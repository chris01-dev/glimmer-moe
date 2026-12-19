"""CPU-only checks of the DFlash-2 port on tiny random models (no downloads, no GPU).

Run:  python tests/test_dflash2.py        (the functions are also collectable by pytest)
"""
import random
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.dflash2 import (  # noqa: E402
    Attention,
    CandidateSelector,
    DFlash2Config,
    DFlash2Drafter,
    DFlash2Model,
    GroupedConv,
)

CFG = DFlash2Config(
    hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    head_dim=16, rms_norm_eps=1e-5, rope_theta=10000.0, vocab_size=512, sliding_window=None, block_size=8,
    mask_token_id=511, target_layer_ids=(1, 3, 5), conv_kernel_size=2, conv_group_size=8, selector_rank=16,
    selector_top_k=4,
)
NF = len(CFG.target_layer_ids) * CFG.hidden_size


class _Embed(nn.Embedding):
    """Like the main model's table: the forward applies a weight-less RMS norm that DFlash must bypass."""

    def __init__(self, n, d):
        super().__init__(n, d)
        self.embed_norm = _Rms()

    def forward(self, ids):
        return self.embed_norm(super().forward(ids))


class _Rms(nn.Module):
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class StubMain(nn.Module):
    def __init__(self, vocab=CFG.vocab_size, hidden=CFG.hidden_size):
        super().__init__()
        self.emb, self.lm_head = _Embed(vocab, hidden), nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.lm_head


F64 = torch.float64  # the caching / rollback checks run in float64 so that rounding cannot hide a real difference


def build(cfg=CFG, seed=0, dtype=torch.float32, **kw):
    torch.manual_seed(seed)
    model, main = DFlash2Model(cfg, dtype=dtype).eval(), StubMain(cfg.vocab_size, cfg.hidden_size).to(dtype).eval()
    return model, main, DFlash2Drafter(model, main, 10_000, **kw)


def scratch(model, main, feats, anchor):
    """One pass with nothing cached: all context keys/values recomputed from the features."""
    n, cfg = feats.shape[0], model.cfg
    kv = model.context_kv(model.project_context(feats), torch.arange(n))
    ids = torch.tensor([anchor] + [cfg.mask_token_id] * (cfg.block_size - 1))
    hidden = model(main.emb.weight[ids], torch.arange(n, n + cfg.block_size), kv, torch.arange(n))
    return hidden, model.propose(hidden, anchor, main.lm_head)


@torch.no_grad()
def test_shapes():
    model, main, dr = build()
    feats = torch.randn(11, NF)
    ctx = model.project_context(feats)
    assert ctx.shape == (11, CFG.hidden_size)
    kv = model.context_kv(ctx, torch.arange(11))
    assert kv.shape == (CFG.num_hidden_layers, 2, 11, CFG.num_key_value_heads, CFG.head_dim)
    hidden = model(torch.randn(CFG.block_size, CFG.hidden_size), torch.arange(11, 11 + CFG.block_size), kv, torch.arange(11))
    assert hidden.shape == (CFG.block_size, CFG.hidden_size) and torch.isfinite(hidden).all()
    toks, cand, scores = model.propose(hidden, 7, main.lm_head, return_lattice=True)
    E, K = CFG.block_size - 1, CFG.selector_top_k
    assert toks.shape == (E,) and cand.shape == (E, K) and scores.shape == (E, K, K)
    assert all(int(t) in cand[e].tolist() for e, t in enumerate(toks))
    assert dr.hidden_layers == [1, 3, 5] and dr.pass_cost > 0 and dr.token_cost == dr.pass_cost
    dr.sync(list(range(11)), feats, 0, True)
    out, passes, processed = dr.draft(7, 5)
    assert out.dtype == torch.long and out.shape == (E,) and (passes, processed) == (1, CFG.block_size)
    # the noise block is embedded without the main model's embedding norm
    ids = torch.tensor([7, 511])
    assert torch.equal(dr._embed_raw(ids), main.emb.weight[ids]) and not torch.allclose(main.emb(ids), main.emb.weight[ids])
    assert isinstance(main.emb.embed_norm, _Rms)
    # no context at all still works (attention over the block only)
    assert model(torch.randn(CFG.block_size, CFG.hidden_size), torch.arange(CFG.block_size)).shape == hidden.shape


@torch.no_grad()
def test_grouped_conv_formula():
    torch.manual_seed(1)
    H, block, taps, group, T = 24, 4, 3, 6, 8  # two blocks, to see that nothing crosses a block boundary
    conv = GroupedConv(H, block, taps, group, dtype=torch.float32)
    conv.base_kernel.copy_(torch.randn(2, taps, H))
    conv.kernel_projection.weight.copy_(torch.randn(2 * taps * (H // group), H) * 0.3)
    x, y = torch.randn(T, H), torch.randn(T, H)
    delta = conv.deltas(x)
    assert delta.shape == (T, 2, taps, H // group)
    flat = x @ conv.kernel_projection.weight.T  # index = (side * taps + tap) * groups + group
    for side, inp in ((0, x), (1, y)):
        want = torch.zeros(T, H)
        for i in range(T):
            for c in range(H):
                g = c // group
                for t in range(taps):
                    if i % block >= t:
                        coef = conv.base_kernel[side, t, c] + flat[i, (side * taps + t) * (H // group) + g]
                        want[i, c] += coef * inp[i - t, c]
        got = conv.apply(inp, delta[:, side], side)
        assert torch.allclose(got, want, atol=1e-5), (side, (got - want).abs().max())
    # identity kernel: base tap 0 = 1, nothing else
    conv.base_kernel.zero_()
    conv.base_kernel[:, 0] = 1.0
    conv.kernel_projection.weight.zero_()
    assert torch.equal(conv.apply(y, conv.deltas(x)[:, 1], 1), y)


@torch.no_grad()
def test_attention_reference():
    """Grouped-query attention with the left-edge window against a naive per-head implementation."""
    torch.manual_seed(2)
    cfg = replace(CFG, sliding_window=6)
    model = DFlash2Model(cfg).eval()
    att: Attention = model.layers[0].self_attn
    S, T, nh, kvh, d = 9, cfg.block_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    ctx, x = torch.randn(S, cfg.hidden_size), torch.randn(T, cfg.hidden_size)
    cpos, pos = torch.arange(S), torch.arange(S, S + T)
    ck, cv = att.kv(ctx, cpos, model.inv_freq)
    got = att(x, pos, torch.stack([ck, cv]), cpos, model.inv_freq)

    def rope(v, p):  # (N, heads, d), rotate-half formulation
        ang = p.float()[:, None] * model.inv_freq[None]
        cos, sin = torch.cat([ang.cos(), ang.cos()], -1)[:, None], torch.cat([ang.sin(), ang.sin()], -1)[:, None]
        rot = torch.cat([-v[..., d // 2 :], v[..., : d // 2]], -1)
        return v * cos + rot * sin

    allx, allp = torch.cat([ctx, x]), torch.cat([cpos, pos])
    q = rope(att.q_norm((x @ att.q_proj.weight.T).view(T, nh, d)), pos)
    k = rope(att.k_norm((allx @ att.k_proj.weight.T).view(S + T, kvh, d)), allp).repeat_interleave(nh // kvh, dim=1)
    v = (allx @ att.v_proj.weight.T).view(S + T, kvh, d).repeat_interleave(nh // kvh, dim=1)
    out = torch.zeros(T, nh, d)
    for i in range(T):
        vis = [j for j in range(S + T) if int(allp[j]) >= int(pos[i]) - (cfg.sliding_window - 1)]
        assert len(vis) < S + T and S + T - 1 in vis  # the window cuts something; later block rows stay visible
        for h in range(nh):
            w = torch.softmax((k[vis, h] @ q[i, h]) / d**0.5, 0)
            out[i, h] = w @ v[vis, h]
    want = out.reshape(T, nh * d) @ att.o_proj.weight.T
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()


@torch.no_grad()
def test_backbone_matches_transformers_dflash1():
    """Without convolution and selector the model is the DFlash-1 backbone: compare with transformers' class."""
    try:
        from transformers import MuseGlimmerAssistantConfig, MuseGlimmerAssistantModel
        from transformers.cache_utils import DFlashCache

        from glimmer_moe.stream import cache_truncate
    except ImportError:
        print("  (transformers has no MuseGlimmerAssistantModel: skipped)")
        return
    torch.manual_seed(3)
    acfg = MuseGlimmerAssistantConfig(
        hidden_size=64, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, sliding_window=64, max_position_embeddings=512, block_size=8, mask_token_id=511,
        target_layer_ids=[1, 3, 5], bos_token_id=0, eos_token_id=1, pad_token_id=2, initializer_range=0.2,
    )
    hf = MuseGlimmerAssistantModel(acfg).eval()
    for n, p in hf.named_parameters():  # make the norms non-trivial
        if "norm" in n:
            p.copy_(1.0 + 0.2 * torch.randn_like(p))
    d = acfg.to_dict()
    cfg = DFlash2Config.from_dict({**d, "conv_kernel_size": 0, "selector_rank": 0})
    assert cfg.sliding_window == 64 and cfg.target_layer_ids == (1, 3, 5) and cfg.block_size == 8
    mine = DFlash2Model(cfg).eval()
    alias = {"encoder.fc.weight": "fc.weight", "encoder.output_norm_enc.weight": "hidden_norm.weight"}
    sd = {alias.get(k, k): v for k, v in hf.state_dict().items()}
    missing, unexpected = mine.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)

    n1, n2, B = 9, 4, cfg.block_size
    feats = torch.randn(n1 + n2, 3 * 64)
    cache = DFlashCache(config=acfg)
    cache.activate_past_recording()
    kv = None
    for a, b in ((0, n1), (n1, n1 + n2)):  # two passes, the second one on top of cached context
        noise = torch.randn(B, 64)
        cache.set_previous_accepted_tokens(b - a)
        want = hf(
            noise_embeds=noise[None], context_hidden_states=feats[None, a:b],
            position_ids=torch.arange(a, b + B)[None], attention_mask=torch.ones(1, b + B, dtype=torch.long), cache=cache,
        ).last_hidden_state[0]
        cache_truncate(cache, B)  # evict the noise block; only context stays cached
        new = mine.context_kv(mine.project_context(feats[a:b]), torch.arange(a, b))
        kv = new if kv is None else torch.cat([kv, new], dim=2)
        got = mine(noise, torch.arange(b, b + B), kv, torch.arange(b))
        assert torch.allclose(got, want, atol=2e-4, rtol=1e-4), (got - want).abs().max()


@torch.no_grad()
def test_selector_formula():
    torch.manual_seed(4)
    sel = CandidateSelector(CFG, dtype=torch.float32)
    for p in sel.parameters():
        p.normal_()
    E, K, anchor = 6, CFG.selector_top_k, 17
    cand = torch.stack([torch.randperm(CFG.vocab_size)[:K] for _ in range(E)])
    unary, hidden = torch.randn(E, K), torch.randn(E, CFG.hidden_size)
    scores = sel.lattice(cand, unary, hidden, anchor)
    A, Bk, W = sel.predecessor_codebook, sel.successor_codebook, sel.hidden_projection.weight
    for e in range(E):
        h = W @ hidden[e]
        for p in range(K):
            prev = anchor if e == 0 else int(cand[e - 1, p])
            for c in range(K):
                want = unary[e, c] + (A[prev] * h * Bk[cand[e, c]]).sum()
                assert torch.allclose(scores[e, p, c], want, atol=1e-3, rtol=1e-4)
    toks = sel.greedy_walk(cand, scores)
    idx, want = 0, []
    for e in range(E):
        idx = max(range(K), key=lambda c: float(scores[e, idx if e else 0, c]))
        want.append(int(cand[e, idx]))
    assert toks.tolist() == want
    # with a zero pairwise term the walk is the plain argmax of the unary logits
    sel.hidden_projection.weight.zero_()
    plain = cand.gather(1, unary.argmax(-1, keepdim=True))[:, 0]
    assert torch.equal(sel.greedy_walk(cand, sel.lattice(cand, unary, hidden, anchor)), plain)


@torch.no_grad()
def test_incremental_equals_scratch():
    model, main, dr = build(seed=5, dtype=F64)
    feats = torch.randn(40, NF, dtype=F64)
    cuts = [0, 13, 14, 22, 40]  # context arrives in pieces, with a drafter pass after each
    for a, b in zip(cuts, cuts[1:]):
        dr.sync(list(range(a, b)), feats[a:b], a, True)
        toks, _, _ = dr.draft(b % 500, 0)
        hidden, want = scratch(model, main, feats[:b], b % 500)
        assert torch.allclose(dr.last_hidden, hidden, atol=1e-10), (b, (dr.last_hidden - hidden).abs().max())
        assert torch.equal(toks, want), b
    assert dr.n_ctx == 40 and not dr.pending
    # two syncs without a pass in between are simply queued
    model2, main2, dr2 = build(seed=5, dtype=F64)
    dr2.sync([], feats[:13], 0, True)
    dr2.sync([], feats[13:40], 13, True)
    assert torch.equal(dr2.draft(40, 0)[0], toks)


@torch.no_grad()
def test_rollback_after_provisional_context():
    model, main, dr = build(seed=6, dtype=F64)
    good, fast, later = torch.randn(20, NF, dtype=F64), torch.randn(30, NF, dtype=F64), torch.randn(9, NF, dtype=F64)
    dr.sync([], good, 0, True)
    first = dr.draft(3, 0)[0]
    # fast mode adds provisional context three times, with drafter passes in between (as the chain does)
    dr.sync([], fast[:5], 20, False)
    prov = dr.draft(4, 0)[0]
    assert torch.equal(prov, scratch(model, main, torch.cat([good, fast[:5]]), 4)[1])  # provisional context is used
    dr.sync([], fast[5:17], 25, False)
    dr.draft(5, 0)
    dr.sync([], fast[17:], 37, False)  # left pending: never turned into keys/values
    assert dr.snap == 20 and dr.n_ctx == 37 and len(dr.pending) == 1
    # the full model verified 9 tokens from position 20: all provisional context must be gone
    dr.sync([], later, 20, True)
    assert dr.snap is None and dr.n_ctx == 20
    after = dr.draft(6, 0)[0]
    after_hidden = dr.last_hidden

    _, _, clean = build(seed=6, dtype=F64)  # same weights, never saw the provisional context
    clean.sync([], good, 0, True)
    assert torch.equal(clean.draft(3, 0)[0], first)
    clean.sync([], later, 20, True)
    assert torch.equal(clean.draft(6, 0)[0], after)
    assert torch.equal(clean.last_hidden, after_hidden)  # bit-identical, not just close
    assert torch.equal(clean.kv[:, :, :29], dr.kv[:, :, :29]) and clean.n_ctx == dr.n_ctx == 29
    assert not torch.equal(prov, after)


@torch.no_grad()
def test_sliding_window_and_pruning():
    W = 12
    cfg = replace(CFG, sliding_window=W)
    model, main, pruned = build(cfg, seed=7, dtype=F64)
    _, _, full = build(cfg, seed=7, dtype=F64, prune=False)
    feats = torch.randn(150, NF, dtype=F64)
    n = 0
    rng = random.Random(0)
    while n < 150:
        k = min(rng.randint(1, 9), 150 - n)
        for d in (pruned, full):
            d.sync([], feats[n : n + k], n, True)
        n += k
        if rng.random() < 0.3:  # a provisional detour that is rolled back by the next verified sync
            junk = torch.randn(rng.randint(1, 20), NF, dtype=F64)
            for d in (pruned, full):
                d.draft(1, 0)
                d.sync([], junk, n, False)
                d.draft(2, 0)
        a, b = pruned.draft(n % 500, 0)[0], full.draft(n % 500, 0)[0]
        err = (pruned.last_hidden - full.last_hidden).abs().max().item()  # masked keys vs dropped keys
        assert torch.equal(a, b) and err < 1e-10, (n, err)
    assert pruned.off > 0 and full.off == 0 and pruned._rows() <= 2 * W + 9 + 20
    hidden, toks = scratch(model, main, feats, 150 % 500)
    assert torch.allclose(pruned.last_hidden, hidden, atol=1e-10) and torch.equal(a, toks)
    # a key at position j is visible to a query at position p iff j >= p - (W - 1): the first block row
    # (p = 150) still sees position 139, nothing sees 138
    changed = feats.clone()
    changed[:139] = torch.randn(139, NF, dtype=F64)
    assert torch.allclose(scratch(model, main, changed, 150)[0], hidden, atol=1e-10)
    changed = feats.clone()
    changed[139] = torch.randn(NF, dtype=F64)
    other = scratch(model, main, changed, 150)[0]
    assert not torch.allclose(other[0], hidden[0], atol=1e-4)
    # with one layer and no convolution the later block rows (p >= 151) cannot be reached by position 139 at all
    one = replace(cfg, num_hidden_layers=1, conv_kernel_size=0, conv_group_size=0)
    m1, main1, _ = build(one, seed=8, dtype=F64)
    h_a, h_b = scratch(m1, main1, feats, 150)[0], scratch(m1, main1, changed, 150)[0]
    assert not torch.allclose(h_a[0], h_b[0], atol=1e-4) and torch.allclose(h_a[1:], h_b[1:], atol=1e-10)


@torch.no_grad()
def test_chain_is_lossless_and_cache_ends_verified():
    """The real driver (cascade.Chain) on a tiny Glimmer: output equals greedy, and after a run with a fast tier
    the drafter's cached context equals what the full model's hidden states give from scratch."""
    try:
        from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
    except ImportError:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    from glimmer_moe.cascade import Chain
    from glimmer_moe.mlp import MoE

    torch.manual_seed(0)
    text = dict(
        vocab_size=512, hidden_size=64, intermediate_size=192, num_hidden_layers=8, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, sliding_window=16, max_position_embeddings=512,
        bos_token_id=0, eos_token_id=1, pad_token_id=2, initializer_range=0.2,
    )
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)
    mcfg = MuseGlimmerConfig(text_config=text, vision_config=vision, out_hidden_size=128, projector_hidden_size=64,
                             image_token_id=510, video_token_id=509)
    main = MuseGlimmerForConditionalGeneration(mcfg).eval()
    prompt, N = torch.randint(3, 500, (24,)), 60
    P = prompt.numel()
    long = main.generate(prompt[None], max_new_tokens=N + 48, do_sample=False, eos_token_id=None, pad_token_id=2)[0]
    ref = long[: P + N]  # greedy output; the chain may have verified a few tokens beyond it
    moe = MoE(main, n_groups=8)
    for b in moe.blocks:
        b.router_w = torch.randn_like(b.router_w)
    cfg = replace(CFG, sliding_window=16)
    drafter_model = DFlash2Model(cfg).eval()
    rng = random.Random(1)

    class Oracle(DFlash2Drafter):
        """Runs the real pass, then overwrites the (random-weight) guesses with the true continuation up to a
        random slot, so that the chain accepts runs of varying length."""

        def draft(self, anchor, n=0):
            toks, passes, processed = super().draft(anchor, n)
            if self.snap is None:  # all context verified: the anchor is the greedy token right after it
                assert anchor == int(long[self.n_ctx])
            true = long[self.n_ctx + 1 : self.n_ctx + self.block]
            good = min(rng.randint(0, self.block - 1), len(true))
            toks = toks.clone()
            toks[:good] = true[:good]
            return toks, passes, processed

    def run(name, **kw):
        dr = Oracle(drafter_model, main, moe.p_token) if kw.pop("drafter", False) else None
        out, led = Chain(main, moe, drafter=dr, **kw).generate(prompt, max_new_tokens=N)
        assert torch.equal(out, ref), name
        return dr, led

    run("plain")
    dr, led = run("dflash2 + full", drafter=True)
    assert led.draft_passes == led.full_passes and max(led.accepted_per_full) > 2
    for name, kw in {
        "dflash2 + fast + full": dict(fast=dict(keep=4), chunk=12),
        "dflash2 + fast(pass) + full": dict(fast=dict(keep=4, scope="pass"), chunk=12),
        "dflash2 + fast + full, early handover": dict(fast=dict(keep=4), chunk=12, stop_margin=0.2),
    }.items():
        dr, led = run(name, drafter=True, **kw)
        assert led.fast_passes > 0 and dr.snap is None
        # every cached row must come from full-mode hidden states (fast-mode context fully rolled back)
        dr._flush()
        n = dr.n_ctx
        assert P + N - 1 <= n <= long.numel()
        hs = main(input_ids=long[None, :n], output_hidden_states=True).hidden_states
        feats = torch.cat([hs[i + 1][0] for i in dr.hidden_layers], dim=-1)
        want = drafter_model.context_kv(drafter_model.project_context(feats), torch.arange(n))
        got = dr.kv[:, :, : dr._rows()]
        err = (got - want[:, :, dr.off :]).abs().max().item()
        assert err < 5e-3, (name, err)
        with moe.fast(4):  # ... and fast-mode states would have been far off
            hs = main(input_ids=long[None, :n], output_hidden_states=True).hidden_states
        fast_feats = torch.cat([hs[i + 1][0] for i in dr.hidden_layers], dim=-1)
        off = drafter_model.context_kv(drafter_model.project_context(fast_feats), torch.arange(n))[:, :, dr.off :]
        far = (got - off).abs().max().item()
        assert far > 20 * err, (name, err, far)
        print(f"  {name}: full passes {led.full_passes}, fast {led.fast_passes}, draft {led.draft_passes}; "
              f"tokens per full pass up to {max(led.accepted_per_full)}; cached context off by {err:.0e} "
              f"(fast-mode states would be off by {far:.1f})")
    moe.detach()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("ALL OK")
