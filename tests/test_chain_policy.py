"""The chain's policy switches (pad, trust, max_rounds, skip_conf) and the drafter's lattice continuation.

CPU only, tiny random models, no downloads.  What is shown:
  * every combination of the switches reproduces plain greedy output exactly,
  * with the defaults the chain makes exactly the passes the old loop made (a copy of it is kept below),
  * from the same position a padded cycle never approves fewer tokens than the plain one (always true), and
    over whole runs padding needs fewer full passes in total (a single run can need one or two more, because
    it lands on other positions; those runs are printed),
  * the drafter's cached context is fully verified again after every run.

Random weights give a fast mode that almost never agrees with the full model, so fast mode here only thins the
last layers (agreement about 0.6 to 0.8), and the drafters are made right up to a slot that depends only on the
position (so that two runs that reach the same position see the same draft).

Run:  python tests/test_chain_policy.py        (the functions are also collectable by pytest)
"""
import itertools
import random
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.cascade import CausalLMDrafter, Chain, DFlashDrafter, Ledger, NoDrafter, _lead  # noqa: E402
from glimmer_moe.dflash2 import CandidateSelector, DFlash2Drafter, DFlash2Model  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.probe import applied  # noqa: E402
from glimmer_moe.stream import Stream  # noqa: E402
from tests.test_dflash2 import CFG, F64, build  # noqa: E402
from tests.test_glimmer_structure import tiny  # noqa: E402
from tests.test_nvfp4 import packed_model  # noqa: E402

N = 60  # new tokens per run
FAST_A = dict(keep=[8] * 7 + [4])  # tiny Glimmer: only the last layer is thinned, routed per token
FAST_B = dict(keep=[8] * 6 + [4, 4], scope="pass")  # the last two layers, one expert choice per pass
MARGIN = 0.00035  # early handover: about the median top-1 / top-2 gap of fast mode on the tiny Glimmer
SWITCHES = dict(pad=(False, True), trust=(0.0, 0.93), max_rounds=(0, 1, 2), skip_conf=(0.0, 0.9))


def combos(**grid):
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]


def label(kw):
    fast = kw.get("fast")
    parts = [] if fast is None else [f"fast={fast['keep']}" + (" per-pass" if fast.get("scope") == "pass" else "")]
    return ", ".join(parts + [f"{k}={v}" for k, v in kw.items() if k != "fast"]) or "defaults"


# --------------------------------------------------------------------------- #
# The round loop as it was before the switches existed (reference for the defaults)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def old_generate(c: Chain, prompt, max_new_tokens):
    dr, led = c.drafter, Ledger()
    st = Stream(c.model, hidden_layers=dr.hidden_layers)
    prompt = prompt.view(-1).cpu()
    P = prompt.numel()
    with c._full():
        lg = st.feed(prompt, last_only=True)
    st.trim()
    dr.sync(prompt.tolist(), st.last_hidden, 0, True)
    anchor = int(lg[-1].argmax())
    out = prompt.tolist() + [anchor]
    plain = c.fast is None and isinstance(dr, NoDrafter)

    def done():
        return len(out) - P >= max_new_tokens or (c.eos is not None and c.eos in out[P:])

    while not done():
        snap = st.snapshot()
        chunk: list[int] = []
        if c.fast is not None:
            cur = anchor
            while len(chunk) < c.chunk:
                d, dp, dt = dr.draft(cur, c.gamma)
                led.draft_passes += dp
                led.mem += dp * dr.pass_cost
                led.cpu += dt * dr.token_cost if not isinstance(dr, DFlashDrafter) else dp * dr.pass_cost
                seg = torch.cat([torch.tensor([cur]), d])
                with applied(c.moe, c.fast):
                    lf = st.feed(seg)
                p = lf.argmax(-1).cpu()
                ntok, act, uni = c.moe.last_pass()
                led.fast_passes += 1
                led.mem += c.moe.cost(uni)
                led.cpu += ntok * c.moe.cost(act)
                n = _lead(d, p)
                led.fast_ok += n
                led.fast_checked += n + (1 if n < len(d) else 0)
                st.truncate(len(d) - n)
                dr.sync(seg[: n + 1].tolist(), None if st.last_hidden is None else st.last_hidden[: n + 1], st.n - (n + 1), False)
                led.accepted_per_fast.append(n + 1)
                unsure = False
                if c.stop_margin > 0:
                    top2 = lf[n].float().softmax(-1).topk(2).values
                    unsure = float(top2[0] - top2[1]) < c.stop_margin
                if unsure:
                    chunk += d[:n].tolist()
                    break
                chunk += d[:n].tolist() + [int(p[n])]
                cur = int(p[n])
                if c.eos is not None and c.eos in chunk:
                    break
            st.restore(snap)
        elif not plain:
            d, dp, dt = dr.draft(anchor, c.gamma)
            led.draft_passes += dp
            led.mem += dp * dr.pass_cost
            led.cpu += dt * dr.token_cost if not isinstance(dr, DFlashDrafter) else dp * dr.pass_cost
            chunk = d.tolist()
        seg = torch.tensor([anchor] + chunk)
        with c._full():
            q = st.feed(seg).argmax(-1).cpu()
        led.full_passes += 1
        led.mem += 1.0
        led.cpu += seg.numel()
        k = _lead(seg[1:], q)
        led.full_ok += k
        led.full_checked += k + (1 if k < len(chunk) else 0)
        st.truncate(len(chunk) - k)
        st.trim()
        dr.sync(seg[: k + 1].tolist(), None if st.last_hidden is None else st.last_hidden[: k + 1], st.n - (k + 1), True)
        out += chunk[:k] + [int(q[k])]
        led.accepted_per_full.append(k + 1)
        anchor = int(q[k])
    out = out[: P + max_new_tokens]
    if c.eos is not None and c.eos in out[P:]:
        out = out[: P + out[P:].index(c.eos) + 1]
    led.generated = len(out) - P - 1
    return torch.tensor(out), led


OLD_FIELDS = ("full_passes", "fast_passes", "draft_passes", "mem", "cpu", "generated", "accepted_per_full",
              "accepted_per_fast", "full_checked", "full_ok", "fast_checked", "fast_ok")


def same_ledger(a: Ledger, b: Ledger):
    return all(getattr(a, f) == getattr(b, f) for f in OLD_FIELDS)


# --------------------------------------------------------------------------- #
# Tiny models
# --------------------------------------------------------------------------- #
_G: dict = {}


def glimmer():
    """Tiny Glimmer with experts, its greedy output, a tiny DFlash-2 and a tiny DFlash-1 assistant."""
    if not _G:
        try:
            main, asst = tiny()
        except ImportError:
            return None
        prompt = torch.randint(3, 500, (24,))
        with torch.no_grad():
            long = main.generate(prompt[None], max_new_tokens=N + 48, do_sample=False, eos_token_id=None, pad_token_id=2)[0]
        moe = MoE(main, n_groups=8)
        for b in moe.blocks:
            b.router_w = torch.randn_like(b.router_w)
        dm = DFlash2Model(replace(CFG, sliding_window=16)).eval()
        _G.update(main=main, asst=asst, moe=moe, prompt=prompt, long=long, ref=long[: prompt.numel() + N], dm=dm)
    return _G


class LatticeOracle(DFlash2Drafter):
    """Runs the real pass, then rewrites the candidate lattice from the true continuation ``long``.

    * The greedy walk follows the truth for the first g slots and is wrong from slot g on.
    * At slot g the true token is a candidate the walk does not pick; the walk that starts from it
      (``continuation``) follows the truth for m more slots.
    g and m depend only on the position, so the draft is a function of the context, as for a real drafter.
    """

    def __init__(self, drafter_model, main, target, long, seed=1):
        super().__init__(drafter_model, main, target)
        rng = random.Random(seed)
        self.long = long
        self.plan = [(rng.randint(0, self.block - 1), rng.randint(0, 4)) for _ in range(long.numel() + self.block)]

    def draft(self, anchor, n=0):
        _, passes, processed = super().draft(anchor, n)
        if self.snap is None:  # all context verified: the anchor is the greedy token right after it
            assert anchor == int(self.long[self.n_ctx])
        cand, scores = self.last_cand.clone(), self.last_scores.clone()
        true = self.long[self.n_ctx + 1 : self.n_ctx + self.block].tolist()
        g, m = self.plan[self.n_ctx]
        g, big = min(g, len(true)), 1e4

        def put(e, c, tok):  # make tok candidate c of slot e; the candidates of a slot stay distinct
            hit = (cand[e] == tok).nonzero()
            if hit.numel():
                cand[e, int(hit[0])] = cand[e, c]
            cand[e, c] = tok

        for e in range(g):
            put(e, 0, true[e])
            scores[e, :, 0] = big
        if g < len(true):
            put(g, 1, true[g])
            scores[g, :, 1] = -big
            for e in range(g + 1, min(g + 1 + m, len(true))):
                put(e, 0, true[e])
                scores[e, :, 0] = -big  # reachable only from the true token before it
                scores[e, 1 if e == g + 1 else 0, 0] = big
        tokens = CandidateSelector.greedy_walk(cand, scores)
        self._keep_lattice(tokens, cand, scores)
        return tokens, passes, processed


def oracle(G):
    return LatticeOracle(G["dm"], G["main"], G["moe"].p_token, G["long"])


@torch.no_grad()
def cache_error(G, dr):
    """How far the drafter's cached context is from what the full model's hidden states give from scratch."""
    dr._flush()
    n = dr.n_ctx
    assert G["prompt"].numel() + N - 1 <= n <= G["long"].numel()
    hs = G["main"](input_ids=G["long"][None, :n], output_hidden_states=True).hidden_states
    feats = torch.cat([hs[i + 1][0] for i in dr.hidden_layers], dim=-1)
    want = G["dm"].context_kv(G["dm"].project_context(feats), torch.arange(n))
    return (dr.kv[:, :, : dr._rows()] - want[:, :, dr.off :]).abs().max().item()


def check_ledger(led: Ledger, kw: dict, block_drafter: bool):
    """Counts that must hold on every path."""
    mr, name = kw.get("max_rounds", 0), label(kw)
    assert led.generated == N - 1, name
    assert led.full_ok == sum(led.accepted_per_full) - led.full_passes, name
    assert led.fast_ok == sum(led.accepted_per_fast) - led.fast_passes == led.fast_checked - (led.fast_checked - led.fast_ok), name
    assert 0 <= led.full_checked - led.full_ok <= led.full_passes, name  # at most one miss per full pass
    assert 0 <= led.fast_checked - led.fast_ok <= led.fast_passes, name
    assert led.fast_passes >= led.full_passes - led.skips, name  # a cycle has a fast pass unless it was skipped
    if block_drafter:
        assert led.draft_passes == led.fast_passes + led.skips, name  # one drafter pass per round, one per skipped cycle
    if mr:
        assert led.fast_passes <= mr * (led.full_passes - led.skips), name
    if not kw.get("skip_conf"):
        assert led.skips == 0, name
    if not kw.get("trust"):
        assert led.trusted == 0, name
    if not kw.get("pad"):
        assert led.pad_checked == led.pad_ok == 0, name
    assert 0 <= led.pad_ok <= led.pad_checked <= led.full_checked and led.pad_ok <= led.full_ok, name
    assert led.trusted <= led.fast_ok, name


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
@torch.no_grad()
def test_lattice_continuation_and_confidence():
    model, main, dr = build(seed=11, dtype=F64)
    E, K = CFG.block_size - 1, CFG.selector_top_k
    assert dr.last_cand is None and dr.last_conf is None and dr.continuation(0, 5).numel() == 0
    dr.sync([], torch.randn(19, len(CFG.target_layer_ids) * CFG.hidden_size, dtype=F64), 0, True)
    toks, _, _ = dr.draft(7, 0)
    want_toks, cand, scores = model.propose(dr.last_hidden, 7, main.lm_head, return_lattice=True)
    assert torch.equal(toks, want_toks) and torch.equal(toks, model.propose(dr.last_hidden, 7, main.lm_head))
    assert torch.equal(dr.last_cand, cand) and torch.equal(dr.last_scores, scores)
    assert dr.last_cand.shape == (E, K) and dr.last_scores.shape == (E, K, K)
    # confidence: probability of the drafted token among its slot's candidates, given the token drafted before it
    assert dr.last_conf.shape == (E,) and dr.last_conf.dtype == torch.float32
    prev = 0
    for e in range(E):
        row = scores[e, prev].softmax(-1)
        prev = cand[e].tolist().index(int(toks[e]))
        assert abs(float(dr.last_conf[e]) - float(row[prev])) < 1e-6 and float(row[prev]) == float(row.max())
        assert 1.0 / K <= float(dr.last_conf[e]) <= 1.0
    # continuation: the walk for the later slots from any candidate of a slot, checked against the definition
    off_path = 0
    for slot in range(E):
        assert torch.equal(dr.continuation(slot, int(toks[slot])), toks[slot + 1 :])  # the draft continues itself
        for c in range(K):
            idx, want = c, []
            for e in range(slot + 1, E):
                idx = max(range(K), key=lambda j: float(scores[e, idx, j]))
                want.append(int(cand[e, idx]))
            got = dr.continuation(slot, int(cand[slot, c]))
            assert got.dtype == torch.long and got.tolist() == want
            off_path += got.tolist() != toks[slot + 1 :].tolist()
        outside = next(t for t in range(CFG.vocab_size) if t not in cand[slot].tolist())
        assert dr.continuation(slot, outside).numel() == 0  # not a candidate of that slot
    assert off_path > 0  # some other candidate really leads to a different continuation
    assert dr.continuation(E - 1, int(cand[E - 1, 1])).numel() == 0  # nothing after the last slot
    assert dr.continuation(E, int(toks[0])).numel() == 0 and dr.continuation(-1, int(toks[0])).numel() == 0
    dr.reset()
    assert dr.last_cand is None and dr.last_scores is None and dr.last_conf is None
    # without a candidate selector there is no lattice: no confidence (the chain then never skips), no continuation
    _, _, plain = build(replace(CFG, selector_rank=0, selector_top_k=0), seed=12)
    plain.sync([], torch.randn(9, len(CFG.target_layer_ids) * CFG.hidden_size), 0, True)
    toks = plain.draft(7, 0)[0]
    assert toks.shape == (E,) and plain.last_conf is None and plain.continuation(0, int(toks[0])).numel() == 0


@torch.no_grad()
def test_defaults_make_the_old_passes():
    G = glimmer()
    if G is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    main, moe, prompt, ref = G["main"], G["moe"], G["prompt"], G["ref"]
    setups = {
        "plain": (lambda: None, {}),
        "dflash2 + full": (lambda: oracle(G), {}),
        "fast + full": (lambda: None, dict(fast=dict(keep=4), chunk=6)),
        "fast + full, early handover": (lambda: None, dict(fast=FAST_A, chunk=6, stop_margin=MARGIN)),
        "dflash2 + fast": (lambda: oracle(G), dict(fast=FAST_A, chunk=12)),
        "dflash2 + fast (4 of 8 everywhere)": (lambda: oracle(G), dict(fast=dict(keep=4), chunk=12)),
        "dflash2 + fast per-pass, early handover": (lambda: oracle(G), dict(fast=FAST_B, chunk=12, stop_margin=MARGIN)),
        "dflash2 + fast, chunk 4, early handover": (lambda: oracle(G), dict(fast=FAST_A, chunk=4, stop_margin=MARGIN)),
        "dflash1 + fast": (lambda: DFlashDrafter(G["asst"], main, moe.p_token), dict(fast=FAST_A, chunk=12)),
    }
    for name, (D, kw) in setups.items():
        out, led = Chain(main, moe, drafter=D(), **kw).generate(prompt, max_new_tokens=N)
        old_out, old_led = old_generate(Chain(main, moe, drafter=D(), **kw), prompt, N)
        assert torch.equal(out, ref) and torch.equal(old_out, ref), name
        assert same_ledger(led, old_led), (name, led.summary(), old_led.summary())
        assert led.trusted == led.skips == led.pad_checked == led.pad_ok == 0, name
        print(f"  {name:40s} full {led.full_passes:2d}, fast {led.fast_passes:3d}, draft {led.draft_passes:3d}: same as the old loop")


BASES = (dict(fast=FAST_A, chunk=12), dict(fast=FAST_A, chunk=12, stop_margin=MARGIN),
         dict(fast=FAST_B, chunk=12, stop_margin=MARGIN), dict(fast=FAST_B, chunk=4))
_SWEEP: dict = {}


@torch.no_grad()
def sweep(G):
    """Every combination of the switches on tiny Glimmer + DFlash-2, run once: label -> Ledger (all checks inside)."""
    if _SWEEP:
        return _SWEEP
    main, moe, prompt, ref = G["main"], G["moe"], G["prompt"], G["ref"]
    seen = dict(trusted=0, skips=0, pad_ok=0, pad_ok_lattice=0, runs=0)
    worst = 0.0
    table = {}
    for base in BASES:
        for sw in combos(**SWITCHES):
            kw = {**base, **sw}
            dr = oracle(G)
            out, led = Chain(main, moe, drafter=dr, **kw).generate(prompt, max_new_tokens=N)
            assert torch.equal(out, ref), label(kw)
            check_ledger(led, kw, block_drafter=True)
            if kw["fast"].get("scope") == "pass":  # one expert choice per pass: every fast pass costs the same
                frac = sum(kw["fast"]["keep"]) / (moe.G * len(moe.blocks))
                want = led.full_passes + led.draft_passes * dr.pass_cost + led.fast_passes * moe.cost(frac)
                assert abs(led.mem - want) < 1e-6, (label(kw), led.mem, want)
            # the drafter is back on verified context only, and that context comes from full-mode states
            assert dr.snap is None, label(kw)
            err = cache_error(G, dr)
            assert err < 5e-3, (label(kw), err)
            worst = max(worst, err)
            seen["runs"] += 1
            seen["trusted"] += led.trusted
            seen["skips"] += led.skips
            seen["pad_ok"] += led.pad_ok
            if not kw.get("stop_margin"):
                seen["pad_ok_lattice"] += led.pad_ok  # without early handover only the lattice continuation pads
            table[label(kw)] = led
    assert seen["trusted"] > 0 and seen["skips"] > 0 and seen["pad_ok"] > 0 and seen["pad_ok_lattice"] > 0, seen
    _SWEEP.update(table)
    print(f"  {seen['runs']} runs on tiny Glimmer + DFlash-2, all identical to plain greedy; cached context off by at most {worst:.0e}")
    print(f"  the switches did something: {seen['trusted']} drafted tokens trusted, {seen['skips']} cycles without a fast pass, "
          f"{seen['pad_ok']} padding guesses approved ({seen['pad_ok_lattice']} of them in runs where only the lattice pads)")
    assert len(table) == seen["runs"]  # every run has its own label
    for sw in (dict(pad=False, trust=0.0, max_rounds=0, skip_conf=0.0), dict(pad=True, trust=0.0, max_rounds=0, skip_conf=0.0),
               dict(pad=True, trust=0.93, max_rounds=1, skip_conf=0.0), dict(pad=True, trust=0.93, max_rounds=1, skip_conf=0.9)):
        led = table[label({**BASES[2], **sw})]  # per-pass routing with early handover, as in the real chain runs
        print(f"    {label(sw):58s} full {led.full_passes:2d}, fast {led.fast_passes:2d}, draft {led.draft_passes:2d}, "
              f"tokens per full pass {led.generated / led.full_passes:.2f}")
    return _SWEEP


@torch.no_grad()
def test_every_combination_is_lossless():
    G = glimmer()
    if G is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    main, moe, prompt, ref = G["main"], G["moe"], G["prompt"], G["ref"]
    sweep(G)
    # the old DFlash-1 driver has no lattice and no confidence: the switches must still be safe with it
    kw = dict(fast=FAST_A, chunk=12, stop_margin=MARGIN, pad=True, trust=0.5, max_rounds=1, skip_conf=0.5)
    out, led = Chain(main, moe, drafter=DFlashDrafter(G["asst"], main, moe.p_token), **kw).generate(prompt, max_new_tokens=N)
    assert torch.equal(out, ref) and led.skips == 0
    check_ledger(led, kw, block_drafter=True)
    # no drafter at all (fast mode drafts token by token)
    for sw in combos(pad=(False, True), max_rounds=(0, 2), skip_conf=(0.0, 0.9)):
        kw = dict(fast=FAST_A, chunk=6, stop_margin=MARGIN, trust=0.5, **sw)
        out, led = Chain(main, moe, **kw).generate(prompt, max_new_tokens=N)
        assert torch.equal(out, ref) and led.skips == led.trusted == led.draft_passes == 0, label(kw)
        check_ledger(led, kw, block_drafter=False)


@torch.no_grad()
def test_pad_never_lowers_tokens_per_full_pass():
    G = glimmer()
    if G is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    main, moe, prompt, long = G["main"], G["moe"], G["prompt"], G["long"]
    P = prompt.numel()

    # 1. One cycle from every verified position.  The rounds of a cycle do not depend on ``pad``, so the padded
    #    chunk is the plain chunk plus a tail and the full model can only approve more: this must hold always.
    gained = cycles = 0
    for base in (dict(fast=FAST_A, chunk=12, stop_margin=MARGIN), dict(fast=FAST_B, chunk=12, max_rounds=1),
                 dict(fast=FAST_A, chunk=4, trust=0.93),
                 dict(fast=FAST_A, chunk=12, stop_margin=MARGIN, trust=0.93, max_rounds=2, skip_conf=0.9)):
        for x in range(P, P + N, 2):
            a, b = (Chain(main, moe, drafter=oracle(G), pad=pad, **base).generate(long[:x], max_new_tokens=2)[1].accepted_per_full
                    for pad in (False, True))
            assert len(a) == len(b) == 1 and b[0] >= a[0], (label(base), x, a, b)
            gained += b[0] > a[0]
            cycles += 1
    assert gained > 0
    print(f"  one cycle from each of {cycles} (setting, position) pairs: padding never approved fewer tokens, and more in {gained}")

    # 2. Whole runs.  A padded run lands on other positions, so one run can come out a pass or two behind;
    #    over all settings padding needs fewer full passes.
    table = sweep(G)
    pairs = [(k, table[k], table[k.replace("pad=False", "pad=True")]) for k in table if "pad=False" in k]
    assert len(pairs) == len(table) // 2 and all(a.generated == b.generated for _, a, b in pairs)
    plain, padded = sum(a.full_passes for _, a, _ in pairs), sum(b.full_passes for _, _, b in pairs)
    fewer = sum(b.full_passes < a.full_passes for _, a, b in pairs)
    more = [(k, a.full_passes, b.full_passes) for k, a, b in pairs if b.full_passes > a.full_passes]
    assert padded < plain and fewer > len(more), (plain, padded, fewer, more)
    print(f"  whole runs, {len(pairs)} settings: full passes without / with padding {plain} / {padded} "
          f"(tokens per full pass {sum(a.generated for _, a, _ in pairs) / plain:.2f} -> {sum(b.generated for _, _, b in pairs) / padded:.2f}); "
          f"fewer full passes with padding in {fewer} settings, the same in {len(pairs) - fewer - len(more)}, more in {len(more)}")
    for k, x, y in more:
        print(f"    more full passes with padding ({x} -> {y}): {k}")


class SlotNoise(CausalLMDrafter):
    """A token-by-token drafter that is wrong from a slot on; the slot depends only on the position."""

    def __init__(self, model, target, seed=3):
        super().__init__(model, target)
        rng = random.Random(seed)
        self.plan = [rng.randint(0, 5) for _ in range(512)]

    def draft(self, anchor, n):
        d, passes, tokens = super().draft(anchor, n)
        d = d.clone()
        g = self.plan[len(self.ctx)]
        d[g:] = 3 + (d[g:] - 3 + 1) % 297  # another token (ids 0-2 are reserved)
        return d, passes, tokens


@torch.no_grad()
def test_packed_model_with_token_drafter():
    """Tiny packed (NVFP4) model; the drafter is a copy of the same model, so it is right until the noise sets in."""
    model = packed_model()
    data = torch.randint(3, 300, (4096,))
    x = data[:16]
    greedy = model.generate(x[None], max_new_tokens=48, do_sample=False, pad_token_id=2, eos_token_id=None)[0]
    moe = MoE(model, n_groups=8)
    for b in moe.blocks:
        b.router_w = torch.randn_like(b.router_w)
    twin = packed_model()  # same seed, same weights
    fast, margin = dict(keep=[8, 8, 8, 4]), 0.015
    D = lambda: SlotNoise(twin, moe.p_token)  # noqa: E731

    def run(**kw):
        out, led = Chain(model, moe, drafter=D(), gamma=5, chunk=10, **kw).generate(x, max_new_tokens=48)
        assert torch.equal(out, greedy), label(kw)
        return led

    for kw in (dict(fast=fast), dict(fast=fast, stop_margin=margin), dict(fast=dict(keep=4, scope="pass"), stop_margin=margin)):
        led = run(**kw)
        _, old = old_generate(Chain(model, moe, drafter=D(), gamma=5, chunk=10, **kw), x, 48)
        assert same_ledger(led, old), label(kw)
    seen = dict(trusted=0, pad_ok=0, runs=0)
    lower, total = [], [0, 0]
    for sm in (0.0, margin):
        for sw in combos(trust=(0.0, 0.7), max_rounds=(0, 1, 2), skip_conf=(0.0, 0.9)):
            leds = []
            for pad in (False, True):
                kw = dict(fast=fast, stop_margin=sm, pad=pad, **sw)
                led = run(**kw)
                assert led.generated == 47 and led.skips == 0, label(kw)  # no confidence signal: never skipped
                assert led.full_ok == sum(led.accepted_per_full) - led.full_passes
                assert led.fast_ok == sum(led.accepted_per_fast) - led.fast_passes
                assert led.draft_passes == 5 * led.fast_passes  # one drafter pass per drafted token
                if sw["max_rounds"]:
                    assert led.fast_passes <= sw["max_rounds"] * led.full_passes
                if not sw["trust"]:
                    assert led.trusted == 0
                if not pad or not sm:
                    assert led.pad_checked == 0, label(kw)  # this drafter has no lattice: padding needs early handover
                seen["trusted"] += led.trusted
                seen["pad_ok"] += led.pad_ok
                seen["runs"] += 1
                leds.append(led)
            if leds[1].full_passes > leds[0].full_passes:
                lower.append((label(kw), leds[0].full_passes, leds[1].full_passes))
            total[0] += leds[0].full_passes
            total[1] += leds[1].full_passes
    assert seen["trusted"] > 0 and seen["pad_ok"] > 0, seen
    assert total[1] <= total[0], total
    print(f"  {seen['runs']} runs on the tiny packed model with a token-by-token drafter, all identical to plain greedy; "
          f"{seen['trusted']} drafted tokens trusted, {seen['pad_ok']} padding guesses approved; "
          f"full passes without / with padding {total[0]} / {total[1]}, more with padding in {len(lower)} settings")
    for k, x, y in lower:
        print(f"    more full passes with padding ({x} -> {y}): {k}")
    moe.detach()


@torch.no_grad()
def test_switch_values_are_checked():
    G = glimmer()
    if G is None:
        return
    for bad in (dict(trust=1.5), dict(trust=-0.1), dict(max_rounds=-1), dict(skip_conf=-0.5)):
        try:
            Chain(G["main"], G["moe"], fast=FAST_A, **bad)
        except ValueError:
            continue
        raise AssertionError(bad)


@torch.no_grad()
def test_one_round_ignores_chunk_length():
    """With max_rounds=1 a cycle is one round whatever ``chunk`` says: such runs need no second chunk length."""
    G = glimmer()
    if G is None:
        return
    for sw in (dict(pad=True), dict(pad=True, trust=0.93, skip_conf=0.9), dict(stop_margin=MARGIN)):
        a, b = (Chain(G["main"], G["moe"], drafter=oracle(G), fast=FAST_B, chunk=c, max_rounds=1, **sw).generate(G["prompt"], N)[1]
                for c in (4, 12))
        assert same_ledger(a, b) and (a.pad_ok, a.skips, a.trusted) == (b.pad_ok, b.skips, b.trusted), label(sw)


def test_policy_names_on_the_command_line():
    """scripts/run_chain.py: every policy gets its own setup name, the same from --policies and from the single flags."""
    from scripts.run_chain import check_policy, parse_policies, policy_suffix, setups_for

    pols = parse_policies("none; pad; pad,max_rounds=1; pad,trust=0.3,max-rounds=1; pad=1,trust=0.3,max_rounds=1,skip_conf=0.9; pad=0,trust=0")
    assert pols == [{}, dict(pad=True), dict(pad=True, max_rounds=1), dict(pad=True, trust=0.3, max_rounds=1),
                    dict(pad=True, trust=0.3, max_rounds=1, skip_conf=0.9), {}]
    assert isinstance(pols[2]["max_rounds"], int)
    names = [policy_suffix(p) for p in pols]
    assert names == ["", ", pad", ", pad, max rounds 1", ", pad, trust 0.3, max rounds 1", ", pad, trust 0.3, max rounds 1, skip 0.9", ""]

    class Sched:  # stands in for the MoE controller: only the per-layer budgets are asked for
        def schedule(self, frac):
            return [4]

    seen = {}
    for pol in pols:
        S = setups_for(Sched(), [0.25], 16, 8, 0.3, True, ["stop+pass"], ", add-on" + policy_suffix(pol), pol)
        assert "pad" not in S["drafter + full"] and S["full model only"] == {}  # no fast tier: no policy, one name
        for name, kw in S.items():
            if "fast" in kw:
                assert {k: kw[k] for k in ("pad", "trust", "max_rounds", "skip_conf") if k in kw} == pol, name
                assert seen.setdefault(name, pol) == pol, name  # one name, one policy
                Chain(None, moe=object(), **{k: v for k, v in kw.items() if k != "drafter"})  # the Chain takes these arguments
    assert "drafter + fast 25% early handover + per-pass, add-on, pad, trust 0.3, max rounds 1, skip 0.9 + full" in seen
    assert len(seen) == 2 * 5  # five different policies, each with and without the drafter
    for bad in ("trust", "pad,max_rounds", "speed=1", "trust=1.5", "max_rounds=-1", "skip_conf=-0.1"):
        try:
            parse_policies(bad)
        except SystemExit:
            continue
        raise AssertionError(bad)
    assert check_policy(dict(pad=True, trust=1.0)) == dict(pad=True, trust=1.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("ALL OK")
