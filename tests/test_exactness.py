"""Self-contained checks on tiny randomly initialised models (no downloads).

Run:  python tests/test_exactness.py
"""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.calibrate import collect_coactivation, collect_means, regroup, token_batches, train_routers  # noqa: E402
from glimmer_moe.cascade import CausalLMDrafter, Chain  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402


def make(kind, layers=4, seed=0):
    torch.manual_seed(seed)
    if kind == "gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel

        return GPT2LMHeadModel(GPT2Config(vocab_size=300, n_positions=256, n_embd=48, n_layer=layers, n_head=4, initializer_range=0.2,
                                              bos_token_id=0, eos_token_id=1)).eval()
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=300, hidden_size=48, intermediate_size=160, num_hidden_layers=layers, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, initializer_range=0.2)
    return LlamaForCausalLM(cfg).eval()


@torch.no_grad()
def check(kind):
    model = make(kind)
    data = torch.randint(3, 300, (4096,))  # ids 0-2 are reserved so generate() does not infer padding
    x = data[:128][None]
    ref = model(input_ids=x).logits
    greedy = model.generate(x[:, :16], max_new_tokens=48, do_sample=False, pad_token_id=2, eos_token_id=None)[0]

    moe = MoE(model, n_groups=8)
    assert torch.equal(model(input_ids=x).logits, ref), "full mode must be bit-identical after attach"
    B = lambda: token_batches(data, 64, 8)  # noqa: E731
    collect_means(model, moe, B())
    feats, _ = collect_coactivation(model, moe, B(), proj_dim=64)
    regroup(moe, feats, 8)
    with torch.enable_grad():
        train_routers(model, moe, lambda ep: B(), epochs=2, on_policy_keep=4)
    assert torch.equal(model(input_ids=x).logits, ref), "full mode must stay bit-identical after regrouping"

    # the work-skipping path equals the reference (compute everything, then substitute) path, block by block
    for b in moe.blocks:
        xx = torch.randn(24, b.ad.d_in)
        for scope in ("token", "pass"):
            b.mode, b.keep, b.selector, b.scope = "fast", 3, "router", scope
            b.impl = "mask"
            o1 = b(xx)
            b.impl = "gather"
            o2 = b(xx)
            assert torch.allclose(o1, o2, atol=1e-4, rtol=1e-4), (kind, scope, (o1 - o2).abs().max())
        b.mode, b.scope = "full", "token"
    # all groups on in fast mode == full mode (up to float rounding)
    with moe.fast(8):
        assert torch.allclose(model(input_ids=x).logits, ref, atol=2e-3, rtol=1e-3)
    with moe.fast(3):
        assert not torch.allclose(model(input_ids=x).logits, ref, atol=1e-2)

    # sidecar round trip, then physically regrouped weights
    with tempfile.TemporaryDirectory() as td:
        path = f"{td}/experts.safetensors"
        moe.save(path, {"schedules": {"0.5": [4] * len(moe.blocks)}})
        with moe.fast(3):
            fast_ref = model(input_ids=x).logits
        moe.detach()
        m2 = make(kind)
        moe2 = MoE(m2).load(path)
        assert moe2.schedule(0.5) == [4] * len(moe2.blocks)
        with moe2.fast(3):
            assert torch.allclose(m2(input_ids=x).logits, fast_ref, atol=1e-4, rtol=1e-4)
        moe2.detach()
        m3 = make(kind)
        moe3 = MoE(m3).load(path, layout="grouped")
        d = (m3(input_ids=x).logits - ref).abs().max().item()
        assert d < 2e-3, d  # same function; only float summation order differs
        with moe3.fast(3):
            assert torch.allclose(m3(input_ids=x).logits, fast_ref, atol=2e-3, rtol=1e-3)
        print(f"  {kind}: regrouped-in-memory full mode differs from stock by at most {d:.1e} (float rounding)")

    # the chain reproduces plain greedy decoding in every configuration
    model = make(kind)
    moe = MoE(model, n_groups=8)
    for b in moe.blocks:
        b.router_w = torch.randn_like(b.router_w)
    small = make(kind, layers=1, seed=1)
    D = lambda: CausalLMDrafter(small, moe.p_token)  # noqa: E731
    for name, kw in {
        "plain": {},
        "drafter+full": dict(drafter=D(), gamma=5),
        "fast+full": dict(fast=dict(keep=4), chunk=5),
        "chain": dict(drafter=D(), fast=dict(keep=4), gamma=5, chunk=10),
        "chain per-pass": dict(drafter=D(), fast=dict(keep=4, scope="pass"), gamma=5, chunk=10),
        "chain stop-margin": dict(drafter=D(), fast=dict(keep=4), gamma=5, chunk=10, stop_margin=0.2),
    }.items():
        out, led = Chain(model, moe, **kw).generate(x[0, :16], max_new_tokens=48)
        assert torch.equal(out, greedy), (kind, name)
    print(f"  {kind}: full mode bit-identical, fast paths consistent, sidecar round-trips, all chain variants lossless")


if __name__ == "__main__":
    for k in ("gpt2", "swiglu"):
        check(k)
    print("ALL OK")
