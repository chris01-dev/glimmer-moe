"""Packed NVFP4 weights on a tiny random SwiGLU model (CPU, no downloads).

Run:  python tests/test_nvfp4.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.calibrate import collect_coactivation, collect_means, regroup, train_routers  # noqa: E402
from glimmer_moe.cascade import Chain  # noqa: E402
from glimmer_moe.mlp import MoE, _PackedSwiGLU  # noqa: E402
from glimmer_moe.nvfp4 import E2M1, PackedLinear, dequant, e4m3_table, n_weights, quantize_nvfp4  # noqa: E402
from glimmer_moe.probe import chunked_batches, evaluate  # noqa: E402


def reference_dequant(packed, scale, scale2):
    """The decoding written out the slow way (as in SGLang's NVFP4 embedding): low nibble first, then scales."""
    codes = packed.new_empty(packed.shape[0], packed.shape[1] * 2)
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = packed >> 4
    mag = torch.tensor(E2M1)[(codes & 7).long()]
    vals = torch.where(codes & 8 != 0, -mag, mag)
    eff = e4m3_table()[scale.long()] * scale2
    return (vals.view(packed.shape[0], -1, 16) * eff.unsqueeze(-1)).view(packed.shape[0], -1)


def packed_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=300, hidden_size=48, intermediate_size=160, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, initializer_range=0.2)
    model = LlamaForCausalLM(cfg).eval()
    for layer in model.model.layers:
        for name in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(layer.mlp, name)
            setattr(layer.mlp, name, PackedLinear(*quantize_nvfp4(lin.weight.data), dtype=torch.float32))
    return model


@torch.no_grad()
def main():
    torch.manual_seed(0)
    w = torch.randn(40, 64) * 0.05
    packed, scale, s2 = quantize_nvfp4(w)
    dense = dequant(packed, scale, s2, dtype=torch.float32)
    assert torch.equal(dense, reference_dequant(packed, scale, s2)), "dequant must equal the reference decoding"
    assert F.cosine_similarity(dense.flatten(), w.flatten(), dim=0) > 0.97  # 4 bits: close, not equal
    rows, cols = torch.tensor([3, 0, 17]), torch.tensor([63, 1, 16, 2, 33])
    assert torch.equal(dequant(packed, scale, s2, rows=rows, dtype=torch.float32), dense[rows])
    assert torch.equal(dequant(packed, scale, s2, cols=cols, dtype=torch.float32), dense[:, cols])
    assert torch.equal(dequant(packed, scale, s2, rows=slice(8, 24), dtype=torch.float32), dense[8:24])
    lin = PackedLinear(packed, scale, s2, dtype=torch.float32)
    x = torch.randn(5, 64)
    assert torch.equal(lin(x), F.linear(x, dense))
    lin.row_chunk = 16
    assert torch.allclose(lin(x), F.linear(x, dense), atol=1e-6)
    with torch.enable_grad():  # backward re-dequantizes instead of keeping the dense weight alive
        xg = torch.randn(5, 64, requires_grad=True)
        lin.row_chunk = None
        lin(xg).pow(2).sum().backward()
        ref = torch.autograd.grad(F.linear(xg, dense).pow(2).sum(), xg)[0]
        assert torch.allclose(xg.grad, ref, atol=1e-6)
    print("  dequantization, row / column subsets, chunked head and recompute-in-backward: ok")

    model = packed_model()
    data = torch.randint(3, 300, (4096,))
    xs = data[:128][None]
    ref = model(input_ids=xs).logits
    greedy = model.generate(xs[:, :16], max_new_tokens=48, do_sample=False, pad_token_id=2, eos_token_id=None)[0]
    moe = MoE(model, n_groups=8)
    assert all(isinstance(b.ad, _PackedSwiGLU) for b in moe.blocks)
    assert moe.p_mlp == 4 * 3 * 48 * 160 and moe.p_stack == n_weights(model.model.layers)
    assert torch.equal(model(input_ids=xs).logits, ref), "full mode must be bit-identical after attach"
    mask = torch.ones(8, 64, dtype=torch.bool)
    mask[:, 0] = False
    batches = [(data[i * 512 : (i + 1) * 512].view(8, 64), mask) for i in range(6)]
    collect_means(model, moe, batches)
    feats, _ = collect_coactivation(model, moe, batches, proj_dim=64)
    regroup(moe, feats, 8)
    with torch.enable_grad():
        train_routers(model, moe, lambda ep: batches, epochs=2, on_policy_keep=4)
    assert torch.equal(model(input_ids=xs).logits, ref), "full mode must stay bit-identical after regrouping"
    with moe.fast(8):
        assert torch.equal(model(input_ids=xs).logits, ref), "every expert on = the stock block"
    with moe.using(mode="fast", keep=8, exact_when_all=False):
        assert torch.allclose(model(input_ids=xs).logits, ref, atol=2e-3, rtol=1e-3)
    for b in moe.blocks:  # work-skipping path == reference path, per block, for both routing scopes
        xx = torch.randn(24, b.ad.d_in)
        for scope in ("token", "pass"):
            b.mode, b.keep, b.selector, b.scope = "fast", 3, "router", scope
            b.impl = "mask"
            o1 = b(xx)
            b.impl = "gather"
            o2 = b(xx)
            assert torch.allclose(o1, o2, atol=1e-4, rtol=1e-4), (scope, (o1 - o2).abs().max())
        x3 = torch.randn(3, 5, b.ad.d_in)  # three parallel streams: per-pass routing chooses per stream
        b.scope, b.impl = "pass", "mask"
        alone = torch.stack([b(x3[i]) for i in range(3)])
        assert torch.allclose(b(x3), alone, atol=1e-5) and abs(b.last[2] - 3) < 1e-6
        b.impl = "gather"
        assert torch.allclose(b(x3), alone, atol=1e-4, rtol=1e-4)
        e = b.group_energy(b.ad.hidden(xx))  # Gram form == direct form
        hc = b.ad.hidden(xx) - b.mu_h
        direct = torch.stack([b.ad.out(hc[:, ids], ids, bias=False).pow(2).sum(-1) for ids in b.ids], 1)
        assert torch.allclose(e, direct, rtol=1e-3, atol=1e-6)
        b.mode, b.scope = "full", "token"
    cfgs = [dict(name="router", keep=4), dict(name="oracle", keep=4, selector="oracle"), dict(name="neurons", keep=4, selector="neuron_oracle"),
            dict(name="all on", keep=8), dict(name="full split", split=8), dict(name="skip", skip=[1])]
    ch = chunked_batches(model, moe, batches[:2], cfgs, chunk=16, min_prefix=16)
    assert ch["all on"]["agree"] == 1.0 and ch["all on"]["whole"] == 1.0 and ch["full split"]["agree"] > 0.99
    assert 0 < ch["router"]["agree"] <= ch["oracle"]["agree"] + 0.05 and ch["router"]["union"] <= 1.0
    ev = {r["name"]: r for r in evaluate(model, moe, batches[:1], cfgs[:4])}
    assert ev["all on"]["agree"] == 1.0 and ev["all on"]["kl"] < 1e-9
    for name, kw in {"plain": {}, "fast+full": dict(fast=dict(keep=4), chunk=5), "fast(pass)+full": dict(fast=dict(keep=4, scope="pass"), chunk=5)}.items():
        out, led = Chain(model, moe, **kw).generate(xs[0, :16], max_new_tokens=48)
        assert torch.equal(out, greedy), name
    print("  packed model: full mode bit-identical, fast paths consistent, masked calibration, agreement tests, chain lossless")
    print("ALL OK")


if __name__ == "__main__":
    main()
