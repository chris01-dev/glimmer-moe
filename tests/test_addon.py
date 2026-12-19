"""The fast-mode add-on on a tiny packed model (CPU): trains, leaves full mode untouched, round-trips.

Run:  python tests/test_addon.py
"""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe import addon  # noqa: E402
from glimmer_moe.cascade import Chain  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.probe import chunked_batches  # noqa: E402
from tests.test_nvfp4 import packed_model  # noqa: E402


def main():
    model = packed_model()
    torch.manual_seed(1)
    data = torch.randint(3, 300, (8192,))
    xs = data[:128][None]
    with torch.no_grad():
        ref = model(input_ids=xs).logits
        greedy = model.generate(xs[:, :16], max_new_tokens=40, do_sample=False, pad_token_id=2, eos_token_id=None)[0]
    moe = MoE(model, n_groups=8)
    for b in moe.blocks:
        b.router_w = torch.randn_like(b.router_w)
    batches = [data[i * 512 : (i + 1) * 512].view(8, 64) for i in range(16)]
    cfg = dict(name="fast", keep=3, scope="pass")
    before = chunked_batches(model, moe, batches[12:], [cfg], chunk=16, min_prefix=16)["fast"]
    n_model_params = sum(p.numel() for p in model.parameters())
    mods = addon.attach(moe, r=16)
    assert sum(p.numel() for p in model.parameters()) == n_model_params, "the add-on must not become part of the model"
    with torch.no_grad():
        assert torch.equal(model(input_ids=xs).logits, ref), "full mode must be bit-identical with the add-on attached"
    hist = addon.train(model, moe, mods, batches[:12], cfg, chunk=16, min_prefix=16, lr=3e-3, epochs=4, log_every=12)
    assert hist[-1]["kl"] < 0.9 * hist[0]["kl"], (hist[0], hist[-1])
    with torch.no_grad():
        assert torch.equal(model(input_ids=xs).logits, ref), "full mode must stay bit-identical after training"
        with moe.fast(8):
            assert torch.equal(model(input_ids=xs).logits, ref), "every expert on = the stock block, add-on or not"
    after = chunked_batches(model, moe, batches[12:], [cfg], chunk=16, min_prefix=16)["fast"]
    assert after["kl"] < before["kl"], (before["kl"], after["kl"])
    with tempfile.TemporaryDirectory() as td:
        addon.save(moe, f"{td}/addon.safetensors")
        with torch.no_grad(), moe.using(mode="fast", keep=3):
            y = model(input_ids=xs).logits
        addon.detach(moe)
        with torch.no_grad(), moe.using(mode="fast", keep=3):
            assert not torch.equal(model(input_ids=xs).logits, y)
        addon.load(moe, f"{td}/addon.safetensors")
        with torch.no_grad(), moe.using(mode="fast", keep=3):
            assert torch.equal(model(input_ids=xs).logits, y)
    out, _ = Chain(model, moe, fast=dict(keep=3, scope="pass"), chunk=5).generate(xs[0, :16], max_new_tokens=40)
    assert torch.equal(out, greedy), "the chain stays lossless with the add-on"
    print(f"  held-out KL to the full model {before['kl']:.4f} -> {after['kl']:.4f}, agreement {before['agree']:.3f} -> {after['agree']:.3f}")
    print("ALL OK")


if __name__ == "__main__":
    main()
