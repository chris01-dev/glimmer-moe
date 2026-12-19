"""Layer-local training of the fast-mode add-on on a tiny packed model (CPU): forward passes only.

Run:  python tests/test_local_distill.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe import addon  # noqa: E402
from glimmer_moe.calibrate import collect_coactivation, collect_means, regroup, train_routers  # noqa: E402
from glimmer_moe.cascade import Chain  # noqa: E402
from glimmer_moe.local_distill import body, choose, local_error, pieces, skip_target, train_local  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.probe import applied, chunked_batches  # noqa: E402
from tests.test_nvfp4 import packed_model  # noqa: E402


def switches(moe):
    return [(b.mode, b.keep, b.selector, b.impl, b.scope, b.window, b.recorder, b.rec_mask) for b in moe.blocks]


def glimmer_layers():
    """The trainer on Muse Glimmer's own layer code (tiny random model, text only as the 4-bit loader leaves it)."""
    from tests.test_glimmer_structure import tiny

    model, _ = tiny()
    core = model.model
    core.vision_tower = core.vision_adapter = core.vision_projection = None
    torch.manual_seed(2)
    data = torch.randint(3, 500, (4096,))
    xs = data[:96][None]
    with torch.no_grad():
        ref = model(input_ids=xs).logits
    moe = MoE(model, n_groups=8)
    for b in moe.blocks:
        b.router_w = torch.randn_like(b.router_w)
    batches = [data[i * 256 : (i + 1) * 256].view(4, 64) for i in range(16)]  # plain id tensors: every position counts
    with torch.no_grad():
        collect_means(model, moe, batches[:4])
    cfg = dict(keep=3, scope="pass")
    mods = addon.attach(moe, r=16)
    e0 = local_error(model, moe, batches[12:], cfg)
    hist = train_local(model, moe, mods, batches[:12], cfg, lr=1e-2, epochs=3, on_policy_from=3, log_every=12)
    e1 = local_error(model, moe, batches[12:], cfg)
    assert len(hist) == 3 and hist[-1]["on_policy"] and all(v is not None for v in hist[-1]["by_layer"])
    assert e1["loss"] < e0["loss"] and e1["tokens"] == 4 * 256, (e0["loss"], e1["loss"])
    with torch.no_grad():
        assert torch.equal(model(input_ids=xs).logits, ref), "full mode must stay bit-identical"
    print(f"  Glimmer layers: layer-local loss on held-out text {e0['loss']:.4f} -> {e1['loss']:.4f}")


def input_size():
    """Block inputs 6 times larger (the norm in front of the block has learned weights): no overshoot at the default rate."""
    model = packed_model()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.post_attention_layernorm.weight.mul_(6.0)
    torch.manual_seed(1)
    data = torch.randint(3, 300, (4096,))
    moe = MoE(model, n_groups=8)
    for b in moe.blocks:
        b.router_w = torch.randn_like(b.router_w)
    mask = torch.ones(8, 64, dtype=torch.bool)
    mask[:, 0] = False
    batches = [(data[i * 512 : (i + 1) * 512].view(8, 64), mask) for i in range(8)]
    with torch.no_grad():
        collect_means(model, moe, batches[:4])
    mods = addon.attach(moe, r=512)
    hist = train_local(model, moe, mods, batches, dict(keep=3, scope="pass"), log_every=4)  # default learning rate
    assert all(h["loss"] < h["base"] for h in hist), [(round(h["loss"], 3), round(h["base"], 3)) for h in hist]
    assert hist[-1]["loss"] < 0.85 * hist[-1]["base"], (hist[-1]["loss"], hist[-1]["base"])
    print(f"  block inputs 6 times larger: loss {hist[0]['loss']:.4f} -> {hist[-1]['loss']:.4f}, never above no add-on ({hist[-1]['base']:.4f})")


def scripts():
    """Both command lines end to end on a tiny model saved to disk: local training, then end to end from its result."""
    from tokenizers import Tokenizer, models
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from transformers.utils import logging

    logging.disable_progress_bar()
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")  # a test never touches the GPU
    with tempfile.TemporaryDirectory() as td:
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=300, hidden_size=48, intermediate_size=160, num_hidden_layers=3, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=256, initializer_range=0.2)
        model = LlamaForCausalLM(cfg).eval()
        model.save_pretrained(f"{td}/model")
        tok = Tokenizer(models.WordLevel({f"t{i}": i for i in range(300)}, unk_token="t0"))
        PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="t0").save_pretrained(f"{td}/model")
        moe = MoE(model, n_groups=8)
        for b in moe.blocks:
            b.router_w = torch.randn_like(b.router_w)
        data = torch.randint(3, 300, (8192,))
        mask = torch.ones(4, 128, dtype=torch.bool)  # rows long enough for the end-to-end trainer's exact prefix
        mask[:, 0] = False
        batches = [(data[i * 512 : (i + 1) * 512].view(4, 128), mask) for i in range(16)]
        with torch.no_grad():
            collect_means(model, moe, batches[:4])
        moe.save(f"{td}/experts.safetensors")
        torch.save(batches[:12], f"{td}/calib.pt")
        torch.save({"prose": batches[12:14], "code": batches[14:]}, f"{td}/heldout.pt")
        base = ["--model", f"{td}/model", "--experts", f"{td}/experts.safetensors", "--batches", f"{td}/calib.pt", "--keep", "0.375"]

        def run(script, *args):
            r = subprocess.run([sys.executable, str(root / "scripts" / script), *base, *args], env=env, capture_output=True, text=True)
            assert r.returncode == 0, r.stdout + r.stderr
            return r.stdout

        out = run("train_addon_local.py", "--neurons", "16", "--lr", "1e-2", "--epochs", "3", "--on-policy-from", "3", "--held", f"{td}/heldout.pt",
                  "--out", f"{td}/local.safetensors", "--log", f"{td}/logs/local.json")
        assert "add-on: 16 neurons per layer, 0M weights = " in out and "of what a token reads" in out, out
        log = json.loads(Path(f"{td}/logs/local.json").read_text())
        assert log["neurons"] == 16 and log["per_pass"] and log["weights"] == 3 * (3 * 16 * 48 + 48) and 0 < log["share"] < 1
        assert [c["passes"] for c in log["curve"]] == [12, 20, 24, 36] and [c["on_policy"] for c in log["curve"]] == [False] * 3 + [True]
        assert log["held"]["after"]["loss"] < log["held"]["before"]["loss"] == log["held"]["before"]["base"]
        out = run("train_addon_local.py", "--neurons", "99", "--init", f"{td}/local.safetensors", "--max-batches", "2", "--out", f"{td}/local2.safetensors")
        assert "add-on: 16 neurons per layer" in out, out  # the file's size wins
        out = run("train_addon.py", "--per-pass", "--init", f"{td}/local.safetensors", "--max-steps", "6", "--out", f"{td}/e2e.safetensors",
                  "--log", f"{td}/logs/e2e.json")
        assert "starting from" in out and "add-on: 16 neurons per layer" in out, out
        e2e = json.loads(Path(f"{td}/logs/e2e.json").read_text())
        assert e2e["neurons"] == 16 and e2e["init"].endswith("local.safetensors") and e2e["curve"][-1]["step"] == 6
        from safetensors.torch import load_file

        a, b = load_file(f"{td}/local.safetensors"), load_file(f"{td}/e2e.safetensors")
        assert a.keys() == b.keys() and a["L0.b"].shape == (48, 16) and a["L0.b"].any()
        assert not torch.equal(a["L0.b"], b["L0.b"]), "the end-to-end trainer moved on from the local result"
    print("  scripts: train_addon_local.py (fresh, and --init), then train_addon.py --init")


def main():
    model = packed_model()
    torch.manual_seed(1)
    data = torch.randint(3, 300, (12288,))
    xs = data[:128][None]
    with torch.no_grad():
        ref = model(input_ids=xs).logits
        greedy = model.generate(xs[:, :16], max_new_tokens=40, do_sample=False, pad_token_id=2, eos_token_id=None)[0]
    moe = MoE(model, n_groups=8)
    mask = torch.ones(8, 64, dtype=torch.bool)
    mask[:, 0] = False  # rows start with a position that does not count, as the real data does
    batches = [(data[i * 512 : (i + 1) * 512].view(8, 64), mask) for i in range(24)]
    train, held = batches[:18], batches[18:]
    with torch.no_grad():
        collect_means(model, moe, train[:6])
        feats, _ = collect_coactivation(model, moe, train[:6], proj_dim=64)
    regroup(moe, feats, 8)
    train_routers(model, moe, lambda ep: train[:6], epochs=2, on_policy_keep=4)
    cfg = dict(name="fast", keep=[3, 2, 8, 3], scope="pass")  # per-layer budgets; layer 2 runs everything
    state = switches(moe)

    # passes: rows cut to whole windows, and only windows that count entirely are used
    ps = pieces([(torch.zeros(5, 70, dtype=torch.long), torch.ones(5, 70, dtype=torch.bool))], 16, 4)
    assert [tuple(i.shape) for i, _ in ps] == [(4, 64), (1, 64)]
    ps = pieces(train[:1], 16, 4)
    assert len(ps) == 2 and not ps[0][1][:, :16].any() and ps[0][1][:, 16:].all()
    assert pieces(train[:1], 16, 4, whole_windows=False)[0][1][:, 1:16].all()

    # the choice worked out on the side is the one fast mode makes itself, and the target is full minus fast
    seen = {}

    def rec(layer, xf, h, sel):
        target, full = skip_target(layer, h, sel)
        fast = layer.ad.out(torch.where(sel[:, layer.gid], h, layer.mu_h))
        seen[layer.index] = (bool(torch.equal(choose(layer, xf, h, 16), sel)), float((full - fast - target).abs().max()),
                             float(sel.view(-1, 16, layer.G).any(1).sum(-1).float().mean()))

    with torch.no_grad(), applied(moe, cfg), moe.using(impl="mask", window=16, recorder=rec):
        body(model)(input_ids=train[0][0])
    assert len(seen) == 4 and all(same for same, _, _ in seen.values()), seen
    assert all(err < 1e-4 for _, err, _ in seen.values()), seen
    assert [round(u) for _, _, u in seen.values()] == [3, 2, 8, 3], "one choice per 16-token window"
    for scope in ("token", "pass"):  # also against the block's own selection code, on loose inputs
        b = moe.blocks[1]
        xx = torch.randn(32, b.ad.d_in)
        with moe.using(keep=3, selector="router", scope=scope):
            assert torch.equal(choose(b, xx, None, 16), b._select(xx, None, 2 if scope == "pass" else 1))
    assert switches(moe) == state

    before = chunked_batches(model, moe, held, [cfg], chunk=16, min_prefix=16)["fast"]
    n_model_params = sum(p.numel() for p in model.parameters())
    mods = addon.attach(moe, r=32)
    assert sum(p.numel() for p in model.parameters()) == n_model_params, "the add-on must not become part of the model"
    e0 = local_error(model, moe, held, cfg)
    assert abs(e0["loss"] - e0["base"]) < 1e-9 and e0["by_layer"][2] is None, "a fresh add-on is a no-op"
    with torch.no_grad():
        assert torch.equal(model(input_ids=xs).logits, ref), "full mode must be bit-identical with the add-on attached"

    lines = []
    hist = train_local(model, moe, mods, train, cfg, window=16, lr=1e-2, epochs=4, on_policy_from=4, rows_per_pass=4,
                       log=lines.append, log_every=12)
    assert switches(moe) == state, "every switch is put back"
    assert len(hist) == 12 and len(lines) == 12 and hist[-1]["passes"] == 144
    assert [h["on_policy"] for h in hist] == [False] * 9 + [True] * 3
    assert abs(hist[0]["base"] - e0["base"]) < 0.5 * e0["base"]
    assert hist[2]["loss"] < 0.95 * hist[0]["loss"], (hist[0]["loss"], hist[2]["loss"])  # first epoch: text not seen before
    assert hist[8]["loss"] < 0.85 * hist[0]["loss"] and hist[8]["loss"] < 0.85 * hist[8]["base"], (hist[0]["loss"], hist[8]["loss"])
    assert hist[-1]["loss"] < 0.9 * hist[-1]["base"], "on-policy: still better than no add-on"
    assert hist[-1]["by_layer"][2] is None and not mods[2].b.any(), "a layer that skips nothing is left alone"
    e1 = local_error(model, moe, held, cfg)
    e1_on = local_error(model, moe, held, cfg, on_policy=True)
    assert e1["loss"] < 0.85 * e0["loss"] and e1["base"] == e0["base"], (e0["loss"], e1["loss"])
    assert e1_on["loss"] < 0.9 * e1_on["base"], (e1_on["loss"], e1_on["base"])
    assert all(a < b for a, b in zip(e1["by_layer"], e0["by_layer"]) if a is not None), "every trained layer improves"
    # fast mode never runs the add-on of a layer that keeps every expert, so the on-policy pass must not either
    # (such an add-on is not zero when it was trained for a smaller budget)
    with torch.no_grad():
        mods[2].b.normal_(0, 0.1)
    again = local_error(model, moe, held, cfg, on_policy=True)
    assert again["loss"] == e1_on["loss"] and again["by_layer"] == e1_on["by_layer"], "on-policy inputs = real fast mode's"
    assert moe.blocks[2].addon is mods[2], "the add-on is put back after the pass"
    with torch.no_grad():
        mods[2].b.zero_()

    with torch.no_grad():
        assert torch.equal(model(input_ids=xs).logits, ref), "full mode must stay bit-identical after training"
        with moe.fast(8):
            assert torch.equal(model(input_ids=xs).logits, ref), "every expert on = the stock block, add-on or not"
    after = chunked_batches(model, moe, held, [cfg], chunk=16, min_prefix=16)["fast"]
    assert after["kl"] < 0.9 * before["kl"], (before["kl"], after["kl"])

    with tempfile.TemporaryDirectory() as td:
        addon.save(moe, f"{td}/addon.safetensors", dict(trainer="local"))
        with torch.no_grad(), applied(moe, cfg):
            y = model(input_ids=xs).logits
        addon.detach(moe)
        with torch.no_grad(), applied(moe, cfg):
            assert not torch.equal(model(input_ids=xs).logits, y)
        loaded = addon.load(moe, f"{td}/addon.safetensors")
        with torch.no_grad(), applied(moe, cfg):
            assert torch.equal(model(input_ids=xs).logits, y), "the saved add-on round-trips"
        # the end-to-end trainer can carry on from the loaded add-on
        h2 = addon.train(model, moe, loaded, train[:4], cfg, chunk=16, min_prefix=16, lr=1e-3, log_every=6)
        assert h2 and h2[-1]["kl"] == h2[-1]["kl"]
    out, _ = Chain(model, moe, fast=dict(keep=cfg["keep"], scope="pass"), chunk=5).generate(xs[0, :16], max_new_tokens=40)
    assert torch.equal(out, greedy), "the chain stays lossless with the add-on"
    print(f"  layer-local loss on held-out text {e0['loss']:.4f} -> {e1['loss']:.4f} (on-policy {e1_on['base']:.4f} -> {e1_on['loss']:.4f})")
    print(f"  held-out KL to the full model {before['kl']:.4f} -> {after['kl']:.4f}, agreement {before['agree']:.3f} -> {after['agree']:.3f}")
    glimmer_layers()
    input_size()
    scripts()
    print("ALL OK")


if __name__ == "__main__":
    main()
