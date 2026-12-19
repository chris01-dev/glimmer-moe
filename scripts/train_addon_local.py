#!/usr/bin/env python
"""Step 4b (optional) - train the fast-mode add-on layer by layer, from forward passes only.

    python scripts/train_addon_local.py --model models/glimmer15-nvfp4 --experts glimmer15.experts.safetensors \
        --batches data/calib.pt --keep 0.25 --neurons 512 --epochs 2 --on-policy-from 2 --out glimmer15.addon25-local.safetensors

Every routed block's add-on learns what that block loses when fast mode skips experts (see
glimmer_moe/local_distill.py).  Nothing is backpropagated through the model, so a pass can carry whole
batches and all layers train at once; scripts/train_addon.py needs about a second per 32 to 64 tokens.
The printed loss is the error left in a block's output, as a share of that output's energy, next to the
same number with no add-on.

Use the result with ``--addon`` in scripts/probe.py and scripts/run_chain.py, or carry on end to end with
``scripts/train_addon.py --init``.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe import addon  # noqa: E402
from glimmer_moe.local_distill import local_error, train_local  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.util import load_lm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--batches", required=True, help="calibration batches from scripts/make_data.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=float, default=0.25, help="share of experts fast mode runs while training")
    ap.add_argument("--neurons", type=int, default=256, help="add-on neurons per layer")
    ap.add_argument("--lr", type=float, default=1e-3, help="per 1024 input dimensions; scaled down for wider layers")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--on-policy-from", type=int, default=None,
                    help="from this epoch on (counted from 1) the forward pass itself runs in fast mode; default: never")
    ap.add_argument("--rows-per-pass", type=int, default=4, help="rows per forward pass (memory grows with it)")
    ap.add_argument("--steps-per-pass", type=int, default=4, help="Adam steps per layer after each forward pass")
    ap.add_argument("--window", type=int, default=16, help="tokens that share one expert choice (the chain's chunk length)")
    ap.add_argument("--per-token", action="store_true", help="train for one expert choice per token instead of one per pass")
    ap.add_argument("--per-pass", action="store_true", help="one shared expert choice per pass (already the default here)")
    ap.add_argument("--init", default=None, help="start from this add-on file instead of a fresh add-on (its size wins over --neurons)")
    ap.add_argument("--skip-batches", type=int, default=0, help="leave out the first N calibration batches")
    ap.add_argument("--max-batches", type=int, default=None, help="use at most N calibration batches (for a quick timing run)")
    ap.add_argument("--held", default=None, help="heldout.pt from scripts/make_data.py: also report the loss on held-out text before and after")
    ap.add_argument("--held-batches", type=int, default=2, help="held-out batches per set for --held")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--log", default=None, help="write the training curve to this JSON file")
    a = ap.parse_args()
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    model, tok = load_lm(a.model, a.dtype)
    moe = MoE(model).load(a.experts)
    batches = torch.load(a.batches)[a.skip_batches :][: a.max_batches]
    torch.manual_seed(a.seed)
    mods = addon.load(moe, a.init) if a.init else addon.attach(moe, a.neurons)
    neurons = mods[0].b.shape[1]
    if a.init:
        log(f"starting from {a.init} ({neurons} neurons per layer)")
    per_pass = not a.per_token
    cfg = dict(name="fast", keep=moe.schedule(a.keep), scope="pass" if per_pass else "token")
    log(f"add-on: {neurons} neurons per layer, {moe.p_addon / 1e6:.0f}M weights = {moe.p_addon / moe.p_token:.2%} of what a token reads; "
        f"with the optimizer's state it takes {3 * 4 * moe.p_addon / 2**30:.1f} GiB while training")
    idle = sum(1 for b, k in zip(moe.blocks, cfg["keep"]) if k >= b.G)
    if idle:
        log(f"{idle} of {len(moe.blocks)} layers run every expert at this budget; their add-ons are never used and stay as they are")

    held = None
    if a.held:
        sets = torch.load(a.held)
        held = [b for k in ("prose", "code", "chat") if k in sets for b in sets[k][: a.held_batches]]
        before = local_error(model, moe, held, cfg, window=a.window, rows_per_pass=a.rows_per_pass)
        log(f"held-out ({before['tokens']:,} tokens): loss {before['loss']:.4f}, no add-on {before['base']:.4f}")

    t0 = time.time()
    hist = train_local(model, moe, mods, batches, cfg, window=a.window, lr=a.lr, epochs=a.epochs, steps_per_pass=a.steps_per_pass,
                       on_policy_from=a.on_policy_from, rows_per_pass=a.rows_per_pass, log=log)
    secs = time.time() - t0
    passes, tokens = (hist[-1]["passes"], hist[-1]["tokens"]) if hist else (0, 0)
    addon.save(moe, a.out, dict(keep=a.keep, per_pass=per_pass, neurons=neurons, trainer="local", window=a.window, epochs=a.epochs,
                                on_policy_from=a.on_policy_from, passes=passes, init=a.init))
    log(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.0f} MB) after {secs:.0f}s: {passes} passes, {tokens:,} counted tokens"
        + (f", {tokens / secs:.0f} tokens/s" if secs > 0 else ""))
    after = None
    if held:
        after = local_error(model, moe, held, cfg, window=a.window, rows_per_pass=a.rows_per_pass)
        on = local_error(model, moe, held, cfg, window=a.window, rows_per_pass=a.rows_per_pass, on_policy=True)
        log(f"held-out: loss {before['loss']:.4f} -> {after['loss']:.4f} (no add-on {after['base']:.4f}); "
            f"with fast-mode inputs {on['loss']:.4f} (no add-on {on['base']:.4f})")
        after = dict(before=before, after=after, on_policy=on)
    if a.log:
        Path(a.log).parent.mkdir(exist_ok=True)
        Path(a.log).write_text(json.dumps(dict(keep=a.keep, per_pass=per_pass, neurons=neurons, lr=a.lr, epochs=a.epochs, window=a.window,
                                               on_policy_from=a.on_policy_from, rows_per_pass=a.rows_per_pass, steps_per_pass=a.steps_per_pass,
                                               init=a.init, weights=moe.p_addon, share=moe.p_addon / moe.p_token, seconds=secs,
                                               held=after, curve=hist), indent=1))


if __name__ == "__main__":
    main()
