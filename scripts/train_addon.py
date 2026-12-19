#!/usr/bin/env python
"""Step 4 (optional) - train a small add-on that is active only in fast mode.

    python scripts/train_addon.py --model models/glimmer15-nvfp4 --experts glimmer15.experts.safetensors \
        --batches data/calib.pt --keep 0.25 --per-pass --out glimmer15.addon25.safetensors

Every routed block gets ``--neurons`` extra SwiGLU neurons of its own.  They are trained so that fast mode's
next-token distribution matches the full model's on 16-token chunks over an exact prefix (the chain's setting).
Full mode never runs them, so the normal model stays bit-identical.  Use the result with ``--addon`` in
scripts/probe.py and scripts/run_chain.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe import addon  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.util import load_lm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--batches", required=True, help="calibration batches from scripts/make_data.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=float, default=0.25, help="share of experts fast mode runs while training")
    ap.add_argument("--per-pass", action="store_true", help="train for one shared expert choice per pass")
    ap.add_argument("--neurons", type=int, default=256, help="add-on neurons per layer")
    ap.add_argument("--init", default=None,
                    help="start from this add-on file (for example one from scripts/train_addon_local.py) instead of a fresh add-on; its size wins over --neurons")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--stream-tokens", type=int, default=1200,
                    help="streams x context length per training step (memory grows with it: 1200 fits a 32 GB card next to the model)")
    ap.add_argument("--skip-batches", type=int, default=0, help="leave out the first N calibration batches")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--log", default=None, help="write the training curve to this JSON file")
    a = ap.parse_args()
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    model, tok = load_lm(a.model, a.dtype)
    moe = MoE(model).load(a.experts)
    batches = torch.load(a.batches)[a.skip_batches :]
    mods = addon.load(moe, a.init) if a.init else addon.attach(moe, a.neurons)
    neurons = mods[0].b.shape[1]
    if a.init:
        log(f"starting from {a.init} ({neurons} neurons per layer)")
    cfg = dict(name="fast", keep=moe.schedule(a.keep), scope="pass" if a.per_pass else "token")
    log(f"add-on: {neurons} neurons per layer, {moe.p_addon / 1e6:.0f}M weights = {moe.p_addon / moe.p_token:.2%} of what a token reads")
    t0 = time.time()
    hist = addon.train(model, moe, mods, batches, cfg, lr=a.lr, epochs=a.epochs, max_steps=a.max_steps, log=log, stream_tokens=a.stream_tokens)
    addon.save(moe, a.out, dict(keep=a.keep, per_pass=a.per_pass, neurons=neurons, steps=hist[-1]["step"] if hist else 0, init=a.init))
    log(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.0f} MB) after {time.time() - t0:.0f}s")
    if a.log:
        Path(a.log).parent.mkdir(exist_ok=True)
        Path(a.log).write_text(json.dumps(dict(keep=a.keep, per_pass=a.per_pass, neurons=neurons, lr=a.lr, init=a.init, seconds=time.time() - t0, curve=hist), indent=1))


if __name__ == "__main__":
    main()
