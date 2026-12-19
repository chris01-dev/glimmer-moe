#!/usr/bin/env python
"""Step 1 - regroup a dense model's feed-forward neurons into routed experts.

Reads the model, never writes to it.  Output is one sidecar file holding the neuron grouping,
the routers and each neuron's mean activation.

    python scripts/build_experts.py --model models/glimmer15-nvfp4 --batches data/calib.pt \
        --out glimmer15.experts.safetensors
    python scripts/build_experts.py --model gpt2-medium --text calibration.txt --out gpt2m.experts.safetensors

Resumable: the sidecar is saved after each stage (groups -> routers -> budgets) and an existing
sidecar is continued from the stage it reached.  ``--stage groups`` stops after the grouping,
which is all the oracle ceilings need.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe import data as D  # noqa: E402
from glimmer_moe.calibrate import collect_coactivation, collect_means, regroup, token_batches, train_routers  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.probe import allocate_budget, layer_sensitivity  # noqa: E402
from glimmer_moe.util import encode_file, load_lm  # noqa: E402

STAGES = ["groups", "routers", "done"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", help="plain-text calibration file")
    ap.add_argument("--batches", help="calibration batches from scripts/make_data.py (instead of --text)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="done", choices=STAGES, help="stop after this stage")
    ap.add_argument("--groups", type=int, default=128, help="experts per layer")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--mean-tokens", type=int, default=None, help="tokens for the mean activations (default: half of --stat-tokens)")
    ap.add_argument("--stat-tokens", type=int, default=32768, help="tokens for the co-firing statistics")
    ap.add_argument("--router-tokens", type=int, default=65536, help="tokens per router epoch")
    ap.add_argument("--held-tokens", type=int, default=4096, help="tokens for the per-layer budgets")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-3, help="router learning rate per 1024 input dimensions")
    ap.add_argument("--on-policy", type=float, default=0.5, help="keep fraction used for the last (on-policy) router epoch; 0 = off")
    ap.add_argument("--budgets", default="0.5,0.25,0.125", help="keep fractions to precompute per-layer schedules for ('' = skip)")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    t00 = time.time()
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    mean_tokens = a.mean_tokens or a.stat_tokens // 2

    model, tok = load_lm(a.model, a.dtype, a.device)
    if a.batches:
        batches = torch.load(a.batches)
        b_mean, i = D.take(batches, mean_tokens)
        b_stat, i = D.take(batches, a.stat_tokens, i)
        b_route, i = D.take(batches, a.router_tokens, i)
        b_held, i = D.take(batches, a.held_tokens, i)
        log(f"{D.counted(batches):,} calibration tokens; means {D.counted(b_mean):,}, co-firing {D.counted(b_stat):,}, "
            f"routers {D.counted(b_route):,} per epoch, budgets {D.counted(b_held):,}")
    else:
        ids = encode_file(tok, a.text)
        B = lambda n, off=0: list(token_batches(ids, a.seq_len, a.batch, max_tokens=n, offset=off))  # noqa: E731
        b_mean, b_stat = B(mean_tokens), B(a.stat_tokens, mean_tokens)
        off = mean_tokens + a.stat_tokens
        b_route, b_held = B(a.router_tokens, off), B(a.held_tokens, off + a.router_tokens)
        log(f"{ids.numel():,} calibration tokens (using up to {off + a.router_tokens + a.held_tokens:,})")
    moe = MoE(model, a.groups)
    log(f"{len(moe.blocks)} feed-forward blocks, {moe.blocks[0].H} neurons each; they are {moe.p_mlp / moe.p_token:.1%} of the weights a token reads")

    stage = None
    if Path(a.out).exists():
        moe.load(a.out)
        stage = moe.meta.get("stage", "done")
        log(f"resuming from {a.out} (stage reached: {stage})")
    reached = lambda s: stage is not None and STAGES.index(stage) >= STAGES.index(s)  # noqa: E731
    meta = {"model": Path(a.model).name}

    if not reached("groups"):
        t0 = time.time()
        collect_means(model, moe, b_mean)
        log(f"mean activations: {time.time() - t0:.0f}s")
        t0 = time.time()
        feats, _ = collect_coactivation(model, moe, b_stat)
        log(f"co-firing statistics: {time.time() - t0:.0f}s")
        t0 = time.time()
        regroup(moe, feats, a.groups)
        del feats
        log(f"grouped into {a.groups} experts per layer: {time.time() - t0:.0f}s")
        moe.save(a.out, {**meta, "stage": "groups"})
    if a.stage == "groups":
        return log(f"wrote {a.out} (groups and means only) in {time.time() - t00:.0f}s")

    if not reached("routers"):
        t0 = time.time()
        train_routers(
            model, moe, lambda ep: b_route, epochs=a.epochs, lr=a.lr,
            on_policy_keep=max(1, round(a.groups * a.on_policy)) if a.on_policy > 0 else None, on_policy_from=a.epochs, log=log,
        )
        log(f"routers: {time.time() - t0:.0f}s ({moe.p_router / 1e6:.1f}M parameters in total)")
        moe.save(a.out, {**meta, "stage": "routers"})
    if a.stage == "routers":
        return log(f"wrote {a.out} (no per-layer budgets) in {time.time() - t00:.0f}s")

    if a.budgets and not reached("done"):
        t0 = time.time()
        table = layer_sensitivity(model, moe, b_held)
        sched = {}
        for f in (float(x) for x in a.budgets.split(",")):
            sched[str(f)] = allocate_budget(model, moe, b_held, f, table=table)
            log(f"  budget {f}: per-layer groups {sched[str(f)]}")
        meta["schedules"] = sched
        meta["sensitivity"] = {"levels": table[0], "kl": [[round(float(v), 6) for v in row] for row in table[1]]}
        log(f"per-layer budgets: {time.time() - t0:.0f}s")
    moe.save(a.out, {**meta, "stage": "done"})
    log(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB) in {time.time() - t00:.0f}s total")


if __name__ == "__main__":
    main()
