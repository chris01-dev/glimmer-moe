#!/usr/bin/env python
"""What could the Lazy-KV loop give with a perfect fast mode?  (CPU, replay on recorded traces.)

    python scripts/lazykv_bound.py results/traces_addon25b.pt

The recorded fast-mode rows are replaced by rows that always hold the full model's token with full confidence,
at the unchanged cost of a fast pass, and the loop is replayed with glimmer_moe/chainsim.py:

  * "confirms only": fast mode may accept a drafted token (consensus), never put its own token in its place;
  * "also corrects": where the drafted token is wrong, fast mode's token (the right one) is taken (override).

The first is the ceiling of everything that comes from agreement between drafter and fast mode.  The second
shows what correcting the drafter's wrong tokens would be worth.  Speeds are against drafter + full in the same
replay, under both rules for positions that were not recorded.
"""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe import chainsim as cs  # noqa: E402


def perfect(traces: dict) -> dict:
    """The traces with every fast-mode row replaced: top token = true token, probability 1."""
    for recs in traces["prompts"]:
        for r in recs:
            true, draft = r["true"], r["draft"]
            for f in r["fast"].values():
                m = min(f["top"].numel(), true.numel())
                f["top"] = f["top"].clone()
                f["top"][:m] = true[:m]
                f["p_top"], f["p_2"], f["p_true"] = torch.ones_like(f["p_top"]), torch.zeros_like(f["p_2"]), torch.ones_like(f["p_true"])
                pd = torch.zeros_like(f["p_draft"])
                k = min(pd.numel(), true.numel(), draft.numel())
                pd[:k] = (draft[:k] == true[:k]).float()
                f["p_draft"] = pd
    return traces


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "results/traces_addon25b.pt"
    traces = perfect(torch.load(src, weights_only=False))
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "perfect.pt")
        torch.save(traces, path)
        print("| Perfect fast mode | Share of experts (pass cost) | min_lazy | Against drafter + full, earlier stand-in | later stand-in |")
        print("|---|---|---|---|---|")
        for keep in traces["meta"]["keeps"]:
            for label, over in (("confirms only", None), ("also corrects", 0.9)):
                for mn in (1, 2, 3):
                    got = [cs.simulate(path, cs.lazy(keep, tau_agree=0.5, tau_override=over, min_lazy=mn, max_lazy=32, tau_hard=0.0, borrow=b))
                           for b in ("earlier", "later")]
                    assert all(g["agreement"] == 1.0 for g in got)
                    print(f"| {label} | {keep} | {mn} | {got[0]['vs_draft']:.2f}x | {got[1]['vs_draft']:.2f}x |")


if __name__ == "__main__":
    main()
