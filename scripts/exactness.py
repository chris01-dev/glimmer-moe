#!/usr/bin/env python
"""Exactness on the real model: with the experts attached and everything on, logits are bit-identical to stock.

    python scripts/exactness.py --model models/glimmer15-nvfp4 --data data/heldout.pt [--experts glimmer15.experts.safetensors]

Checks, each against the logits of the untouched model on the same inputs:
  1. after attaching the routed blocks (full mode),
  2. after loading a sidecar (groups, routers, means), full mode,
  3. fast mode with every expert switched on,
  4. the KV-cache path the chain uses (prompt, then 16-token chunks),
and reports how far fast mode with all experts computed through the gather path is (float rounding only).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.stream import Stream  # noqa: E402
from glimmer_moe.util import load_lm  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="heldout.pt from scripts/make_data.py")
    ap.add_argument("--experts", default=None)
    ap.add_argument("--groups", type=int, default=128)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dtype", default="auto", help="activation precision for 4-bit checkpoints: auto (float32) or bfloat16")
    a = ap.parse_args()
    model, tok = load_lm(a.model, a.dtype)
    dev = next(model.parameters()).device
    held = torch.load(a.data)
    inputs = {k: held[k][0][0][:4].to(dev) for k in ("prose", "code", "chat")}  # 4 rows of each kind

    def chain_path(ids):
        st = Stream(model)
        out = [st.feed(ids[:1, :64])]
        for p in range(64, ids.shape[1] - 15, 16):
            out.append(st.feed(ids[:1, p : p + 16]))
            st.trim()
        return torch.cat(out, 1)

    ref = {k: model(input_ids=v).logits for k, v in inputs.items()}
    ref_chain = chain_path(inputs["chat"])
    res = {"tokens": {k: int(v.numel()) for k, v in inputs.items()}}

    moe = MoE(model, a.groups)
    res["attached_full_mode_identical"] = all(torch.equal(model(input_ids=v).logits, ref[k]) for k, v in inputs.items())
    if a.experts:
        moe.load(a.experts)
        res["sidecar_loaded_full_mode_identical"] = all(torch.equal(model(input_ids=v).logits, ref[k]) for k, v in inputs.items())
    with moe.fast(moe.G):
        res["fast_mode_all_experts_on_identical"] = all(torch.equal(model(input_ids=v).logits, ref[k]) for k, v in inputs.items())
    res["chain_cache_path_identical"] = bool(torch.equal(chain_path(inputs["chat"]), ref_chain))
    # same function through the work-skipping code path (all groups gathered): only float rounding may differ
    with moe.using(mode="fast", keep=moe.G, exact_when_all=False):
        lg = model(input_ids=inputs["prose"]).logits
    d = (lg.float() - ref["prose"].float()).abs()
    res["gather_path_all_groups"] = {
        "max_abs_logit_diff": float(d.max()),
        "top1_same": float((lg.argmax(-1) == ref["prose"].argmax(-1)).float().mean()),
    }
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
    ok = all(v for k, v in res.items() if k.endswith("identical"))
    print("EXACT" if ok else "NOT EXACT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
