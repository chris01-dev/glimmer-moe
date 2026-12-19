#!/usr/bin/env python
"""Where does the time of a pass go?  One fast pass against one full pass, by component.

    python scripts/profile_pass.py --model models/glimmer15-nvfp4 --experts glimmer15.experts.safetensors \
        --addon glimmer15.addon25b.safetensors --prompts data/chain_prompts.pt --chain results/chain.json \
        --keeps 0.125,0.25 --out results/profile_pass.json

The cost model says a fast pass costs the share of weights it reads (0.33 of a full pass at 12.5% of experts).
On the clock it costs more.  This script times the parts of a pass over --tokens tokens on top of a real
prefix, with the GPU synchronised around every part, so the parts add up:

    attention      every layer's attention module
    feed-forward   every layer's (routed) feed-forward block; in fast mode split into
                     router          scoring the groups
                     read experts    unpacking and applying the chosen groups (hidden and output projections)
                     add-on          the extra neurons that run only in fast mode
                     rest            means of skipped groups, reshapes, Python
    output head    the vocabulary projection
    embedding      the token embedding
    rest           norms, cache handling, Python

The synchronisation makes each part a little slower than in a normal run; the untimed total is printed too.
"""
import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe import addon as addon_mod  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.probe import applied  # noqa: E402
from glimmer_moe.stream import Stream  # noqa: E402
from glimmer_moe.util import load_lm  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Clock:
    """Adds up synchronised wall-clock time per named part."""

    def __init__(self):
        self.t = defaultdict(float)
        self._undo = []
        self.on = False

    def module(self, mod, name):
        start = {}

        def pre(m, a):
            if self.on:
                sync()
                start[0] = time.perf_counter()

        def post(m, a, o):
            if self.on:
                sync()
                self.t[name] += time.perf_counter() - start[0]

        h1, h2 = mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)
        self._undo += [h1.remove, h2.remove]

    def method(self, obj, attr, name):
        fn = getattr(obj, attr)

        def timed(*a, **k):
            if not self.on:
                return fn(*a, **k)
            sync()
            t = time.perf_counter()
            r = fn(*a, **k)
            sync()
            self.t[name] += time.perf_counter() - t
            return r

        setattr(obj, attr, timed)
        self._undo.append(lambda: delattr(obj, attr))

    def close(self):
        for u in self._undo:
            u()
        self._undo = []


def find_attention(layer):
    for n in ("self_attn", "attn", "attention"):
        if hasattr(layer, n):
            return getattr(layer, n)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--addon", default=None)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--chain", default=None, help="results/chain.json: continue the prompt with its plain greedy tokens")
    ap.add_argument("--keeps", default="0.125,0.25")
    ap.add_argument("--tokens", type=int, default=16, help="tokens per timed pass")
    ap.add_argument("--prefix", type=int, default=40, help="generated tokens put into the cache before timing")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--taps", default="1,13,25,37,49", help="layers whose outputs the pass returns (as in the chain)")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    keeps = [float(k) for k in a.keeps.split(",")]

    model, _ = load_lm(a.model, a.dtype, a.device)
    moe = MoE(model).load(a.experts)
    if a.addon:
        addon_mod.load(moe, a.addon)
    prompt = torch.load(a.prompts)[0]
    if a.chain:
        cont = torch.tensor(json.load(open(a.chain))["runs"]["0"]["full model only"]["tokens"])
    else:
        cont = prompt[-(a.prefix + a.tokens):]
        prompt = prompt[: -(a.prefix + a.tokens)]
    taps = [int(t) for t in a.taps.split(",") if t.strip()]
    taps = [t for t in taps if t < len(moe.blocks)] or None
    st = Stream(model, hidden_layers=taps)
    with moe.full():
        st.feed(torch.cat([prompt, cont[: a.prefix]]), last_only=True)
    st.trim()
    seg = cont[a.prefix : a.prefix + a.tokens]
    snap = st.snapshot()

    clock = Clock()
    body = getattr(model, "model", model)
    layers = getattr(getattr(body, "language_model", body), "layers", None)
    if layers is not None:
        for layer in layers:
            att = find_attention(layer)
            if att is not None:
                clock.module(att, "attention")
    for blk in moe.blocks:
        clock.module(blk, "feed-forward")
        clock.method(blk, "_select", "ff: router")
        clock.method(blk, "_gather", "ff: read experts")
        if getattr(blk, "addon", None) is not None:
            clock.module(blk.addon, "ff: add-on")
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)
    if head is not None:
        clock.module(head, "output head")
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb is not None:
        clock.module(emb, "embedding")

    def run(cfg):
        st.restore(snap)
        if cfg is None:
            with moe.full():
                st.feed(seg)
        else:
            with applied(moe, cfg):
                st.feed(seg)

    def measure(cfg):
        run(cfg)  # warm-up
        plain = []
        for _ in range(a.reps):  # untimed parts: the real duration of a pass
            sync()
            t = time.perf_counter()
            run(cfg)
            sync()
            plain.append(time.perf_counter() - t)
        parts = []
        for _ in range(a.reps):
            clock.t.clear()
            clock.on = True
            sync()
            t = time.perf_counter()
            run(cfg)
            sync()
            total = time.perf_counter() - t
            clock.on = False
            d = dict(clock.t)
            d["total"] = total
            parts.append(d)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        names = sorted({k for p in parts for k in p})
        med = {k: statistics.median(p.get(k, 0.0) for p in parts) for k in names}
        top = sum(med.get(k, 0.0) for k in ("attention", "feed-forward", "output head", "embedding"))
        med["rest"] = max(0.0, med["total"] - top)
        if cfg is not None:
            med["ff: rest"] = max(0.0, med.get("feed-forward", 0.0) - sum(med.get(k, 0.0) for k in ("ff: router", "ff: read experts", "ff: add-on")))
        med["untimed total"] = statistics.median(plain)
        return med

    out = {"meta": {"tokens": a.tokens, "prefix": a.prefix, "reps": a.reps, "keeps": keeps, "addon": bool(a.addon)}, "passes": {}}
    full = measure(None)
    out["passes"]["full"] = dict(full, cost_model=1.0)
    order = ["attention", "feed-forward", "ff: router", "ff: read experts", "ff: add-on", "ff: rest", "output head", "embedding", "rest", "total", "untimed total"]
    cols = [("full", full)]
    for keep in keeps:
        cfg = dict(keep=moe.schedule(keep), scope="pass")
        m = measure(cfg)
        n, act, uni = moe.last_pass()
        m["cost_model"] = moe.cost(uni)
        out["passes"][str(keep)] = m
        cols.append((f"fast {keep:g}", m))
    st.restore(snap)

    print("\n| Part (seconds per pass of %d tokens) | %s |" % (a.tokens, " | ".join(c for c, _ in cols)))
    print("|---|" + "---|" * len(cols))
    for k in order:
        if any(k in m for _, m in cols):
            print("| %s | %s |" % (k, " | ".join(("%.4f" % m[k]) if k in m else "" for _, m in cols)))
    print("| share of the full pass, clock | %s |" % " | ".join("%.2f" % (m["untimed total"] / full["untimed total"]) for _, m in cols))
    print("| share of the full pass, cost model | %s |" % " | ".join("%.2f" % m["cost_model"] if "cost_model" in m else "1.00" for _, m in cols))
    if torch.cuda.is_available():
        print("peak GPU memory %.1f GiB" % (torch.cuda.max_memory_allocated() / 2**30))
    clock.close()
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
