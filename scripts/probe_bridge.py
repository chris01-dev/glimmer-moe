#!/usr/bin/env python
"""Context-refresh bridge, first measurement: the tap-fidelity probe.

    python scripts/probe_bridge.py --model models/glimmer15-nvfp4 --experts glimmer15.experts.safetensors \
        --addon glimmer15.addon25b.safetensors --drafter models/glimmer15-nvfp4-assistant \
        --chain results/chain.json --prompts data/chain_prompts.pt --n-prompts 10 --keeps 0.125,0.25 --ks 8,14 \
        --stride 4 --out results/bridge_probe.json

The bridge lets the drafter propose a second block in the same cycle.  For that the drafter needs main-model
tap states for the tokens of its first block, and it would get them from ONE context-only pass in fast mode
(the tapped depth only, no output head).  The question here: how good is the second block with that context?

    alpha_ctx = E[T2 with fast context] / E[T2 with exact context]

T2 = leading right tokens of the second block.  The walk goes along the plain greedy continuation stored in the
chain results (runs[i]["full model only"]["tokens"]), as scripts/collect_traces.py does.  With t counting the
tokens of the continuation, at every --stride-th position pos and every k of --ks that still has a whole block
of true tokens after pos + k:

    L1        leading right tokens of the draft from true[pos] with exact context   (block 1; "survives to k"
              means L1 >= k: the bridge would really have had right tokens to run the context pass over)
    T2_exact  leading right tokens of the draft from true[pos + k] with exact context for everything before it
    T2_fast   the same draft when the context of true[pos .. pos + k - 1] comes from one context-only pass in
              fast mode on top of the exact context before pos (one expert choice per pass, moe.schedule(keep))

Every exact draft is made once (the one at pos + k is the L1 draft of another position whenever it can be).
Per probed position this costs --stride / --walk full passes for the walk, one or two drafter passes for the
exact drafts, and one context-only fast pass plus one drafter pass per (keep, k).  A pass over k tokens cannot be
cut out of a longer one: with one expert choice per pass the choice depends on all tokens in the pass.

The output JSON holds meta, timings (medians in seconds and as a share of a full pass, next to the cost-model
costs), results[keep][k] and the raw records per prompt.  The run is resumable: finished prompts are kept.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.probe import tap_fidelity  # noqa: E402
from glimmer_moe.stream import Stream  # noqa: E402
from glimmer_moe.util import load_drafter, load_lm  # noqa: E402

GO, STOP, AT = 0.80, 0.55, 0.25  # alpha_ctx: go at or above GO, stop below STOP, both judged at 25% of experts


def lead(draft, want) -> int:
    """How many leading drafted tokens are the true ones."""
    n = 0
    for d, w in zip(torch.as_tensor(draft).tolist(), torch.as_tensor(want).tolist()):
        if d != w:
            break
        n += 1
    return n


def plan(T: int, nd: int, ks, stride: int):
    """Which positions get which k, and where an exact draft is needed.

    A pair (pos, k) needs the true tokens of a whole second block: true[pos + k + 1 .. pos + k + nd].
    Returns ({pos: [k, ...]}, sorted positions that need an exact draft).
    """
    probes = {}
    for pos in range(0, T, stride):
        mine = [k for k in ks if pos + k + nd <= T - 1]
        if mine:
            probes[pos] = mine
    needed = set(probes) | {pos + k for pos, mine in probes.items() for k in mine}
    return probes, sorted(needed)


@torch.no_grad()
def probe_prompt(model, moe, drafter, prompt, true, fast_cfgs: dict, ks, stride: int = 4, walk: int = 16, st=None):
    """The probe for one prompt.  ``true``: its plain greedy continuation (first new token first).

    ``fast_cfgs``: name -> config for probe.applied, e.g. {"0.25": dict(keep=moe.schedule(0.25), scope="pass")}.
    ``walk``: true tokens per full pass of the walk; the exact context of a position inside is reached by
    dropping the tail of that pass again.  ``st``: a fresh Stream to use (tests look at it afterwards).
    Returns a record that json can store:
        exact   t, lead, conf: the exact draft from true[t] at every position that needs one
        fast    per config: pos, k, t2, touched, cost, seconds, draft_seconds (one entry per pair)
        times   seconds of the full passes of the walk (whole ones only) and of the exact drafter passes
    Afterwards stream and drafter hold exact context only (the prompt and the true tokens walked over).
    """
    prompt, true = prompt.view(-1).cpu(), true.view(-1).cpu()
    P, T = prompt.numel(), true.numel()
    nd = drafter.block - 1  # tokens in a drafted block
    probes, needed = plan(T, nd, ks, stride)
    rec = dict(tokens=T, walk_mismatch=0, exact=dict(t=[], lead=[], conf=[]),
               fast={name: dict(pos=[], k=[], t2=[], touched=[], cost=[], seconds=[], draft_seconds=[]) for name in fast_cfgs},
               times=dict(full=[], draft=[]))
    if not probes:  # the continuation is too short for a single pair
        return rec
    st = st if st is not None else Stream(model, hidden_layers=drafter.hidden_layers)
    cuda = st.device.type == "cuda"

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    with moe.full():
        lg = st.feed(prompt, last_only=True)
    st.trim()
    drafter.sync(prompt.tolist(), st.last_hidden, 0, True)
    rec["walk_mismatch"] = int(int(lg[-1].argmax()) != int(true[0]))
    del lg
    needed_set = set(needed)
    for g0 in range(0, needed[-1] + 1, walk):  # positions g0 .. g1 - 1 share one full pass
        g1 = min(g0 + walk, T)
        t0 = clock()
        with moe.full():
            lg = st.feed(true[g0:g1])
        t1 = clock()
        if g1 - g0 == walk:
            rec["times"]["full"].append(t1 - t0)
        q = lg.argmax(-1).cpu()  # q[j]: the full model's token after true[g0 + j]
        del lg
        feats = st.last_hidden
        n = min(g1, T - 1) - g0
        rec["walk_mismatch"] += int((q[:n] != true[g0 + 1 : g0 + 1 + n]).sum())
        done = st.snapshot()
        for t in range(g0, g1):
            if t > g0:  # the drafter gets the exact features of the token just walked over
                drafter.sync([int(true[t - 1])], feats[t - 1 - g0 : t - g0], P + t - 1, True)
            if t not in needed_set:
                continue
            # the drafter holds exactly the context before true[t] here; a draft pass leaves it as it is
            t0 = clock()
            d = drafter.draft(int(true[t]))[0]
            rec["times"]["draft"].append(clock() - t0)
            conf = getattr(drafter, "last_conf", None)
            rec["exact"]["t"].append(t)
            rec["exact"]["lead"].append(lead(d, true[t + 1 : t + 1 + nd]))
            rec["exact"]["conf"].append(None if conf is None else [round(float(c), 4) for c in conf])
            if t in probes and fast_cfgs:
                st.restore(done)
                st.truncate(g1 - t)  # exact context: prompt + true[:t]
                for k in probes[t]:
                    for name, cfg in fast_cfgs.items():
                        r = tap_fidelity(st, moe, drafter, true[t : t + k], int(true[t + k]), cfg, base=P + t)
                        f = rec["fast"][name]
                        f["pos"].append(t)
                        f["k"].append(k)
                        f["t2"].append(lead(r["draft"], true[t + k + 1 : t + k + 1 + nd]))
                        for key in ("touched", "cost", "seconds", "draft_seconds"):
                            f[key].append(float(r[key]))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # pass sizes change all the time: keep the allocator's cache small
        drafter.sync([int(true[g1 - 1])], feats[g1 - 1 - g0 : g1 - g0], P + g1 - 1, True)
        st.restore(done)
        st.trim()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rec


def _stats(rows: dict) -> dict:
    """Means and alpha_ctx of one group of pairs; ``rows`` holds the per-pair lists (prompt, pos, k, l1, t2_exact, t2_fast)."""

    def part(idx):
        n = len(idx)
        se, sf = sum(rows["t2_exact"][i] for i in idx), sum(rows["t2_fast"][i] for i in idx)
        return dict(pairs=n, t2_exact=se / n if n else None, t2_fast=sf / n if n else None, alpha_ctx=sf / se if se else None)

    every = list(range(len(rows["pos"])))
    out = part(every)
    out["survive"] = part([i for i in every if rows["l1"][i] >= rows["k"][i]])  # block 1 is right up to k
    n = max(len(every), 1)
    out["first_exact"] = sum(v >= 1 for v in rows["t2_exact"]) / n  # first token of block 2 right, exact context
    out["first_fast"] = sum(v >= 1 for v in rows["t2_fast"]) / n  # ... and with the fast context
    out["lists"] = rows
    return out


def summarize(prompts: list, keeps, ks) -> dict:
    """results[keep][str(k)] (and "all": every k together) from the per-prompt records."""
    res = {}
    for keep in keeps:
        per = {str(k): dict(prompt=[], pos=[], k=[], l1=[], t2_exact=[], t2_fast=[]) for k in list(ks) + ["all"]}
        for rec in prompts:
            exact = dict(zip(rec["exact"]["t"], rec["exact"]["lead"]))
            f = rec["fast"][keep]
            for pos, k, t2 in zip(f["pos"], f["k"], f["t2"]):
                for rows in (per[str(k)], per["all"]):
                    rows["prompt"].append(rec.get("prompt", 0))
                    rows["pos"].append(pos)
                    rows["k"].append(k)
                    rows["l1"].append(exact[pos])
                    rows["t2_exact"].append(exact[pos + k])
                    rows["t2_fast"].append(t2)
        res[keep] = {name: _stats(rows) for name, rows in per.items()}
    return res


def timings(prompts: list, keeps, ks, walk: int, drafter_pass_cost: float) -> dict:
    """Median seconds per kind of pass, their share of a full pass, and the cost-model costs next to them."""
    med = lambda v: statistics.median(v) if v else None  # noqa: E731
    full_s = [s for rec in prompts for s in rec["times"]["full"]]
    draft_s = [s for rec in prompts for s in rec["times"]["draft"]]
    full = med(full_s)
    share = lambda s: s / full if s is not None and full else None  # noqa: E731
    out = dict(
        full_pass=dict(seconds=full, tokens=walk, n=len(full_s), cost_model=1.0),
        drafter_pass=dict(seconds=med(draft_s), share=share(med(draft_s)), n=len(draft_s), cost_model=drafter_pass_cost),
        context_pass={},
    )
    for keep in keeps:
        rows = [(k, s, ds, tc, c) for rec in prompts for k, s, ds, tc, c in zip(
            rec["fast"][keep]["k"], rec["fast"][keep]["seconds"], rec["fast"][keep]["draft_seconds"],
            rec["fast"][keep]["touched"], rec["fast"][keep]["cost"])]
        n = max(len(rows), 1)
        sec, dsec = med([r[1] for r in rows]), med([r[2] for r in rows])
        by_k = {}
        for k in ks:
            mine = [r[1] for r in rows if r[0] == k]
            by_k[str(k)] = dict(seconds=med(mine), share=share(med(mine)), n=len(mine))
        out["context_pass"][keep] = dict(
            seconds=sec, share=share(sec), n=len(rows), by_k=by_k,
            touched=sum(r[3] for r in rows) / n,  # measured share of experts one pass read
            cost_model=sum(r[4] for r in rows) / n if rows else None,  # moe.cost_context at that share
            second_draft=dict(seconds=dsec, share=share(dsec)),  # the drafter pass that also takes in the new context
        )
    return out


def verdict(results: dict, keeps):
    """The best alpha_ctx over the k values at 25% of experts (at the nearest budget, if that one was not run)
    against the thresholds.  Returns (dict for the result file or None, the line to print)."""
    if not keeps:
        return None, "no alpha_ctx: no fast budget was run"
    near = min(keeps, key=lambda k: abs(float(k) - AT))
    at = abs(float(near) - AT) < 1e-6
    rows = [(r["alpha_ctx"], near, k, r) for k, r in results[near].items() if k != "all" and r["alpha_ctx"] is not None]
    if not rows:
        return None, "no alpha_ctx: no pair had a right token with exact context"
    alpha, keep, k, r = max(rows, key=lambda x: x[0])
    word = "GO" if alpha >= GO else ("STOP" if alpha < STOP else "IN BETWEEN")
    sv = r["survive"]
    note = "n/a" if sv["alpha_ctx"] is None else f"{sv['alpha_ctx']:.3f}"
    where = f"at {float(keep):.1%} of experts" + ("" if at else f" (no run at {AT:.0%}, the budget the thresholds are meant for)")
    line = (f"best alpha_ctx {where}: {alpha:.3f} (k = {k}, {r['pairs']} pairs; {note} over the {sv['pairs']} pairs where "
            f"block 1 survives to k) -> {word}  (go >= {GO:.2f}, stop < {STOP:.2f})")
    return dict(alpha_ctx=alpha, keep=keep, k=k, verdict=word), line


def table(results: dict, tm: dict, log=print):
    f = lambda v, d=3: "n/a" if v is None else f"{v:.{d}f}"  # noqa: E731
    log("| Experts | k | Pairs | T2 exact | T2 fast | alpha_ctx | Pairs, block 1 survives | T2 exact | T2 fast | alpha_ctx | First token right, exact | ...fast |")
    log("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for keep, per in results.items():
        for k, r in per.items():
            s = r["survive"]
            log(f"| {float(keep):.1%} | {k} | {r['pairs']} | {f(r['t2_exact'], 2)} | {f(r['t2_fast'], 2)} | {f(r['alpha_ctx'])} | "
                f"{s['pairs']} | {f(s['t2_exact'], 2)} | {f(s['t2_fast'], 2)} | {f(s['alpha_ctx'])} | {f(r['first_exact'])} | {f(r['first_fast'])} |")
    fp, dp = tm["full_pass"], tm["drafter_pass"]
    log(f"full pass over {fp['tokens']} tokens: {f(fp['seconds'], 4)} s (median of {fp['n']})")
    log(f"drafter pass: {f(dp['seconds'], 4)} s = {f(dp['share'])} of a full pass (cost model {dp['cost_model']:.3f})")
    for keep, c in tm["context_pass"].items():
        per_k = ", ".join(f"k {k}: {f(v['share'])}" for k, v in c["by_k"].items())
        log(f"context-only fast pass, {float(keep):.1%} of experts: {f(c['seconds'], 4)} s = {f(c['share'])} of a full pass "
            f"(cost model {f(c['cost_model'])}, experts touched {c['touched']:.3f}; {per_k}); the drafter pass after it: "
            f"{f(c['second_draft']['share'])}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--addon", default=None, help="trained fast-mode add-on from scripts/train_addon.py")
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--chain", default="results/chain.json", help="chain results holding the plain greedy tokens per prompt")
    ap.add_argument("--prompts", default="data/chain_prompts.pt", help="the prompts those results were made from")
    ap.add_argument("--n-prompts", type=int, default=10)
    ap.add_argument("--keeps", default="0.125,0.25", help="shares of experts the context-only fast pass runs")
    ap.add_argument("--ks", default="8,14", help="refresh points: the context pass covers the anchor and k - 1 block tokens")
    ap.add_argument("--stride", type=int, default=4, help="probe every S-th position of the continuation")
    ap.add_argument("--walk", type=int, default=16, help="true tokens fed per full pass of the walk (also the timed full pass)")
    ap.add_argument("--tokens", type=int, default=None, help="use only the first N tokens of each continuation")
    ap.add_argument("--out", default="results/bridge_probe.json", help="result file (also used to resume)")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    keeps = [k for k in a.keeps.split(",") if k]
    ks = sorted({int(k) for k in a.ks.split(",") if k})
    runs = json.loads(Path(a.chain).read_text())["runs"]
    prompts = torch.load(a.prompts)[: a.n_prompts]
    missing = [i for i in range(len(prompts)) if "full model only" not in runs.get(str(i), {})]
    if missing:
        raise SystemExit(f"{a.chain} has no plain greedy tokens for prompts {missing}")
    model, _ = load_lm(a.model, a.dtype, a.device)
    moe = MoE(model).load(a.experts)
    if a.addon:
        from glimmer_moe import addon

        addon.load(moe, a.addon)
    drafter = load_drafter(a.drafter, model, moe.p_token)
    if not (drafter.hidden_layers and hasattr(drafter, "drop_provisional")):
        raise SystemExit("the probe needs a drafter that is conditioned on main-model states and can drop provisional context (DFlash-2)")
    nd = drafter.block - 1
    if not ks or ks[0] < 1 or ks[-1] > nd:
        raise SystemExit(f"--ks must lie between 1 and {nd} (the tokens of one drafted block)")
    fast_cfgs = {k: dict(keep=moe.schedule(float(k)), scope="pass") for k in keeps}
    depth = Stream(model, hidden_layers=drafter.hidden_layers).context_depth()
    setup = dict(model=Path(a.model).name, experts=Path(a.experts).name, addon=Path(a.addon).name if a.addon else None,
                 drafter=Path(a.drafter).name, dtype=a.dtype, keeps=keeps, ks=ks, stride=a.stride, walk=a.walk, tokens=a.tokens)
    meta = dict(setup, block=nd, taps=list(drafter.hidden_layers), context_depth=depth, layers=len(moe.blocks),
                drafter_pass_cost=float(drafter.pass_cost), thresholds=dict(go=GO, stop=STOP, at=AT), walk_mismatch=[])
    out, done = Path(a.out), []
    if out.exists():
        old = json.loads(out.read_text())
        if any(old["meta"].get(k) != v for k, v in setup.items()):
            raise SystemExit(f"{a.out} was made with other settings; choose another --out")
        meta, done = old["meta"], old["prompts"]
        log(f"resuming: {len(done)} prompts already in {a.out}")

    def result():
        res = summarize(done, keeps, ks)
        best, line = verdict(res, keeps)
        return dict(meta=dict(meta, best=best), timings=timings(done, keeps, ks, a.walk, meta["drafter_pass_cost"]),
                    results=res, prompts=done), line

    t0 = time.time()
    for pi in range(len(done), len(prompts)):
        true = torch.tensor(runs[str(pi)]["full model only"]["tokens"])[: a.tokens]
        drafter.reset()
        rec = probe_prompt(model, moe, drafter, prompts[pi], true, fast_cfgs, ks, stride=a.stride, walk=a.walk)
        rec["prompt"] = pi
        done.append(rec)
        meta["walk_mismatch"].append(rec["walk_mismatch"])
        res, _ = result()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(res))
        os.replace(tmp, out)
        now = "  ".join(f"{float(k):.1%}: " + ("n/a" if res["results"][k]["all"]["alpha_ctx"] is None else f"{res['results'][k]['all']['alpha_ctx']:.3f}")
                        for k in keeps)
        log(f"prompt {pi:2d}: {len(rec['exact']['t'])} exact drafts, {sum(len(f['pos']) for f in rec['fast'].values())} fast-context "
            f"drafts, walk mismatches {rec['walk_mismatch']}; alpha_ctx so far (every k)  {now}  ({time.time() - t0:.0f}s)")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    res, line = result()
    bad = sum(meta["walk_mismatch"])
    if bad:
        log(f"WARNING: the full model disagreed with the stored greedy tokens at {bad} positions; "
            "the stored continuation is not this model's greedy output (other dtype or other prompts?)")
    table(res["results"], res["timings"], log)
    log(line)
    log(f"wrote {a.out}: {len(done)} prompts")
    return res


if __name__ == "__main__":
    main()
