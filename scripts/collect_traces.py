#!/usr/bin/env python
"""Stage 2 - record how the drafter and fast mode fail together, along the true greedy sequence.

    python scripts/collect_traces.py --model models/glimmer15-nvfp4 --experts glimmer15.experts.safetensors \
        --addon glimmer15.addon25.safetensors --drafter models/glimmer15-nvfp4-assistant \
        --chain results/chain.json --n-prompts 20 --keep 0.25,0.5 --stride 1 --out results/traces_addon.pt

For each prompt the plain greedy continuation is read from the chain results (runs[i]["full model only"]["tokens"]).
The exact full-mode model walks along that sequence, and at every --stride-th position t (anchor = true token t,
context = prompt + true tokens before t, all exact) one record is written:

    t, anchor   position in the continuation and the anchor token
    true        the next true tokens, true[t+1 : t+1+chunk]              (fewer near the end)
    draft       the drafter's proposal from the anchor (15 tokens for DFlash-2), drafter used as the chain uses it
    conf        the drafter's confidence per drafted slot, or None       (see meta["conf_source"])
    in_cand     per drafted slot: is the true token among the drafter's candidates for it   (None without a lattice)
    cont        per drafted slot j: had slot j held the true token, how many of the following tokens the drafter's
                free continuation (DFlash2Drafter.continuation) gets right   (None without a lattice)
    fast[keep]  fast mode fed [true[t], ..., true[t+chunk-1]] as ONE pass on top of the exact prefix, one expert
                choice per pass with moe.schedule(keep); row j looks at the token after true[t+j]:
                top, p_top (its top token and probability), p_2 (runner-up probability), p_true (probability of
                the true next token), p_draft (probability of the drafted token of slot j), cost (weights read)

The file is {"meta": ..., "prompts": [records of prompt 0, records of prompt 1, ...]} (torch.save).  Replay chain
policies on it with glimmer_moe/chainsim.py (CPU).  The run is resumable: finished prompts are kept.

Cost of the recording, in full passes per recorded position: 1 / --walk for the walk itself, one drafter pass,
one fast pass per --keep value, and a few percent for the drafter confidence (--no-conf leaves it out).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.probe import applied  # noqa: E402
from glimmer_moe.stream import Stream  # noqa: E402
from glimmer_moe.util import load_drafter, load_lm  # noqa: E402


def draft_conf(drafter, anchor: int):
    """Confidence of the draft just made, one number per drafted slot, and where it came from.

    Uses ``drafter.last_conf`` when the drafter has it.  Otherwise, for DFlash-2, the selector's scores are
    computed again and the confidence of a slot is the softmax share of the chosen candidate among that slot's
    candidates (given the previous pick).  Returns (None, None) when neither is available.
    """
    conf = getattr(drafter, "last_conf", None)
    if conf is not None:
        return torch.as_tensor(conf).float().flatten().cpu(), "last_conf"
    block = getattr(drafter, "last_hidden", None)
    model = getattr(drafter, "model", None)
    if block is None or not hasattr(model, "propose"):
        return None, None
    _, _, scores = model.propose(block, anchor, drafter.head, return_lattice=True)
    if scores is None:
        return None, None
    idx, out = 0, []
    for e in range(scores.shape[0]):  # the same greedy walk as the drafter's own
        p = scores[e, idx].float().softmax(-1)
        idx = int(p.argmax())
        out.append(float(p[idx]))
    return torch.tensor(out), "lattice"


def continuation_runs(drafter, after, nd: int):
    """What the drafter's lattice of the last pass holds for the true sequence ``after`` (the tokens following the
    anchor): (in_cand, cont), each (nd,), or (None, None) for a drafter without a lattice.

    in_cand[j]: the true token of slot j is one of that slot's candidates.  cont[j]: the leading tokens that
    ``drafter.continuation(j, true token of slot j)`` gets right, i.e. what padding the chunk with the drafter's
    continuation gains when fast mode has put the true token into slot j.
    """
    cand = getattr(drafter, "last_cand", None)
    if cand is None or not hasattr(drafter, "continuation"):
        return None, None
    has, runs = [], []
    for j in range(nd):
        tok = int(after[j])
        has.append(bool((cand[j] == tok).any()))
        tail, want = drafter.continuation(j, tok).tolist(), after[j + 1 :].tolist()
        n = 0
        while n < min(len(tail), len(want)) and tail[n] == want[n]:
            n += 1
        runs.append(n)
    return torch.tensor(has, dtype=torch.bool), torch.tensor(runs, dtype=torch.long)


@torch.no_grad()
def collect(model, moe, drafter, prompt, true, fast_cfgs: dict, stride: int = 1, chunk: int | None = None,
            gamma: int = 8, walk: int = 16, conf: bool = True):
    """Records for one prompt.  ``true``: its plain greedy continuation (first new token first).

    ``fast_cfgs``: name -> config for probe.applied, e.g. {"0.25": dict(keep=moe.schedule(0.25), scope="pass")}.
    ``walk``: how many true tokens one full pass of the walk feeds.  The exact context of every position inside
    is then reached by dropping the tail of that pass again (the chain rolls back the same way).
    Returns (records, info); info holds walk_mismatch (positions where the full model's own top token is not the
    stored one: must be 0), the summed cost of the fast passes per config, and the source of ``conf``.
    """
    prompt, true = prompt.view(-1).cpu(), true.view(-1).cpu()
    P, T = prompt.numel(), true.numel()
    chunk = chunk or getattr(drafter, "block", 16)
    st = Stream(model, hidden_layers=drafter.hidden_layers)
    with moe.full():
        lg = st.feed(prompt, last_only=True)
    st.trim()
    drafter.sync(prompt.tolist(), st.last_hidden, 0, True)
    info = dict(walk_mismatch=int(int(lg[-1].argmax()) != int(true[0])), fast_cost={k: 0.0 for k in fast_cfgs},
                positions=0, conf_source=None)
    recs = []

    def record(t):
        anchor = int(true[t])
        # the drafter holds exactly the verified context here; a draft pass leaves that context as it is
        # (DFlash-2 only turns pending features into keys/values), so nothing has to be restored afterwards
        d = drafter.draft(anchor, gamma)[0].cpu()
        c = None
        if conf:
            c, info["conf_source"] = draft_conf(drafter, anchor)
        L = min(chunk, T - 1 - t)  # every row of the fast pass has a known true next token
        seg, nxt = true[t : t + L], true[t + 1 : t + 1 + L]
        nd = min(d.numel(), L)
        rec = dict(t=t, anchor=anchor, true=nxt.clone(), draft=d.clone(), conf=c, fast={})
        rec["in_cand"], rec["cont"] = continuation_runs(drafter, true[t + 1 :], nd)
        for name, cfg in fast_cfgs.items():
            snap = st.snapshot()
            with applied(moe, cfg):
                pr = st.feed(seg).float().softmax(-1)
            cost = moe.cost(moe.last_pass()[2])
            st.restore(snap)
            top2 = pr.topk(2, dim=-1)
            rows = torch.arange(L, device=pr.device)
            rec["fast"][name] = dict(
                top=top2.indices[:, 0].cpu(), p_top=top2.values[:, 0].cpu(), p_2=top2.values[:, 1].cpu(),
                p_true=pr[rows, nxt.to(pr.device)].cpu(), p_draft=pr[rows[:nd], d[:nd].to(pr.device)].cpu(), cost=cost,
            )
            info["fast_cost"][name] += cost
            del pr
        info["positions"] += 1
        return rec

    for g0 in range(0, T - 1, walk):  # positions g0 .. g1 - 1 share one full pass
        g1 = min(g0 + walk, T - 1)
        with moe.full():
            q = st.feed(true[g0:g1]).argmax(-1).cpu()  # q[j]: the full model's token after true[g0 + j]
        feats = st.last_hidden
        info["walk_mismatch"] += int((q != true[g0 + 1 : g1 + 1]).sum())
        done = st.snapshot()
        for t in range(g0, g1):
            if t > g0:  # the drafter gets the exact features of the token just walked over
                drafter.sync([int(true[t - 1])], None if feats is None else feats[t - 1 - g0 : t - g0], P + t - 1, True)
            if t % stride:
                continue
            st.restore(done)
            st.truncate(g1 - t)  # exact context: prompt + true[:t]
            recs.append(record(t))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # as the chain does after every full pass: pass sizes change all the time
        drafter.sync([int(true[g1 - 1])], None if feats is None else feats[g1 - 1 - g0 : g1 - g0], P + g1 - 1, True)
        st.restore(done)
        st.trim()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return recs, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--addon", default=None, help="trained fast-mode add-on from scripts/train_addon.py")
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--chain", default="results/chain.json", help="chain results holding the plain greedy tokens per prompt")
    ap.add_argument("--prompts", default="data/chain_prompts.pt", help="the prompts those results were made from")
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--keep", default="0.25", help="shares of experts fast mode runs, e.g. 0.25,0.5")
    ap.add_argument("--stride", type=int, default=1, help="record every S-th position of the continuation")
    ap.add_argument("--chunk", type=int, default=None, help="tokens in a fast pass (default: the drafter's block, 16)")
    ap.add_argument("--walk", type=int, default=16, help="true tokens fed per full pass of the walk")
    ap.add_argument("--gamma", type=int, default=8, help="guesses per call for token-by-token drafters")
    ap.add_argument("--tokens", type=int, default=None, help="use only the first N tokens of each continuation")
    ap.add_argument("--no-conf", action="store_true", help="do not record the drafter's confidence")
    ap.add_argument("--out", required=True, help="traces file (also used to resume)")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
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
    keeps = a.keep.split(",")
    fast_cfgs = {k: dict(keep=moe.schedule(float(k)), scope="pass") for k in keeps}
    chunk = a.chunk or getattr(drafter, "block", 16)
    setup = dict(keeps=keeps, stride=a.stride, chunk=chunk, tokens=a.tokens, addon=Path(a.addon).name if a.addon else None,
                 conf=not a.no_conf)
    meta = dict(setup, model=Path(a.model).name, experts=Path(a.experts).name, drafter=Path(a.drafter).name,
                dtype=a.dtype, walk=a.walk, drafter_pass_cost=float(drafter.pass_cost), fast_cost_sum={k: 0.0 for k in keeps},
                positions=0, walk_mismatch=[], conf_source=None)
    out, done = Path(a.out), []
    if out.exists():
        old = torch.load(out)
        same = dict(setup, **{k: meta[k] for k in ("model", "experts", "drafter", "dtype")})
        if any(old["meta"].get(k) != v for k, v in same.items()):
            raise SystemExit(f"{a.out} was recorded with other settings; choose another --out")
        meta, done = old["meta"], old["prompts"]
        log(f"resuming: {len(done)} prompts already in {a.out}")
    t0 = time.time()
    for pi in range(len(done), len(prompts)):
        true = torch.tensor(runs[str(pi)]["full model only"]["tokens"])[: a.tokens]
        if hasattr(drafter, "reset"):
            drafter.reset()
        else:  # a drafter that cannot forget its context is loaded again
            drafter = load_drafter(a.drafter, model, moe.p_token)
        recs, info = collect(model, moe, drafter, prompts[pi], true, fast_cfgs, stride=a.stride, chunk=chunk,
                             gamma=a.gamma, walk=a.walk, conf=not a.no_conf)
        done.append(recs)
        meta["walk_mismatch"].append(info["walk_mismatch"])
        meta["positions"] += info["positions"]
        meta["conf_source"] = info["conf_source"]
        for k in keeps:
            meta["fast_cost_sum"][k] += info["fast_cost"][k]
        meta["fast_cost"] = {k: meta["fast_cost_sum"][k] / max(meta["positions"], 1) for k in keeps}
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        torch.save(dict(meta=meta, prompts=done), tmp)
        os.replace(tmp, out)
        ok = [int(r["draft"][0] == r["true"][0]) for r in recs if len(r["true"])]
        fa = "  ".join(f"fast {k}: {sum(int(r['fast'][k]['top'][0] == r['true'][0]) for r in recs) / max(len(recs), 1):.3f}" for k in keeps)
        log(f"prompt {pi:2d}: {len(recs)} positions, walk mismatches {info['walk_mismatch']}, first slot right: "
            f"draft {sum(ok) / max(len(ok), 1):.3f}  {fa}  ({time.time() - t0:.0f}s)")
    bad = sum(meta["walk_mismatch"])
    if bad:
        log(f"WARNING: the full model disagreed with the stored greedy tokens at {bad} positions; "
            "the stored continuation is not this model's greedy output (other dtype or other prompts?)")
    log(f"wrote {a.out}: {len(done)} prompts, {meta['positions']} positions; drafter pass {meta['drafter_pass_cost']:.3f}, "
        + ", ".join(f"fast {k} pass {v:.3f}" for k, v in meta.get("fast_cost", {}).items()) + f"; confidence from {meta['conf_source']}")
    log(f"next: python -m glimmer_moe.chainsim {a.out} --chain {a.chain}")


if __name__ == "__main__":
    main()
