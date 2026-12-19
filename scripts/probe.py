#!/usr/bin/env python
"""Step 2 - the go/no-go measurement: how often does fast mode pick the full model's token, at what cost?

    python scripts/probe.py --model models/glimmer15-nvfp4 --experts glimmer15.experts.safetensors \
        --data data/heldout.pt --oracle --layer-skip --noise-floor --out results/agreement.json
    python scripts/probe.py --model gpt2-medium --experts gpt2m.experts.safetensors --text heldout.txt

"chain" columns use the chain's own setting: fast mode only ever runs on a short unverified chunk on
top of an exact prefix.  "stream" runs whole sequences in fast mode (harsher).  The last columns compare
against drafter + full using the cost model in glimmer_moe/economics.py (modelled, not measured).

``--no-router`` skips the trained-router rows (ceilings only; needs just groups and means in the sidecar).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe import economics as eco  # noqa: E402
from glimmer_moe.calibrate import token_batches  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.nvfp4 import n_weights  # noqa: E402
from glimmer_moe.probe import chunked_batches, config_cost, evaluate  # noqa: E402
from glimmer_moe.util import encode_file, load_lm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--text", help="held-out plain text (not the calibration file)")
    ap.add_argument("--data", help="heldout.pt from scripts/make_data.py (instead of --text)")
    ap.add_argument("--sets", default="prose,code,chat")
    ap.add_argument("--fracs", default="0.5,0.25,0.125")
    ap.add_argument("--tokens", type=int, default=8192, help="chain-setting tokens per set")
    ap.add_argument("--stream-rows", type=int, default=8, help="rows per set for the whole-stream test (0 = skip)")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--window", type=int, default=768, help="context length per test window for --text")
    ap.add_argument("--no-router", action="store_true", help="skip the trained-router rows")
    ap.add_argument("--uniform", action="store_true", help="also test the routers with the same budget in every layer")
    ap.add_argument("--oracle", action="store_true", help="also show the ceilings no router can beat")
    ap.add_argument("--layer-skip", action="store_true", help="also show depth-wise fast modes at matching cost")
    ap.add_argument("--history", action="store_true",
                    help="also route each pass from the exact activations of the tokens verified last (groups and single neurons)")
    ap.add_argument("--oracle-pass", action="store_true", help="also show the best neurons shared by a whole pass (hindsight)")
    ap.add_argument("--noise-floor", action="store_true", help="also compare the full model with itself under a different pass shape")
    ap.add_argument("--draft-cost", type=float, default=None, help="drafter pass cost / full pass (default: Glimmer's DFlash)")
    ap.add_argument("--draft-accept", type=float, default=0.85)
    ap.add_argument("--draft-block", type=int, default=15)
    ap.add_argument("--addon", default=None, help="trained fast-mode add-on from scripts/train_addon.py")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="write all numbers to this JSON file")
    a = ap.parse_args()
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    model, tok = load_lm(a.model, a.dtype, a.device)
    moe = MoE(model).load(a.experts)
    if a.addon:
        from glimmer_moe import addon

        addon.load(moe, a.addon)
    G, L = moe.G, len(moe.blocks)
    dc = a.draft_cost if a.draft_cost is not None else eco.glimmer_costs()["drafter_pass"]
    fracs = [float(x) for x in a.fracs.split(",")]

    if a.data:
        held = torch.load(a.data)
        sets = {k: held[k] for k in a.sets.split(",")}
    else:
        ids = encode_file(tok, a.text)
        sets = {"text": [(b, torch.ones_like(b, dtype=torch.bool)) for b in token_batches(ids, a.window, 4, max_tokens=a.tokens * 2)]}

    cfgs = []
    for f in fracs:
        k = max(1, round(G * f))
        if not a.no_router:
            cfgs.append(dict(name=f"router {f:g}", keep=moe.schedule(f)))
            cfgs.append(dict(name=f"router {f:g} per-pass", keep=moe.schedule(f), scope="pass"))
            if a.uniform:
                cfgs.append(dict(name=f"router {f:g} uniform", keep=k))
                cfgs.append(dict(name=f"router {f:g} uniform per-pass", keep=k, scope="pass"))
        if a.oracle:
            cfgs.append(dict(name=f"oracle groups {f:g}", keep=k, selector="oracle"))
            cfgs.append(dict(name=f"oracle groups {f:g} per-pass", keep=k, selector="oracle", scope="pass"))
            cfgs.append(dict(name=f"oracle neurons {f:g}", keep=k, selector="neuron_oracle"))
    for f in fracs:
        k = max(1, round(G * f))
        if a.history:
            cfgs.append(dict(name=f"history groups {f:g} per-pass", keep=moe.schedule(f), selector="history", scope="pass"))
            cfgs.append(dict(name=f"history neurons {f:g} per-pass", keep=k, selector="neuron_history", scope="pass"))
        if a.oracle_pass:
            cfgs.append(dict(name=f"oracle neurons {f:g} per-pass", keep=k, selector="neuron_oracle", scope="pass"))
    if a.layer_skip:  # skip as many layers as it takes to read the same share of weights as each expert budget
        per_layer = n_weights(moe.layers[0]) / moe.p_token
        for f in fracs:
            n = min(L - 2, round((1 - moe.cost(f)) / per_layer))
            cfgs.append(dict(name=f"skip {n} of {L} layers", skip=list(range(L - 1 - n, L - 1))))
    if a.noise_floor:
        cfgs.append(dict(name="full model, same pass again"))
        cfgs.append(dict(name=f"full model, chunk fed as 2 x {a.chunk // 2}", split=a.chunk // 2))

    res = {"meta": dict(model=Path(a.model).name, layers=L, groups=G, mlp_share=moe.p_mlp / moe.p_token, draft_cost=dc,
                        draft_accept=a.draft_accept, draft_block=a.draft_block, chunk=a.chunk), "sets": {}}
    t0 = time.time()
    part = Path(a.out + ".partial") if a.out else None
    if part and part.exists():  # resume: sets that were already measured with the same configs
        old = json.loads(part.read_text())
        res["sets"] = {k: v for k, v in old.items() if k in sets and set(v) == {c["name"] for c in cfgs}}
    for name, batches in sets.items():
        if name in res["sets"]:
            log(f"== {name}: resumed")
            continue
        log(f"== {name}")
        ch = chunked_batches(model, moe, batches, cfgs, chunk=a.chunk, max_tokens=a.tokens, log=log)
        stream = {}
        if a.stream_rows:
            sc = [c for c in cfgs if c.get("scope") != "pass" and not c.get("split")]
            rows = [(i[: a.stream_rows], m[: a.stream_rows]) for i, m in batches[:1]]
            stream = {r["name"]: r for r in evaluate(model, moe, rows, sc)}
        res["sets"][name] = {c["name"]: {**ch[c["name"]], "stream_agree": stream.get(c["name"], {}).get("agree"),
                                         "stream_kl": stream.get(c["name"], {}).get("kl")} for c in cfgs}
        log(f"   {time.time() - t0:.0f}s elapsed")
        if part:
            part.parent.mkdir(exist_ok=True)
            part.write_text(json.dumps(res["sets"]))

    # combine the sets (token-weighted) and attach costs and the cost-model comparison
    base = eco.two_tier(a.draft_accept, a.draft_block, dc)
    rows = {}
    for c in cfgs:
        per = [res["sets"][s][c["name"]] for s in res["sets"]]
        n = sum(p["tokens"] for p in per)
        w = lambda key: sum(p[key] * p["tokens"] for p in per) / n  # noqa: E731
        routed = c.get("keep") is not None and not c.get("skip") and c.get("selector") != "neuron_oracle" or (
            c.get("selector") == "neuron_oracle" and c.get("scope") == "pass")
        union = w("union") if routed else None
        cost = 1.0 if c.get("keep") is None and not c.get("skip") else (moe.cost(union) if routed else config_cost(moe, c))
        need = eco.breakeven_agreement(a.draft_accept, a.draft_block, dc, cost) if cost < 1 else None
        need20 = eco.breakeven_agreement(a.draft_accept, a.draft_block, dc, cost, margin=1.2) if cost < 1 else None
        rate, best_chunk = eco.best_three_tier(a.draft_accept, a.draft_block, dc, cost, min(w("agree"), 0.9999))
        st = [p["stream_agree"] for p in per if p["stream_agree"] is not None]
        rows[c["name"]] = dict(cost=cost, union=union, agree=w("agree"), run=w("run"), whole=w("whole"), kl=w("kl"), tokens=n,
                               stream_agree=sum(st) / len(st) if st else None, need_tie=need, need_plus20=need20,
                               modelled_chain_vs_baseline=rate / base, modelled_best_chunk=best_chunk,
                               per_set={s: res["sets"][s][c["name"]]["agree"] for s in res["sets"]})
    res["combined"] = rows
    res["meta"]["baseline_tokens_per_cost"] = base

    names = list(res["sets"])
    print(f"\n{L} layers x {G} experts; feed-forward = {moe.p_mlp / moe.p_token:.1%} of per-token weights")
    print(f"modelled baseline drafter + full: {base:.2f} tokens per full-pass of compute (drafter pass {dc:.3f}, accept {a.draft_accept})\n")
    f3 = lambda v: "   n/a" if v is None else f"{v:6.3f}"  # noqa: E731
    print(f"{'fast mode':36s} {'cost':>6s} {'stream':>6s} {'chain':>6s} " + " ".join(f"{s[:6]:>6s}" for s in names)
          + f" {'run':>6s} {'all16':>6s} {'tie at':>6s} {'+20%':>6s} {'model':>7s}")
    for c in cfgs:
        r = rows[c["name"]]
        print(f"{c['name']:36s} {r['cost']:6.3f} {f3(r['stream_agree'])} {r['agree']:6.3f} "
              + " ".join(f"{r['per_set'][s]:6.3f}" for s in names)
              + f" {r['run']:6.2f} {r['whole']:6.3f} {'never' if r['need_tie'] is None else f3(r['need_tie']):>6s} "
              f"{'never' if r['need_plus20'] is None else f3(r['need_plus20']):>6s} {r['modelled_chain_vs_baseline']:6.2f}x")
    print(
        "\ncost = share of a full pass's weights one fast pass reads (routed modes: the union over the chunk's tokens)."
        "\nstream = agreement when whole sequences run in fast mode; chain = agreement on a 16-token chunk over an exact prefix,"
        "\n         overall and per data set.  run = leading tokens of a chunk that match; all16 = chunks matched entirely."
        "\ntie at / +20% = agreement at which drafter + fast + full would tie / beat by 20% drafter + full at that cost (modelled)."
        "\nmodel = modelled speed of drafter + fast + full relative to drafter + full at the measured agreement."
    )
    if a.out:
        Path(a.out).parent.mkdir(exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        part.unlink(missing_ok=True)
        log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
