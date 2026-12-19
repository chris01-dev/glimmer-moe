#!/usr/bin/env python
"""Print the result JSON files as Markdown tables (so the numbers in the README are copied, not retyped).

    python scripts/tables.py agreement results/ceilings.json
    python scripts/tables.py chain results/chain.json
"""
import json
import sys


def agreement(path):
    r = json.load(open(path))
    sets = list(r["sets"])
    print(f"| Fast mode | Cost of a 16-token pass | Agreement, chain setting | " + " | ".join(sets) + " | Leading tokens matched (of 16) | Whole chunk matched | Whole-stream agreement | Needed to tie | Needed for +20% | Modelled chain vs drafter + full |")
    print("|---|---|---|" + "---|" * len(sets) + "---|---|---|---|---|---|")
    f = lambda v, d=3: "n/a" if v is None else f"{v:.{d}f}"  # noqa: E731
    for name, c in r["combined"].items():
        need = "never" if c["need_tie"] is None and c["cost"] < 1 else f(c["need_tie"])
        need20 = "never" if c["need_plus20"] is None and c["cost"] < 1 else f(c["need_plus20"])
        print(f"| {name} | {c['cost']:.2f} | {c['agree']:.3f} | " + " | ".join(f"{c['per_set'][s]:.3f}" for s in sets)
              + f" | {c['run']:.1f} | {c['whole']:.3f} | {f(c['stream_agree'])} | {need} | {need20} | {c['modelled_chain_vs_baseline']:.2f}x |")
    m = r["meta"]
    n = next(iter(r["combined"].values()))["tokens"]
    print(f"\n{n:,} held-out tokens in the chain setting ({', '.join(f'{s} {next(iter(r['sets'][s].values()))['tokens']:,}' for s in sets)}). "
          f"Modelled baseline: drafter + full at {m['baseline_tokens_per_cost']:.2f} tokens per full pass of compute "
          f"(drafter pass {m['draft_cost']:.3f}, draft acceptance {m['draft_accept']}).")


def brief(path):
    """The columns that matter for the verdict."""
    r = json.load(open(path))
    sets = list(r["sets"])
    print("| Fast mode | Cost of one fast pass (share of a full pass) | Agreement with the full model | " + " | ".join(sets) + " | Leading tokens matched, of 16 | Agreement needed to tie | ...to be 20% faster |")
    print("|---|---|---|" + "---|" * len(sets) + "---|---|---|")
    f = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    for name, c in r["combined"].items():
        full = c["cost"] >= 1
        need = "-" if full else ("never" if c["need_tie"] is None else f(c["need_tie"]))
        need20 = "-" if full else ("never" if c["need_plus20"] is None else f(c["need_plus20"]))
        print(f"| {name} | {c['cost']:.2f} | **{c['agree']:.3f}** | " + " | ".join(f"{c['per_set'][s]:.3f}" for s in sets) + f" | {c['run']:.1f} | {need} | {need20} |")


def chain(path):
    """One row per setup, over the prompts that setup was run on; speed-ups are against plain on the same prompts."""
    r = json.load(open(path))
    allruns = list(r["runs"].values())
    names = []
    for x in allruns:
        names += [n for n in x if n not in names]
    gen = lambda x: x["tokens_per_full_pass"] * x["full_passes"]  # noqa: E731
    print("| Setup | Prompts | Output identical to plain greedy | Tokens approved per full pass | Passes full / fast / draft | Guesses accepted by full | Drafts accepted by fast | Cost-model speed-up | Tokens/s here | Wall-clock speed-up here |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        runs = [x for x in allruns if n in x and "full model only" in x]
        base = sum(gen(x["full model only"]) for x in runs) / sum(x["full model only"]["seconds"] for x in runs)
        t = sum(gen(x[n]) for x in runs)
        full, fast, draft = (sum(x[n][k] for x in runs) for k in ("full_passes", "fast_passes", "draft_passes"))
        cost, secs = sum(x[n]["cost_units"] for x in runs), sum(x[n]["seconds"] for x in runs)
        acc = lambda k: (lambda v: "n/a" if not v else f"{sum(v) / len(v):.3f}")([x[n][k] for x in runs if x[n].get(k) is not None])  # noqa: E731
        print(f"| {n} | {len(runs)} | {sum(x[n]['identical'] for x in runs)}/{len(runs)} | {t / full:.2f} | {full} / {fast} / {draft} | {acc('full_accept')} | {acc('fast_accept')} "
              f"| {t / cost:.2f}x | {t / secs:.2f} | {t / secs / base:.2f}x |")
    print(f"\n{r['meta']['max_new_tokens']} new tokens per prompt, greedy.")


if __name__ == "__main__":
    {"agreement": agreement, "brief": brief, "chain": chain}[sys.argv[1]](sys.argv[2])
