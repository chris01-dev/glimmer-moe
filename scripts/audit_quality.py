#!/usr/bin/env python
"""Quality audit for chain outputs that are not guaranteed to equal plain greedy decoding.

    python scripts/audit_quality.py --model models/glimmer15-nvfp4 --results results/chain_lazykv_125.json \
        [--baseline results/chain.json] --prompts data/chain_prompts.pt [--n-prompts 20] [--only lazy,drafter] \
        [--show 3] [--out results/audit_lazykv_125.json] [--dtype bfloat16]

The results file is the one scripts/run_chain.py writes.  For every prompt and every setup that stored its new
tokens, the full model scores prompt + output in ONE pass (no experts, no cache; row j predicts token j + 1), and
for every new token the audit takes:
  * its negative log-likelihood under the full model, given the tokens that were really emitted before it,
  * whether it is the full model's top token there (step-level top-1 agreement), and whether it is in the top 5,
and against the plain greedy output of the same prompt ("full model only", from --baseline when the results file
has none): the first position where the two differ and the share of positions that hold the same token.

One Markdown table (one row per setup) is printed, then for --show prompts the decoded texts one after the other.
Delta NLL is against the plain greedy outputs of the same prompts, scored in the same way; it can be slightly
negative (greedy decoding does not maximise the likelihood of the whole sequence).  A token counts as the top
token when no other token has a higher logit, so an exact tie is not a miss; how often such a tie went against
argmax is counted (top1_ties) and noted, it happens with bfloat16 only.  The plain greedy row is the check
of the audit itself: it must show agreement 1.0 (a note is printed when it does not).  An output that ends
earlier or later than plain greedy (an end token) is averaged over its own tokens; a note says where.

With --out everything is written to a JSON file, per prompt, and a later run scores only what is missing (a setup
whose stored tokens changed is scored again).  A finished audit prints again without loading the model.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.util import load_lm  # noqa: E402

PLAIN = "full model only"  # the setup name scripts/run_chain.py gives plain greedy decoding
MIN_TOP1, MAX_DNLL = 0.985, 0.05  # the near-lossless target: step-level agreement, and nats per token above plain greedy


# --------------------------------------------------------------------------- #
# Scoring (one full-model pass per output)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def score(model, prompt, new) -> dict:
    """One pass of the model over prompt + new tokens.  Per new token:

    nll   negative log-likelihood, given the prompt and the new tokens before it,
    rank  how many tokens have a higher logit there (0 = it is the model's top token, below 5 = in the top 5),
    top   the model's own top token at that step.
    """
    prompt, new = torch.as_tensor(prompt).view(-1).long(), torch.as_tensor(new).view(-1).long()
    P, n = prompt.numel(), new.numel()
    assert P >= 1 and n >= 1, "needs a prompt and at least one new token"
    dev = next(model.parameters()).device
    ids = torch.cat([prompt, new])[None].to(dev)
    lg = model(input_ids=ids).logits[0, P - 1 : P + n - 1].float()  # row j predicts token j + 1
    tgt = new.to(lg.device)[:, None]
    nll = -lg.log_softmax(-1).gather(1, tgt)[:, 0]
    if not bool(torch.isfinite(nll).all()):
        raise RuntimeError("the scoring pass gave logits that are not finite")
    rank = (lg > lg.gather(1, tgt)).sum(-1)
    res = dict(nll=nll.double().cpu().tolist(), rank=rank.cpu().tolist(), top=lg.argmax(-1).cpu().tolist())
    del lg, nll, rank
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # keep the allocator's cache out of (slow) shared GPU memory
    return res


def compare(new, plain) -> dict:
    """Against plain greedy: are the outputs equal, the first position where they differ (None when equal; the
    length of the shorter one when it is the start of the other), and the share of positions with the same token."""
    new, plain = list(new), list(plain)
    eq = [a == b for a, b in zip(new, plain)]
    lead = next((i for i, e in enumerate(eq) if not e), len(eq))
    same = new == plain
    return dict(identical=same, first_diff=None if same else lead, same_positions=sum(eq),
                same_share=sum(eq) / max(len(new), len(plain), 1))


def entry(sc: dict, new) -> dict:
    """The per-prompt numbers of one output, from its scoring pass."""
    new, nll, rank = list(new), sc["nll"], sc["rank"]
    n = len(new)
    worst = max(range(n), key=lambda i: nll[i])
    return dict(
        n=n, nll_sum=sum(nll), nll=sum(nll) / n,
        top1=sum(r == 0 for r in rank) / n, top5=sum(r < 5 for r in rank) / n,
        top1_hits=sum(r == 0 for r in rank), top5_hits=sum(r < 5 for r in rank),
        # top-1 hits that are an exact tie of the highest logit where argmax picks the other token (bfloat16 has such ties)
        top1_ties=sum(rank[i] == 0 and sc["top"][i] != new[i] for i in range(n)),
        max_nll=nll[worst], max_nll_pos=worst,
        # every step where the emitted token is not the full model's top token: position, emitted, full model's, rank, nll
        not_top1=[[i, new[i], sc["top"][i], rank[i], round(nll[i], 4)] for i in range(n) if rank[i] > 0],
        nll_tokens=[round(x, 4) for x in nll], tokens=new,
    )


# --------------------------------------------------------------------------- #
# Reading the results files
# --------------------------------------------------------------------------- #
def stored(run) -> list | None:
    """The new tokens a run stored, or None (older results files hold them for plain greedy only)."""
    t = run.get("tokens") if isinstance(run, dict) else None
    return [int(x) for x in t] if isinstance(t, (list, tuple)) and len(t) else None


def wanted(name: str, only) -> bool:
    return name == PLAIN or not only or any(s in name for s in only)


def setup_names(runs: dict, idx, only) -> list[str]:
    """Setup names in the order they first show up, plain greedy first."""
    names = [PLAIN]
    for pi in idx:
        names += [n for n in runs.get(str(pi), {}) if n not in names]
    return [n for n in names if wanted(n, only)]


# --------------------------------------------------------------------------- #
# Aggregation and the table
# --------------------------------------------------------------------------- #
def aggregate(runs: dict, names) -> dict:
    """Per setup, over the prompts it was scored on (plain greedy is scored on every audited prompt)."""
    out = {}
    for name in names:
        rs = [r for r in runs.values() if name in r and PLAIN in r]
        if not rs:
            continue
        mine, plain = [r[name] for r in rs], [r[PLAIN] for r in rs]
        n = sum(e["n"] for e in mine)
        nll = sum(e["nll_sum"] for e in mine) / n
        nll_plain = sum(e["nll_sum"] for e in plain) / sum(e["n"] for e in plain)
        diffs = [e["first_diff"] for e in mine if e["first_diff"] is not None]
        longest = sum(max(e["n"], p["n"]) for e, p in zip(mine, plain))
        top1 = sum(e["top1_hits"] for e in mine) / n
        cost = [(e.get("cost_units"), e.get("speedup_mem")) for e in mine]  # tokens generated = speed-up x cost
        speed = sum(c * s for c, s in cost) / sum(c for c, _ in cost) if all(c and s for c, s in cost) else None
        out[name] = dict(
            prompts=len(rs), tokens=n, nll=nll, nll_plain=nll_plain, d_nll=nll - nll_plain,
            worst_prompt_d_nll=max(e["nll"] - p["nll"] for e, p in zip(mine, plain)),
            top1=top1, top5=sum(e["top5_hits"] for e in mine) / n, min_prompt_top1=min(e["top1"] for e in mine),
            top1_ties=sum(e.get("top1_ties", 0) for e in mine),  # of the top-1 hits: exact ties that argmax decides the other way
            tokens_plain=sum(e["n"] for e in plain), other_length=sum(e["n"] != p["n"] for e, p in zip(mine, plain)),
            identical=sum(e["identical"] for e in mine),
            first_diff_mean=sum(diffs) / len(diffs) if diffs else None,
            same_share=sum(e["same_positions"] for e in mine) / max(longest, 1),
            within_target=bool(top1 >= MIN_TOP1 and nll - nll_plain <= MAX_DNLL),
            speedup_mem=speed,  # cost-model speed-up against plain decoding, as the results file counted it
        )
    return out


def table(setups: dict) -> str:
    """The Markdown table, one row per setup."""
    rows = ["| Setup | Prompts | New tokens | NLL per token (full model) | Delta NLL against plain greedy | Step-level top-1 agreement "
            "| In the top 5 | Lowest top-1 of a prompt | Identical to plain greedy | Mean first difference (prompts that differ) "
            f"| Positions equal to plain greedy | Target (top-1 >= {MIN_TOP1:g}, Delta NLL <= {MAX_DNLL:g}) "
            "| Cost-model speed-up (results file) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in setups.items():
        fd = "n/a" if s["first_diff_mean"] is None else f"{s['first_diff_mean']:.1f}"
        sp = "n/a" if s.get("speedup_mem") is None else f"{s['speedup_mem']:.2f}x"
        rows.append(f"| {name}{' (plain greedy)' if name == PLAIN else ''} | {s['prompts']} | {s['tokens']} | {s['nll']:.4f} | {s['d_nll']:+.4f} "
                    f"| {s['top1']:.4f} | {s['top5']:.4f} | {s['min_prompt_top1']:.4f} | {s['identical']}/{s['prompts']} | {fd} "
                    f"| {s['same_share']:.4f} | {'yes' if s['within_target'] else 'no'} | {sp} |")
    return "\n".join(rows)


# --------------------------------------------------------------------------- #
# The audit
# --------------------------------------------------------------------------- #
def write_json(path, obj):
    """Write through a temporary file, so that a run stopped in the middle leaves the old file whole."""
    Path(path).parent.mkdir(exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def audit(load, results: dict, prompts, baseline: dict | None = None, n_prompts: int = 20, only=None, out=None,
          meta: dict | None = None, log=print) -> dict:
    """Score every stored output of ``results`` (and plain greedy) and aggregate per setup.

    ``load()`` returns the model; it is called once, and only when something has to be scored.  ``results`` and
    ``baseline`` are the loaded JSON files of scripts/run_chain.py, ``prompts`` the list of prompt token tensors.
    ``out``: JSON path, written after every prompt and read back to resume.
    """
    meta = dict(meta or {})
    res = {"meta": meta, "setups": {}, "table": "", "skipped": {}, "notes": [], "runs": {}}
    if out and Path(out).exists():
        old = json.loads(Path(out).read_text())
        same = all(old.get("meta", {}).get(k) == meta.get(k) for k in ("model", "dtype"))
        if same:
            res["runs"] = old.get("runs", {})
        else:
            log(f"{out} was written for another model or precision: starting again")
    runs, base = results.get("runs", {}), (baseline or {}).get("runs", {})
    idx = [pi for pi in range(min(n_prompts, len(prompts))) if str(pi) in runs]
    names = setup_names(runs, idx, only)
    model, done, notes = None, {}, []

    def save():
        res["runs"] = {k: res["runs"][k] for k in sorted(res["runs"], key=int)}
        res["setups"] = aggregate(done, names)
        res["table"] = table(res["setups"])
        if out:
            write_json(out, res)

    for pi in idx:
        key, run = str(pi), runs[str(pi)]
        plain = stored(run.get(PLAIN))
        other = stored(base.get(key, {}).get(PLAIN))
        if plain is not None and other is not None and plain != other:
            notes.append(f"prompt {pi}: plain greedy differs between the results file and the baseline file (the results file's is used)")
        plain = plain if plain is not None else other
        if plain is None:
            notes.append(f"prompt {pi}: no plain greedy output ('{PLAIN}') in the results file or the baseline: skipped")
            continue
        todo = {PLAIN: plain}
        for name in names[1:]:
            if name not in run:
                continue
            toks = stored(run[name])
            if toks is None:
                res["skipped"].setdefault(name, []).append(pi)
            else:
                todo[name] = toks
        old, cur = res["runs"].get(key, {}), {}
        sig = [int(prompts[pi].numel()), int(prompts[pi].sum())]  # to notice another prompt under the same number
        for name, toks in todo.items():
            e = old.get(name)
            if e is None or e.get("tokens") != toks or e.get("prompt_sig") != sig:  # not scored yet, or the run changed since
                if model is None:
                    model = load()
                e = dict(entry(score(model, prompts[pi], toks), toks), prompt_sig=sig)
            e = dict(e, **compare(toks, plain))
            src = run.get(name) or base.get(key, {}).get(name) or {}  # plain greedy may come from the baseline file
            e["cost_units"], e["speedup_mem"] = src.get("cost_units"), src.get("speedup_mem")
            if name != PLAIN and run[name].get("identical") is not None and bool(run[name]["identical"]) != e["identical"]:
                notes.append(f"prompt {pi}, {name}: the results file says identical={run[name]['identical']}, the stored tokens say {e['identical']}")
            cur[name] = e
            fd = "none" if e["first_diff"] is None else str(e["first_diff"])
            log(f"prompt {pi:2d} {name:{max(46, *map(len, names))}s} n={e['n']:3d} nll={e['nll']:.4f} "
                f"({e['nll'] - cur[PLAIN]['nll']:+.4f}) top1={e['top1']:.4f} top5={e['top5']:.4f} first diff={fd}")
        res["runs"][key] = done[key] = dict(cur)
        save()
    for name, where in res["skipped"].items():
        notes.append(f"{name}: no stored tokens on {len(where)} prompt{'s' if len(where) != 1 else ''}, skipped there")
    off = sum(len(r[PLAIN]["not_top1"]) for r in done.values())
    if off:  # the scoring pass is one pass over the whole sequence, decoding fed it piece by piece on a cache
        notes.append(f"plain greedy is not the full model's top token at {off} of {sum(r[PLAIN]['n'] for r in done.values())} steps of the "
                     "scoring pass (near ties, or these outputs are not this model's): read the agreement numbers against that")
    for name, s in aggregate(done, names).items():
        if s["other_length"]:  # an end token came earlier or later: the means are over different numbers of tokens
            notes.append(f"{name}: the output has another length than plain greedy on {s['other_length']} of {s['prompts']} prompts "
                         f"({s['tokens']} against {s['tokens_plain']} new tokens in all); NLL per token and agreement are over each "
                         "output's own tokens")
        if s["top1_ties"]:
            notes.append(f"{name}: {s['top1_ties']} of the steps counted as top-1 are exact ties of the highest logit that argmax "
                         "decides for the other token")
    res["notes"] = notes
    res["runs"] = dict(done)  # only what this run covers (an older file may hold prompts or setups that are gone)
    save()
    return res


# --------------------------------------------------------------------------- #
# Printing
# --------------------------------------------------------------------------- #
def decode(tok, ids) -> str:
    """Text with the special tokens left in; token ids when there is no tokenizer."""
    ids = [int(x) for x in ids]
    if tok is None:
        return " ".join(map(str, ids))
    return tok.decode(ids, skip_special_tokens=False)


def show(res: dict, prompts, tok, n: int, log=print) -> dict:
    """Print, for the first ``n`` audited prompts, the plain greedy text and then every audited setup's text.
    Returns the texts (prompt index -> label -> text)."""
    texts = {}
    for key in list(res["runs"])[: max(n, 0)]:
        run, t = res["runs"][key], {}
        plain = run[PLAIN]
        log(f"\n{'=' * 100}\nPROMPT {key}  ({len(prompts[int(key)])} tokens)\n{'=' * 100}")
        t["prompt"] = decode(tok, prompts[int(key)])
        log(t["prompt"])
        for name, e in run.items():
            if name == PLAIN:
                head = f"PLAIN GREEDY ({name}): {e['n']} tokens, NLL {e['nll']:.4f}, top-1 {e['top1']:.4f}"
            else:
                where = "identical to plain greedy" if e["identical"] else f"differs from plain greedy from new token {e['first_diff']}"
                head = (f"SETUP {name}: {e['n']} tokens, NLL {e['nll']:.4f} ({e['nll'] - plain['nll']:+.4f}), top-1 {e['top1']:.4f}, "
                        f"top-5 {e['top5']:.4f}, {where}")
            log(f"\n{'-' * 100}\n[prompt {key}] {head}\n{'-' * 100}")
            t[name] = decode(tok, e["tokens"])
            log(t[name])
            if name != PLAIN and not e["identical"]:
                k = e["first_diff"]
                ends = "(the output ends here)"
                log(f"\n    first difference, new token {k} and the 11 after it:\n"
                    f"      plain greedy: {repr(decode(tok, plain['tokens'][k : k + 12])) if k < plain['n'] else ends}\n"
                    f"      this setup:   {repr(decode(tok, e['tokens'][k : k + 12])) if k < e['n'] else ends}")
            for i, emitted, top, rank, nll in e["not_top1"][:8]:
                log(f"    new token {i}: emitted {decode(tok, [emitted])!r}, the full model's top token is {decode(tok, [top])!r} "
                    f"(emitted token is its number {rank + 1}, nll {nll:.2f})")
            if len(e["not_top1"]) > 8:
                log(f"    ... and {len(e['not_top1']) - 8} more where the emitted token is not the full model's top token")
        texts[key] = t
    return texts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--results", required=True, help="results JSON of scripts/run_chain.py with stored tokens")
    ap.add_argument("--baseline", default=None, help="results JSON that holds the plain greedy outputs ('full model only'), "
                                                     "used where --results has none")
    ap.add_argument("--prompts", required=True, help="chain_prompts.pt from scripts/make_data.py (the prompts of the run)")
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--only", default=None, help="comma-separated substrings; audit only setups whose name contains one")
    ap.add_argument("--show", type=int, default=3, help="print the decoded texts of this many prompts")
    ap.add_argument("--out", default=None, help="JSON file with everything, per prompt (also used to resume)")
    ap.add_argument("--dtype", default="auto", help="activation precision for 4-bit checkpoints: auto (float32) or bfloat16")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # decoded text holds characters a Windows console code page lacks
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    results = json.loads(Path(a.results).read_text())
    baseline = json.loads(Path(a.baseline).read_text()) if a.baseline else None
    prompts = torch.load(a.prompts)[: a.n_prompts]
    loaded = {}

    def load():
        loaded["model"], loaded["tok"] = load_lm(a.model, a.dtype, a.device)
        return loaded["model"]

    meta = dict(model=Path(a.model).name, dtype=a.dtype, results=str(a.results), baseline=a.baseline, prompts=str(a.prompts),
                n_prompts=a.n_prompts, only=a.only, plain=PLAIN, target=dict(min_top1=MIN_TOP1, max_d_nll=MAX_DNLL),
                results_meta=results.get("meta"))
    res = audit(load, results, prompts, baseline, a.n_prompts, a.only.split(",") if a.only else None, a.out, meta, log)
    if not res["setups"]:
        log("nothing to audit: no prompt has both a plain greedy output and a setup with stored tokens")
    else:
        n = next(iter(res["setups"].values()))["prompts"]
        log(f"\n{n} prompts, every output scored by the full model in one pass ({meta['model']})\n")
        log(res["table"])
    for note in res["notes"]:
        log("note:", note)
    if a.show > 0 and res["runs"]:
        if "tok" not in loaded:  # everything was already scored: only the tokenizer is needed
            from transformers import AutoTokenizer

            loaded["tok"] = AutoTokenizer.from_pretrained(a.model)
        res["texts"] = show(res, prompts, loaded["tok"], a.show, log)
        if a.out:
            write_json(a.out, res)
    return res


if __name__ == "__main__":
    main()
