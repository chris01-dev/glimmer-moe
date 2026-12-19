#!/usr/bin/env python
"""Step 3 - generate with the chain and compare against plain greedy decoding.

    python scripts/run_chain.py --model models/glimmer15-nvfp4 --experts glimmer15.experts.safetensors \
        --drafter models/glimmer15-nvfp4-assistant --prompts data/chain_prompts.pt --n-prompts 20 --out results/chain.json
    python scripts/run_chain.py --model gpt2-medium --experts gpt2m.experts.safetensors --drafter distilgpt2 --prompt "..."

For every prompt each setup generates the same number of tokens greedily; the table reports whether the
output equals plain decoding, tokens approved per full pass, the cost-model speed-up (each pass costs the
share of weights it reads) and wall-clock speed inside this harness.  With --out the run is resumable.

Chain policy (setups with a fast tier only; every non-default value shows in the setup name):
    --pad  --trust 0.3  --max-rounds 1  --skip-conf 0.9
or several policies with one model load, e.g. --policies "none;pad;pad,max_rounds=1;pad,trust=0.3,max_rounds=1".
With --max-rounds 1 the chunk length has no effect (a cycle is one round), so --chunk then only changes the name.

Lazy-KV policy (not lossless: agreed tokens are emitted without a full pass; see glimmer_moe/cascade.py):
    --lazy-policies "keep=0.125,agree=0.3,min=2,max=32,hard=0.5;keep=0.25,agree=0.5,prob=0.9,override=0.9,min=2,max=32"
    --lazy-policies "source=draft,conf=0.9,max=15"          (the ablation without fast mode; rest=1 lets its
                                                             full pass also check the rest of the draft)
Each setting is one more setup, e.g. "drafter + lazy 12.5% agree 0.3 min 2 max 32 hard 0.5 + full"; --only selects
them like any other setup.  For these the table also shows how much of the output equals plain decoding.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.cascade import Chain  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.util import load_drafter, load_lm  # noqa: E402


POLICY = dict(pad=False, trust=0.0, max_rounds=0, skip_conf=0.0)  # the Chain's policy switches and their defaults


def parse_policies(text):
    """'none;pad;pad,max_rounds=1,trust=0.3' -> list of dicts with the non-default switches of each policy."""
    out = []
    for item in text.split(";"):
        pol = {}
        for part in filter(None, (s.strip() for s in item.split(","))):
            key, _, val = part.partition("=")
            key = key.strip().replace("-", "_")
            if key == "none":
                continue
            if key not in POLICY:
                raise SystemExit(f"unknown policy switch {key!r} (known: {', '.join(POLICY)})")
            if val.strip() == "" and key != "pad":
                raise SystemExit(f"policy switch {key!r} needs a value, e.g. {key}=1")
            pol[key] = True if key == "pad" and val.strip() == "" else type(POLICY[key])(float(val))
        out.append(check_policy({k: v for k, v in pol.items() if v}))
    return out


def check_policy(pol):
    """Stop on values the Chain would refuse (before the model is loaded, not in the middle of a long run)."""
    if not 0.0 <= pol.get("trust", 0.0) <= 1.0:
        raise SystemExit(f"trust must be between 0 and 1, got {pol['trust']}")
    if pol.get("max_rounds", 0) < 0 or pol.get("skip_conf", 0.0) < 0:
        raise SystemExit("max_rounds and skip_conf cannot be negative")
    return pol


def policy_suffix(pol):
    """Non-default policy switches as they show in a setup name."""
    return ((", pad" if pol.get("pad") else "") + (f", trust {pol['trust']:g}" if pol.get("trust") else "")
            + (f", max rounds {pol['max_rounds']}" if pol.get("max_rounds") else "")
            + (f", skip {pol['skip_conf']:g}" if pol.get("skip_conf") else ""))


# --lazy-policies: switch -> (key of the Chain's lazy policy, type, lowest value, highest value)
LAZY_SWITCHES = dict(keep=("keep", float, 0.0, 1.0), agree=("tau_agree", float, 0.0, 1.0), prob=("tau_prob", float, 0.0, 1.0),
                     override=("tau_override", float, 0.0, 1.0), min=("min_lazy", int, 1, 4096), max=("max_lazy", int, 1, 4096),
                     hard=("tau_hard", float, 0.0, 1.0), conf=("tau_conf", float, 0.0, 1.0), final=("final_check", int, 0, 1),
                     rest=("check_rest", int, 0, 1))
LAZY_DRAFT_ONLY = ("conf", "max", "final", "rest")  # the switches the ablation without fast mode takes


def parse_lazy(text):
    """'keep=0.125,agree=0.3,min=2,max=32,hard=0.5;source=draft,conf=0.9,max=15' -> list of checked settings.

    A setting holds ``keep`` (share of experts) and the keys of the Chain's lazy policy, defaults filled in for
    the ones that show in the setup name.  Stops on unknown switches and values out of range.
    """
    out, names = [], set()
    for item in filter(None, (s.strip() for s in text.split(";"))):
        raw = {}
        for part in filter(None, (s.strip() for s in item.split(","))):
            key, _, val = part.partition("=")
            key, val = key.strip().replace("-", "_"), val.strip()
            if key != "source" and key not in LAZY_SWITCHES:
                raise SystemExit(f"unknown lazy switch {key!r} (known: source, {', '.join(LAZY_SWITCHES)})")
            if val == "":
                raise SystemExit(f"lazy switch {key!r} needs a value, e.g. {key}=1")
            if key in raw:
                raise SystemExit(f"lazy switch {key!r} is given twice in {item!r}")
            raw[key] = val
        pol = check_lazy(raw, item)
        if lazy_name(pol) in names:
            raise SystemExit(f"the lazy setting {item!r} is given twice")
        names.add(lazy_name(pol))
        out.append(pol)
    return out


def check_lazy(raw, item=""):
    """One --lazy-policies setting as text values -> dict for the Chain (plus ``keep``), range-checked."""
    source = raw.get("source", "fast")
    if source not in ("fast", "draft"):
        raise SystemExit(f"lazy source must be fast or draft, got {source!r}")
    pol = dict(source=source)
    for key, val in raw.items():
        if key == "source":
            continue
        if source == "draft" and key not in LAZY_DRAFT_ONLY:
            raise SystemExit(f"source=draft takes only {', '.join(LAZY_DRAFT_ONLY)}; got {key!r} in {item!r}")
        if source == "fast" and key in ("conf", "rest"):
            raise SystemExit(f"{key} belongs to source=draft; got it in {item!r}")
        name, kind, lo, hi = LAZY_SWITCHES[key]
        try:
            num = float(val)
        except ValueError:
            raise SystemExit(f"lazy switch {key}={val!r} is not a number") from None
        if kind is int and num != int(num):
            raise SystemExit(f"lazy switch {key} must be a whole number, got {val}")
        if not lo <= num <= hi:
            raise SystemExit(f"lazy switch {key} must be between {lo} and {hi}, got {val}")
        pol[name] = kind(num)
    if source == "draft":
        pol.setdefault("tau_conf", 0.9)
        pol.setdefault("max_lazy", 15)
    else:
        if not pol.get("keep"):
            raise SystemExit(f"a lazy setting needs keep (share of experts in fast mode, above 0), e.g. keep=0.125; got {item!r}")
        pol.setdefault("tau_agree", 0.3)
        pol.setdefault("min_lazy", 2)
        pol.setdefault("max_lazy", 32)
    pol["final_check"] = bool(pol.get("final_check", 0))
    if not pol["final_check"]:
        del pol["final_check"]
    pol["check_rest"] = bool(pol.get("check_rest", 0))
    if not pol["check_rest"]:
        del pol["check_rest"]
    return pol


def lazy_name(pol, addon=False):
    """Setup name of a lazy setting; every switch that is set shows in it."""
    final = " final check" if pol.get("final_check") else ""
    if pol["source"] == "draft":
        rest = " rest checked" if pol.get("check_rest") else ""
        return f"drafter-only lazy conf {pol['tau_conf']:g} max {pol['max_lazy']}{rest}{final} + full"
    return (f"drafter + lazy {pol['keep'] * 100:g}% agree {pol['tau_agree']:g}"
            + (f" prob {pol['tau_prob']:g}" if pol.get("tau_prob") is not None else "")
            + (f" override {pol['tau_override']:g}" if pol.get("tau_override") is not None else "")
            + f" min {pol['min_lazy']} max {pol['max_lazy']}"
            + (f" hard {pol['tau_hard']:g}" if pol.get("tau_hard") else "")
            + final + (", add-on" if addon else "") + " + full")


def lazy_setups(moe, pols, gamma, addon=False):
    """name -> Chain kwargs for the lazy settings (fast mode makes one expert choice per pass)."""
    S = {}
    for pol in pols:
        lazy = {k: v for k, v in pol.items() if k != "keep"}
        if pol["source"] == "fast":
            lazy["fast"] = dict(keep=moe.schedule(pol["keep"]), scope="pass")
        S[lazy_name(pol, addon)] = dict(drafter=True, gamma=gamma, lazy=lazy)
    return S


def setups_for(moe, fracs, chunk, gamma, margin, drafter, variants, suffix="", policy=None):
    """name -> Chain kwargs. variants: 'base' (per-token routing, no early handover), 'stop', 'pass', 'stop+pass'.

    ``policy`` (pad, trust, max_rounds, skip_conf) goes to every setup with a fast tier; put it in ``suffix`` too.
    """
    policy = policy or {}
    S = {"full model only": {}}
    if drafter:
        S["drafter + full"] = dict(drafter=True, gamma=gamma)
    for f in fracs:
        for v in variants:
            fast = dict(keep=moe.schedule(f), scope="pass" if "pass" in v else "token")
            sm = margin if "stop" in v else 0.0
            tag = f"{f:.0%}" + ("" if v == "base" else " " + v.replace("stop", "early handover").replace("pass", "per-pass").replace("+", " + ")) + suffix
            if v in ("base", "stop+pass"):
                S[f"fast {tag} + full"] = dict(fast=fast, chunk=min(chunk, 8), stop_margin=sm, **policy)
            if drafter:
                S[f"drafter + fast {tag} + full"] = dict(drafter=True, fast=fast, gamma=gamma, chunk=chunk, stop_margin=sm, **policy)
    return S


def run_record(led, new, ref):
    """What is stored for one run: the ledger's summary, the comparison with plain greedy output (``ref``) and
    the new tokens.  ``match`` is the share of positions where the output equals plain greedy output."""
    n = min(len(new), len(ref))
    same = int((new[:n] == ref[:n]).long().cumprod(0).sum())
    match = int((new[:n] == ref[:n]).sum()) / max(len(new), len(ref), 1)
    return dict(led.summary(), identical=bool(torch.equal(new, ref)), first_diff=None if torch.equal(new, ref) else same,
                match=match, tokens=new.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--drafter", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--prompts", default=None, help="chain_prompts.pt from scripts/make_data.py (token tensors, already chat-templated)")
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--chat", action="store_true", help="wrap --prompt with the tokenizer's chat template")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--keep", default="0.5,0.25", help="shares of experts fast mode runs")
    ap.add_argument("--variants", default="base,stop,pass,stop+pass",
                    help="fast-tier variants: base, stop (early handover), pass (one expert choice per pass), stop+pass")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--gamma", type=int, default=8)
    ap.add_argument("--stop-margin", type=float, default=0.3)
    ap.add_argument("--pad", action="store_true", help="pad the chunk for the full model with unchecked guesses")
    ap.add_argument("--trust", type=float, default=0.0,
                    help="fast mode overrides a drafted token only when p_fast(draft) < trust * p_fast(top); 0 = always")
    ap.add_argument("--max-rounds", type=int, default=0, help="at most this many drafter + fast rounds per full pass; 0 = no limit")
    ap.add_argument("--skip-conf", type=float, default=0.0,
                    help="no fast pass in a cycle where the drafter's mean confidence over its first 4 slots is at least this; 0 = off")
    ap.add_argument("--policies", default=None,
                    help="several policies in one run instead of the four flags above: ';' between policies, ',' between "
                         "switches, e.g. \"none;pad;pad,max_rounds=1,trust=0.3,skip_conf=0.9\"")
    ap.add_argument("--lazy-policies", default=None,
                    help="lazy-KV settings (not lossless), each one more setup: ';' between settings, ',' between switches "
                         "(keep, agree, prob, override, min, max, hard, final; or source=draft with conf, max), e.g. "
                         "\"keep=0.125,agree=0.3,min=2,max=32,hard=0.5;source=draft,conf=0.9,max=15\"")
    ap.add_argument("--only", default=None, help="comma-separated substrings; run only setups whose name contains one")
    ap.add_argument("--layout", default="original", choices=["original", "grouped"],
                    help="grouped physically reorders the weights in memory: faster fast mode, full mode equal up to float rounding")
    ap.add_argument("--addon", default=None, help="trained fast-mode add-on from scripts/train_addon.py")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="JSON file with per-prompt results (also used to resume)")
    a = ap.parse_args()
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    flags = dict(pad=a.pad, trust=a.trust, max_rounds=a.max_rounds, skip_conf=a.skip_conf)
    if a.policies and any(flags.values()):
        raise SystemExit("--policies replaces --pad / --trust / --max-rounds / --skip-conf: give one or the other")
    policies = parse_policies(a.policies) if a.policies else [check_policy({k: v for k, v in flags.items() if v})]
    lazies = parse_lazy(a.lazy_policies) if a.lazy_policies else []
    if lazies and not a.drafter:
        raise SystemExit("--lazy-policies needs --drafter")
    model, tok = load_lm(a.model, a.dtype, a.device)
    if a.prompts:
        prompts = torch.load(a.prompts)[: a.n_prompts]
    else:
        text = a.prompt if a.prompt is not None else Path(a.prompt_file).read_text()
        if a.chat:
            enc = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
            prompts = [enc["input_ids"][0]]
        else:
            prompts = [torch.tensor(tok(text)["input_ids"])]
    moe = MoE(model).load(a.experts, layout=a.layout)
    if a.addon:
        from glimmer_moe import addon

        addon.load(moe, a.addon)
    drafter = load_drafter(a.drafter, model, moe.p_token) if a.drafter else None
    suffix = ("" if a.chunk == 16 else f", chunk {a.chunk}") + (", add-on" if a.addon else "")  # non-default settings show in the name
    setups = {}
    for pol in policies:  # the setups without a fast tier have the same name under every policy
        setups.update(setups_for(moe, [float(x) for x in a.keep.split(",")], a.chunk, a.gamma, a.stop_margin, drafter is not None,
                                 a.variants.split(","), suffix + policy_suffix(pol), pol))
    setups.update(lazy_setups(moe, lazies, a.gamma, bool(a.addon)))
    if a.only:
        keys = a.only.split(",")
        setups = {k: v for k, v in setups.items() if k == "full model only" or any(s in k for s in keys)}
    eos = tok.eos_token_id
    eos = eos if isinstance(eos, int) or eos is None else eos[0]

    res = {"meta": dict(model=Path(a.model).name, max_new_tokens=a.max_new_tokens, stop_margin=a.stop_margin, chunk=a.chunk, policies=policies,
                        drafter=Path(a.drafter).name if a.drafter else None,
                        drafter_pass_cost=getattr(drafter, "pass_cost", None), fast_cost={f: moe.cost(float(f)) for f in a.keep.split(",")},
                        lazy_policies=lazies, lazy_fast_cost={f"{p['keep']:g}": moe.cost(p["keep"]) for p in lazies if "keep" in p}),
           "runs": {}}
    if a.out and Path(a.out).exists():
        res["runs"] = json.loads(Path(a.out).read_text())["runs"]
    for pi, prompt in enumerate(prompts):
        runs = res["runs"].setdefault(str(pi), {})
        ref = torch.tensor(runs["full model only"]["tokens"]) if "full model only" in runs else None
        for name, kw in setups.items():
            if name in runs:
                continue
            kw = dict(kw)
            if kw.pop("drafter", False):
                if hasattr(drafter, "reset"):
                    drafter.reset()
                kw["drafter"] = drafter if hasattr(drafter, "reset") else load_drafter(a.drafter, model, moe.p_token)
            out, led = Chain(model, moe, eos_token_id=eos, **kw).generate(prompt, a.max_new_tokens)
            new = out[prompt.numel():]
            if ref is None:
                ref = new
            runs[name] = run_record(led, new, ref)
            s, match = runs[name], runs[name]["match"]
            log(f"prompt {pi:2d} {name:{max(46, *map(len, setups))}s} same={str(s['identical']):5s} tok/full={s['tokens_per_full_pass']:5.2f} "
                f"passes {s['full_passes']:3d}/{s['fast_passes']:3d}/{s['draft_passes']:3d} model x{s['speedup_mem']:.2f} {s['tok_per_s']:.2f} tok/s"
                + (f" match={match:.3f} lazy {s['lazy_tokens']} (right {s['lazy_ok']}/{s['lazy_checked']}) scrubs {s['kv_scrubs']}" if "lazy" in kw else ""))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if a.out:
                Path(a.out).parent.mkdir(exist_ok=True)
                Path(a.out).write_text(json.dumps(res))
    summarize(res, list(setups))
    if len(prompts) == 1:
        print("\n" + tok.decode(torch.tensor(res["runs"]["0"]["full model only"]["tokens"]), skip_special_tokens=True))


def summarize(res, names):
    runs = [r for r in res["runs"].values() if all(n in r for n in names)]
    if not runs:
        return
    w = max(46, *map(len, names))
    print(f"\n{len(runs)} prompts x {res['meta']['max_new_tokens']} tokens, greedy")
    print(f"{'setup':{w}s} {'same as':>8s} {'tokens/':>8s} {'fast/':>6s} {'accept':>7s} {'accept':>7s} {'speed-up':>9s} {'tok/s':>7s} {'speed-up':>9s}")
    print(f"{'':{w}s} {'plain':>8s} {'full':>8s} {'full':>6s} {'by full':>7s} {'by fast':>7s} {'modelled':>9s} {'here':>7s} {'here':>9s}")
    base_t = sum(r["full model only"]["tokens_generated"] if "tokens_generated" in r["full model only"] else len(r["full model only"]["tokens"]) - 1 for r in runs) / sum(r["full model only"]["seconds"] for r in runs)
    for n in names:
        # a stored token list gives the count directly (a lazy run can end without any full pass); older rows have none
        tok_n = sum(r[n]["tokens_generated"] if "tokens_generated" in r[n] else len(r[n]["tokens"]) - 1 if isinstance(r[n].get("tokens"), list)
                    else r[n]["tokens_per_full_pass"] * r[n]["full_passes"] for r in runs)
        full = sum(r[n]["full_passes"] for r in runs)
        cost = sum(r[n]["cost_units"] for r in runs)
        secs = sum(r[n]["seconds"] for r in runs)
        acc = lambda key: (lambda v: "    n/a" if not v else f"{sum(v) / len(v):7.3f}")([r[n][key] for r in runs if r[n][key] is not None])  # noqa: E731
        fast = sum(r[n]["fast_passes"] for r in runs)  # fast (and drafter) rounds spent per full pass
        print(f"{n:{w}s} {sum(r[n]['identical'] for r in runs):>5d}/{len(runs):<2d} {tok_n / max(full, 1):8.2f} {fast / max(full, 1):6.2f} {acc('full_accept')} {acc('fast_accept')} "
              f"{tok_n / cost:8.2f}x {tok_n / secs:7.2f} {tok_n / secs / base_t:8.2f}x")
    summarize_lazy(res, runs, [n for n in names if " lazy " in n], w)


def summarize_lazy(res, runs, names, w):
    """Second table, for the lazy setups: how close the output is to plain decoding, and what the passes cost."""
    if not names:
        return
    from glimmer_moe.economics import pass_speed

    count = lambda r: len(r["tokens"]) - 1 if isinstance(r.get("tokens"), list) else r["tokens_per_full_pass"] * r["full_passes"]  # noqa: E731
    dc = res["meta"].get("drafter_pass_cost") or 0.0
    base = None  # drafter + full on the same prompts, if it was run
    if all("drafter + full" in r for r in runs):
        b = [r["drafter + full"] for r in runs]
        base = pass_speed(sum(count(r) for r in b), sum(r["full_passes"] for r in b), None, sum(r["draft_passes"] for r in b),
                          fast_cost=0.0, draft_cost=dc)["speedup"]
    print("\nlazy setups: tokens emitted without a full pass (the output may differ from plain decoding)")
    print("(end scrub = the same with one more full pass for every prompt that ended on lazy tokens)")
    print(f"{'setup':{w}s} {'equal to':>8s} {'step':>7s} {'lazy':>6s} {'lazy':>7s} {'tokens/':>8s} {'fast/':>6s} {'fast pass':>9s} {'speed-up':>9s} {'against':>9s} {'with end':>9s} {'against':>9s}")
    print(f"{'':{w}s} {'plain':>8s} {'agree':>7s} {'share':>6s} {'right':>7s} {'full':>8s} {'full':>6s} {'cost':>9s} {'modelled':>9s} {'drf+full':>9s} {'scrub':>9s} {'drf+full':>9s}")
    for n in names:
        rows = [r[n] for r in runs]
        tok_n, total = sum(count(r) for r in rows), lambda key: sum(r.get(key) or 0 for r in rows)  # noqa: E731
        full, fast, draft, lazy = total("full_passes"), total("fast_passes"), total("draft_passes"), total("lazy_tokens")
        checked, ok = total("lazy_checked"), total("lazy_ok")
        fast_units = max(total("cost_units") - full - draft * dc, 0.0) if fast else 0.0  # what the fast passes were charged
        sp = pass_speed(tok_n, full, fast, draft, fast_cost=fast_units / max(fast, 1), draft_cost=dc, base=base)
        # prompts that ended on lazy tokens; rows stored before ``open_end`` existed are worked out from their counts
        ends = sum(r["open_end"] if "open_end" in r else int((r.get("lazy_tokens") or 0) > (r.get("lazy_checked") or 0)
                                                             or (r.get("final_checks") or 0) > 0) for r in rows)
        closed = pass_speed(tok_n, full + ends, fast, draft, fast_cost=fast_units / max(fast, 1), draft_cost=dc, base=base)
        match = sum(r.get("match", float(r["identical"])) * count(r) for r in rows) / max(tok_n, 1)
        known = tok_n - lazy + checked
        print(f"{n:{w}s} {match:8.4f} {1 - (checked - ok) / max(known, 1):7.4f} {lazy / max(tok_n, 1):6.3f} "
              f"{(f'{ok / checked:7.4f}' if checked else '    n/a')} {sp['tokens_per_full_pass']:8.2f} {sp['fast_per_full']:6.2f} "
              f"{sp['costs']['fast']:9.3f} {sp['speedup']:8.2f}x " + (f"{sp['vs_base']:8.2f}x" if base else "      n/a")
              + f" {closed['speedup']:8.2f}x " + (f"{closed['vs_base']:8.2f}x" if base else "      n/a"))


if __name__ == "__main__":
    main()
