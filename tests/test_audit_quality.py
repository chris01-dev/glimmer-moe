"""The quality audit (scripts/audit_quality.py) on tiny random models.  CPU only, no downloads.

A results file is built by hand, in the layout scripts/run_chain.py writes: per prompt a plain greedy output,
a copy of it, a copy with a few tokens replaced, a copy with one late token replaced by the runner-up, a shorter
copy, and a setup that stored no tokens.  What is shown:
  * the one-pass scoring gives, for every new token, the same numbers as feeding the emitted prefix step by step,
  * plain greedy and its copy: top-1 agreement 1.0, Delta NLL 0, identical on every prompt,
  * the corrupted copies: lower agreement, a positive Delta NLL, the right first-difference position,
  * a setup without stored tokens is skipped with a note,
  * plain greedy is taken from the baseline file when the results file has none, --only filters the setups,
  * a second run with the same --out scores nothing again (the model is not even loaded), and a changed output
    is scored again,
  * the command line runs end to end (with the loader replaced by the tiny model) and prints the texts,
  * every stored number comes out again when it is worked out another way (cross entropy, top-k) from one pass,
  * an exact tie of the highest logit counts as a hit, and how often that happened is counted and noted,
  * on outputs of the real chain (plain, lazy-KV, the ablation without fast mode), written the way
    scripts/run_chain.py writes them, the audit finds the misses the chain itself counted in its full passes.

Run:  python tests/test_audit_quality.py        (the functions are also collectable by pytest)
"""
import contextlib
import copy
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import audit_quality as aq  # noqa: E402
from audit_quality import PLAIN, audit, compare, score  # noqa: E402
from tests.test_exactness import make  # noqa: E402
from tests.test_glimmer_structure import tiny  # noqa: E402

N = 40  # new tokens per prompt (well past the tiny Glimmer's 16-token sliding window)
CUT = (5, 17, 30)  # where the corrupted copy of prompt 0, 1, 2 gets its first wrong token
TAIL = 10  # the "other ending" copy has the full model's runner-up token TAIL tokens before the end


VOCAB = dict(glimmer=512, llama=300, gpt2=300)


def other(t):
    """Another valid token id."""
    return t - 1 if t > 3 else t + 1


class Tok:
    """Stands in for a tokenizer: readable text for any token id."""

    def decode(self, ids, skip_special_tokens=False):
        return " ".join("<eos>" if int(i) == 1 else f"w{int(i)}" for i in ids)


@torch.no_grad()
def greedy(model, prompt, n):
    """Plain greedy decoding, token by token, without a cache: every step is a pass over the whole prefix."""
    ids = prompt.tolist()
    for _ in range(n):
        ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
    return ids[len(prompt):]


@torch.no_grad()
def build(model, vocab, n_prompts=3):
    """(prompts, results dict): plain greedy outputs and the hand-made variants of each."""
    g = torch.Generator().manual_seed(1)
    prompts = [torch.randint(3, vocab - 12, (20 + 3 * i,), generator=g) for i in range(n_prompts)]
    runs = {}
    for i, p in enumerate(prompts):
        plain = greedy(model, p, N)
        lg = model(input_ids=torch.tensor([p.tolist() + plain])).logits[0, len(p) - 1 : -1]
        bad = list(plain)
        for k in (CUT[i], CUT[i] + 4, CUT[i] + 9):
            bad[k] = int(lg[k].argmin())  # the token the full model likes least there
        tail = plain[: N - TAIL] + [int(lg[N - TAIL].topk(2).indices[1])] + plain[N - TAIL + 1 :]  # runner-up, then the old ending
        runs[str(i)] = {
            PLAIN: dict(tokens=plain, identical=True, first_diff=None, cost_units=float(N - 1), speedup_mem=1.0),
            "copy": dict(tokens=list(plain), identical=True, first_diff=None, cost_units=10.0, speedup_mem=3.9),
            "corrupted": dict(tokens=bad, identical=False, first_diff=CUT[i], cost_units=10.0, speedup_mem=3.9),
            "other ending": dict(tokens=tail, identical=False, first_diff=N - TAIL),
            "short": dict(tokens=plain[: N - 4], identical=False, first_diff=N - 4),
            "no tokens": dict(tokens=None, identical=True, first_diff=None),
        }
    return prompts, {"meta": dict(model="tiny", max_new_tokens=N), "runs": runs}


_made = {}


def setup(kind="glimmer"):
    if kind not in _made:
        model = tiny()[0] if kind == "glimmer" else make(kind)
        _made[kind] = (model, *build(model, VOCAB[kind]))
    return _made[kind]


def quiet(*a):
    pass


# --------------------------------------------------------------------------- #
def test_score_equals_step_by_step():
    """One pass over prompt + output gives each token the numbers of a pass over just its prefix."""
    for kind in ("glimmer", "llama", "gpt2"):
        model, prompts, results = setup(kind)
        for i, p in enumerate(prompts[:2]):
            for name in (PLAIN, "corrupted"):
                new = results["runs"][str(i)][name]["tokens"]
                sc = score(model, p, new)
                assert len(sc["nll"]) == len(sc["rank"]) == len(sc["top"]) == N
                for k in (0, 1, CUT[i], CUT[i] + 1, N - 1):
                    with torch.no_grad():
                        row = model(input_ids=torch.tensor([p.tolist() + new[:k]])).logits[0, -1].float()
                    assert abs(float(-row.log_softmax(-1)[new[k]]) - sc["nll"][k]) < 1e-3, (kind, name, k)
                    assert int(row.argmax()) == sc["top"][k] and int((row > row[new[k]]).sum()) == sc["rank"][k], (kind, name, k)
                if name == PLAIN:  # greedy output: every token is the top token
                    assert sc["rank"] == [0] * N and sc["top"] == new, kind
                else:  # the replaced tokens are the least likely ones
                    assert sc["rank"][CUT[i]] == VOCAB[kind] - 1 and sc["top"][CUT[i]] == results["runs"][str(i)][PLAIN]["tokens"][CUT[i]]
                    assert sc["nll"][CUT[i]] > max(score(model, p, results["runs"][str(i)][PLAIN]["tokens"])["nll"])


def test_compare():
    assert compare([1, 2, 3], [1, 2, 3]) == dict(identical=True, first_diff=None, same_positions=3, same_share=1.0)
    assert compare([1, 9, 3, 4], [1, 2, 3, 4]) == dict(identical=False, first_diff=1, same_positions=3, same_share=0.75)
    assert compare([1, 2], [1, 2, 3, 4]) == dict(identical=False, first_diff=2, same_positions=2, same_share=0.5)  # shorter
    assert compare([1, 2, 3, 4], [1, 2]) == dict(identical=False, first_diff=2, same_positions=2, same_share=0.5)  # longer
    assert compare([7, 2, 3], [1, 2, 3])["first_diff"] == 0


def test_audit_copy_and_corrupted():
    for kind in ("glimmer", "llama"):
        model, prompts, results = setup(kind)
        res = audit(lambda: model, results, prompts, log=quiet)
        S = res["setups"]
        assert list(S) == [PLAIN, "copy", "corrupted", "other ending", "short"], list(S)  # one row per setup with tokens
        for name in (PLAIN, "copy"):
            s = S[name]
            assert s["prompts"] == 3 and s["tokens"] == 3 * N
            assert s["top1"] == 1.0 and s["top5"] == 1.0 and s["min_prompt_top1"] == 1.0, (kind, name, s)
            assert abs(s["d_nll"]) < 1e-9 and abs(s["worst_prompt_d_nll"]) < 1e-9, (kind, name, s["d_nll"])
            assert s["identical"] == 3 and s["first_diff_mean"] is None and s["same_share"] == 1.0 and s["within_target"]
        bad = S["corrupted"]
        assert bad["top1"] < 1.0 - 3 / N + 1e-9 and bad["top5"] < 1.0 and bad["d_nll"] > 0.05, (kind, bad)
        assert bad["identical"] == 0 and not bad["within_target"]
        assert abs(bad["first_diff_mean"] - sum(CUT) / 3) < 1e-9, bad["first_diff_mean"]
        assert bad["nll_plain"] == S[PLAIN]["nll"] and abs(bad["nll"] - bad["nll_plain"] - bad["d_nll"]) < 1e-12
        tail = S["other ending"]
        assert tail["identical"] == 0 and tail["first_diff_mean"] == N - TAIL and tail["top1"] < 1.0 and tail["d_nll"] > 0
        assert abs(tail["same_share"] - (N - 1) / N) < 1e-9  # one token replaced
        short = S["short"]  # the start of a greedy output is still greedy, it only ends early
        assert short["top1"] == 1.0 and short["identical"] == 0 and short["first_diff_mean"] == N - 4 and short["tokens"] == 3 * (N - 4)
        assert abs(short["same_share"] - (N - 4) / N) < 1e-9
        # the speed-up is copied from the results file where it is there
        assert abs(S["copy"]["speedup_mem"] - 3.9) < 1e-9 and S[PLAIN]["speedup_mem"] == 1.0 and S["short"]["speedup_mem"] is None
        # per-prompt numbers
        for i in range(3):
            run = res["runs"][str(i)]
            plain = results["runs"][str(i)][PLAIN]["tokens"]
            assert run["corrupted"]["first_diff"] == CUT[i] and run["copy"]["first_diff"] is None and run[PLAIN]["identical"]
            assert abs(run["copy"]["nll_sum"] - run[PLAIN]["nll_sum"]) < 1e-9 and run["copy"]["not_top1"] == []
            e = run["corrupted"]
            assert e["n"] == N and len(e["nll_tokens"]) == N and e["tokens"] == results["runs"][str(i)]["corrupted"]["tokens"]
            first = e["not_top1"][0]  # position, emitted token, the full model's top token, rank, nll
            assert first[:3] == [CUT[i], e["tokens"][CUT[i]], plain[CUT[i]]] and first[3] > 4, first
            assert abs(e["top1"] - (1 - len(e["not_top1"]) / N)) < 1e-12 and e["max_nll"] >= first[4] - 1e-3
            # the same up to the first wrong token
            assert all(abs(a - b) < 2e-4 for a, b in zip(e["nll_tokens"][: CUT[i]], run[PLAIN]["nll_tokens"][: CUT[i]]))
            assert run["other ending"]["not_top1"][0][:3] == [N - TAIL, e_tail(results, i)[N - TAIL], plain[N - TAIL]]
            assert run["other ending"]["not_top1"][0][3] == 1  # the runner-up
        # every stored number again, worked out another way from one pass: no token left out, the prompt not counted
        for i, p in enumerate(prompts):
            for name, e in res["runs"][str(i)].items():
                toks = torch.tensor(e["tokens"])
                with torch.no_grad():
                    lg = model(input_ids=torch.cat([p, toks])[None]).logits[0, len(p) - 1 : -1].float()
                assert lg.shape[0] == e["n"] == len(results["runs"][str(i)][name]["tokens"]), (kind, i, name)
                assert abs(float(F.cross_entropy(lg, toks, reduction="sum")) - e["nll_sum"]) < 1e-2, (kind, i, name)
                assert abs(e["nll"] - e["nll_sum"] / e["n"]) < 1e-12 and abs(sum(e["nll_tokens"]) - e["nll_sum"]) < 1e-2
                assert e["top1_hits"] == int((lg.argmax(-1) == toks).sum()) and e["top1_ties"] == 0, (kind, i, name)
                assert e["top5_hits"] == int((lg.topk(5).indices == toks[:, None]).any(-1).sum()), (kind, i, name)
                assert abs(e["top1"] - e["top1_hits"] / e["n"]) < 1e-12 and abs(e["top5"] - e["top5_hits"] / e["n"]) < 1e-12
        for name, s in S.items():  # per setup: pooled over the tokens of all prompts
            es = [res["runs"][str(i)][name] for i in range(3)]
            n = sum(e["n"] for e in es)
            assert s["tokens"] == n and abs(s["nll"] - sum(e["nll_sum"] for e in es) / n) < 1e-12, name
            assert abs(s["top1"] - sum(e["top1_hits"] for e in es) / n) < 1e-12 and abs(s["top5"] - sum(e["top5_hits"] for e in es) / n) < 1e-12
            assert s["tokens_plain"] == 3 * N and s["other_length"] == (3 if name == "short" else 0) and s["top1_ties"] == 0, name
        assert tail["top5"] > tail["top1"]  # the runner-up is in the top 5
        # the setup without tokens is skipped with a note, and is in no table row
        assert res["skipped"] == {"no tokens": [0, 1, 2]} and any("no tokens" in n and "skipped" in n for n in res["notes"])
        # an output that ends somewhere else than plain greedy gets a note (its means are over other tokens)
        assert any(n.startswith("short: ") and "another length" in n and f"{3 * (N - 4)} against {3 * N}" in n for n in res["notes"])
        assert sum("another length" in n for n in res["notes"]) == 1
        rows = res["table"].splitlines()
        assert len(rows) == 2 + len(S) and rows[2].startswith(f"| {PLAIN} (plain greedy) | 3 | {3 * N} |") and "no tokens" not in res["table"]
        assert all(r.count("|") == rows[0].count("|") for r in rows)
        assert rows[3].startswith("| copy | 3 |") and "| 3/3 | n/a | 1.0000 | yes | 3.90x |" in rows[3], rows[3]
        assert "| 0/3 |" in rows[4] and "| no | 3.90x |" in rows[4], rows[4]


def e_tail(results, i):
    return results["runs"][str(i)]["other ending"]["tokens"]


def test_baseline_only_and_missing():
    model, prompts, results = setup()
    full = audit(lambda: model, results, prompts, log=quiet)
    # plain greedy only in the baseline file
    part = copy.deepcopy(results)
    base = {"runs": {k: {PLAIN: r.pop(PLAIN)} for k, r in part["runs"].items()}}
    res = audit(lambda: model, part, prompts, baseline=base, log=quiet)
    assert res["setups"] == full["setups"] and res["notes"] == full["notes"]
    assert len(full["notes"]) == 2  # the setup without tokens, and the one that ends early
    # --only: plain greedy is always there
    res = audit(lambda: model, part, prompts, baseline=base, only=["corr", "short"], log=quiet)
    assert list(res["setups"]) == [PLAIN, "corrupted", "short"] and res["setups"]["corrupted"] == full["setups"]["corrupted"]
    assert res["skipped"] == {}
    # --n-prompts
    res = audit(lambda: model, results, prompts, n_prompts=2, log=quiet)
    assert list(res["runs"]) == ["0", "1"] and res["setups"]["corrupted"]["prompts"] == 2
    assert abs(res["setups"]["corrupted"]["first_diff_mean"] - sum(CUT[:2]) / 2) < 1e-9
    # a prompt without any plain greedy output is left out with a note; the model is not loaded for nothing
    del base["runs"]["1"]

    def never():
        raise AssertionError("nothing to score: the model must not be loaded")

    res = audit(lambda: model, part, prompts, baseline=base, log=quiet)
    assert list(res["runs"]) == ["0", "2"] and res["setups"]["copy"]["prompts"] == 2 and any("prompt 1" in n for n in res["notes"])
    res = audit(never, part, prompts, log=quiet)
    assert res["setups"] == {} and res["runs"] == {} and len(res["notes"]) >= 3
    # the two files disagree about plain greedy: the results file wins, and a note says so
    base2 = copy.deepcopy(results)
    base2["runs"]["2"][PLAIN]["tokens"][3] = other(base2["runs"]["2"][PLAIN]["tokens"][3])
    res = audit(lambda: model, results, prompts, baseline=base2, log=quiet)
    assert res["setups"] == full["setups"] and any("prompt 2" in n and "differs" in n for n in res["notes"])
    # outputs of another model: plain greedy is not the top token everywhere, and a note says so
    _, lp, lr = setup("llama")
    res = audit(lambda: setup("gpt2")[0], lr, lp, only=["copy"], log=quiet)
    assert res["setups"][PLAIN]["top1"] < 0.5 and any("plain greedy is not the full model's top token" in n for n in res["notes"])
    # a results file whose own "identical" flag does not fit its tokens gets a note
    wrong = copy.deepcopy(results)
    wrong["runs"]["0"]["corrupted"]["identical"] = True
    res = audit(lambda: model, wrong, prompts, only=["corr"], log=quiet)
    assert any("prompt 0, corrupted" in n for n in res["notes"])


class Coarse(torch.nn.Module):
    """A model whose logits are rounded to whole numbers: exact ties of the highest logit at many steps."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.model(input_ids=input_ids).logits.round())


def test_exact_ties():
    """A token that shares the highest logit counts as a hit; the audit says how often argmax picks the other one."""
    model, prompts, _ = setup("llama")
    coarse, p = Coarse(model), prompts[0]
    first, last = p.tolist(), p.tolist()  # greedy as argmax does it (first of the highest), and with the last of the highest
    with torch.no_grad():
        for _ in range(N):
            row = coarse(input_ids=torch.tensor([first])).logits[0, -1]
            first.append(int(row.argmax()))
            row = coarse(input_ids=torch.tensor([last])).logits[0, -1]
            last.append(int((row == row.max()).nonzero()[-1]))
        lg = coarse(input_ids=torch.tensor([last])).logits[0, len(p) - 1 : -1]
    new = last[len(p):]
    top = lg.max(-1).values
    hit = lg[torch.arange(N), torch.tensor(new)] == top
    ties = int((hit & (lg.argmax(-1) != torch.tensor(new))).sum())
    assert ties > 0  # or this test shows nothing
    sc = score(coarse, p, new)
    assert [r == 0 for r in sc["rank"]] == hit.tolist() and sc["top"] == lg.argmax(-1).tolist()
    results = {"runs": {"0": {PLAIN: dict(tokens=first[len(p):]), "last of the highest": dict(tokens=new)}}}
    res = audit(lambda: coarse, results, [p], log=quiet)
    e, s = res["runs"]["0"]["last of the highest"], res["setups"]["last of the highest"]
    assert e["top1_hits"] == int(hit.sum()) and e["top1_ties"] == ties == s["top1_ties"], (e["top1_hits"], e["top1_ties"], ties)
    assert len(e["not_top1"]) == N - int(hit.sum())  # a tie is not listed as a miss
    assert any(n.startswith("last of the highest: ") and f"{ties} of the steps" in n and "ties" in n for n in res["notes"]), res["notes"]
    assert res["runs"]["0"][PLAIN]["top1_ties"] == 0 and not any(n.startswith(PLAIN) and "ties" in n for n in res["notes"])


def test_outputs_of_the_chain():
    """Real chain runs on the tiny Glimmer, stored as scripts/run_chain.py stores them.  The plain run (fed piece by
    piece on a cache) is the full model's top token at every step of the one-pass scoring, and for the runs that
    check every lazily emitted token in a full pass the audit finds exactly the misses the chain counted."""
    from glimmer_moe.cascade import Chain
    from run_chain import run_record
    from tests.test_lazykv import FEW, THIN, FollowOracle, glimmer

    G = glimmer()
    if G is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    main, moe, prompt, n_new = G["main"], G["moe"], G["prompt"], 48
    P = prompt.numel()
    lazy = {"lazy thin": dict(fast=THIN, tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12, final_check=True),
            "lazy few": dict(fast=FEW, tau_agree=0.0, tau_prob=0.0, tau_override=0.0, min_lazy=1, max_lazy=5, final_check=True),
            "lazy thin, open end": dict(fast=THIN, tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12),
            "drafter-only": dict(source="draft", tau_conf=0.0, max_lazy=3, final_check=True)}
    out, led = Chain(main, moe).generate(prompt, n_new)
    ref = out[P:]
    runs, leds = {PLAIN: run_record(led, ref, ref)}, {}
    for name, kw in lazy.items():
        out, leds[name] = Chain(main, moe, drafter=FollowOracle(G), lazy=dict(kw)).generate(prompt, n_new)
        runs[name] = run_record(leds[name], out[P:], ref)
    results = json.loads(json.dumps({"meta": {}, "runs": {"0": runs}}))  # as read back from the file
    res = audit(lambda: main, results, [prompt], log=quiet)
    S = res["setups"]
    assert list(S) == [PLAIN, *lazy] and res["skipped"] == {} and res["notes"] == [], res["notes"]
    assert S[PLAIN]["top1"] == 1.0 and S[PLAIN]["tokens"] == n_new and S[PLAIN]["speedup_mem"] == 1.0
    wrong = 0
    for name, led in leds.items():
        e, rec = res["runs"]["0"][name], results["runs"]["0"][name]
        miss, counted, unchecked = len(e["not_top1"]), led.lazy_checked - led.lazy_ok, led.lazy_tokens - led.lazy_checked
        assert e["n"] == led.generated + 1 == n_new and e["tokens"] == rec["tokens"], name
        assert counted <= miss <= counted + unchecked, (name, miss, counted, unchecked)
        if lazy[name].get("final_check"):  # every lazily emitted token went through a full pass
            assert unchecked == 0 and abs(rec["step_agree"] - (1 - miss / led.generated)) < 1e-12, name
        assert abs(e["top1"] - (1 - miss / n_new)) < 1e-12, name
        assert e["identical"] == rec["identical"] and e["first_diff"] == rec["first_diff"], (name, e["first_diff"], rec["first_diff"])
        assert abs(e["same_share"] - rec["match"]) < 1e-12 and abs(S[name]["speedup_mem"] - led.generated / led.mem) < 1e-9, name
        wrong += miss
    assert wrong > 0 and S["lazy few"]["identical"] == 0 and S["lazy few"]["top1"] < 1.0  # runs that really left the greedy path


def test_resume():
    model, prompts, results = setup()
    calls = []
    real = aq.score
    aq.score = lambda m, p, t: (calls.append(list(t)), real(m, p, t))[1]
    try:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "sub" / "audit.json"

            def never():
                raise AssertionError("everything is scored already: the model must not be loaded")

            first = audit(lambda: model, results, prompts, out=out, log=quiet)
            assert len(calls) == 3 * 5  # three prompts, five setups with tokens: one pass each
            saved = json.loads(out.read_text())
            assert saved["setups"] == json.loads(json.dumps(first["setups"])) and list(saved["runs"]) == ["0", "1", "2"]
            assert saved["table"] == first["table"] and saved["skipped"] == {"no tokens": [0, 1, 2]}
            del calls[:]
            again = audit(never, results, prompts, out=out, log=quiet)
            assert calls == [] and again["setups"] == saved["setups"] and again["table"] == first["table"]
            # a run that stopped after the first prompt: only the rest is scored
            cut = dict(saved, runs={"0": saved["runs"]["0"]})
            out.write_text(json.dumps(cut))
            again = audit(lambda: model, results, prompts, out=out, log=quiet)
            assert len(calls) == 2 * 5 and again["setups"] == saved["setups"]
            # one output changed in the results file: that one is scored again, nothing else
            del calls[:]
            new = copy.deepcopy(results)
            new["runs"]["1"]["corrupted"]["tokens"][CUT[1] - 2] = other(new["runs"]["1"]["corrupted"]["tokens"][CUT[1] - 2])
            again = audit(lambda: model, new, prompts, out=out, log=quiet)
            assert calls == [new["runs"]["1"]["corrupted"]["tokens"]]
            assert again["runs"]["1"]["corrupted"]["first_diff"] == CUT[1] - 2
            assert again["runs"]["0"] == saved["runs"]["0"] and again["runs"]["1"]["copy"] == saved["runs"]["1"]["copy"]
            # another prompt under the same number: everything of that prompt is scored again
            del calls[:]
            p2 = [q.clone() for q in prompts]
            p2[2][0] = other(int(p2[2][0]))
            audit(lambda: model, new, p2, out=out, log=quiet)
            assert len(calls) == 5
            # a file written for another model is not reused
            del calls[:]
            audit(lambda: model, results, prompts, out=out, meta=dict(model="other"), log=quiet)
            assert len(calls) == 3 * 5
    finally:
        aq.score = real


def test_show():
    model, prompts, results = setup()
    res = audit(lambda: model, results, prompts, only=["copy", "corr"], log=quiet)
    lines = []
    texts = aq.show(res, prompts, Tok(), 2, lambda *x: lines.append(" ".join(map(str, x))))
    text = "\n".join(lines)
    assert list(texts) == ["0", "1"] and list(texts["0"]) == ["prompt", PLAIN, "copy", "corrupted"]
    plain = results["runs"]["0"][PLAIN]["tokens"]
    assert texts["0"][PLAIN] == Tok().decode(plain) and texts["0"]["copy"] == texts["0"][PLAIN]
    assert texts["0"]["corrupted"] != texts["0"][PLAIN]
    for label in ("PROMPT 0", "PROMPT 1", f"[prompt 0] PLAIN GREEDY ({PLAIN})", "[prompt 0] SETUP copy", "[prompt 1] SETUP corrupted",
                  "identical to plain greedy", f"differs from plain greedy from new token {CUT[0]}", f"first difference, new token {CUT[1]}"):
        assert label in text, label
    assert "PROMPT 2" not in text
    assert text.index("PLAIN GREEDY") < text.index("SETUP copy") < text.index("SETUP corrupted")  # one after the other
    for t in texts["0"].values():
        assert t in text
    bad = results["runs"]["0"]["corrupted"]["tokens"][CUT[0]]
    assert f"new token {CUT[0]}: emitted {Tok().decode([bad])!r}, the full model's top token is {Tok().decode([plain[CUT[0]]])!r}" in text
    # without a tokenizer the token ids are printed
    assert aq.show(res, prompts, None, 1, quiet)["0"][PLAIN] == " ".join(map(str, plain))
    assert aq.show(res, prompts, Tok(), 0, quiet) == {}


def test_command_line():
    """main() end to end: the files on disk, the loader replaced by the tiny model."""
    model, prompts, results = setup()
    real, loads = aq.load_lm, []
    aq.load_lm = lambda path, dtype="auto", device=None: (loads.append((path, dtype)), (model, Tok()))[1]
    try:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            part = copy.deepcopy(results)
            base = {"meta": {}, "runs": {k: {PLAIN: r.pop(PLAIN)} for k, r in part["runs"].items()}}
            (d / "res.json").write_text(json.dumps(part))
            (d / "base.json").write_text(json.dumps(base))
            torch.save(prompts, d / "prompts.pt")
            args = ["--model", str(d / "tiny-model"), "--results", str(d / "res.json"), "--baseline", str(d / "base.json"),
                    "--prompts", str(d / "prompts.pt"), "--n-prompts", "3", "--only", "copy,corrupted", "--out", str(d / "audit.json")]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = aq.main(args + ["--show", "1", "--dtype", "float32"])
            text = buf.getvalue()
            assert loads == [(str(d / "tiny-model"), "float32")]
            assert "| Setup | Prompts |" in text and "| copy | 3 |" in text and "| corrupted | 3 |" in text
            assert "PROMPT 0" in text and "PROMPT 1" not in text and "[prompt 0] SETUP corrupted" in text
            saved = json.loads((d / "audit.json").read_text())
            assert list(saved["setups"]) == [PLAIN, "copy", "corrupted"] and list(saved["texts"]) == ["0"]
            assert saved["meta"]["model"] == "tiny-model" and saved["meta"]["results_meta"] == results["meta"]
            assert saved["setups"]["copy"]["top1"] == 1.0 and abs(saved["setups"]["copy"]["d_nll"]) < 1e-9
            assert saved["setups"]["corrupted"]["top1"] < 1.0 and saved["setups"]["corrupted"]["d_nll"] > 0
            assert res["setups"] == saved["setups"]
            # again: nothing is scored, so nothing is loaded, and the same table comes out
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                again = aq.main(args + ["--show", "0", "--dtype", "float32"])
            assert len(loads) == 1 and again["table"] == res["table"] and res["table"] in buf.getvalue()
    finally:
        aq.load_lm = real


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("ALL OK")
