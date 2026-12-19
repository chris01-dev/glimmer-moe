"""CPU-only checks of the trace recorder (scripts/collect_traces.py) and the chain replay (glimmer_moe/chainsim.py).

Synthetic traces with known behaviour must give the speed-ups one can work out by hand from the cost model, and
the recorder must run end to end on a tiny random Glimmer with a tiny DFlash-2 drafter.

Run:  python tests/test_chainsim.py        (the functions are also collectable by pytest)
"""
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from glimmer_moe import chainsim as cs  # noqa: E402

CD, CF = 0.151, 0.42  # drafter pass, fast pass at 25% of experts
COSTS = dict(full=1.0, draft=CD, fast=CF)
KEY = "0.25"


def synth(T, draft_ok, fast_ok, block=15, chunk=16, margin=0.85, conf=None, stride=1, p_draft=True, cont=None):
    """One prompt whose continuation has T tokens.  draft_ok(t, j): is the drafted token of slot j right when
    drafting from position t.  fast_ok(t, j): True = fast mode's top token is the true one, False = a third
    token, "draft" = it repeats the drafted token.  cont: right tokens of the drafter's free continuation
    after any slot that holds the true token."""
    seq = [10 + t for t in range(T)]
    recs = []
    for t in range(0, T - 1, stride):
        L = min(chunk, T - 1 - t)
        true = seq[t + 1 : t + 1 + L]
        draft = [(seq[t + 1 + j] if t + 1 + j < T else 0) if draft_ok(t, j) else 1 for j in range(block)]
        top = []
        for j in range(L):
            f = fast_ok(t, j)
            top.append(draft[j] if f == "draft" and j < block else (true[j] if f else 2))
        hi, lo = 0.5 + margin / 2, 0.5 - margin / 2
        fast = dict(top=torch.tensor(top), p_top=torch.full((L,), hi), p_2=torch.full((L,), lo),
                    p_true=torch.tensor([hi if top[j] == true[j] else 0.01 for j in range(L)]), cost=CF)
        if p_draft:
            fast["p_draft"] = torch.tensor([hi if draft[j] == top[j] else 0.01 for j in range(min(L, block))])
        recs.append(dict(t=t, anchor=seq[t], true=torch.tensor(true), draft=torch.tensor(draft),
                         conf=None if conf is None else torch.full((block,), conf), fast={KEY: fast},
                         cont=None if cont is None else torch.full((min(L, block),), cont),
                         in_cand=None if cont is None else torch.ones(min(L, block), dtype=torch.bool)))
    return dict(meta=dict(drafter_pass_cost=CD, fast_cost={KEY: CF}), prompts=[recs])


yes, no = (lambda t, j: True), (lambda t, j: False)


def speed(tr, pol, **kw):
    return cs.simulate(tr, pol, COSTS, **kw)


def near(a, b):
    return abs(a - b) < 1e-9


def test_plain_drafter():
    r = speed(synth(129, yes, no), cs.plain())  # perfect drafter: 15 drafted tokens + 1 free per full pass
    assert r["tokens"] == 128 and r["full_passes"] == 8 and r["draft_passes"] == 8 and r["fast_passes"] == 0
    assert near(r["speedup"], 16 / (1 + CD)) and near(r["tokens_per_full_pass"], 16) and near(r["full_accept"], 1.0)
    r = speed(synth(129, no, yes), cs.plain())  # useless drafter: one token per full pass, the drafter pass is wasted
    assert near(r["speedup"], 1 / (1 + CD)) and near(r["passes_per_token"]["draft"], 1.0) and near(r["full_accept"], 0.0)
    assert near(speed(synth(129, no, yes), dict(kind="full"))["speedup"], 1.0)
    r = speed(synth(129, lambda t, j: j < 3, no), cs.plain())  # three right tokens per draft
    assert near(r["speedup"], 4 / (1 + CD)) and near(r["full_accept"], 0.75)
    # every second position recorded: drafts from even positions are exact, odd ones borrow a neighbour's pattern
    assert near(speed(synth(129, yes, no, stride=2), cs.plain())["speedup"], 16 / (1 + CD))
    assert near(speed(synth(129, no, yes, stride=2), cs.plain())["speedup"], 1 / (1 + CD))


def test_perfect_fast_mode():
    tr = synth(137, no, yes)  # fast mode repairs one token per round; 16 rounds fill the chunk, 17 tokens per full pass
    r = speed(tr, cs.today(KEY, 16, 0.0))
    assert r["tokens"] == 136 and r["full_passes"] == 8 and r["fast_passes"] == 128 and r["draft_passes"] == 128
    assert near(r["speedup"], 17 / (1 + 16 * (CD + CF))) and near(r["rounds_per_full_pass"], 16)
    assert near(r["full_accept"], 1.0) and near(r["fast_accept"], 0.0)
    assert near(speed(synth(131, no, yes), cs.today(KEY, 4, 0.0))["speedup"], 5 / (1 + 4 * (CD + CF)))
    assert near(speed(synth(129, no, yes), cs.today(KEY, 16, 0.0, max_rounds=1))["speedup"], 2 / (1 + CD + CF))
    assert near(speed(synth(129, no, yes), cs.today(KEY, 16, 0.0, max_rounds=2))["speedup"], 3 / (1 + 2 * (CD + CF)) * 128 / 129)
    # perfect drafter too: one round hands over 15 drafted tokens and fast mode's own next one
    r = speed(synth(137, yes, yes), cs.today(KEY, 16, 0.3))
    assert near(r["speedup"], 17 / (1 + CD + CF)) and near(r["fast_accept"], 1.0) and r["fast_passes"] == 8


def test_useless_fast_mode():
    tr = synth(129, yes, no)  # fast mode overrules the first (right) drafted token with a wrong one, every round
    r = speed(tr, cs.today(KEY, 16, 0.0))
    assert near(r["speedup"], 1 / (1 + 16 * (CD + CF))) and near(r["tokens_per_full_pass"], 1.0)
    assert near(speed(tr, cs.today(KEY, 16, 0.0, offpath="stop"))["speedup"], 1 / (1 + CD + CF))
    # early handover (margin 0.85 is below 0.9): the chunk is empty, the full model decides one token
    assert near(speed(tr, cs.today(KEY, 16, 0.9))["speedup"], 1 / (1 + CD + CF))
    # ... unless the rest of the draft goes along
    assert near(speed(tr, cs.today(KEY, 16, 0.9, pad="unsure"))["speedup"], 16 / (1 + CD + CF))
    assert near(speed(tr, cs.today(KEY, 16, 0.9, pad=True))["speedup"], 16 / (1 + CD + CF))
    # never overrule the drafter: 15 right drafted tokens, fast mode's own 16th is wrong
    assert near(speed(tr, cs.today(KEY, 16, 0.0, trust=1e-9))["speedup"], 16 / (1 + CD + CF))
    for off in (0.0, None, 1.0):  # 0 and None switch the rule off; 1 keeps a draft only if it ties fast mode's top token
        assert near(speed(tr, cs.today(KEY, 16, 0.0, trust=off))["speedup"], 1 / (1 + 16 * (CD + CF)))
    # a confident drafter skips fast mode: the same as drafter + full
    conf = synth(129, yes, no, conf=0.99)
    assert near(speed(conf, cs.today(KEY, 16, 0.0, skip_conf=0.5))["speedup"], 16 / (1 + CD))
    assert near(speed(conf, cs.today(KEY, 16, 0.0, skip_conf=0.995))["speedup"], 1 / (1 + 16 * (CD + CF)))
    assert near(speed(conf, cs.today(KEY, 16, 0.0, skip_conf=0.0))["speedup"], 1 / (1 + 16 * (CD + CF)))
    # perfect drafter and fast mode, but fast mode is unsure about its own 16th token: it goes along only with pad
    both = synth(137, yes, yes)
    assert near(speed(synth(129, yes, yes), cs.today(KEY, 16, 0.9))["speedup"], 16 / (1 + CD + CF))
    assert near(speed(both, cs.today(KEY, 16, 0.9, pad=True))["speedup"], 17 / (1 + CD + CF))
    try:
        speed(tr, cs.today(KEY, 16, 0.0, skip_conf=0.5))
        raise AssertionError("skip_conf without a recorded confidence must fail")
    except ValueError:
        pass


def test_fix_and_pad():
    tr = synth(129, lambda t, j: j > 0, yes)  # the drafter misses only its first slot; fast mode repairs it
    assert near(speed(tr, cs.plain())["speedup"], 1 / (1 + CD))
    assert near(speed(tr, cs.today(KEY, 16, 0.0, max_rounds=1))["speedup"], 2 / (1 + CD + CF))
    assert near(speed(tr, cs.today(KEY, 16, 0.0, max_rounds=1, pad="unsure"))["speedup"], 2 / (1 + CD + CF))
    r = speed(tr, cs.today(KEY, 16, 0.0, max_rounds=1, pad="tail"))  # repaired slot + the 14 drafted tokens after it
    assert near(r["speedup"], 16 / (1 + CD + CF)) and r["full_passes"] == 8
    # the drafter's free continuation after the repaired slot gets 5 more tokens right: 1 + 5 + 1 per full pass
    tr = synth(127, lambda t, j: j > 0, yes, cont=5)
    assert near(speed(tr, cs.today(KEY, 16, 0.0, max_rounds=1, pad="cont"))["speedup"], 7 / (1 + CD + CF))
    assert near(speed(tr, cs.today(KEY, 4, 0.0, pad="cont"))["speedup"], (4 + 5 + 1) / (1 + 4 * (CD + CF)) * 126 / 130)
    s = cs.summarize(tr)["draft"]
    assert s["first_miss_in_candidates"] == 1.0 and 4.5 < s["cont_run_after_fix"] <= 5.0 and s["tail_run_after_fix"] > 12
    for bad in (dict(pad="cont"), dict(pad="sometimes")):  # no continuation runs in these traces / no such mode
        try:
            speed(synth(33, yes, yes), cs.today(KEY, 16, 0.0, **bad))
            raise AssertionError(bad)
        except ValueError:
            pass


def test_fast_repeats_a_wrong_draft():
    def fast(t, j):
        return "draft" if j == 3 else True

    tr = synth(129, lambda t, j: j < 3, fast)  # 3 right drafted tokens, then a wrong one that fast mode lets through
    assert near(speed(tr, cs.plain())["speedup"], 4 / (1 + CD))
    r = speed(tr, cs.today(KEY, 16, 0.0))  # rounds of 5 tokens until the chunk holds 16: 4 rounds, 3 + 1 tokens gained
    assert near(r["speedup"], 4 / (1 + 4 * (CD + CF))) and near(r["rounds_per_full_pass"], 4)
    assert near(r["full_accept"], 3 / 4) and near(r["fast_accept"], 4 / 5)
    assert near(speed(tr, cs.today(KEY, 16, 0.0, offpath="stop"))["speedup"], 4 / (1 + CD + CF))
    # without p_draft in the traces the trust rule falls back to bounds; today's rule does not use it at all
    old = synth(129, lambda t, j: j < 3, fast, p_draft=False)
    assert near(speed(old, cs.today(KEY, 16, 0.0))["speedup"], r["speedup"])
    assert near(speed(old, cs.today(KEY, 16, 0.0, trust=1.0))["speedup"], r["speedup"])

    s = cs.summarize(tr)
    assert s["prompts"] == 1 and s["positions"] == 128 and s["tokens"] == 128
    d, f = s["draft"], s["fast"][KEY]
    assert d["right_by_slot"][:4] == [1.0, 1.0, 1.0, 0.0] and d["lead_by_slot"][2] == 1.0 and d["lead_by_slot"][3] == 0.0
    assert 2.9 < d["run_mean"] <= 3.0 and 0.75 <= d["accept"] < 0.76  # the last few drafts are cut short
    assert f["right_given_draft_right"] == 1.0 and 0.9 < f["right_given_draft_wrong"] < 1.0
    assert 0.05 < f["agrees_wrong_draft"] < 0.2  # one of the twelve wrong slots
    fm = f["first_miss"]
    assert fm["agrees"] == 1.0 and fm["fixed"] == 0.0 and fm["spoiled"] == 0.0 and fm["other"] == 0.0
    assert near(f["cost"], CF) and f["right_by_slot"][3] == 0.0 and f["right_by_slot"][4] == 1.0
    cal = [b for b in f["calibration"] if b["n"]]
    assert len(cal) == 1 and (cal[0]["lo"], cal[0]["hi"]) == (0.7, 0.9) and near(cal[0]["acc"], f["right"])
    # a drafter that misses slot 3 only, with a fast mode that repairs it: the run after one fix
    s2 = cs.summarize(synth(129, lambda t, j: j != 3, yes))["fast"][KEY]
    assert s2["first_miss"]["fixed"] == 1.0 and s2["one_fix_run"] > s2["round1_run"] > 3.9


def test_end_of_recording():
    # 32 tokens, both tiers perfect: the first cycle gives 17, the second one runs into the end of the recording
    # after 15.  Its round is paid for; a guess past the end counts neither as confirmed nor as rejected
    r = speed(synth(33, yes, yes), cs.today(KEY, 16, 0.0))
    assert (r["tokens"], r["full_passes"], r["fast_passes"], r["draft_passes"]) == (32, 2, 2, 2)
    assert near(r["speedup"], 32 / (2 * (1 + CD + CF))) and near(r["full_accept"], 1.0)
    # the pattern borrowed for that round is the one a pass length earlier (position 1), not always the last full
    # record (position 16), where fast mode here overrules the first drafted token: 16 rounds if it were repeated
    odd = synth(33, yes, lambda t, j: not (t == 16 and j == 0))
    r = speed(odd, cs.today(KEY, 16, 0.0))
    assert (r["tokens"], r["full_passes"], r["fast_passes"], r["draft_passes"]) == (32, 2, 2, 2)
    # the drafter alone: the last draft is cut by the end of the recording, which is not a miss
    r = speed(synth(30, yes, no), cs.plain())
    assert (r["tokens"], r["full_passes"]) == (29, 2) and near(r["full_accept"], 1.0)
    r = speed(synth(30, lambda t, j: j < 3, no), cs.plain())  # 4 tokens per cycle; the last cycle has one token left
    assert (r["tokens"], r["full_passes"]) == (29, 8) and near(r["full_accept"], 22 / 29)


def test_sweep_and_cli():
    tr = synth(129, lambda t, j: j > 0, yes, conf=0.4)
    buf = io.StringIO()
    out = cs.sweep(tr, grid=dict(chunk=(4, 16), stop_margin=(0.0, 0.9), trust=(None, 0.1), max_rounds=(None, 1),
                                 pad=(None, "cont", "tail")), costs=COSTS, log=lambda *a: print(*a, file=buf))
    best, base, now = out["best"][KEY][0], out["base"], out["today"][KEY]
    assert near(base["speedup"], 1 / (1 + CD)) and best["policy"]["pad"] == "tail"  # "cont" is left out: not recorded
    assert near(best["speedup"], 16 / (1 + CD + CF)) and best["speedup"] >= now["speedup"]
    text = buf.getvalue()
    assert "drafter + full" in text and "best" in text and "beats drafter + full" in text
    assert out["held_out"] == {} and "held out" not in text  # one prompt: nothing to hold out
    four = dict(meta=tr["meta"], prompts=tr["prompts"] * 4)
    out = cs.sweep(four, grid=dict(chunk=(16,), stop_margin=(0.0,), max_rounds=(None, 1), pad=(None, "tail")), costs=COSTS,
                   log=lambda *a: print(*a, file=buf))
    h = out["held_out"][KEY]
    assert (h["tuned_on"], h["scored_on"]) == (2, 2) and h["result"]["policy"]["pad"] == "tail"
    assert near(h["result"]["speedup"], 16 / (1 + CD + CF)) and near(h["base"]["speedup"], 1 / (1 + CD))
    assert "held out (searched on 2 prompts, scored on the other 2)" in buf.getvalue()
    with tempfile.TemporaryDirectory() as td:  # the command line: statistics, measured runs next to the replay, sweep
        torch.save(synth(129, yes, no, conf=0.9), f"{td}/traces.pt")
        runs = {"0": {"drafter + full": dict(tokens_per_full_pass=16.0, full_passes=8, cost_units=8 * (1 + CD))}}
        Path(f"{td}/chain.json").write_text(json.dumps(dict(meta={}, runs=runs)))
        buf = io.StringIO()
        with redirect_stdout(buf):
            cs.main([f"{td}/traces.pt", "--chain", f"{td}/chain.json", "--out", f"{td}/sim.json", "--top", "2"])
        saved = json.loads(Path(f"{td}/sim.json").read_text())
        m = saved["measured"]["drafter + full"]
        assert m["measured"]["full_passes"] == m["replay"]["full_passes"] == 8
        assert "does not beat drafter + full" in buf.getvalue() and saved["summary"]["draft"]["accept"] == 1.0


# --------------------------------------------------------------------------- #
# The bridge replay (one context-refresh step per cycle)
# --------------------------------------------------------------------------- #
BC = cs.BRIDGE_COST
STEP, CYCLE = cs.BRIDGE_COST + cs.DRAFT_COST, 1 + cs.DRAFT_COST  # one bridge step, one cycle without it
BRIDGE = dict(full=1.0, draft=CD, fast=BC)


def test_bridge_perfect_drafter():
    tr = cs.load(synth(129, yes, no, conf=0.99))  # 128 records; those at t <= 112 have all 16 true tokens
    p = tr.prompts[0]
    assert len(p.at) == 128 and p.at[7].t == 7 and cs.tree_len(p.at[0]) == 15
    o = cs.bridge_oracle(tr)
    assert [row["k"] for row in o["rows"]] == list(cs.BRIDGE_KS)
    for row in o["rows"]:  # every block survives; block 2 is right in all 15 slots and replaces a tail of 15 - k
        k = row["k"]
        assert (row["n"], row["survive"], row["t2"], row["tail"], row["delta_hit"]) == (113 - k, 1.0, 15, 15 - k, k)
        assert near(row["base_tokens"], 16) and near(row["ratio"], ((16 + k) / (CYCLE + STEP)) / (16 / CYCLE))
    w = o["wall"]  # every position is recorded: nothing to bracket at k = 15
    assert (w["k"], w["n"], w["survive"], w["delta_low"], w["delta_high"], w["exact"]) == (15, 98, 1.0, 15, 15, True)
    assert (o["knee"]["n"], o["knee"]["g"], o["knee"]["delta_hit"]) == (99, 1.0, 14)
    wall = dict(family="wall", tau=0.5)  # 0.99 ** 14 = 0.87, 0.9 ** 14 = 0.23
    assert cs.bridge_point([0.99] * 15, wall) == 14 and cs.bridge_point(torch.full((15,), 0.9), wall) == 0
    assert cs.bridge_point([0.99] * 15, None) == 0
    g = cs.bridge_gate(tr, wall)  # fires on every draft, every bridge survives, T2 = 15 against a tail of 1
    assert (g["n"], g["g"], g["p_hit"], g["delta_hit"], g["product"]) == (99, 1.0, 1.0, 14, 14)
    assert near(g["net_per_draft"], 14) and near(g["base_tokens"], 16) and near(g["break_even"], 16 / CYCLE * STEP)
    assert near(g["ratio"], (30 / (CYCLE + STEP)) / (16 / CYCLE))
    g = cs.bridge_gate(tr, dict(family="wall", tau=0.9))  # never fires: nothing gained, nothing paid
    assert (g["g"], g["p_hit"], g["product"], g["net_per_draft"]) == (0.0, None, None, 0.0) and near(g["ratio"], 1.0)
    # chain order: 14 tokens of block 1, the 15 of block 2 and the free one per full pass, for two drafter passes
    tr = synth(121, yes, no, conf=0.99)
    for costs in (BRIDGE, None):  # by default the bridge pass costs BRIDGE_COST, not a recorded fast pass
        r = cs.simulate(tr, dict(kind="bridge", gate=wall), costs)
        assert (r["tokens"], r["full_passes"], r["draft_passes"], r["fast_passes"]) == (120, 4, 8, 4)
        assert near(r["speedup"], 30 / (1 + 2 * CD + BC)) and near(r["full_accept"], 1.0) and r["costs"]["fast"] == BC
        assert (r["g"], r["p_hit"], r["delta_hit"], r["product"]) == (1.0, 1.0, 14, 14)
    r = cs.simulate(tr, dict(kind="bridge", gate=wall, oracle_k=14), BRIDGE)
    assert near(r["speedup"], 30 / (1 + 2 * CD + BC)) and "bridge" in cs.describe(r["policy"])
    try:
        cs.simulate(synth(33, yes, no), dict(kind="bridge", gate=wall))
        raise AssertionError("a gate without a recorded confidence must fail")
    except ValueError:
        pass


def test_bridge_knee():
    raw = synth(92, lambda t, j: j < 6, no)  # right for exactly 6 slots, then wrong; 76 records have 16 true tokens
    conf = [0.99] * 6 + [0.1] * 9  # c_4 = 0.961, c_6 = 0.941, c_8 = 0.0094, c_14 = 9.4e-9
    for r in raw["prompts"][0]:
        r["conf"] = torch.tensor(conf)
    tr = cs.load(raw)
    o = cs.bridge_oracle(tr)
    for row in o["rows"]:
        k = row["k"]
        if k <= 6:  # block 2 gives 6 again and replaces the 6 - k tokens block 1 still had
            assert (row["n"], row["survive"], row["t2"], row["tail"], row["delta_hit"]) == (76 - k, 1.0, 6, 6 - k, k)
        else:
            assert (row["n"], row["survive"], row["t2"], row["delta_hit"]) == (76 - k, 0.0, None, None) and near(row["ratio"], 1.0)
    assert o["wall"]["survive"] == 0.0 and (o["knee"]["n"], o["knee"]["g"], o["knee"]["delta_hit"]) == (62, 1.0, 6)
    knee = dict(family="knee", tau=0.5, kmin=4, tail=None)
    assert cs.bridge_point(conf, knee) == 6 and cs.bridge_point(conf, dict(knee, tau=0.95)) == 4
    assert cs.bridge_point(conf, dict(knee, kmin=8)) == 0 and cs.bridge_point(conf, dict(knee, tau=0.97)) == 0
    assert cs.bridge_point(conf, dict(knee, tail=0.5)) == 6  # the confidence collapses after slot 6
    assert cs.bridge_point([0.99] * 15, knee) == 14 and cs.bridge_point([0.99] * 15, dict(knee, tail=0.5)) == 0  # no collapse
    assert cs.bridge_point([0.99] * 14 + [0.4], dict(knee, tail=0.5)) == 14
    assert cs.bridge_point(conf, dict(family="wall", tau=0.5)) == 0 and cs.bridge_point(conf, dict(family="wall", tau=1e-12)) == 14
    g = cs.bridge_gate(tr, knee)
    assert (g["n"], g["g"], g["p_hit"], g["delta_hit"], g["product"]) == (62, 1.0, 1.0, 6, 6)
    assert near(g["base_tokens"], 7) and near(g["ratio"], (13 / (CYCLE + STEP)) / (7 / CYCLE))
    assert cs.bridge_gate(tr, dict(knee, tau=0.95))["delta_hit"] == 4  # refresh at 4: block 1 would have given 2 more
    g = cs.bridge_gate(tr, dict(family="wall", tau=1e-12))  # fires at 14, where no block arrives: paid for nothing
    assert (g["g"], g["p_hit"], g["delta_hit"], g["product"]) == (1.0, 0.0, None, 0.0) and near(g["ratio"], CYCLE / (CYCLE + STEP))
    # the search finds the knee, also when it is chosen on one prompt and scored on the other
    sw = cs.bridge_sweep(dict(meta=raw["meta"], prompts=raw["prompts"] * 2))
    for goal in ("by_product", "by_ratio"):
        e = sw[goal]
        assert e["all"]["gate"]["family"] == "knee" and e["all"]["product"] == 6 and e["all"]["n"] == 124
        assert [f["tuned_on"] for f in e["folds"]] == [[0], [1]] and [f["scored_on"] for f in e["folds"]] == [[1], [0]]
        assert e["held_out"]["product"] == 6 and near(e["held_out"]["ratio"], (13 / (CYCLE + STEP)) / (7 / CYCLE))
    assert sw["gates"] == len(cs.bridge_gates()) and sw["top"][0]["product"] == 6
    assert cs.bridge_sweep(tr)["by_product"]["held_out"] is None  # one prompt: nothing to hold out
    # chain order: 6 + 6 + 1 tokens per full pass; 91 tokens are 7 such cycles, or 13 cycles of 7 without a bridge
    for pol in (dict(gate=knee), dict(oracle_k=6), dict(oracle_k="knee")):
        r = cs.simulate(tr, dict(kind="bridge", **pol), BRIDGE)
        assert (r["tokens"], r["full_passes"], r["draft_passes"], r["fast_passes"]) == (91, 7, 14, 7), pol
        assert near(r["speedup"], 13 / (1 + 2 * CD + BC)) and (r["g"], r["p_hit"], r["delta_hit"]) == (1.0, 1.0, 6)
    base = speed(tr, cs.plain())
    r = cs.simulate(tr, dict(kind="bridge", oracle_k=8), BRIDGE)  # no block survives to 8: the oracle never fires
    assert (r["g"], r["p_hit"], r["fast_passes"]) == (0.0, None, 0)
    assert all(r[k] == base[k] for k in ("tokens", "full_passes", "draft_passes", "full_accept", "speedup"))
    r = cs.simulate(tr, dict(kind="bridge", gate=dict(family="wall", tau=1e-12)), BRIDGE)
    assert (r["full_passes"], r["draft_passes"], r["fast_passes"]) == (13, 26, 13) and near(r["speedup"], 7 / (1 + 2 * CD + BC))
    assert (r["g"], r["p_hit"], r["delta_hit"], r["product"]) == (1.0, 0.0, None, 0.0) and near(r["full_accept"], base["full_accept"])


def test_bridge_tree():
    # 3 right slots; the true token of slot 3 is among the candidates and the lattice gets 4 more right: 3 + 1 + 4
    raw = synth(100, lambda t, j: j < 3, no, cont=4, conf=0.99)
    tr = cs.load(raw)
    assert cs.tree_len(tr.prompts[0].at[0]) == 8 and tr.prompts[0].at[0].m == 3
    r = cs.simulate(tr, dict(kind="tree"), BRIDGE)  # 8 + 1 tokens per full pass, no bridge pass
    assert (r["tokens"], r["full_passes"], r["draft_passes"], r["fast_passes"]) == (99, 11, 11, 0)
    assert near(r["speedup"], 9 / (1 + CD)) and r["g"] == 0.0 and "tree" in cs.describe(r["policy"])
    o = cs.bridge_oracle(tr, tree=True)  # the bridged rows hold the branch that turns out right
    for row in o["rows"]:
        k = row["k"]
        if k <= 8:
            assert (row["n"], row["survive"], row["t2"], row["tail"], row["delta_hit"]) == (84 - k, 1.0, 8, 8 - k, k)
            assert near(row["base_tokens"], 9)
        else:
            assert row["survive"] == 0.0 and row["delta_hit"] is None
    assert all(row["survive"] == 0.0 for row in cs.bridge_oracle(tr, tree=True, branch="greedy")["rows"])  # the greedy row breaks at 3
    assert all(row["survive"] == 0.0 and near(row["base_tokens"], 4) for row in cs.bridge_oracle(tr)["rows"])
    g = cs.bridge_gate(tr, dict(family="wall", tau=0.5), tree=True)  # confident to the end, wrong after 8
    assert (g["g"], g["p_hit"], g["product"]) == (1.0, 0.0, 0.0) and near(g["base_tokens"], 9)
    off = synth(100, lambda t, j: j < 3, no, cont=4)
    for rec in off["prompts"][0]:  # the true token is not a candidate: the tree adds nothing
        rec["in_cand"] = torch.zeros_like(rec["in_cand"])
    assert cs.tree_len(cs.load(off).prompts[0].at[0]) == 3
    assert near(cs.simulate(off, dict(kind="tree"), BRIDGE)["speedup"], speed(off, cs.plain())["speedup"])
    # chain order: 8 tokens of block 1's tree, 8 of block 2's and the free one; 102 tokens are 6 such cycles
    tr = cs.load(synth(103, lambda t, j: j < 3, no, cont=4))
    r = cs.simulate(tr, dict(kind="bridge", tree=True, oracle_k=8), BRIDGE)
    assert (r["tokens"], r["full_passes"], r["draft_passes"], r["fast_passes"]) == (102, 6, 12, 6)
    assert near(r["speedup"], 17 / (1 + 2 * CD + BC)) and (r["g"], r["p_hit"], r["delta_hit"]) == (1.0, 1.0, 8)
    r = cs.simulate(tr, dict(kind="bridge", tree=True, oracle_k=8, branch="greedy"), BRIDGE)  # the greedy row never gets to 8
    assert r["fast_passes"] == 0 and near(r["speedup"], cs.simulate(tr, dict(kind="tree"), BRIDGE)["speedup"])
    for bad in (dict(kind="tree"), dict(kind="bridge", tree=True, oracle_k=4)):  # no candidate lattice in these traces
        try:
            cs.simulate(synth(33, yes, no), bad)
            raise AssertionError(bad)
        except ValueError:
            pass


def test_bridge_stride_and_cli():
    lead = {0: 2, 2: 0, 4: 4, 6: 0}  # leading right slots by recorded position; 8 tokens to produce
    tr = cs.load(synth(9, lambda t, j: j < lead[t], no, stride=2))
    p = tr.prompts[0]
    assert [p.recs[i].t for i in (p.near[3], p.late[3], p.near[4], p.late[4])] == [2, 4, 4, 4] and 3 not in p.at
    early = cs.simulate(tr, dict(kind="bridge", gate=None, borrow="earlier"), BRIDGE)  # 3 tokens, 1 (record 2), 4
    late = cs.simulate(tr, dict(kind="bridge", gate=None, borrow="later"), BRIDGE)  # 3 tokens, 5 (record 4)
    assert (early["tokens"], early["full_passes"]) == (8, 3) and (late["tokens"], late["full_passes"]) == (8, 2)
    base = speed(tr, cs.plain())  # without a gate the earlier rule is drafter + full as it always was
    assert all(early[k] == base[k] for k in ("tokens", "full_passes", "draft_passes", "full_accept", "speedup"))
    try:
        cs.simulate(tr, dict(kind="bridge", gate=None, borrow="nearest"))
        raise AssertionError("an unknown stand-in rule must fail")
    except ValueError:
        pass
    # every second position recorded, perfect drafter: k = 15 has no record and is bracketed by its neighbours
    raw = synth(129, yes, no, conf=0.99, stride=2, cont=0)
    tr = cs.load(raw)
    o = cs.bridge_oracle(tr)
    assert [(row["n"], row["delta_hit"]) for row in o["rows"]] == [(57 - k // 2, k) for k in cs.BRIDGE_KS]
    w = o["wall"]  # the draft one token earlier loses a slot (14); the one one token later is credited a 16th token
    assert (w["n"], w["survive"], w["delta_low"], w["delta_high"], w["delta_high_capped"], w["exact"]) == (49, 1.0, 14, 16, 15, False)
    g = cs.bridge_gate(tr, dict(family="wall", tau=0.5, k=15))
    assert (g["n"], g["g"], g["p_hit"], g["delta_hit"], g["delta_hit_high"], g["delta_hit_capped"]) == (49, 1.0, 1.0, 14, 16, 15)
    assert cs.bridge_gate(tr, dict(family="wall", tau=0.5))["n"] == 50 and "delta_hit_high" not in cs.bridge_gate(tr, dict(family="wall", tau=0.5))
    quiet = cs.bridge_report(synth(129, yes, no), log=lambda *a: None)  # no confidence, no lattice: oracle gates only
    assert list(quiet["modes"]) == ["1A"] and quiet["modes"]["1A"]["sweep"] is None
    assert quiet["modes"]["1A"]["part_a"]["go_in_sample"] == "n/a" and quiet["modes"]["1A"]["part_a"]["stop_applies"] is False
    with tempfile.TemporaryDirectory() as td:  # the command line
        torch.save(dict(meta=raw["meta"], prompts=raw["prompts"] * 2), f"{td}/traces.pt")
        buf = io.StringIO()
        with redirect_stdout(buf):
            cs.main([f"{td}/traces.pt", "--bridge", "--out", f"{td}/bridge.json"])
        text, saved = buf.getvalue(), json.loads(Path(f"{td}/bridge.json").read_text())
        assert list(saved) == ["bridge"] and list(saved["bridge"]["modes"]) == ["1A", "1B", "1B_greedy"]
        assert "Mode 1A" in text and "Mode 1B" in text and text.count("Part A, GO") == 3 and text.count("Part A, STOP") == 3
        a = saved["bridge"]["modes"]["1A"]
        assert a["oracle"]["rows"][-1]["delta_hit"] == 14 and a["sweep"]["by_product"]["all"]["gate"]["family"] == "wall"
        assert a["sweep"]["by_product"]["held_out"]["product"] == 14 and a["part_a"]["go_held_out"] == "met"
        assert a["part_a"]["stop_applies"] is False and saved["bridge"]["sanity"]["accept"] == 1.0
        for rule in ("earlier", "later"):  # 14 + 15 + 1 tokens per cycle against 16; the fifth cycle runs into the
            run = a["replay"][rule]["runs"][0]  # end of the recording: its bridge is paid for and gains nothing
            assert near(a["replay"][rule]["base"]["tokens_per_full_pass"], 16) and run["result"]["p_hit"] == 0.8
            assert near(run["result"]["tokens_per_full_pass"], 128 / 5) and run["result"]["fast_passes"] == 10
            assert near(run["ratio"], (128 / (5 + 10 * cs.DRAFT_COST + 5 * BC)) / (16 / CYCLE))


# --------------------------------------------------------------------------- #
# The Lazy-KV replay (consensus tokens emitted without a full pass)
# --------------------------------------------------------------------------- #
def counts(r):
    return r["tokens"], r["full_passes"], r["fast_passes"], r["draft_passes"]


def lazy_counts(r):
    return r["lazy_commits"], r["budget_hits"], r["scrubs"], r["lazy_tokens"], r["lazy_wrong"]


def test_lazy_perfect():
    # perfect drafter, perfect confident fast mode (gap 0.85): every walk accepts all 15 drafted tokens.
    # max_lazy 32: commit 15 (15 lazy), commit 15 (30 lazy), then 30 + 15 >= 32: the budget is hit, 15 more tokens are
    # emitted lazily and the full pass (nothing of the draft is left to check) adds its own token.
    # One stretch = 46 tokens for 1 full pass and 3 drafter + 3 fast passes; 92 tokens are two stretches
    r = speed(synth(93, yes, yes, conf=0.99), cs.lazy(KEY, tau_agree=0.3, min_lazy=2, max_lazy=32))
    assert counts(r) == (92, 2, 6, 6) and lazy_counts(r) == (4, 2, 2, 90, 0)
    assert r["agreement"] == 1.0 and r["lazy_right"] == 90 and near(r["lazy_share"], 90 / 92) and r["lazy_accuracy"] == 1.0
    assert near(r["speedup"], 46 / (1 + 3 * (CD + CF))) and near(r["passes_per_128"]["full"], 128 * 2 / 92)
    assert near(r["passes_per_128"]["fast"], 128 * 6 / 92) and near(r["tokens_per_full_pass"], 46)
    # drafter + full on the same tokens: 16 per full pass, 5 cycles and one of 12 tokens
    assert (r["base"]["tokens"], r["base"]["full_passes"], r["base"]["draft_passes"]) == (92, 6, 6)
    assert near(r["base"]["speedup"], 92 / (6 * (1 + CD))) and near(r["vs_draft"], r["speedup"] / r["base"]["speedup"])
    assert "lazy fast=0.25" in cs.describe(r["policy"]) and "max_lazy=32" in cs.describe(r["policy"])
    # max_lazy 16: commit 15, then 15 + 15 >= 16: 15 more and the full pass: 31 tokens per full pass
    r = speed(synth(94, yes, yes), cs.lazy(KEY, max_lazy=16))
    assert counts(r) == (93, 3, 6, 6) and lazy_counts(r) == (3, 3, 3, 90, 0) and near(r["speedup"], 31 / (1 + 2 * (CD + CF)))
    # max_lazy 8: the budget is hit in every cycle: 15 lazy tokens and the full model's own one per full pass
    r = speed(synth(97, yes, yes), cs.lazy(KEY, max_lazy=8))
    assert counts(r) == (96, 6, 6, 6) and lazy_counts(r) == (0, 6, 6, 90, 0) and near(r["speedup"], 16 / (1 + CD + CF))
    # 128 tokens: two stretches of 46, then 15 + 15 + 6 lazy tokens reach the end of the prompt.  They still need
    # their full pass (a longer text would): one more full pass is charged unless final_scrub is off
    tr = synth(129, yes, yes)
    r = speed(tr, cs.lazy(KEY, max_lazy=32))
    assert counts(r) == (128, 3, 9, 9) and lazy_counts(r) == (6, 3, 3, 126, 0) and near(r["speedup"], 128 / (3 + 9 * (CD + CF)))
    r = speed(tr, cs.lazy(KEY, max_lazy=32, final_scrub=False))
    assert counts(r) == (128, 2, 9, 9) and lazy_counts(r) == (6, 3, 2, 126, 0) and "no full pass at the end" in cs.describe(r["policy"])
    # every second position recorded: the stand-in records have the same pattern, nothing changes
    for rule in ("earlier", "later"):
        r = speed(synth(93, yes, yes, stride=2), cs.lazy(KEY, max_lazy=32, borrow=rule))
        assert counts(r) == (92, 2, 6, 6) and r["agreement"] == 1.0
    for bad in (dict(borrow="nearest"), dict(gate="sometimes"), dict(min_lazy=0)):
        try:
            speed(tr, cs.lazy(KEY, **bad))
            raise AssertionError(bad)
        except ValueError:
            pass


def test_lazy_repeats_a_wrong_draft():
    # 3 right drafted tokens, then a wrong one; fast mode repeats every drafted token with gap 0.85
    tr = synth(100, lambda t, j: j < 3, lambda t, j: "draft")
    # each walk accepts 4 tokens, the last one wrong (the replay's walk ends there).  Commits at 0, 4, .., 24 lazy
    # tokens (7 commits), then 28 + 4 >= 32: 4 more are emitted and the full pass adds its own token (the draft
    # after the wrong token is wrong).  One stretch = 33 tokens, 8 of them wrong, 8 drafter + 8 fast passes
    r = speed(tr, cs.lazy(KEY, tau_agree=0.3, min_lazy=2, max_lazy=32))
    assert counts(r) == (99, 3, 24, 24) and lazy_counts(r) == (21, 3, 3, 96, 24)
    assert near(r["agreement"], 1 - 24 / 99) and r["lazy_right"] == 72 and near(r["lazy_accuracy"], 0.75)
    assert r["lazy_cut"] == 0 and r["agreement_low"] == r["agreement"]  # every wrong token was emitted and counted
    assert near(r["speedup"], 33 / (1 + 8 * (CD + CF)))
    # gap 0.85 is below tau_agree 0.9, but p_fast(drafted) = 0.925 passes tau_prob 0.9: the same walk
    assert lazy_counts(speed(tr, cs.lazy(KEY, tau_agree=0.9, tau_prob=0.9))) == (21, 3, 3, 96, 24)
    # neither threshold passes: nothing is accepted, the raw draft goes to the full model, the fast pass is wasted
    r = speed(tr, cs.lazy(KEY, tau_agree=0.9, tau_prob=0.95))
    assert counts(r) == (99, 25, 25, 25) and lazy_counts(r) == (0, 0, 0, 0, 0) and r["agreement"] == 1.0
    assert near(r["speedup"], 99 / (25 * (1 + CD + CF))) and r["lazy_accuracy"] is None
    # min_lazy 5: 4 accepted tokens are too few, the walk did not end with an override: the raw draft is checked,
    # so the wrong token is never emitted
    r = speed(tr, cs.lazy(KEY, min_lazy=5))
    assert counts(r) == (99, 25, 25, 25) and r["lazy_wrong"] == 0 and r["agreement"] == 1.0
    # ... in the replay.  The real walk goes on past the wrong token and may still commit it: these walks are
    # counted as cut (24: the cycle at position 96 has 3 tokens left and no wrong one), and agreement_low takes
    # each of them as one error
    assert r["lazy_cut"] == 24 and near(r["agreement_low"], 1 - 24 / 99)
    # a walk that stops before the wrong token (no consensus at slot 3) is not a cut walk
    stop = speed(synth(100, lambda t, j: j < 3, lambda t, j: j < 3), cs.lazy(KEY, min_lazy=5))
    assert counts(stop) == (99, 25, 25, 25) and stop["lazy_cut"] == 0 and stop["agreement_low"] == 1.0
    # a pre-gate with hindsight runs no fast pass in such a cycle: then it is drafter + full
    r = speed(tr, cs.lazy(KEY, min_lazy=5, gate="oracle"))
    assert counts(r) == (99, 25, 0, 25) and near(r["vs_draft"], 1.0) and "hindsight" in cs.describe(r["policy"])
    assert r["lazy_cut"] == 0  # no fast pass, no walk


def test_lazy_never_accepts():
    # thresholds that never accept: tokens and full passes are those of drafter + full, plus one fast pass per cycle
    tr = synth(129, lambda t, j: j < (t * 3 + 1) % 5, lambda t, j: (t + j) % 3 != 0, conf=0.9, stride=2)
    for rule, base in (("earlier", speed(tr, cs.plain())), ("later", cs.simulate(tr, dict(kind="bridge", gate=None, borrow="later"), BRIDGE))):
        r = speed(tr, cs.lazy(KEY, tau_agree=0.99, borrow=rule))
        assert counts(r) == (base["tokens"], base["full_passes"], base["full_passes"], base["draft_passes"]), rule
        assert lazy_counts(r) == (0, 0, 0, 0, 0) and r["agreement"] == 1.0
        assert near(r["cost"], base["cost"] + base["full_passes"] * CF) and near(r["base"]["speedup"], base["speedup"])
        assert near(r["vs_draft"], base["cost"] / r["cost"])
        # the pre-gate fires in every cycle (confidence 0.9 < 0.95): no fast pass at all, exactly drafter + full
        r = speed(tr, cs.lazy(KEY, tau_agree=0.0, tau_hard=0.95, borrow=rule))
        assert counts(r) == (base["tokens"], base["full_passes"], 0, base["draft_passes"]), rule
        assert near(r["speedup"], base["speedup"]) and near(r["vs_draft"], 1.0) and r["lazy_tokens"] == 0
    assert base["full_passes"] != speed(tr, cs.plain())["full_passes"]  # the two stand-in rules do differ on this trace


def test_lazy_pregate():
    raw = synth(93, yes, yes, conf=0.9)
    for r in raw["prompts"][0]:
        if r["t"] >= 46:
            r["conf"][0] = 0.2
    # one lazy stretch of 46 tokens (1 full, 3 fast, 3 drafter passes); from position 46 on the drafter is unsure
    # about its first slot: no fast pass, the raw draft is checked: 16, 16 and the last 14 tokens
    r = speed(raw, cs.lazy(KEY, tau_hard=0.5, max_lazy=32))
    assert counts(r) == (92, 4, 3, 6) and lazy_counts(r) == (2, 1, 1, 45, 0)
    assert counts(speed(raw, cs.lazy(KEY, tau_hard=0.2, max_lazy=32))) == (92, 2, 6, 6)  # 0.2 is not below 0.2: never fires
    assert counts(speed(raw, cs.lazy(KEY, tau_hard=0.95, max_lazy=32))) == (92, 6, 0, 6)  # always fires: drafter + full
    # the pre-gate with lazy tokens outstanding: its full pass scrubs them.  Unsure at positions 15 .. 30:
    # 0: commit 15; 15: gate, full pass + scrub, 16 tokens; 31: commit 15; 46: commit 15; 61: budget hit, 15 lazy
    # tokens + 1; 77: commit 15, the prompt ends with them outstanding: one more full pass
    raw = synth(93, yes, yes, conf=0.9)
    for r in raw["prompts"][0]:
        if 15 <= r["t"] < 31:
            r["conf"][0] = 0.2
    r = speed(raw, cs.lazy(KEY, tau_hard=0.5, max_lazy=32))
    assert counts(r) == (92, 3, 5, 6) and lazy_counts(r) == (4, 1, 3, 75, 0)
    try:
        speed(synth(93, yes, yes), cs.lazy(KEY, tau_hard=0.5))
        raise AssertionError("tau_hard without a recorded confidence must fail")
    except ValueError:
        pass


def test_lazy_budget_and_guesses():
    # A. the drafter misses slot 2 only, fast mode has the true token everywhere (gap 0.85)
    fix = synth(69, lambda t, j: j != 2, yes)
    # override at slot 2: 3 accepted tokens per walk.  Commits at 0, 3, .., 27 lazy tokens (10 commits), then
    # 30 + 3 >= 32: 3 more, and the full pass checks nothing after an override: 34 tokens, 11 drafter + fast passes
    r = speed(fix, cs.lazy(KEY, tau_override=0.8, min_lazy=2, max_lazy=32))
    assert counts(r) == (68, 2, 22, 22) and lazy_counts(r) == (20, 2, 2, 66, 0) and r["agreement"] == 1.0
    assert near(r["speedup"], 34 / (1 + 11 * (CD + CF)))
    # stuck (3 accepted < min_lazy 10) after an override: the accepted tokens go to the full model, the override
    # last: 3 + 1 tokens per full pass; the raw draft would have given 2 + 1
    r = speed(fix, cs.lazy(KEY, tau_override=0.8, min_lazy=10))
    assert counts(r) == (68, 17, 17, 17) and lazy_counts(r) == (0, 0, 0, 0, 0) and near(r["speedup"], 4 / (1 + CD + CF))
    assert near(r["base"]["speedup"], 68 / (23 * (1 + CD)))  # drafter + full: 3 tokens per cycle, the last one 2
    # no override (gap 0.85 < 0.9): stuck walks hand over the raw draft: 3 tokens per full pass
    r = speed(fix, cs.lazy(KEY, tau_override=0.9, min_lazy=10))
    assert counts(r) == (68, 23, 23, 23) and r["lazy_tokens"] == 0
    # B. perfect drafter; fast mode agrees on slots 0..3 and then prefers a third (wrong) token
    part = synth(89, yes, lambda t, j: j < 4)
    # 4 accepted per walk: commits at 0, 4, .., 24 (7 commits), then 28 + 4 >= 32: 4 more are emitted and the full
    # pass checks the rest of the draft after them: 11 right tokens + its own: 28 + 4 + 12 = 44 tokens per full pass
    r = speed(part, cs.lazy(KEY, min_lazy=2, max_lazy=32))
    assert counts(r) == (88, 2, 16, 16) and lazy_counts(r) == (14, 2, 2, 64, 0) and near(r["speedup"], 44 / (1 + 8 * (CD + CF)))
    # with overrides fast mode pushes its wrong token: 5 accepted, the last one wrong.  Commits at 0, 5, .., 25
    # (6 commits), then 30 + 5 >= 32: 5 more, nothing to check after an override: 36 tokens, 7 of them wrong
    part = synth(73, yes, lambda t, j: j < 4)
    r = speed(part, cs.lazy(KEY, tau_override=0.8, min_lazy=2, max_lazy=32))
    assert counts(r) == (72, 2, 14, 14) and lazy_counts(r) == (12, 2, 2, 70, 14) and near(r["agreement"], 1 - 14 / 72)
    assert near(r["speedup"], 36 / (1 + 7 * (CD + CF)))
    # stuck after that wrong override: the full model gets 4 right tokens and the wrong one: 5 tokens per full pass
    # (the raw draft would have given 16); the last cycle has 2 tokens left and no override in reach
    r = speed(part, cs.lazy(KEY, tau_override=0.8, min_lazy=10))
    assert counts(r) == (72, 15, 15, 15) and lazy_counts(r) == (0, 0, 0, 0, 0) and r["agreement"] == 1.0


def test_lazy_drafter_only():
    def with_conf(raw, conf):
        for r in raw["prompts"][0]:
            r["conf"] = torch.tensor(conf)
        return raw

    # 5 right drafted tokens; the drafter is confident about 3: they are emitted unchecked, the full pass over
    # [anchor + 3 tokens] adds its own: 4 tokens per full pass, where drafter + full gets 6
    tr = with_conf(synth(97, lambda t, j: j < 5, no), [0.95] * 3 + [0.6] * 12)
    r = speed(tr, dict(kind="lazy_draft", tau_conf=0.9))
    assert counts(r) == (96, 24, 0, 24) and lazy_counts(r) == (24, 0, 0, 72, 0) and r["agreement"] == 1.0
    assert near(r["speedup"], 4 / (1 + CD)) and near(r["vs_draft"], 4 / 6) and "drafter only" in cs.describe(r["policy"])
    r = speed(tr, dict(kind="lazy_draft", tau_conf=0.9, rest=True))  # the rest of the draft is checked too: 3 + 2 + 1
    assert counts(r) == (96, 16, 0, 16) and r["lazy_tokens"] == 48 and near(r["vs_draft"], 1.0)
    assert counts(speed(tr, dict(kind="lazy_draft", tau_conf=0.9, max_lazy=2))) == (96, 32, 0, 32)  # at most 2 unchecked
    r = speed(tr, dict(kind="lazy_draft", tau_conf=0.99))  # never confident: one token per full pass
    assert counts(r) == (96, 96, 0, 96) and r["lazy_tokens"] == 0 and near(r["speedup"], 1 / (1 + CD))
    # confident about 8 slots, right in 5: the wrong sixth token is emitted (one error; the replay's cycle ends
    # there) and the full pass adds its own: 7 tokens per full pass
    tr = with_conf(synth(85, lambda t, j: j < 5, no), [0.95] * 8 + [0.6] * 7)
    for rest in (False, True):
        r = speed(tr, dict(kind="lazy_draft", tau_conf=0.9, rest=rest))
        assert counts(r) == (84, 12, 0, 12) and lazy_counts(r) == (12, 0, 0, 72, 12) and near(r["agreement"], 1 - 12 / 84)
        assert near(r["speedup"], 7 / (1 + CD))
    try:
        speed(synth(33, yes, no), dict(kind="lazy_draft", tau_conf=0.9))
        raise AssertionError("the ablation without a recorded confidence must fail")
    except ValueError:
        pass


def test_lazy_tables():
    # 3 right drafted tokens, then a wrong one that fast mode repeats.  Valid rows of a record: slots 0..3.
    # Records 0..28 have all four (3 right, 1 wrong), the last three records 3, 2 and 1 right rows
    t = cs.lazy_tables(synth(33, lambda t, j: j < 3, lambda t, j: "draft"))[KEY]
    assert t["rows"] == 122 and t["consensus"]["n"] == 122 and near(t["consensus"]["acc"], 93 / 122)
    gap = [b for b in t["by_gap"] if b["n"]]
    prob = [b for b in t["by_p"] if b["n"]]
    assert len(gap) == 1 and (gap[0]["lo"], gap[0]["hi"], gap[0]["n"]) == (0.7, 0.9, 122) and near(gap[0]["acc"], 93 / 122)
    assert len(prob) == 1 and (prob[0]["lo"], prob[0]["hi"], prob[0]["n"]) == (0.9, 1.0, 122)  # p_fast(drafted) = 0.925
    assert [(o["t"], o["n"], o["acc"]) for o in t["override"]] == [(0.85, 0, None), (0.9, 0, None), (0.95, 0, None)]
    assert list(t["reached"]) == ["0", "0.1", "0.2", "0.3", "0.5", "0.7", "0.9"]
    walk = t["reached"]["0.3"]  # gap 0.85 passes: the walk reaches every valid row and accepts it
    assert walk["rows"] == 122 and walk["accepted"]["n"] == 122 and near(walk["accepted"]["acc"], 93 / 122)
    walk = t["reached"]["0.9"]  # it does not pass: only slot 0 of each record is reached, nothing is accepted
    assert walk["rows"] == 32 and walk["consensus"]["n"] == 32 and walk["accepted"] == dict(n=0, acc=None)
    # the drafter misses slot 2 only, fast mode has the true token (gap 0.87): rows 0 and 1 are consensus rows,
    # row 2 is an override row; the rows after it are not valid.  30 records have a slot 2
    t = cs.lazy_tables(synth(33, lambda t, j: j != 2, yes, margin=0.87))[KEY]
    assert t["rows"] == 93 and t["consensus"]["n"] == 63 and t["consensus"]["acc"] == 1.0
    assert [(o["n"], o["acc"]) for o in t["override"]] == [(30, 1.0), (0, None), (0, None)]
    assert t["reached"]["0.5"]["override"][0]["n"] == 30 and t["reached"]["0.9"]["override"][0]["n"] == 0
    # a fast mode that overrules the first (right) drafted token: later rows are valid but the walk never gets there
    t = cs.lazy_tables(synth(33, yes, lambda t, j: j > 0, margin=0.87))[KEY]
    assert t["rows"] == sum(min(15, 32 - s) for s in range(32)) and t["override"][0]["n"] == 32 and t["override"][0]["acc"] == 0.0
    assert t["reached"]["0"]["rows"] == 32 and t["reached"]["0"]["consensus"]["n"] == 0


def test_lazy_positions():
    # every complete recorded position starts a cycle (77 of the 92 records have all 16 true tokens)
    r = cs.lazy_positions(synth(93, yes, yes), cs.lazy(KEY, tau_agree=0.3), COSTS)  # every cycle commits 15 tokens
    assert (r["positions"], r["tokens"], r["agreement"], r["lazy_share"]) == (77, 77 * 15, 1.0, 1.0)
    assert near(r["speedup"], 15 / (CD + CF)) and near(r["base_speedup"], 16 / (1 + CD)) and near(r["vs_draft"], r["speedup"] / r["base_speedup"])
    tr = synth(93, lambda t, j: j < 3, lambda t, j: "draft")  # 3 right tokens and a wrong one that fast mode repeats
    r = cs.lazy_positions(tr, cs.lazy(KEY, tau_agree=0.3), COSTS)  # commits of 4 tokens, one of them wrong
    assert near(r["agreement"], 0.75) and near(r["speedup"], 4 / (CD + CF)) and near(r["base_speedup"], 4 / (1 + CD))
    r = cs.lazy_positions(tr, cs.lazy(KEY, tau_agree=0.3, min_lazy=5), COSTS)  # stuck: the raw draft, 3 + 1 tokens per full pass
    assert r["agreement"] == 1.0 and r["lazy_share"] == 0.0 and near(r["speedup"], 4 / (1 + CD + CF))
    r = cs.lazy_positions(synth(93, lambda t, j: j < 3, lambda t, j: "draft", conf=0.4), cs.lazy(KEY, tau_hard=0.5), COSTS)
    assert near(r["vs_draft"], 1.0) and r["lazy_share"] == 0.0  # the pre-gate fires everywhere: drafter + full


def random_traces(seed, T=70, stride=1, prompts=2):
    """Drafts, fast-mode rows, gaps and confidences drawn at random (the same for a given seed)."""
    g = torch.Generator().manual_seed(seed)
    u = lambda: float(torch.rand((), generator=g))  # noqa: E731
    out = []
    for _ in range(prompts):
        seq, recs = [10 + t for t in range(T)], []
        for t in range(0, T - 1, stride):
            L = min(16, T - 1 - t)
            true = seq[t + 1 : t + 1 + L]
            draft, on = [], True
            for j in range(15):
                right = t + 1 + j < T and u() < (0.85 if on else 0.3)
                draft.append(seq[t + 1 + j] if right else 1)
                on = on and right
            top, pt, p2, pd = [], [], [], []
            for j in range(L):
                x = u()
                top.append(draft[j] if j < 15 and x < 0.6 else (true[j] if x < 0.85 else 2))
                pt.append(0.3 + 0.7 * u())
                p2.append((1 - pt[-1]) * u())
                if j < 15:
                    pd.append(pt[-1] if draft[j] == top[-1] else p2[-1] * u())
            ptrue = [pt[j] if top[j] == true[j] else 0.0 for j in range(L)]
            fast = dict(top=torch.tensor(top), p_top=torch.tensor(pt), p_2=torch.tensor(p2), p_true=torch.tensor(ptrue),
                        p_draft=torch.tensor(pd), cost=CF)
            recs.append(dict(t=t, anchor=seq[t], true=torch.tensor(true), draft=torch.tensor(draft),
                             conf=torch.tensor([u() for _ in range(15)]), fast={KEY: fast}, cont=None, in_cand=None))
        out.append(recs)
    return dict(meta=dict(drafter_pass_cost=CD, fast_cost={KEY: CF}, addon="x"), prompts=out)


def lazy_reference(raw, pol):
    """The loop written out token by token on the raw records, with explicit token lists: an independent count of
    what cs.simulate must give for kind="lazy".  Same conventions as the replay: a wrong lazy token ends the walk
    of its cycle, the true sequence goes on, the walk stops where the recording ends."""
    ta, tp, to = pol["tau_agree"], pol.get("tau_prob"), pol.get("tau_override")
    tot = dict(tokens=0, full=0, fast=0, draft=0, commits=0, hits=0, scrubs=0, ltok=0, lbad=0, cut=0)
    for recs in raw["prompts"]:
        by_t = {int(r["t"]): r for r in recs}
        limit = max(t + len(r["true"]) for t, r in by_t.items())  # tokens to produce
        a = lazy = 0
        while a < limit:
            dist = min(abs(t - a) for t in by_t)
            r = by_t[a - dist if (pol.get("borrow", "earlier") == "earlier" and a - dist in by_t) or a + dist not in by_t else a + dist]
            true = r["true"].tolist()[: limit - a]
            draft = r["draft"].tolist()

            def run(guesses, start):  # leading guesses that equal the true tokens from ``start`` on
                k = 0
                while k < len(guesses) and start + k < len(true) and guesses[k] == true[start + k]:
                    k += 1
                return k

            tot["draft"] += 1
            if pol.get("tau_hard") and float(r["conf"][0]) < pol["tau_hard"]:
                gain, emitted, full = run(draft, 0) + 1, 0, True
            else:
                tot["fast"] += 1
                f = r["fast"][KEY]
                top, pt, p2, pd = (f[k].tolist() for k in ("top", "p_top", "p_2", "p_draft"))
                accepted, override = [], False
                for i in range(min(len(draft), len(true))):
                    gap = pt[i] - p2[i]
                    if draft[i] == top[i] and (gap >= ta or (tp is not None and pd[i] >= tp)):
                        accepted.append(draft[i])
                        if draft[i] != true[i]:
                            break
                    elif draft[i] != top[i] and to is not None and gap >= to:
                        accepted.append(top[i])
                        override = True
                        break
                    else:
                        break
                n = len(accepted)
                if n >= pol["min_lazy"]:
                    emitted, full = n, lazy + n >= pol["max_lazy"]
                    tot["ltok"] += n
                    tot["lbad"] += sum(1 for i, tok in enumerate(accepted) if tok != true[i])
                    tot["commits" if not full else "hits"] += 1
                    gain = n + (run([] if override else draft[n:], n) + 1 if full and a + n < limit else 0)
                    full = full and a + n < limit
                else:
                    gain, emitted, full = run(accepted if override else draft, 0) + 1, 0, True
                    tot["cut"] += bool(accepted) and not override and accepted[-1] != true[n - 1]  # cut at a wrong token
            if full:
                tot["full"] += 1
                tot["scrubs"] += lazy + emitted > 0
                lazy = 0
            else:
                lazy += emitted
            a += min(gain, limit - a)
        tot["tokens"] += a
        if lazy and pol.get("final_scrub", True):
            tot["full"] += 1
            tot["scrubs"] += 1
    return tot


def test_lazy_against_reference():
    g = torch.Generator().manual_seed(5)
    pick = lambda xs: xs[int(torch.randint(len(xs), (), generator=g))]  # noqa: E731
    n = wrong = cut = 0
    for seed, stride in ((1, 1), (2, 2), (3, 2), (4, 1)):
        raw = random_traces(seed, T=64 + 7 * seed, stride=stride)
        tr = cs.load(raw)
        for _ in range(60):
            pol = cs.lazy(KEY, tau_agree=pick(cs.LAZY_GRID["tau_agree"]), tau_prob=pick(cs.LAZY_GRID["tau_prob"]),
                          tau_override=pick((None, 0.3, 0.6, 0.85)), min_lazy=pick((1, 2, 3, 5)), max_lazy=pick((4, 16, 32, 48)),
                          tau_hard=pick(cs.LAZY_GRID["tau_hard"]), borrow=pick(("earlier", "later")), final_scrub=pick((True, False)))
            r, ref = speed(tr, pol), lazy_reference(raw, pol)
            got = dict(tokens=r["tokens"], full=r["full_passes"], fast=r["fast_passes"], draft=r["draft_passes"], commits=r["lazy_commits"],
                       hits=r["budget_hits"], scrubs=r["scrubs"], ltok=r["lazy_tokens"], lbad=r["lazy_wrong"], cut=r["lazy_cut"])
            assert got == ref, (seed, pol, got, ref)
            assert near(r["agreement_low"], 1 - (ref["lbad"] + ref["cut"]) / ref["tokens"]) and r["agreement_low"] <= r["agreement"]
            n += 1
            wrong += r["lazy_wrong"]
            cut += r["lazy_cut"]
    assert wrong > 100 and cut > 30  # the random traces do make the replay emit wrong tokens, and cut walks at them
    print(f"  compressed replay = token-by-token reference in {n} random settings")


def test_lazy_sweep_and_pick():
    scored = [(0.97, 3.0), (0.99, 2.5), (0.985, 2.8), (0.99, 2.4), (1.0, 2.0), (0.99, 2.5)]
    assert cs.lazy_frontier(scored) == [0, 2, 1, 4]  # fastest first; a setting that another one beats or ties is left out
    assert cs.lazy_pick(scored, 0.99) == 1 and cs.lazy_pick(scored, 0.98) == 2 and cs.lazy_pick(scored, 0.9) == 0
    assert cs.lazy_pick(scored, 1.0) == 4 and cs.lazy_pick(scored, 1.01) is None
    raw = random_traces(7, T=80, stride=2, prompts=4)
    tr = cs.load(raw)
    grid = dict(tau_agree=(0.0, 0.3, 0.7), tau_prob=(None, 0.5, 0.9), tau_override=(None, 0.85), min_lazy=(1, 3), max_lazy=(16, 48),
                tau_hard=(0.0, 0.5))
    for rule in ("earlier", "later"):
        sw = cs.lazy_sweep(tr, grid, borrow=rule)
        k = sw["keys"][KEY]
        assert len(k["settings"]) == len(k["counts"]) == 3 * 3 * 2 * 2 * 2 * 2 and near(k["costs"]["fast"], CF)
        scored, low = cs.lazy_score(sw, KEY), cs.lazy_score(sw, KEY, low=True)
        assert any(x[0] < y[0] for x, y in zip(low, scored))  # some setting has cut walks
        for i in range(0, len(scored), 5):  # the sweep shares walks between settings; each must equal its own replay
            a, b = cs.lazy_result(sw, KEY, i), cs.simulate(tr, k["settings"][i])
            assert all(a[x] == b[x] for x in ("tokens", "full_passes", "fast_passes", "draft_passes", "lazy_tokens", "lazy_wrong", "speedup",
                                              "agreement", "vs_draft", "scrubs")), (rule, k["settings"][i])
            assert near(scored[i][0], b["agreement"]) and near(scored[i][1], b["speedup"])
            assert a["lazy_cut"] == b["lazy_cut"] and near(low[i][0], b["agreement_low"]) and near(low[i][1], b["speedup"])
        half = cs.lazy_result(sw, KEY, 3, [0, 1])  # a subset of prompts: the same as a replay of those prompts alone
        alone = cs.simulate(tr.subset([0, 1]), k["settings"][3])
        assert counts(half) == counts(alone) and near(half["vs_draft"], alone["vs_draft"])
    ora = cs.lazy_sweep(tr, dict(grid, tau_hard=(0.0,)), oracle=True)  # a hindsight pre-gate never does worse
    plain_ = cs.lazy_sweep(tr, dict(grid, tau_hard=(0.0,)))
    assert all(a[1] >= b[1] - 1e-9 for a, b in zip(cs.lazy_score(ora, KEY), cs.lazy_score(plain_, KEY)))
    assert ora["keys"][KEY]["settings"][0]["gate"] == "oracle"


def stored_runs(path, sec, noise=None, plain_runs=True):
    """A results file like results/chain.json whose run times follow ``sec`` exactly (times ``noise[i]`` if given)."""
    runs = {}
    for i in range(6):
        full, draft, f25, f12 = 30 + 3 * i, 30 + 3 * i, 9 + i * i, 14 - 2 * i
        runs[str(i)] = {
            "drafter + full": dict(full_passes=full + 7, draft_passes=draft + 7, fast_passes=0, tokens_per_full_pass=127 / (full + 7),
                                   seconds=(full + 7) * (sec["full"] + sec["draft"]), cost_units=(full + 7) * (1 + CD)),
            "drafter + fast 25% per-pass, add-on, pad + full": dict(
                full_passes=full, draft_passes=draft + i, fast_passes=f25, tokens_per_full_pass=127 / full,
                seconds=(full * sec["full"] + (draft + i) * sec["draft"] + f25 * sec["f25"]) * (noise[i] if noise else 1.0)),
            "drafter + fast 12% per-pass, add-on, pad + full": dict(
                full_passes=full + 2, draft_passes=draft + 2, fast_passes=f12, tokens_per_full_pass=127 / (full + 2),
                seconds=(full + 2) * (sec["full"] + sec["draft"]) + f12 * sec["f12"]),
        }
        if plain_runs:
            runs[str(i)]["full model only"] = dict(full_passes=127, draft_passes=0, fast_passes=0, tokens_per_full_pass=1.0,
                                                   seconds=127 * sec["full"])
    Path(path).write_text(json.dumps(dict(meta={}, runs=runs)))
    return path


def test_wall_fit():
    assert cs.fast_label("drafter + fast 12% per-pass, add-on, pad, trust 0.1 + full") == "12%, add-on"
    assert cs.fast_label("drafter + fast 25% early handover + per-pass + full") == "25%"
    assert cs.fast_label("fast 50% + full") == "50% per-token" and cs.fast_label("drafter + full") is None
    assert cs.wall_fit([]) is None and cs.wall_fit(None) is None
    sec = dict(full=0.4, draft=0.06, f25=0.25, f12=0.2)
    tr = cs.load(random_traces(3, T=60))
    with tempfile.TemporaryDirectory() as td:
        path = stored_runs(f"{td}/a.json", sec)
        fit = cs.wall_fit([path, path])  # a run that is in two files counts once
        assert fit["runs"] == 24 and fit["how"] == "steps" and not fit["poor"]
        s = fit["sec"]
        assert near(s["full"], 0.4) and near(s["draft"], 0.06) and list(s["fast"]) == ["12%, add-on", "25%, add-on"]
        assert near(s["fast"]["25%, add-on"], 0.25) and near(s["fast"]["12%, add-on"], 0.2)
        assert fit["rel_rms"] < 1e-9 and fit["worst"] < 1e-9 and near(fit["r2"], 1.0)
        assert near(fit["check"]["measured"], fit["check"]["fitted"]) and near(fit["check"]["fitted"], 0.4 * 6 * 127 / (0.46 * 267))
        assert all(near(fit["joint"][k], v) for k, v in (("full", 0.4), ("draft", 0.06), ("25%, add-on", 0.25)))  # exact data: both agree
        assert cs.wall_label(fit, tr, KEY) == "25%, add-on" and cs.wall_label(fit, tr, "0.125") == "12%, add-on"
        assert cs.wall_label(fit, tr, "0.5") is None and cs.wall_label(None, tr, KEY) is None
        # the fitted times applied to the pass counts of a replay
        r = speed(tr, cs.lazy(KEY, tau_agree=0.3))
        w = cs.wall_estimate(fit, r, "25%, add-on")
        want = r["full_passes"] * 0.4 + r["draft_passes"] * 0.06 + r["fast_passes"] * 0.25
        assert near(w["seconds"], want) and near(w["speedup"], r["tokens"] * 0.4 / want)
        base = r["base"]["full_passes"] * 0.46
        assert near(w["base_speedup"], r["tokens"] * 0.4 / base) and near(w["vs_draft"], base / want)
        assert cs.wall_estimate(fit, r, None) is None and cs.wall_estimate(None, r, "25%, add-on") is None  # no time for its fast passes
        # run times that do not follow the pass counts: the fit says so
        noisy = cs.wall_fit([stored_runs(f"{td}/b.json", sec, noise=[0.4, 1.7, 0.5, 1.6, 0.6, 1.5])])
        assert noisy["poor"] and noisy["rel_rms"] > 0.1 and near(noisy["sec"]["full"], 0.4)
        # without plain-decoding runs the steps cannot start: one joint fit, exact on exact data
        joint = cs.wall_fit([stored_runs(f"{td}/c.json", sec, plain_runs=False)])
        assert joint["how"] == "joint" and near(joint["sec"]["full"], 0.4) and near(joint["sec"]["draft"], 0.06)
        assert near(joint["sec"]["fast"]["12%, add-on"], 0.2) and joint["check"] is None and not joint["poor"]


def test_lazy_cli():
    raw = random_traces(11, T=96, stride=2, prompts=4)
    sec = dict(full=0.4, draft=0.06, f25=0.25, f12=0.2)
    with tempfile.TemporaryDirectory() as td:
        torch.save(raw, f"{td}/traces.pt")
        stored_runs(f"{td}/chain.json", sec)
        stored_runs(f"{td}/stage2.json", sec)
        buf = io.StringIO()
        with redirect_stdout(buf):
            cs.main([f"{td}/traces.pt", "--lazy", "--chain", f"{td}/chain.json", "--stage2", f"{td}/stage2.json", "--out", f"{td}/lazy.json"])
        text, saved = buf.getvalue(), json.loads(Path(f"{td}/lazy.json").read_text())
        for part in ("Lazy-KV replay", "consensus rows", "override rows", "as the walk reaches them", "wall-clock fit from 24 stored runs",
                     "drafter + full in the same replay", "ablation without fast mode", "Pareto frontier", "high fidelity", "max speed",
                     "chosen on 0-1, scored on 2-3", "chosen on 2-3, scored on 0-1", "later stand-in", "KILL SWITCH", "hindsight pre-gate",
                     "measured on the same 4 prompts: 166 full passes", "every complete recorded position as the start of a cycle",
                     "stronger pre-gates than the grid has (tau_hard in 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999",
                     "more walks were cut at a wrong token before min_lazy", "counted as one more error",
                     "=> in the grid of the plan, in the replay's own baseline", "=> with a stronger pre-gate (outside the grid)"):
            assert part in text, part
        rep = saved["lazy"]
        assert list(saved) == ["lazy"] and rep["prompts"] == 4 and rep["tokens"] == 4 * 95 and list(rep["budgets"]) == [KEY]
        assert near(rep["wall_fit"]["sec"]["fast"]["25%, add-on"], 0.25) and rep["wall_fit"]["how"] == "steps"
        b = rep["budgets"][KEY]
        assert b["settings"] == 4032 and b["wall_label"] == "25%, add-on" and set(b["points"]) == {"high fidelity", "max speed"}
        assert b["frontier"]["earlier"] and b["frontier"]["later"] and rep["tables"][KEY]["rows"] > 0
        speeds = [p["speedup"] for p in b["frontier"]["earlier"]]
        agree = [p["agreement"] for p in b["frontier"]["earlier"]]
        assert speeds == sorted(speeds, reverse=True) and agree == sorted(agree)  # a frontier: faster means less agreement
        for name, floor in cs.LAZY_POINTS:
            pt = b["points"][name]
            assert pt["floor"] == floor
            if pt["all"] is not None:  # the chosen point keeps its floor and is the fastest frontier point that does
                assert pt["all"]["agreement"] >= floor and pt["all"]["wall"] is not None
                assert near(pt["all"]["speedup"], max(p["speedup"] for p in b["frontier"]["earlier"] if p["agreement"] >= floor))
                again = cs.simulate(raw, pt["all"]["policy"])
                assert near(again["speedup"], pt["all"]["speedup"]) and again["lazy_wrong"] == pt["all"]["lazy_wrong"]
        ks = rep["kill_switch"]
        assert ks["floor"] == 0.98 and set(ks["budgets"]) == {KEY} and len(ks["variants"]) == 2
        assert set(ks["positions"][KEY]) == {"0.98", "0.99"} and near(rep["base"]["measured_same_prompts"][1], 4 * 127 / (166 * (1 + CD)))
        assert ks["any_in_sample"] == bool(ks["budgets"][KEY] and ks["budgets"][KEY]["beats_replay"])
        # the second sweep: the same knobs with the stronger pre-gates, its own points and its own answer
        assert rep["grid_stronger_gate"]["tau_hard"] == list(cs.LAZY_HARD_MORE) and rep["grid_stronger_gate"]["min_lazy"] == [1, 2, 3]
        assert set(b["stronger_gate"]) == {"high fidelity", "max speed"} and set(ks["stronger_gate"]) == {KEY}
        for name, floor in cs.LAZY_POINTS:
            pt = b["stronger_gate"][name]
            if pt["all"] is not None:
                assert pt["all"]["agreement"] >= floor and pt["all"]["policy"]["tau_hard"] in cs.LAZY_HARD_MORE
                again = cs.simulate(raw, pt["all"]["policy"])
                assert near(again["speedup"], pt["all"]["speedup"]) and again["lazy_cut"] == pt["all"]["lazy_cut"]
        sg = ks["stronger_gate"][KEY]
        assert ks["any_stronger_gate"] == bool(sg and sg["beats_replay"]) and ks["any_stronger_gate_later"] == bool(sg and sg["beats_replay_later"])
        assert ("(outside the grid): earlier stand-in: YES" in text) == ks["any_stronger_gate"]
        assert set(ks["cut_as_errors"]) == {f"grid, fast {KEY}", f"stronger pre-gate, fast {KEY}"}
        for v in ks["cut_as_errors"].values():
            assert v is None or v["agreement_low"] >= 0.98
        assert ("in the replay's own baseline: YES" in text) == ks["any_in_sample"]
        buf = io.StringIO()  # without stored runs: cost-model figures only
        with redirect_stdout(buf):
            cs.main([f"{td}/traces.pt", "--lazy"])
        assert "wall-clock: no fit" in buf.getvalue() and "wall est." not in buf.getvalue() and "KILL SWITCH" in buf.getvalue()


# --------------------------------------------------------------------------- #
# The recorder on tiny models
# --------------------------------------------------------------------------- #
def tiny_setup():
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    from glimmer_moe.dflash2 import DFlash2Model
    from glimmer_moe.mlp import MoE
    from tests.test_dflash2 import CFG

    torch.manual_seed(0)
    text = dict(
        vocab_size=512, hidden_size=64, intermediate_size=192, num_hidden_layers=8, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, sliding_window=16, max_position_embeddings=512,
        bos_token_id=0, eos_token_id=1, pad_token_id=2, initializer_range=0.2,
    )
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)
    mcfg = MuseGlimmerConfig(text_config=text, vision_config=vision, out_hidden_size=128, projector_hidden_size=64,
                             image_token_id=510, video_token_id=509)
    main = MuseGlimmerForConditionalGeneration(mcfg).eval()
    prompts = [torch.randint(3, 500, (24,)), torch.randint(3, 500, (19,))]
    longs = [main.generate(p[None], max_new_tokens=72, do_sample=False, eos_token_id=None, pad_token_id=2)[0] for p in prompts]
    moe = MoE(main, n_groups=8)
    for b in moe.blocks:
        b.router_w = torch.randn_like(b.router_w)
    drafter_model = DFlash2Model(replace(CFG, sliding_window=16)).eval()
    return main, moe, drafter_model, prompts, longs


def oracle_class(long):
    """A drafter whose first few guesses are the true continuation; how many depends only on the position, so
    the recorder and a real chain run see the same drafts."""
    from glimmer_moe.dflash2 import DFlash2Drafter

    class Oracle(DFlash2Drafter):
        def draft(self, anchor, n=0):
            toks, passes, processed = super().draft(anchor, n)
            if self.snap is None:  # all context verified: the anchor is the greedy token right after it
                assert anchor == int(long[self.n_ctx]), "the walk and the drafter context are out of step"
            true = long[self.n_ctx + 1 : self.n_ctx + self.block]
            good = min((self.n_ctx * 7 + 3) % self.block, len(true))
            toks = toks.clone()
            toks[:good] = true[:good]
            self.at = self.n_ctx  # index of the anchor in ``long``
            return toks, passes, processed

        def continuation(self, slot, token):
            """After the true token at ``slot``: a few true tokens (how many depends on the position), then a wrong one."""
            base = self.at + 1 + slot
            if base >= len(long) or int(token) != int(long[base]):
                return torch.empty(0, dtype=torch.long)
            tail = long[base + 1 : base + 1 + (self.at + slot) % 4].tolist() + [1]
            return torch.tensor(tail[: self.block - 2 - slot], dtype=torch.long)

    return Oracle


@torch.no_grad()
def test_collect_on_tiny_models():
    try:
        import transformers

        transformers.MuseGlimmerForConditionalGeneration
    except (ImportError, AttributeError):
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    import collect_traces as ct

    from glimmer_moe.cascade import Chain
    from glimmer_moe.dflash2 import DFlash2Drafter

    main, moe, drafter_model, prompts, longs = tiny_setup()
    prompt, long = prompts[0], longs[0]
    P = prompt.numel()
    true = long[P:]  # 72 greedy tokens
    cfgs = {"0.5": dict(keep=moe.schedule(0.5), scope="pass"), "1.0": dict(keep=moe.schedule(1.0), scope="pass")}
    Oracle = oracle_class(long)

    recs, info = ct.collect(main, moe, Oracle(drafter_model, main, moe.p_token), prompt, true, cfgs)
    assert info["walk_mismatch"] == 0 and info["positions"] == len(recs) == 71
    assert info["conf_source"] in ("last_conf", "lattice")
    assert [r["t"] for r in recs] == list(range(71))
    for r in recs:
        t, L = r["t"], min(8, 71 - r["t"])
        assert r["anchor"] == int(true[t]) and torch.equal(r["true"], true[t + 1 : t + 1 + L])
        assert r["draft"].shape == (7,) and r["conf"].shape == (7,) and bool(((r["conf"] > 0) & (r["conf"] <= 1)).all())
        good = min(((P + t) * 7 + 3) % 8, L)
        assert torch.equal(r["draft"][:good], true[t + 1 : t + 1 + good])  # the drafted slots line up with the true tokens
        assert r["in_cand"].shape == r["cont"].shape == (min(7, L),) and r["in_cand"].dtype == torch.bool
        for j in range(min(7, L)):  # the oracle's continuation: (P + t + j) % 4 true tokens, cut by the block and the end
            want = min((P + t + j) % 4, 6 - j, 70 - t - j)
            assert want <= int(r["cont"][j]) <= want + 1, (t, j, r["cont"])
        full, half = r["fast"]["1.0"], r["fast"]["0.5"]
        assert full["top"].shape == (L,) and half["p_draft"].shape == (min(7, L),)
        # every expert on is the full model: its top token is the greedy token on every row
        assert torch.equal(full["top"], r["true"]) and torch.equal(full["p_true"], full["p_top"])
        assert bool((half["p_top"] >= half["p_2"]).all()) and bool((half["p_true"] <= half["p_top"] + 1e-6).all())
        same = r["draft"][: min(7, L)] == r["true"][: min(7, L)]
        assert torch.allclose(full["p_draft"][same], full["p_true"][: min(7, L)][same])
        assert half["cost"] < full["cost"]
    assert any(not torch.equal(r["fast"]["0.5"]["top"], r["true"]) for r in recs), "fast mode at 50% should differ somewhere"

    # the shape of the walk does not matter: one full pass per position, or 5 or 16 positions per pass
    for walk in (1, 5):
        other, info2 = ct.collect(main, moe, Oracle(drafter_model, main, moe.p_token), prompt, true, cfgs, walk=walk)
        assert info2["walk_mismatch"] == 0 and len(other) == len(recs)
        for a, b in zip(recs, other):
            assert torch.equal(a["draft"], b["draft"]) and torch.allclose(a["conf"], b["conf"], atol=1e-3)
            for k in cfgs:
                assert torch.equal(a["fast"][k]["top"], b["fast"][k]["top"]), (walk, a["t"], k)
                assert torch.allclose(a["fast"][k]["p_top"], b["fast"][k]["p_top"], atol=1e-4)
                assert torch.allclose(a["fast"][k]["p_true"], b["fast"][k]["p_true"], atol=1e-4)

    # the plain drafter's recorded proposals equal those of a fresh drafter given the exact context from scratch
    plain_recs, _ = ct.collect(main, moe, DFlash2Drafter(drafter_model, main, moe.p_token), prompt, true, {}, stride=3)
    assert [r["t"] for r in plain_recs] == list(range(0, 71, 3)) and all(r["fast"] == {} for r in plain_recs)
    hs = main(input_ids=long[None], output_hidden_states=True).hidden_states
    for r in plain_recs[::5]:
        fresh = DFlash2Drafter(drafter_model, main, moe.p_token)
        n = P + r["t"]
        fresh.sync(long[:n].tolist(), torch.cat([hs[i + 1][0, :n] for i in fresh.hidden_layers], dim=-1), 0, True)
        assert torch.equal(fresh.draft(int(true[r["t"]]))[0], r["draft"]), r["t"]
    # ... and the fast passes in between leave the drafter's context alone (it must never see fast-mode states)
    mixed, _ = ct.collect(main, moe, DFlash2Drafter(drafter_model, main, moe.p_token), prompt, true, cfgs, stride=3)
    assert len(mixed) == len(plain_recs) and all(torch.equal(a["draft"], b["draft"]) for a, b in zip(plain_recs, mixed))
    assert all(torch.allclose(a["conf"], b["conf"], atol=1e-5) for a, b in zip(plain_recs, mixed))

    # the replay against real chain runs.  Drafter + full is replayed exactly; so is the chain when fast mode
    # runs every expert (then it is the full model and none of the approximations applies)
    traces = dict(meta=dict(drafter_pass_cost=0.2, fast_cost={"0.5": 0.6, "1.0": 1.0}), prompts=[recs])
    N = 48
    out, led = Chain(main, moe, drafter=Oracle(drafter_model, main, moe.p_token)).generate(prompt, max_new_tokens=N)
    assert torch.equal(out, long[: P + N])
    sim = cs.simulate(traces, cs.plain(), max_tokens=N)
    assert (sim["tokens"], sim["full_passes"], sim["draft_passes"]) == (led.generated, led.full_passes, led.draft_passes)
    assert abs(sim["full_accept"] - led.full_ok / led.full_checked) < 1e-9 and max(led.accepted_per_full) > 3
    assert abs(sim["cost"] - (led.full_passes + 0.2 * led.draft_passes)) < 1e-9
    for chunk, margin in ((12, 0.0), (5, 0.0), (12, 0.2)):
        out, led = Chain(main, moe, drafter=Oracle(drafter_model, main, moe.p_token), fast=cfgs["1.0"], chunk=chunk,
                         stop_margin=margin).generate(prompt, max_new_tokens=N)
        assert torch.equal(out, long[: P + N])
        sim = cs.simulate(traces, cs.today("1.0", chunk, margin), max_tokens=N)
        got = (sim["tokens"], sim["full_passes"], sim["fast_passes"], sim["draft_passes"])
        assert got == (led.generated, led.full_passes, led.fast_passes, led.draft_passes), (chunk, margin, got, led.summary())
        assert abs(sim["fast_accept"] - led.fast_ok / led.fast_checked) < 1e-9
        assert abs(sim["full_accept"] - led.full_ok / led.full_checked) < 1e-9
        print(f"  chain chunk {chunk} stop_margin {margin}: replay = real run ({led.full_passes} full, {led.fast_passes} fast, "
              f"{led.draft_passes} drafter passes)")
    import inspect

    if {"pad", "max_rounds", "skip_conf"} <= set(inspect.signature(Chain.__init__).parameters):
        tr = cs.load(traces)
        confs = sorted(sum(r.conf[:4]) / 4 for r in tr.prompts[0].recs)
        mid = round(confs[len(confs) // 2], 4)
        for chunk, margin, kw, knobs in (
            (12, 0.0, dict(pad=True, max_rounds=1), dict(pad="cont", max_rounds=1)),
            (12, 0.2, dict(pad=True), dict(pad="cont")),
            (5, 0.2, dict(pad=True, max_rounds=2), dict(pad="cont", max_rounds=2)),
            (12, 0.0, dict(skip_conf=mid), dict(skip_conf=mid)),
            (12, 0.2, dict(skip_conf=mid, pad=True, max_rounds=1), dict(skip_conf=mid, pad="cont", max_rounds=1)),
        ):
            out, led = Chain(main, moe, drafter=Oracle(drafter_model, main, moe.p_token), fast=cfgs["1.0"], chunk=chunk,
                             stop_margin=margin, **kw).generate(prompt, max_new_tokens=N)
            assert torch.equal(out, long[: P + N])
            sim = cs.simulate(tr, cs.today("1.0", chunk, margin, **knobs), max_tokens=N)
            got = (sim["tokens"], sim["full_passes"], sim["fast_passes"], sim["draft_passes"])
            assert got == (led.generated, led.full_passes, led.fast_passes, led.draft_passes), (chunk, margin, kw, got, led.summary())
            print(f"  chain chunk {chunk} stop_margin {margin} {kw}: replay = real run ({led.full_passes} full, "
                  f"{led.fast_passes} fast, {led.draft_passes} drafter passes)")
    else:
        print("  (cascade.Chain has no pad / max_rounds / skip_conf: those replays were not compared with real runs)")
    s = cs.summarize(traces)
    assert s["fast"]["1.0"]["right"] == 1.0 and s["fast"]["0.5"]["right"] < 1.0 and s["positions"] == 71

    # the command line, end to end: a tiny chain.json and prompt file, loaders replaced by the tiny models
    with tempfile.TemporaryDirectory() as td:
        moe.save(f"{td}/experts.safetensors")
        moe.detach()
        torch.save(prompts, f"{td}/prompts.pt")
        runs = {str(i): {"full model only": dict(tokens=longs[i][prompts[i].numel() :].tolist())} for i in range(2)}
        Path(f"{td}/chain.json").write_text(json.dumps(dict(meta={}, runs=runs)))
        calls, made = [], []
        old = ct.load_lm, ct.load_drafter, ct.collect, ct.MoE

        class Tracked(ct.MoE):  # remembers the controller, so that the next "load" can hand out the bare model again
            def __init__(self, model):
                super().__init__(model)
                made.append(self)

        def fake_load_lm(path, dtype="auto", device=None):
            while made:
                made.pop().detach()
            return main, None

        ct.load_lm, ct.MoE = fake_load_lm, Tracked
        ct.load_drafter = lambda path, model, p_token, device=None: DFlash2Drafter(drafter_model, model, p_token)
        ct.collect = lambda *a, **k: (calls.append(1), old[2](*a, **k))[1]
        args = ["--model", "tiny", "--experts", f"{td}/experts.safetensors", "--drafter", "tiny-drafter",
                "--chain", f"{td}/chain.json", "--prompts", f"{td}/prompts.pt", "--keep", "0.5,1.0", "--stride", "2",
                "--out", f"{td}/out/traces.pt"]
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                ct.main(args + ["--n-prompts", "1"])
                ct.main(args + ["--n-prompts", "2"])  # resumes: only the second prompt is recorded
            assert len(calls) == 2 and "resuming: 1 prompts" in buf.getvalue() and "WARNING" not in buf.getvalue()
            try:
                with redirect_stdout(io.StringIO()):
                    ct.main(args[:-4] + ["--stride", "1", "--out", f"{td}/out/traces.pt", "--n-prompts", "2"])
                raise AssertionError("other settings on the same file must be refused")
            except SystemExit:
                pass
        finally:
            ct.load_lm, ct.load_drafter, ct.collect, ct.MoE = old
        saved = torch.load(f"{td}/out/traces.pt")
        meta = saved["meta"]
        assert len(saved["prompts"]) == 2 and [len(p) for p in saved["prompts"]] == [36, 36] and meta["positions"] == 72
        assert meta["walk_mismatch"] == [0, 0] and meta["keeps"] == ["0.5", "1.0"] and meta["stride"] == 2 and meta["chunk"] == 8
        assert meta["fast_cost"]["0.5"] < meta["fast_cost"]["1.0"] and meta["drafter_pass_cost"] > 0
        assert meta["conf_source"] in ("last_conf", "lattice")
        assert all(r["cont"] is not None and r["in_cand"] is not None for p in saved["prompts"] for r in p)
        tr = cs.load(f"{td}/out/traces.pt")
        assert tr.keys == ["0.5", "1.0"] and tr.has_conf and tr.has_cont and [p.T for p in tr.prompts] == [72, 72]
        buf = io.StringIO()
        with redirect_stdout(buf):
            cs.main([f"{td}/out/traces.pt", "--top", "1"])
        assert "fast 0.5" in buf.getvalue() and "drafter + full" in buf.getvalue()
        print("  recorder command line: 2 prompts, 72 positions, resumed once; replay command line ran on its output")


@torch.no_grad()
def test_replay_with_a_real_fast_mode():
    """Fast mode at half and a quarter of the experts, so it really differs from the full model.  With per-token
    routing a row of a fast pass depends only on the tokens before it, and with one round per full pass every
    fast pass sits on an exact prefix: then none of the approximations applies and the replay must count the
    same tokens and passes as the real chain, whatever the other knobs are.  Also: runs to the very end of the
    recording, where only the number of full passes is exact."""
    try:
        import transformers

        transformers.MuseGlimmerForConditionalGeneration
    except (ImportError, AttributeError):
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    import collect_traces as ct

    from glimmer_moe.cascade import Chain

    main, moe, drafter_model, prompts, longs = tiny_setup()
    try:
        prompt, long = prompts[1], longs[1]
        P = prompt.numel()
        Oracle = oracle_class(long)
        # the random routers of the tiny model are right on a few percent of tokens only; choosing the neurons
        # with hindsight gives a fast mode that is right often and wrong often, which is what this test needs
        cfgs = {k: dict(keep=moe.schedule(float(k)), scope="token", selector="neuron_oracle") for k in ("0.5", "0.25")}
        recs, info = ct.collect(main, moe, Oracle(drafter_model, main, moe.p_token), prompt, long[P:], cfgs)
        assert info["walk_mismatch"] == 0
        tr = cs.load(dict(meta=dict(drafter_pass_cost=0.2, fast_cost={"0.5": 0.6, "0.25": 0.4}), prompts=[recs]))
        stats = cs.summarize(tr)["fast"]
        right = [stats[k]["right"] for k in ("0.5", "0.25")]
        assert 0.2 < right[1] < right[0] < 0.95, right
        assert all(0.1 < stats[k]["first_miss"]["fixed"] < 0.9 for k in stats), stats  # it repairs some wrong drafts, not all
        confs = sorted(sum(r.conf[:4]) / 4 for r in tr.prompts[0].recs)
        mid = round(confs[len(confs) // 2], 4)
        N, n = 48, 0
        for key, margin, trust, pad, skip in (
            ("0.5", 0.0, 0.0, False, 0.0), ("0.5", 0.2, 0.0, False, 0.0), ("0.5", 0.6, 0.0, True, 0.0), ("0.5", 0.0, 0.3, False, 0.0),
            ("0.5", 0.2, 0.05, True, 0.0), ("0.5", 0.2, 0.3, True, mid), ("0.25", 0.0, 0.0, True, 0.0), ("0.25", 0.2, 0.0, False, mid),
            ("0.25", 0.6, 0.3, False, 0.0), ("0.25", 0.0, 0.05, True, mid), ("0.25", 0.2, 0.3, True, 0.0),
        ):
            out, led = Chain(main, moe, drafter=Oracle(drafter_model, main, moe.p_token), fast=cfgs[key], chunk=12, stop_margin=margin,
                             trust=trust, pad=pad, skip_conf=skip, max_rounds=1).generate(prompt, max_new_tokens=N)
            assert torch.equal(out, long[: P + N])
            pol = cs.today(key, 12, margin, trust=trust, pad="cont" if pad else None, skip_conf=skip, max_rounds=1)
            sim = cs.simulate(tr, pol, max_tokens=N)
            got = (sim["tokens"], sim["full_passes"], sim["fast_passes"], sim["draft_passes"])
            assert got == (led.generated, led.full_passes, led.fast_passes, led.draft_passes), (pol, got, led.summary())
            assert abs(sim["full_accept"] - led.full_ok / led.full_checked) < 1e-9, (pol, sim["full_accept"], led.summary())
            n += 1
        print(f"  fast mode at 50% and 25% (top token right {right[0]:.2f} / {right[1]:.2f}), per-token routing, one round per full pass: "
              f"replay = real run in {n} settings")
        # to the last recorded token, fast mode = every expert: the full passes are exact, the rounds of the last cycle are not
        full = {"1.0": dict(keep=moe.schedule(1.0), scope="pass")}
        for T in (72, 41):
            recs, _ = ct.collect(main, moe, Oracle(drafter_model, main, moe.p_token), prompt, long[P : P + T], full)
            ends = dict(meta=dict(drafter_pass_cost=0.2, fast_cost={"1.0": 1.0}), prompts=[recs])
            for chunk, margin in ((12, 0.0), (5, 0.0), (12, 0.2)):
                out, led = Chain(main, moe, drafter=Oracle(drafter_model, main, moe.p_token), fast=full["1.0"], chunk=chunk,
                                 stop_margin=margin).generate(prompt, max_new_tokens=T)
                sim = cs.simulate(ends, cs.today("1.0", chunk, margin))
                assert (sim["tokens"], sim["full_passes"]) == (led.generated, led.full_passes) == (T - 1, led.full_passes)
                assert abs(sim["fast_passes"] - led.fast_passes) <= 16 and sim["draft_passes"] == sim["fast_passes"]
            out, led = Chain(main, moe, drafter=Oracle(drafter_model, main, moe.p_token)).generate(prompt, max_new_tokens=T)
            sim = cs.simulate(ends, cs.plain())
            assert (sim["tokens"], sim["full_passes"], sim["draft_passes"]) == (led.generated, led.full_passes, led.draft_passes)
    finally:
        moe.detach()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("ALL OK")
