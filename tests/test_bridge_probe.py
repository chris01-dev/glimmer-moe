"""The tap-fidelity probe of the context-refresh bridge (scripts/probe_bridge.py, probe.tap_fidelity) on a tiny
random Muse Glimmer with a tiny DFlash-2 drafter.  CPU only, no downloads.

What is shown:
  * with every expert on, the context-only pass gives the drafter the exact context: the second block equals
    the one drafted with exact context, pair by pair (alpha_ctx = 1 exactly),
  * with few experts the drafter really sees other context (its drafts change), and the script reports a number,
  * after every variant, and after the whole probe, stream and drafter hold exact context only,
  * the command line runs end to end, resumes per prompt and refuses a result file made with other settings.

A random drafter never drafts a right token, so the drafter used for the T2 numbers is helped by the truth: it is
right for a number of slots that depends on the position only, but a slot counts only while the real drafter pass
still proposes what it proposes with exact context.  Wrong context therefore costs right tokens, as it should.

Run:  python tests/test_bridge_probe.py        (the functions are also collectable by pytest)
"""
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

KS, STRIDE = [3, 6], 4  # the tiny drafter drafts 7 tokens per block
_S: dict = {}


def have_glimmer():
    try:
        import transformers

        transformers.MuseGlimmerForConditionalGeneration
        return True
    except (ImportError, AttributeError):
        print("  (transformers has no Muse Glimmer: skipped)")
        return False


def shared():
    """Tiny Glimmer with experts, a tiny DFlash-2, two prompts with their greedy continuations (72 tokens each)."""
    if not _S:
        from tests.test_chainsim import tiny_setup

        main, moe, dm, prompts, longs = tiny_setup()
        _S.update(main=main, moe=moe, dm=dm, prompts=prompts, longs=longs)
    return _S


def cfgs(moe):
    return {"1.0": dict(keep=moe.schedule(1.0), scope="pass"), "0.25": dict(keep=moe.schedule(0.25), scope="pass")}


def recorder_class():
    """The plain drafter; remembers what it drafts at every context length."""
    from glimmer_moe.dflash2 import DFlash2Drafter

    class Recorder(DFlash2Drafter):
        def __init__(self, *a):
            super().__init__(*a)
            self.raw = {}

        def draft(self, anchor, n=0):
            out = super().draft(anchor, n)
            self.raw[self.n_ctx] = out[0].clone()
            return out

    return Recorder


def sensitive_class(prompts, longs, raws):
    """A drafter that is right for the first g slots (g depends on the position only), as long as the real pass
    still drafts what it drafts with exact context (``raws[prompt][context length]``); the slot after is wrong."""
    import probe_bridge as pb

    from glimmer_moe.dflash2 import DFlash2Drafter

    class Sensitive(DFlash2Drafter):
        def sync(self, tokens, feats, base, verified):
            if base == 0 and verified:  # a new sequence: which prompt is it?
                self.i = next(i for i, p in enumerate(prompts) if p.tolist() == [int(t) for t in tokens])
            super().sync(tokens, feats, base, verified)

        def draft(self, anchor, n=0):
            toks, passes, processed = super().draft(anchor, n)
            long = longs[self.i]
            assert anchor == int(long[self.n_ctx]), "the walk and the drafter context are out of step"
            true = long[self.n_ctx + 1 : self.n_ctx + self.block]
            good = min((self.n_ctx * 5 + 3) % self.block, pb.lead(toks, raws[self.i][self.n_ctx]), len(true))
            toks = toks.clone()
            toks[:good] = true[:good]
            if good < len(true):
                toks[good] = (int(true[good]) + 1) % 500
            return toks, passes, processed

    return Sensitive


def raw_drafts(S, i):
    """The plain drafter's drafts along the walk of prompt i, by context length (same walk as the probe's)."""
    import probe_bridge as pb

    P = S["prompts"][i].numel()
    rec_dr = recorder_class()(S["dm"], S["main"], S["moe"].p_token)
    pb.probe_prompt(S["main"], S["moe"], rec_dr, S["prompts"][i], S["longs"][i][P:], {}, KS, stride=STRIDE)
    return rec_dr.raw


@torch.no_grad()
def test_one_position():
    """probe.tap_fidelity: exact context with every expert on, other context with few, exact state afterwards."""
    if not have_glimmer():
        return
    from glimmer_moe import probe as pr
    from glimmer_moe.dflash2 import DFlash2Drafter
    from glimmer_moe.stream import Stream

    S = shared()
    main, moe, dm = S["main"], S["moe"], S["dm"]
    prompt, long = S["prompts"][0], S["longs"][0]
    P, taps = prompt.numel(), list(dm.cfg.target_layer_ids)
    hs = main(input_ids=long[None], output_hidden_states=True).hidden_states
    feats = torch.cat([hs[i + 1][0] for i in taps], dim=-1)  # exact tap states of every token
    c = cfgs(moe)
    changed = 0
    for pos, k in ((0, 3), (5, 6), (20, 7), (33, 1), (41, 4)):
        n = P + pos
        st = Stream(main, hidden_layers=taps)
        with moe.full():
            st.feed(long[:n], last_only=True)
        st.trim()
        dr = DFlash2Drafter(dm, main, moe.p_token)
        dr.sync(long[:n].tolist(), feats[:n], 0, True)
        before = dr.draft(int(long[n]))[0]
        ref = DFlash2Drafter(dm, main, moe.p_token)  # exact context for the k tokens too
        ref.sync(long[: n + k].tolist(), feats[: n + k], 0, True)
        want = ref.draft(int(long[n + k]))[0]
        hidden = st.last_hidden

        every = pr.tap_fidelity(st, moe, dr, long[n : n + k], int(long[n + k]), c["1.0"])
        assert torch.equal(every["draft"], want), (pos, k)
        assert every["touched"] == 1.0 and every["conf"].shape == want.shape
        few = pr.tap_fidelity(st, moe, dr, long[n : n + k], int(long[n + k]), c["0.25"], base=n)
        changed += int(not torch.equal(few["draft"], want))
        assert few["touched"] == 0.25 and few["cost"] < every["cost"] < 1.0
        assert abs(few["cost"] - moe.cost_context(0.25, st.context_depth())) < 1e-12
        assert few["seconds"] > 0 and few["draft_seconds"] > 0
        plain = pr.tap_fidelity(st, moe, dr, long[n : n + k], int(long[n + k]), {})  # full mode, tapped depth only
        assert torch.equal(plain["draft"], want) and plain["touched"] == 1.0

        # everything is back: the stream is at the same exact state, the drafter has verified context only
        assert st.n == n and st.last_hidden is hidden and dr.snap is None and dr.n_ctx + sum(p.shape[0] for p in dr.pending) == n
        assert torch.equal(dr.draft(int(long[n]))[0], before)
        st2 = Stream(main, hidden_layers=taps)
        with moe.full():
            st2.feed(long[:n], last_only=True)
            st2.trim()
            assert torch.equal(st.feed(long[n : n + 5]), st2.feed(long[n : n + 5])), "the stream must be exact again"
    assert changed >= 3, "with a quarter of the experts the drafter must see other context"
    print(f"  one position: every expert on = the exact draft; a quarter of the experts changed {changed} of 5 drafts; "
          "stream and drafter exact afterwards")


@torch.no_grad()
def test_walk_pairs_and_state():
    """probe_prompt: the pairs it plans, alpha_ctx = 1 with every expert on, and the state it leaves behind."""
    if not have_glimmer():
        return
    import probe_bridge as pb

    from glimmer_moe.dflash2 import DFlash2Drafter
    from glimmer_moe.stream import Stream

    S = shared()
    main, moe, dm = S["main"], S["moe"], S["dm"]
    prompt, long = S["prompts"][0], S["longs"][0]
    P = prompt.numel()
    true = long[P:]
    T, nd = true.numel(), dm.cfg.block_size - 1
    Sensitive = sensitive_class(S["prompts"], S["longs"], {0: raw_drafts(S, 0)})
    c = cfgs(moe)

    probes, needed = pb.plan(T, nd, KS, STRIDE)
    assert list(probes) == list(range(0, T - 3 - nd, STRIDE)) and all(p + k + nd <= T - 1 for p, ks in probes.items() for k in ks)
    assert probes[0] == KS and needed == sorted(set(probes) | {p + k for p, ks in probes.items() for k in ks})
    n_pairs = {k: sum(k in ks for ks in probes.values()) for k in KS}

    a_dr, a_st = Sensitive(dm, main, moe.p_token), Stream(main, hidden_layers=list(dm.cfg.target_layer_ids))
    a = pb.probe_prompt(main, moe, a_dr, prompt, true, c, KS, stride=STRIDE, st=a_st)
    b_dr, b_st = Sensitive(dm, main, moe.p_token), Stream(main, hidden_layers=list(dm.cfg.target_layer_ids))
    b = pb.probe_prompt(main, moe, b_dr, prompt, true, {}, KS, stride=STRIDE, st=b_st)  # the untouched walk

    assert a["walk_mismatch"] == b["walk_mismatch"] == 0 and a["exact"]["t"] == needed
    assert a["exact"] == b["exact"], "the exact drafts must not depend on the fast variants in between"
    for t, got in zip(a["exact"]["t"], a["exact"]["lead"]):
        assert got == ((P + t) * 5 + 3) % (nd + 1), t  # exact context: right up to the slot the position gives
    for name in c:
        f = a["fast"][name]
        assert sorted(zip(f["pos"], f["k"])) == sorted((p, k) for p, ks in probes.items() for k in ks)
    assert len(a["times"]["draft"]) == len(needed) and len(a["times"]["full"]) >= 3 and b["fast"] == {}

    res = pb.summarize([a], list(c), KS)
    for k in KS:
        r = res["1.0"][str(k)]
        assert r["pairs"] == n_pairs[k] and r["lists"]["t2_fast"] == r["lists"]["t2_exact"], k  # pair by pair
        assert r["alpha_ctx"] == 1.0 and r["survive"]["alpha_ctx"] == 1.0 and r["first_fast"] == r["first_exact"]
        assert 0 < r["survive"]["pairs"] <= r["pairs"] and all(v == k for v in r["lists"]["k"])
        assert r["lists"]["l1"] == [((P + p) * 5 + 3) % (nd + 1) for p in r["lists"]["pos"]]
        q = res["0.25"][str(k)]
        assert q["pairs"] == r["pairs"] and q["lists"]["t2_exact"] == r["lists"]["t2_exact"]
        assert all(x <= y for x, y in zip(q["lists"]["t2_fast"], q["lists"]["t2_exact"]))
        assert 0.0 <= q["alpha_ctx"] < 1.0, "a quarter of the experts must cost right tokens on a random model"
    assert res["1.0"]["all"]["pairs"] == sum(n_pairs.values()) and res["1.0"]["all"]["alpha_ctx"] == 1.0
    tm = pb.timings([a], list(c), KS, 16, 0.151)
    assert tm["full_pass"]["seconds"] > 0 and tm["drafter_pass"]["share"] > 0 and tm["drafter_pass"]["cost_model"] == 0.151
    lo, hi = tm["context_pass"]["0.25"], tm["context_pass"]["1.0"]
    assert lo["touched"] == 0.25 and hi["touched"] == 1.0 and lo["cost_model"] < hi["cost_model"] < 1.0
    assert lo["share"] > 0 and set(lo["by_k"]) == {"3", "6"} and lo["by_k"]["3"]["n"] == n_pairs[3]

    # after the probe: both walks stand at the same place with the same exact context
    assert a_st.n == b_st.n and a_dr.snap is None and b_dr.snap is None
    a_dr._flush()
    b_dr._flush()
    assert a_dr.n_ctx == b_dr.n_ctx == a_st.n and a_dr.off == b_dr.off
    assert torch.equal(a_dr.kv[:, :, : a_dr._rows()], b_dr.kv[:, :, : b_dr._rows()]), "the drafter's context must be the exact one"
    at = a_st.n - P  # the next true token is the anchor; the plain pass, without the help from the truth
    final = [DFlash2Drafter.draft(d, int(true[at]))[0] for d in (a_dr, b_dr)]
    assert torch.equal(final[0], final[1]), "a final draft must equal the one of the untouched walk"
    with moe.full():
        assert torch.equal(a_st.feed(true[at : at + 6]), b_st.feed(true[at : at + 6])), "the stream must be the exact one"
    print(f"  one prompt: {sum(n_pairs.values())} pairs per budget, alpha_ctx 1.000 with every expert on, "
          f"{res['0.25']['all']['alpha_ctx']:.3f} with a quarter; stream and drafter exact afterwards")


@torch.no_grad()
def test_command_line():
    """The script end to end: a tiny chain.json and prompt file, the loaders replaced by the tiny models."""
    if not have_glimmer():
        return
    import probe_bridge as pb

    from tests.test_chainsim import tiny_setup

    main, moe, dm, prompts, longs = tiny_setup()  # its own models: the experts are detached and loaded again below
    S = dict(main=main, moe=moe, dm=dm, prompts=prompts, longs=longs)
    raws = {i: raw_drafts(S, i) for i in range(2)}
    Sensitive = sensitive_class(prompts, longs, raws)
    with tempfile.TemporaryDirectory() as td:
        moe.save(f"{td}/experts.safetensors")
        moe.detach()
        torch.save(prompts, f"{td}/prompts.pt")
        runs = {str(i): {"full model only": dict(tokens=longs[i][prompts[i].numel() :].tolist())} for i in range(2)}
        Path(f"{td}/chain.json").write_text(json.dumps(dict(meta={}, runs=runs)))
        calls, made = [], []
        old = pb.load_lm, pb.load_drafter, pb.probe_prompt, pb.MoE

        class Tracked(pb.MoE):  # remembers the controller, so that the next "load" can hand out the bare model again
            def __init__(self, model):
                super().__init__(model)
                made.append(self)

        def fake_load_lm(path, dtype="auto", device=None):
            while made:
                made.pop().detach()
            return main, None

        pb.load_lm, pb.MoE = fake_load_lm, Tracked
        pb.load_drafter = lambda path, model, p_token, device=None: Sensitive(dm, model, p_token)
        pb.probe_prompt = lambda *a, **k: (calls.append(1), old[2](*a, **k))[1]
        args = ["--model", "tiny", "--experts", f"{td}/experts.safetensors", "--drafter", "tiny-drafter",
                "--chain", f"{td}/chain.json", "--prompts", f"{td}/prompts.pt", "--keeps", "0.25,1.0", "--ks", "3,6",
                "--stride", str(STRIDE), "--out", f"{td}/out/bridge.json"]
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                pb.main(args + ["--n-prompts", "1"])
                first = json.loads(Path(f"{td}/out/bridge.json").read_text())
                pb.main(args + ["--n-prompts", "2"])  # resumes: only the second prompt is probed
            text = buf.getvalue()
            assert len(calls) == 2 and "resuming: 1 prompts" in text and "WARNING" not in text
            assert "| Experts | k | Pairs |" in text and text.count("best alpha_ctx at 25.0% of experts") == 2
            assert "context-only fast pass, 25.0% of experts" in text and "(go >= 0.80, stop < 0.55)" in text
            for bad in (["--stride", "2"], ["--ks", "3"], ["--keeps", "0.5"]):
                try:
                    with redirect_stdout(io.StringIO()):
                        pb.main(args + bad + ["--n-prompts", "2"])
                    raise AssertionError("other settings on the same file must be refused")
                except SystemExit:
                    pass
            try:
                with redirect_stdout(io.StringIO()):
                    pb.main(args[:-2] + ["--ks", "3,8", "--out", f"{td}/out/other.json"])
                raise AssertionError("a k beyond the drafted block must be refused")
            except SystemExit:
                pass
            assert len(calls) == 2
        finally:
            pb.load_lm, pb.load_drafter, pb.probe_prompt, pb.MoE = old
            while made:
                made.pop().detach()
        res = json.loads(Path(f"{td}/out/bridge.json").read_text())
    meta, tm = res["meta"], res["timings"]
    assert set(res) == {"meta", "timings", "results", "prompts"} and len(first["prompts"]) == 1 and len(res["prompts"]) == 2
    assert meta["keeps"] == ["0.25", "1.0"] and meta["ks"] == [3, 6] and meta["stride"] == STRIDE and meta["block"] == 7
    assert meta["walk_mismatch"] == [0, 0] and meta["context_depth"] == 6 and meta["taps"] == [1, 3, 5] and meta["layers"] == 8
    assert meta["thresholds"] == dict(go=0.80, stop=0.55, at=0.25) and meta["drafter_pass_cost"] > 0
    pairs = {k: 2 * len([p for p in range(0, 72, STRIDE) if p + k + 7 <= 71]) for k in (3, 6)}  # two prompts of 72 tokens
    for k in ("3", "6"):
        every, few = res["results"]["1.0"][k], res["results"]["0.25"][k]
        assert every["pairs"] == few["pairs"] == pairs[int(k)] == len(every["lists"]["pos"])
        assert every["lists"]["t2_fast"] == every["lists"]["t2_exact"] and every["alpha_ctx"] == 1.0
        assert every["survive"]["alpha_ctx"] == 1.0 and 0 < every["survive"]["pairs"] < every["pairs"]
        assert sorted(set(every["lists"]["prompt"])) == [0, 1] and every["t2_exact"] > 0
        assert isinstance(few["alpha_ctx"], float) and 0.0 <= few["alpha_ctx"] < 1.0
        assert few["t2_fast"] <= few["t2_exact"] and few["first_fast"] <= few["first_exact"] == every["first_exact"]
    assert res["results"]["1.0"]["all"]["pairs"] == sum(pairs.values())
    assert meta["best"]["keep"] == "0.25" and meta["best"]["verdict"] in ("GO", "STOP", "IN BETWEEN")
    assert meta["best"]["alpha_ctx"] == max(res["results"]["0.25"][k]["alpha_ctx"] for k in ("3", "6"))
    assert tm["full_pass"]["seconds"] > 0 and tm["full_pass"]["tokens"] == 16 and tm["drafter_pass"]["cost_model"] == meta["drafter_pass_cost"]
    lo, hi = tm["context_pass"]["0.25"], tm["context_pass"]["1.0"]
    assert lo["touched"] == 0.25 and hi["touched"] == 1.0 and lo["cost_model"] < hi["cost_model"] < 1.0
    assert lo["n"] == sum(pairs.values()) and lo["share"] > 0 and lo["second_draft"]["share"] > 0
    assert all(len(p["times"]["full"]) >= 3 and p["prompt"] == i for i, p in enumerate(res["prompts"]))
    print(f"  command line: 2 prompts, {sum(pairs.values())} pairs per budget, resumed once; alpha_ctx 1.000 with every expert on, "
          f"{res['results']['0.25']['all']['alpha_ctx']:.3f} with a quarter ({meta['best']['verdict']})")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("ALL OK")
