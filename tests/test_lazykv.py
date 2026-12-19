"""The lazy-KV policy of the chain: tokens emitted without a full pass, and the full pass that scrubs the cache.

CPU only, tiny random models, no downloads.  What is shown:
  * with every expert on (fast mode is then the full model, bit for bit) and a drafter that is right, tokens are
    emitted lazily and the output is still plain greedy output, with every checked lazy token right,
  * the scrub is exact: replaying only the chain's full-mode feeds on a fresh stream gives the same cache, bit
    for bit, and that cache equals one uninterrupted full pass over the emitted tokens up to rounding (in
    float32 feeding in pieces and one pass differ in the fifth digit; in float64 they agree to 1e-12),
  * thresholds that never accept give plain greedy output with the passes of drafter + full,
  * with a fast mode that really differs the runs complete for many settings, the ledger adds up, the agreement
    the chain counts is the agreement one full pass over the output shows, and an end token stops the run,
  * the ablation without fast mode runs and emits unverified tokens,
  * watched step by step from outside: no full pass and no trim ever meets an approximate cache entry, and the
    drafter is handed the right rows at the right position (provisional ones are gone after every scrub),
  * the command-line settings of scripts/run_chain.py get the expected names and are range-checked, and the
    script runs end to end on the tiny model (stored tokens of every setup, resume, both tables).

The probabilities of a random tiny model are flat (top-1 about 0.005, top-1 / top-2 gap about 0.0003), so the
thresholds here are tiny.

Run:  python tests/test_lazykv.py        (the functions are also collectable by pytest)
"""
import contextlib
import io
import itertools
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe import economics  # noqa: E402
from glimmer_moe.cascade import LAZY, CausalLMDrafter, Chain, Ledger  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402
from glimmer_moe.stream import Stream  # noqa: E402
from tests.test_chain_policy import LatticeOracle, N, glimmer, oracle  # noqa: E402
from tests.test_glimmer_structure import tiny  # noqa: E402

ALL = dict(keep=8, scope="pass")  # every expert on: the stock block, so fast mode is the full model bit for bit
THIN = dict(keep=[8] * 6 + [4, 4], scope="pass")  # the last two layers thinned, one expert choice per pass
FEW = dict(keep=2, scope="pass")  # few experts in every layer
TOKEN = dict(keep=[8] * 5 + [6, 4, 4])  # the last three layers thinned, routed per token
# (thinning only the last layer would leave every cache entry exact: keys and values are made before its feed-forward block)


class FollowOracle(LatticeOracle):
    """The oracle drafter for runs that leave the greedy path.

    ``LatticeOracle`` reads the truth from the plain greedy continuation.  Here the truth is the full model's
    greedy continuation of the tokens that were really emitted, worked out with a second stream of the same model.
    """

    def __init__(self, G, seed=1):
        super().__init__(G["dm"], G["main"], G["moe"].p_token, torch.zeros(4096, dtype=torch.long), seed)
        self.moe = G["moe"]
        self.twin = CausalLMDrafter(G["main"], G["moe"].p_token)

    def sync(self, tokens, feats, base, verified):
        self.twin.sync(tokens, None, base, verified)
        super().sync(tokens, feats, base, verified)

    def draft(self, anchor, n=0):
        with self.moe.full():
            truth = self.twin.draft(anchor, self.block - 1)[0]
        have = self.n_ctx + sum(p.shape[0] for p in self.pending)
        long = torch.zeros(have + self.block, dtype=torch.long)
        long[have] = anchor
        long[have + 1 :] = truth
        self.long = long  # what LatticeOracle.draft reads its truth from
        return super().draft(anchor, n)


class WatchedStream(Stream):
    """A stream that remembers, for every cache entry, its token and whether full mode wrote it.
    It stops when a full pass or a trim meets an approximate entry."""

    moe = None  # the MoE controller (set by the test): its mode says what kind of pass a feed is
    last = None  # the newest stream

    def __init__(self, model, hidden_layers=None):
        super().__init__(model, hidden_layers)
        self.toks, self.flags, self.fed, self.mode, self.log = [], [], [], None, []
        WatchedStream.last = self

    def feed(self, ids, last_only=False):
        self.mode, self.fed = WatchedStream.moe.blocks[0].mode, ids.view(-1).tolist()
        if self.mode == "full":
            assert all(self.flags), "a full pass on top of approximate cache entries"
        out = super().feed(ids, last_only)
        self.toks += self.fed
        self.flags += [self.mode == "full"] * len(self.fed)
        self.log.append(self.mode)
        return out

    def truncate(self, r):
        assert 0 <= r <= self.n, (r, self.n)
        super().truncate(r)
        if r > 0:
            del self.toks[-r:], self.flags[-r:]

    def trim(self):
        assert all(self.flags), "trim() while approximate entries are in the cache"
        self.log.append("trim")
        super().trim()


class WatchedDrafter(FollowOracle):
    """Checks every context hand-over against the watched stream: the right tokens, the right rows of the pass
    that just ran, the right base position, and provisional context gone once verified context comes."""

    def __init__(self, G):
        super().__init__(G)
        self.ctx, self.sure, self.provisional, self.asked = [], [], 0, []

    def sync(self, tokens, feats, base, verified):
        st, n = WatchedStream.last, len(tokens)
        assert list(tokens) == st.fed[:n] and torch.equal(feats, st.last_hidden[:n])  # the first rows of the last pass
        assert (st.mode == "full") == bool(verified)  # fast-mode states are provisional, full-mode states verified
        if verified:  # the provisional context goes first
            keep = self.sure.index(False) if False in self.sure else len(self.sure)
            del self.ctx[keep:], self.sure[keep:]
        else:
            self.provisional += 1
        assert base == len(self.ctx), (base, len(self.ctx))
        self.ctx += list(tokens)
        self.sure += [bool(verified)] * n
        assert self.ctx == st.toks and self.sure == st.flags  # the drafter's context is the cache, entry for entry
        super().sync(tokens, feats, base, verified)
        assert self.n_ctx + sum(p.shape[0] for p in self.pending) == len(self.ctx)

    def draft(self, anchor, n=0):
        st = WatchedStream.last
        assert self.ctx == st.toks and len(self.ctx) == st.n  # nothing in the cache that the drafter does not know
        self.asked.append((st.n, int(anchor)))
        return super().draft(anchor, n)


_G64: dict = {}


def glimmer64():
    """The same tiny Glimmer in float64 (own experts, random routers), so that rounding cannot hide a real difference."""
    if not _G64:
        G = glimmer()
        main = tiny()[0].double()  # tiny() seeds itself: the same weights as the float32 model
        moe = MoE(main, n_groups=8)
        for b in moe.blocks:
            b.router_w = torch.randn_like(b.router_w)
        _G64.update(main=main, moe=moe, dm=G["dm"], prompt=G["prompt"])
    return _G64


def label(kw):
    return ", ".join(f"{k}={v}" for k, v in kw.items())


def frac(G, fast):
    """Share of experts a per-pass fast config runs."""
    moe, keep = G["moe"], fast["keep"]
    ks = keep if isinstance(keep, list) else [keep] * len(moe.blocks)
    return sum(ks) / (moe.G * len(moe.blocks))


@torch.no_grad()
def wrong_steps(G, out, P):
    """New tokens that are not the full model's top token given the emitted prefix (one uninterrupted pass).
    The first new token comes from the prompt pass and is not counted, as in ``Ledger.generated``."""
    with G["moe"].full():
        top = G["main"](input_ids=out[None]).logits[0].argmax(-1)
    return int((top[P:-1] != out[P + 1 :]).sum())


@torch.no_grad()
def drafter_error(G, dr, toks):
    """How far the drafter's cached context is from what full-mode states of ``toks`` give from scratch."""
    dr._flush()
    n = dr.n_ctx
    with G["moe"].full():
        hs = G["main"](input_ids=toks[None, :n], output_hidden_states=True).hidden_states
    feats = torch.cat([hs[i + 1][0] for i in dr.hidden_layers], dim=-1)
    want = G["dm"].context_kv(G["dm"].project_context(feats), torch.arange(n))
    return (dr.kv[:, :, : dr._rows()] - want[:, :, dr.off :]).abs().max().item()


def cache_diff(a: Stream, b: Stream, exact: bool):
    """Compare two streams' caches layer by layer (keys and values): (largest difference, largest entry).
    ``exact``: they must be equal bit for bit."""
    assert a.n == b.n and len(a.cache.layers) == len(b.cache.layers)
    worst = top = 0.0
    for la, lb in zip(a.cache.layers, b.cache.layers):
        assert getattr(la, "cumulative_length", None) == getattr(lb, "cumulative_length", None)
        for x, y in ((la.keys, lb.keys), (la.values, lb.values)):
            assert x.shape == y.shape, (x.shape, y.shape)
            if exact:
                assert torch.equal(x, y)
            worst, top = max(worst, float((x - y).abs().max())), max(top, float(y.abs().max()))
    return worst, top


def check_run(G, c: Chain, out, led: Ledger, dr, kw, n_new=N, eos=False):
    """Counts that must hold after every lazy run (``c`` was built with debug=True)."""
    P, name, z, s = G["prompt"].numel(), label(kw), c.lazy, led.summary()
    emitted, st = c.state["emitted"], c.state["stream"]
    made = len(emitted) - P - 1  # new tokens before the cut at the end (without the prompt pass's token)
    assert torch.equal(out, torch.tensor(emitted[: len(out)])), name
    if not eos:
        assert len(out) == P + n_new and led.generated == n_new - 1, name
    assert led.generated == len(out) - P - 1 and s["tokens"] == led.generated, name
    # tokens = verified + lazy; a lazily emitted token is never cut off at the end
    assert led.lazy_tokens + sum(led.accepted_per_full) == made, name
    assert led.lazy_tokens <= led.generated, name
    assert led.full_passes == len(led.accepted_per_full) and led.fast_passes == len(led.accepted_per_fast), name
    assert led.full_ok == sum(led.accepted_per_full) - led.full_passes, name
    assert 0 <= led.full_checked - led.full_ok <= led.full_passes, name
    assert 0 <= led.lazy_ok <= led.lazy_checked <= led.lazy_tokens, name
    assert led.kv_scrubs <= led.full_passes, name
    assert len(c.feeds) == 1 + led.full_passes + led.final_checks, name
    # one drafter pass per cycle; a cycle ends with a lazy commit or a full pass, except a last cycle that fills
    # the output with lazily emitted tokens
    open_end = led.draft_passes - led.lazy_commits - led.full_passes
    assert open_end in (0, 1), name
    if z["source"] == "fast":
        assert led.fast_passes == led.draft_passes - led.hard_skips, name
        assert open_end <= led.budget_hits and led.budget_hits - open_end <= led.kv_scrubs, name
        assert led.fast_ok <= sum(led.accepted_per_fast) <= led.fast_ok + led.fast_passes, name
        if z["fast"].get("scope") == "pass":  # one expert choice per pass: every fast pass costs the same
            want = economics.pass_speed(led.generated, led.full_passes, led.fast_passes, led.draft_passes,
                                        fast_cost=G["moe"].cost(frac(G, z["fast"])), draft_cost=dr.pass_cost)
            assert abs(led.mem - want["cost"]) < 1e-6, (name, led.mem, want)
            assert led.generated == 0 or abs(s["speedup_mem"] - want["speedup"]) < 1e-6, (name, s, want)
    else:
        assert led.fast_passes == led.lazy_commits == led.kv_scrubs == led.budget_hits == led.hard_skips == 0, name
        if not z["check_rest"]:
            assert all(a == 1 for a in led.accepted_per_full), name  # a full pass adds the full model's own token only
        want = economics.pass_speed(led.generated, led.full_passes, 0, led.draft_passes, draft_cost=dr.pass_cost)
        assert abs(led.mem - want["cost"]) < 1e-6, name
    if not z["tau_hard"]:
        assert led.hard_skips == 0, name
    if z["tau_override"] is None:
        assert led.overrides == 0, name
    # agreement as the summary reports it
    known = led.generated - led.lazy_tokens + led.lazy_checked
    assert abs(s["lazy_share"] - led.lazy_tokens / max(led.generated, 1)) < 1e-12, name
    if known == 0:  # a short run of lazy tokens only, none of them looked at yet: nothing is known
        assert eos or n_new < N, name
        assert s["step_agree"] is None, name
    else:
        assert 0.0 <= s["step_agree"] <= 1.0, name
        assert abs(s["step_agree"] - (1 - (led.lazy_checked - led.lazy_ok) / known)) < 1e-12, name
    assert (s["lazy_agree"] is None) == (led.lazy_checked == 0), name
    # ... and as one uninterrupted full pass over the output shows it
    wrong, unchecked = wrong_steps(G, out, P), led.lazy_tokens - led.lazy_checked
    assert led.lazy_checked - led.lazy_ok <= wrong <= led.lazy_checked - led.lazy_ok + unchecked, (name, wrong, s)
    # the cache: all emitted tokens before the anchor, the lazy ones behind the exact point
    exact, lazy, anchor = c.state["exact"], c.state["lazy"], c.state["anchor"]
    assert emitted[exact : exact + len(lazy)] == lazy, name
    if anchor is None:  # final check: everything is exact and in the cache
        assert led.final_checks == 1 and not lazy and st.n == exact == len(emitted), name
    else:
        assert led.final_checks == 0 and anchor == emitted[-1] and exact + len(lazy) == len(emitted) - 1, name
        if z["source"] == "fast":
            assert st.n == len(emitted) - 1, name
    if z["final_check"]:
        assert unchecked == 0 and wrong == led.lazy_checked - led.lazy_ok, name
        assert abs(s["step_agree"] - (1 - wrong / max(led.generated, 1))) < 1e-12, name
    assert s["open_end"] == int(bool(c.state["lazy"]) or led.final_checks > 0), name  # the run ended on lazy tokens
    assert abs(s["speedup_mem_closed"] - max(led.generated, 1) / max(led.mem + s["open_end"], 1e-9)) < 1e-9, name
    kept = [t for toks, keep in c.feeds for t in toks[:keep]]
    assert kept == emitted[:exact], name  # the full-mode feeds wrote exactly the exact part of the cache
    return wrong


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
@torch.no_grad()
def test_all_experts_and_a_right_drafter_give_greedy_output():
    G = glimmer()
    if G is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    main, moe, prompt, ref = G["main"], G["moe"], G["prompt"], G["ref"]
    _, base = Chain(main, moe, drafter=oracle(G)).generate(prompt, N)
    seen = dict(commits=0, scrubs=0, hits=0, overrides=0, hard=0)
    for kw in (dict(tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12),
               dict(tau_agree=0.0, min_lazy=1, max_lazy=32),
               dict(tau_agree=2.0, tau_prob=0.0, tau_override=0.0, min_lazy=3, max_lazy=9),
               dict(tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12, tau_hard=0.9),
               dict(tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=5, final_check=True)):
        dr = oracle(G)
        c = Chain(main, moe, drafter=dr, lazy=dict(fast=ALL, **kw), debug=True)
        out, led = c.generate(prompt, N)
        assert torch.equal(out, ref), label(kw)
        assert led.lazy_tokens > 0 and led.lazy_commits > 0 and led.lazy_checked > 0, label(kw)
        assert led.lazy_ok == led.lazy_checked and led.summary()["step_agree"] == 1.0, label(kw)
        assert led.full_passes < base.full_passes, label(kw)  # fewer full passes than drafter + full
        assert check_run(G, c, out, led, dr, kw) == 0
        seen["commits"] += led.lazy_commits
        seen["scrubs"] += led.kv_scrubs
        seen["hits"] += led.budget_hits
        seen["overrides"] += led.overrides
        seen["hard"] += led.hard_skips
        print(f"  {label(kw):76s} full {led.full_passes:2d} (drafter + full: {base.full_passes}), lazy {led.lazy_tokens:2d} of "
              f"{led.generated}, checked {led.lazy_checked:2d}, all right")
    assert all(v > 0 for v in seen.values()), seen


@torch.no_grad()
def test_kv_scrub_is_exact():
    if glimmer() is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    approx = 0
    for G, prec in ((glimmer(), "float32"), (glimmer64(), "float64")):
        main, moe, prompt = G["main"], G["moe"], G["prompt"]
        for fast, kw in ((THIN, dict(tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12)),
                         (THIN, dict(tau_agree=0.0, min_lazy=1, max_lazy=6, final_check=True)),
                         (FEW, dict(tau_agree=0.0, tau_override=0.0, min_lazy=1, max_lazy=4)),  # mostly fast mode's own tokens
                         (TOKEN, dict(tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=9, tau_hard=0.9))):
            dr = FollowOracle(G)
            c = Chain(main, moe, drafter=dr, lazy=dict(fast=fast, **kw), debug=True)
            out, led = c.generate(prompt, N)
            name = f"{prec} {fast['keep']}, {label(kw)}"
            check_run(G, c, out, led, dr, kw)
            assert led.lazy_commits >= 2 and led.kv_scrubs >= 2, (name, led.summary())  # real lazy commits and scrubs
            st, exact, lazy, emitted = (c.state[k] for k in ("stream", "exact", "lazy", "emitted"))
            # positions line up: the cache holds every emitted token before the anchor
            assert st.n == exact + len(lazy) == len(emitted) - (0 if c.state["anchor"] is None else 1), name
            toks = torch.tensor(emitted)
            if lazy:  # the entries behind the exact point come from fast mode: they are really approximate
                one = Stream(main)
                with moe.full():
                    one.feed(toks[: st.n])
                deep = max(float((a.keys[..., exact:, :] - b.keys[..., exact:, :]).abs().max())
                           for a, b in zip(st.cache.layers, one.cache.layers) if a.keys.shape == b.keys.shape)
                assert deep > 1e-3, (name, deep)
                approx += 1
            st.truncate(st.n - exact)  # the chain's cache at its last exact point
            # 1. only the full-mode feeds, on a fresh stream, with no fast pass in between: the same cache bit for bit
            again = Stream(main, hidden_layers=dr.hidden_layers)
            with moe.full():
                for i, (fed, keep) in enumerate(c.feeds):
                    again.feed(torch.tensor(fed), last_only=i == 0)
                    again.truncate(len(fed) - keep)
                    again.trim()
            assert again.n == exact == sum(keep for _, keep in c.feeds), name
            cache_diff(st, again, exact=True)
            # 2. one uninterrupted full pass over the same tokens: equal up to rounding.  The replay above has no
            #    fast pass and is the same bit for bit, so what is left is feeding in pieces against one pass.
            one = Stream(main)
            with moe.full():
                one.feed(toks[:exact])
            one.trim()
            worst, top = cache_diff(st, one, exact=False)
            if prec == "float64":
                assert worst < 1e-12, (name, worst)  # far inside 1e-5: nothing approximate is left in the cache
            else:
                # float32: pieces against one pass differ by about 1e-4 at entries of about 12 on this model
                # (rounding only, as the float64 run shows), so the bound is relative to the largest entry
                assert worst < 5e-5 * top, (name, worst, top)
            print(f"  {name:96s} {led.lazy_commits:2d} lazy commits, {led.kv_scrubs:2d} scrubs, {len(c.feeds):2d} full feeds: cache of "
                  f"{exact} tokens bit-identical to the replay, off by {worst:.0e} from one pass (largest entry {top:.0f})")
    assert approx > 0  # at least one run ended on lazy tokens, so the approximate entries were looked at


@torch.no_grad()
def test_thresholds_that_never_accept_give_drafter_plus_full():
    G = glimmer()
    if G is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    main, moe, prompt, ref = G["main"], G["moe"], G["prompt"], G["ref"]
    _, base = Chain(main, moe, drafter=oracle(G)).generate(prompt, N)
    for fast in (ALL, THIN, FEW, TOKEN):
        kw = dict(tau_agree=1.5, min_lazy=1, max_lazy=32)  # a gap is never above 1; no override, no tau_prob
        dr = oracle(G)
        c = Chain(main, moe, drafter=dr, lazy=dict(fast=fast, **kw), debug=True)
        out, led = c.generate(prompt, N)
        assert torch.equal(out, ref), fast
        assert led.lazy_tokens == led.lazy_commits == led.kv_scrubs == led.lazy_checked == led.overrides == 0, fast
        assert led.accepted_per_full == base.accepted_per_full and led.full_checked == base.full_checked, fast
        assert led.fast_passes == led.full_passes == led.draft_passes == base.full_passes, fast
        assert led.summary()["step_agree"] == 1.0 and led.summary()["lazy_share"] == 0.0
        assert check_run(G, c, out, led, dr, kw) == 0
        assert dr.snap is None  # the drafter never saw provisional context
    print(f"  never accepting: plain greedy output, no lazy token, the {base.full_passes} full passes of drafter + full")


@torch.no_grad()
def test_fast_mode_that_differs():
    G = glimmer()
    if G is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    main, moe, prompt, ref = G["main"], G["moe"], G["prompt"], G["ref"]
    grid = [dict(zip(("fast", "tau_agree", "tau_prob", "tau_override", "min_lazy", "max_lazy", "tau_hard", "final_check"), v))
            for v in itertools.product((THIN, FEW, TOKEN), (0.0, 0.0003), (None, 0.0048), (None, 0.0, 0.0004), (1, 2), (3, 12),
                                       (0.0, 0.9), (False, True))]
    picked = random.Random(7).sample(grid, 36)
    picked += [dict(fast=THIN, tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12, final_check=True),
               dict(fast=FEW, tau_agree=0.0, tau_prob=0.0, tau_override=0.0, min_lazy=1, max_lazy=1, final_check=True),  # budget always full
               dict(fast=THIN, tau_agree=0.0, min_lazy=1, max_lazy=1000)]  # no budget: full passes only when stuck
    seen = dict(runs=0, commits=0, scrubs=0, hits=0, overrides=0, hard=0, lazy=0, wrong=0, differ=0, open_end=0)
    worst = 0.0
    for kw in picked:
        dr = FollowOracle(G)
        c = Chain(main, moe, drafter=dr, lazy=dict(kw), debug=True)
        out, led = c.generate(prompt, N)
        name = label(kw)
        wrong = check_run(G, c, out, led, dr, kw)
        if kw.get("final_check"):
            # after the final scrub the drafter holds verified context only, built from full-mode states, for
            # every token in the cache (all emitted tokens, or all but the anchor when the run ended with a full pass)
            in_cache = len(c.state["emitted"]) - (0 if c.state["anchor"] is None else 1)
            assert dr.snap is None and dr.n_ctx + sum(p.shape[0] for p in dr.pending) == in_cache == c.state["stream"].n, name
            assert not c.state["lazy"] and led.lazy_checked == led.lazy_tokens, name
            err = drafter_error(G, dr, torch.tensor(c.state["emitted"]))
            assert err < 5e-3, (name, err)
            worst = max(worst, err)
        elif not c.state["lazy"]:
            assert dr.snap is None, name  # the run ended with a full pass
        else:
            assert dr.snap is not None or led.budget_hits > 0, name  # lazy tokens: provisional context is still there
        if wrong == 0:
            assert torch.equal(out, ref), name  # every step is the full model's choice: this is plain greedy output
        seen["runs"] += 1
        seen["commits"] += led.lazy_commits
        seen["scrubs"] += led.kv_scrubs
        seen["hits"] += led.budget_hits
        seen["overrides"] += led.overrides
        seen["hard"] += led.hard_skips
        seen["lazy"] += led.lazy_tokens
        seen["wrong"] += led.lazy_checked - led.lazy_ok
        seen["differ"] += not torch.equal(out, ref)
        seen["open_end"] += bool(c.state["lazy"])
    assert all(v > 0 for v in seen.values()), seen
    print(f"  {seen['runs']} runs with a fast mode that differs: {seen['lazy']} lazy tokens ({seen['wrong']} of the checked ones wrong), "
          f"{seen['commits']} lazy commits, {seen['scrubs']} scrubs, {seen['hits']} budget hits, {seen['overrides']} overrides, "
          f"{seen['hard']} hard skips; {seen['differ']} outputs differ from plain greedy; "
          f"drafter context after a final scrub off by at most {worst:.0e}")


@torch.no_grad()
def test_end_token_stops_the_run():
    G = glimmer()
    if G is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    main, moe, prompt = G["main"], G["moe"], G["prompt"]
    P = prompt.numel()
    ended = dict(lazy=0, full=0)
    for kw in (dict(fast=THIN, tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12),
               dict(source="draft", tau_conf=0.5, max_lazy=4)):
        long, _ = Chain(main, moe, drafter=FollowOracle(G), lazy=dict(kw)).generate(prompt, N)
        for j in range(P + 1, P + N, 4):
            eos = int(long[j])
            first = P + long[P:].tolist().index(eos)  # the run must stop at the first time this token comes
            dr = FollowOracle(G)
            c = Chain(main, moe, drafter=dr, eos_token_id=eos, lazy=dict(kw), debug=True)
            out, led = c.generate(prompt, N)
            assert torch.equal(out, long[: first + 1]), (label(kw), j)
            assert led.generated == first - P and int(out[-1]) == eos, (label(kw), j)
            check_run(G, c, out, led, dr, kw, eos=True)
            ended["lazy" if c.state["lazy"] else "full"] += 1
        # no new token wanted beyond the prompt pass's: no cycle at all
        out, led = Chain(main, moe, drafter=FollowOracle(G), lazy=dict(kw)).generate(prompt, 1)
        assert torch.equal(out, long[: P + 1]) and led.draft_passes == led.full_passes == led.fast_passes == 0
        # every length: the output is never longer than asked, lazily emitted tokens included
        for n in (2, 3, 5, 8, 13):
            dr = FollowOracle(G)
            c = Chain(main, moe, drafter=dr, lazy=dict(kw), debug=True)
            out, led = c.generate(prompt, n)
            assert torch.equal(out, long[: P + n]), (label(kw), n)
            check_run(G, c, out, led, dr, kw, n_new=n)
    assert ended["lazy"] > 0 and ended["full"] > 0, ended
    print(f"  an end token stops the run: {ended['lazy']} runs ended on a lazily emitted token (no pass after it), {ended['full']} on a full pass")


@torch.no_grad()
def test_drafter_only_ablation():
    G = glimmer()
    if G is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    main, moe, prompt, ref = G["main"], G["moe"], G["prompt"], G["ref"]
    for kw in (dict(tau_conf=0.9, max_lazy=7), dict(tau_conf=0.9, max_lazy=7, final_check=True),
               dict(tau_conf=0.0, max_lazy=3, final_check=True), dict(tau_conf=0.3, max_lazy=2)):
        dr = FollowOracle(G)
        c = Chain(main, moe, drafter=dr, lazy=dict(source="draft", **kw), debug=True)
        out, led = c.generate(prompt, N)
        check_run(G, c, out, led, dr, kw)
        assert led.lazy_tokens > 0 and led.lazy_checked > 0 and led.fast_passes == 0, label(kw)
        if kw["tau_conf"] == 0.0:  # every cycle: max_lazy unverified tokens, then the full model's own token
            assert led.lazy_tokens >= (N - 1) * kw["max_lazy"] // (kw["max_lazy"] + 1) - 1, label(kw)
        if kw.get("final_check"):
            assert dr.snap is None and drafter_error(G, dr, torch.tensor(c.state["emitted"])) < 5e-3, label(kw)
        s = led.summary()
        print(f"  drafter only, {label(kw):46s} full {led.full_passes:2d}, lazy {led.lazy_tokens:2d} of {led.generated} "
              f"(right {led.lazy_ok}/{led.lazy_checked}), step agreement {s['step_agree']:.3f}")
    # a confidence nobody reaches: one token per full pass, plain greedy output
    dr = FollowOracle(G)
    c = Chain(main, moe, drafter=dr, lazy=dict(source="draft", tau_conf=1.5), debug=True)
    out, led = c.generate(prompt, N)
    assert torch.equal(out, ref) and led.lazy_tokens == 0 and led.full_passes == led.draft_passes == N - 1
    check_run(G, c, out, led, dr, dict(tau_conf=1.5))
    # the same with the rest of the draft checked in the full pass: nobody is confident, so every cycle is a
    # cycle of drafter + full (same output, same passes)
    _, base = Chain(main, moe, drafter=oracle(G)).generate(prompt, N)
    dr = oracle(G)
    c = Chain(main, moe, drafter=dr, lazy=dict(source="draft", tau_conf=1.5, check_rest=True), debug=True)
    out, led = c.generate(prompt, N)
    assert torch.equal(out, ref) and led.lazy_tokens == 0, "rest checked, nobody confident"
    assert led.full_passes == led.draft_passes == base.full_passes and led.accepted_per_full == base.accepted_per_full
    check_run(G, c, out, led, dr, dict(tau_conf=1.5, check_rest=True))
    # ... and with confident tokens: unverified tokens are emitted and the full pass goes on behind them
    more = []
    for kw in (dict(tau_conf=0.9, max_lazy=7, check_rest=True), dict(tau_conf=0.0, max_lazy=3, check_rest=True, final_check=True),
               dict(tau_conf=0.3, max_lazy=2, check_rest=True)):
        dr = FollowOracle(G)
        c = Chain(main, moe, drafter=dr, lazy=dict(source="draft", **kw), debug=True)
        out, led = c.generate(prompt, N)
        check_run(G, c, out, led, dr, kw)
        assert led.lazy_tokens > 0 and led.fast_passes == 0, label(kw)
        more.append(max(led.accepted_per_full) > 1)
        print(f"  drafter only, {label(kw):46s} full {led.full_passes:2d}, lazy {led.lazy_tokens:2d} of {led.generated} "
              f"(right {led.lazy_ok}/{led.lazy_checked}), most tokens from one full pass {max(led.accepted_per_full)}")
    assert any(more)  # some full pass accepted drafted tokens behind the unverified ones


@torch.no_grad()
def test_cache_and_drafter_context_step_by_step():
    """The bookkeeping, watched from outside while the chain runs (the other tests look at the end of a run):
    no full pass and no trim ever meets an approximate cache entry, the cache is trimmed right after every full
    pass and nowhere else, the drafter is handed the right rows at the right position, its provisional context
    is gone after every scrub, and every cycle drafts from the newest emitted token."""
    import glimmer_moe.cascade as cascade

    G = glimmer()
    if G is None:
        print("  (transformers has no Muse Glimmer: skipped)")
        return
    main, moe, prompt = G["main"], G["moe"], G["prompt"]
    P = prompt.numel()
    seen = dict(runs=0, provisional=0, scrubs=0, hits=0, overrides=0, hard=0, ended_lazy=0)
    old, cascade.Stream, WatchedStream.moe = cascade.Stream, WatchedStream, moe
    try:
        for kw, n_new in ((dict(fast=THIN, tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12), N),
                          (dict(fast=FEW, tau_agree=0.0, tau_override=0.0, min_lazy=1, max_lazy=4), N),
                          (dict(fast=TOKEN, tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=9, tau_hard=0.9), N),
                          (dict(fast=THIN, tau_agree=0.0, min_lazy=1, max_lazy=1, final_check=True), N),  # budget always full
                          (dict(fast=THIN, tau_agree=0.0, min_lazy=1, max_lazy=1000), 37),  # no budget
                          (dict(fast=FEW, tau_agree=0.0003, tau_prob=0.0048, tau_override=0.0004, min_lazy=2, max_lazy=3), N),
                          (dict(fast=ALL, tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12, final_check=True), 9),
                          (dict(source="draft", tau_conf=0.3, max_lazy=3), N),
                          (dict(source="draft", tau_conf=0.0, max_lazy=40, final_check=True), 11)):
            dr = WatchedDrafter(G)
            c = Chain(main, moe, drafter=dr, lazy=dict(kw), debug=True)
            out, led = c.generate(prompt, n_new)
            name = label(kw)
            st, exact, lazy, emitted = (c.state[k] for k in ("stream", "exact", "lazy", "emitted"))
            assert st is WatchedStream.last and st.toks == emitted[: st.n], name  # the cache holds the emitted tokens, in order
            assert all(st.flags[:exact]) and not any(st.flags[exact:]), name  # exact up to the exact point, approximate behind it
            assert st.n - exact == (len(lazy) if c.lazy["source"] == "fast" else 0), name
            assert st.log.count("full") == st.log.count("trim") == 1 + led.full_passes + led.final_checks, name
            assert all(b == "trim" for a, b in zip(st.log, st.log[1:] + [None]) if a == "full"), name  # trimmed after every full pass
            assert st.log.count("fast") == led.fast_passes and dr.provisional == led.lazy_commits, name
            # every cycle drafts from the newest emitted token; its position is the cache length
            assert len(dr.asked) == led.draft_passes and all(emitted[n] == a for n, a in dr.asked), name
            assert [n for n, _ in dr.asked] == sorted({n for n, _ in dr.asked}) and dr.asked[0][0] == P, name
            check_run(G, c, out, led, dr, kw, n_new=n_new)
            seen["runs"] += 1
            seen["provisional"] += dr.provisional
            seen["scrubs"] += led.kv_scrubs
            seen["hits"] += led.budget_hits
            seen["overrides"] += led.overrides
            seen["hard"] += led.hard_skips
            seen["ended_lazy"] += bool(lazy)
    finally:
        cascade.Stream = old
    assert all(v > 0 for v in seen.values()), seen
    print(f"  {seen['runs']} runs watched step by step: {seen['provisional']} provisional hand-overs, {seen['scrubs']} scrubs, "
          f"{seen['hits']} budget hits, {seen['overrides']} overrides, {seen['hard']} hard skips; no full pass or trim on approximate entries")


@torch.no_grad()
def test_defaults_and_switch_values():
    G = glimmer()
    if G is None:
        return
    main, moe, prompt, ref = G["main"], G["moe"], G["prompt"], G["ref"]
    # without ``lazy`` nothing changes: the new counters stay at zero
    c = Chain(main, moe, drafter=oracle(G))
    out, led = c.generate(prompt, N)
    s = led.summary()
    assert c.lazy is None and c.feeds is None and c.state is None and torch.equal(out, ref)
    assert (led.lazy_commits, led.kv_scrubs, led.lazy_tokens, led.lazy_checked, led.lazy_ok, led.hard_skips, led.overrides,
            led.budget_hits, led.final_checks) == (0,) * 9
    assert s["lazy_share"] == 0.0 and s["lazy_agree"] is None and s["step_agree"] == 1.0
    for key in ("lazy_commits", "kv_scrubs", "lazy_tokens", "lazy_checked", "lazy_ok", "hard_skips", "overrides"):
        assert s[key] == 0
    # defaults are filled in; the Chain's own ``fast`` is used when the policy has none
    c = Chain(main, moe, fast=THIN, lazy=dict(tau_agree=0.5))
    assert c.lazy == {**LAZY, "fast": THIN, "tau_agree": 0.5}
    assert Chain(main, moe, lazy=dict(source="draft")).lazy["fast"] is None
    for bad in (dict(fast=THIN, speed=1), dict(tau_agree=0.3), dict(fast=THIN, source="guess"), dict(fast=THIN, min_lazy=0),
                dict(fast=THIN, max_lazy=0), dict(fast=THIN, tau_agree=-0.1), dict(fast=THIN, tau_override=-1.0),
                dict(fast=THIN, tau_prob=-0.5), dict(fast=THIN, tau_hard=-0.1), dict(source="draft", tau_conf=-0.1)):
        try:
            Chain(main, moe, lazy=bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    for clash in (dict(pad=True), dict(trust=0.3), dict(max_rounds=1), dict(skip_conf=0.5), dict(stop_margin=0.3)):
        try:
            Chain(main, moe, lazy=dict(fast=THIN), **clash)
        except ValueError:
            continue
        raise AssertionError(clash)
    try:
        Chain(main, None, lazy=dict(fast=THIN))  # fast mode needs the MoE controller
    except ValueError:
        pass
    else:
        raise AssertionError("no MoE")


def test_pass_speed():
    r = economics.pass_speed(2540, 665, 0, 665)
    assert abs(r["cost"] - 665 * 1.151) < 1e-9 and abs(r["speedup"] - 2540 / (665 * 1.151)) < 1e-12 and "vs_base" not in r
    assert abs(r["speedup"] - economics.DRAFTER_FULL) < 0.01  # the measured drafter + full run
    r = economics.pass_speed(100, 10, 20, 30, fast_cost=0.327, base=economics.DRAFTER_FULL)
    assert abs(r["cost"] - (10 + 20 * 0.327 + 30 * 0.151)) < 1e-9 and abs(r["vs_base"] - r["speedup"] / 3.32) < 1e-12
    assert r["tokens_per_full_pass"] == 10 and r["fast_per_full"] == 2 and r["costs"] == dict(full=1.0, fast=0.327, draft=0.151)
    # fast passes that did not all cost the same: give their summed cost
    assert abs(economics.pass_speed(50, 5, None, 5, fast_cost=3.3, draft_cost=0.2)["cost"] - (5 + 3.3 + 1.0)) < 1e-9
    assert economics.pass_speed(7, 0, 0, 0)["tokens_per_full_pass"] == 7  # no full pass at all: no division by zero
    assert economics.fast_pass_cost(0.125) == 0.327 and economics.fast_pass_cost(0.25) == 0.425
    assert abs(economics.fast_pass_cost(0.5) - economics.glimmer_fast_cost(0.5)) < 1e-12
    assert economics.pass_speed(128, 128)["speedup"] == 1.0  # plain decoding


@torch.no_grad()
def test_lazy_settings_on_the_command_line():
    """scripts/run_chain.py: names, range checks, what is stored, and the table."""
    from scripts.run_chain import lazy_name, lazy_setups, parse_lazy, run_record, summarize

    pols = parse_lazy("keep=0.125,agree=0.3,min=2,max=32,hard=0.5; keep=0.25,agree=0.5,prob=0.9,override=0.9,min=2,max=32;"
                      "source=draft,conf=0.9,max=15; keep=0.25; keep=0.25,final=1,hard=0;")
    assert pols == [dict(source="fast", keep=0.125, tau_agree=0.3, min_lazy=2, max_lazy=32, tau_hard=0.5),
                    dict(source="fast", keep=0.25, tau_agree=0.5, tau_prob=0.9, tau_override=0.9, min_lazy=2, max_lazy=32),
                    dict(source="draft", tau_conf=0.9, max_lazy=15),
                    dict(source="fast", keep=0.25, tau_agree=0.3, min_lazy=2, max_lazy=32),
                    dict(source="fast", keep=0.25, tau_agree=0.3, min_lazy=2, max_lazy=32, tau_hard=0.0, final_check=True)]
    assert isinstance(pols[0]["min_lazy"], int) and isinstance(pols[2]["max_lazy"], int)
    names = [lazy_name(p) for p in pols]
    assert names == ["drafter + lazy 12.5% agree 0.3 min 2 max 32 hard 0.5 + full",
                     "drafter + lazy 25% agree 0.5 prob 0.9 override 0.9 min 2 max 32 + full",
                     "drafter-only lazy conf 0.9 max 15 + full",
                     "drafter + lazy 25% agree 0.3 min 2 max 32 + full",
                     "drafter + lazy 25% agree 0.3 min 2 max 32 final check + full"]
    assert lazy_name(pols[0], addon=True) == "drafter + lazy 12.5% agree 0.3 min 2 max 32 hard 0.5, add-on + full"
    assert lazy_name(pols[2], addon=True) == names[2]  # no fast mode: the add-on plays no part
    for bad in ("agree=0.3", "keep=0", "keep=1.5", "keep=0.25,agree=1.5", "keep=0.25,agree=-0.1", "keep=0.25,prob=2", "keep=0.25,min=0",
                "keep=0.25,min=1.5", "keep=0.25,max=0", "keep=0.25,hard=7", "keep=0.25,override=x", "keep=0.25,speed=1", "keep=0.25,agree",
                "keep=0.25,conf=0.9", "source=draft,keep=0.25", "source=draft,agree=0.3", "source=draft,conf=1.5", "source=moe,keep=0.25",
                "keep=0.25,agree=0.3,agree=0.4", "keep=0.25;keep=0.25,agree=0.3", "keep=0.25,final=2"):
        try:
            parse_lazy(bad)
        except SystemExit:
            continue
        raise AssertionError(bad)

    class Sched:  # stands in for the MoE controller: only the per-layer budgets are asked for
        def schedule(self, f):
            return [round(8 * f)] * 8

    S = lazy_setups(Sched(), pols, 8, addon=True)
    assert list(S) == [lazy_name(p, True) for p in pols] and len(S) == 5
    for name, kw in S.items():
        assert kw["drafter"] is True and kw["gamma"] == 8 and "keep" not in kw["lazy"], name
        c = Chain(None, moe=object(), **{k: v for k, v in kw.items() if k != "drafter"})  # the Chain takes these arguments
        if "drafter-only" in name:
            assert c.lazy["source"] == "draft" and c.lazy["fast"] is None and c.lazy["tau_conf"] == 0.9 and c.lazy["max_lazy"] == 15
        else:
            assert c.lazy["fast"]["scope"] == "pass" and c.lazy["fast"]["keep"] in ([1] * 8, [2] * 8), name
    assert S[names[0].replace(" + full", ", add-on + full")]["lazy"] == dict(
        source="fast", tau_agree=0.3, min_lazy=2, max_lazy=32, tau_hard=0.5, fast=dict(keep=[1] * 8, scope="pass"))

    # what a run stores, and the table over stored runs
    G = glimmer()
    if G is None:
        return
    main, moe, prompt, ref = G["main"], G["moe"], G["prompt"], G["ref"]
    P = prompt.numel()
    setups = {"full model only": (lambda: None, {}), "drafter + full": (lambda: oracle(G), {}),
              "drafter + lazy 100% agree 0 override 0 min 2 max 12 + full":
                  (lambda: oracle(G), dict(lazy=dict(fast=ALL, tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12))),
              "drafter + lazy 75% agree 0 override 0 min 2 max 12 + full":
                  (lambda: FollowOracle(G), dict(lazy=dict(fast=THIN, tau_agree=0.0, tau_override=0.0, min_lazy=2, max_lazy=12))),
              "drafter-only lazy conf 0.5 max 4 + full": (lambda: FollowOracle(G), dict(lazy=dict(source="draft", tau_conf=0.5, max_lazy=4)))}
    runs, leds = {}, {}
    for name, (D, kw) in setups.items():
        dr = D()
        out, led = Chain(main, moe, drafter=dr, **kw).generate(prompt, N)
        runs[name], leds[name] = run_record(led, out[P:], ref[P:]), led
        if dr is not None:
            cost = dr.pass_cost
    for name, r in runs.items():
        new = torch.tensor(r["tokens"])
        assert len(r["tokens"]) == N and r["identical"] == torch.equal(new, ref[P:]), name  # the tokens of every setup are stored
        assert abs(r["match"] - int((new == ref[P:]).sum()) / N) < 1e-12 and (r["match"] == 1.0) == r["identical"], name
        assert (r["first_diff"] is None) == r["identical"], name
        if not r["identical"]:
            assert r["first_diff"] == int((new != ref[P:]).nonzero()[0]), name
        for key in ("lazy_commits", "kv_scrubs", "lazy_tokens", "lazy_checked", "lazy_ok", "hard_skips", "overrides", "lazy_share",
                    "lazy_agree", "step_agree", "full_passes", "fast_passes", "draft_passes", "cost_units", "tokens_per_full_pass"):
            assert key in r, (name, key)
    assert runs["full model only"]["identical"] and runs["drafter + full"]["identical"] and runs[list(setups)[2]]["identical"]
    assert not runs[list(setups)[3]]["identical"] and 0 < runs[list(setups)[3]]["match"] < 1
    res = {"meta": dict(max_new_tokens=N, drafter_pass_cost=cost), "runs": {"0": runs}}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        summarize(res, list(setups))
    text = buf.getvalue()
    lines = {name: [ln for ln in text.splitlines() if ln.startswith(name)] for name in setups}
    assert [len(v) for v in lines.values()] == [1, 1, 2, 2, 2], text  # the lazy setups are in both tables
    base = (N - 1) / leds["drafter + full"].mem
    for name in list(setups)[2:]:
        led, cols = leds[name], lines[name][1][len(name) :].split()
        assert abs(float(cols[0]) - runs[name]["match"]) < 1e-4 and abs(float(cols[1]) - led.summary()["step_agree"]) < 1e-4, (name, cols)
        assert abs(float(cols[2]) - led.lazy_tokens / (N - 1)) < 1e-3 and abs(float(cols[3]) - led.lazy_ok / led.lazy_checked) < 1e-4, (name, cols)
        assert abs(float(cols[-4].rstrip("x")) - (N - 1) / led.mem) < 0.01, (name, cols)  # cost-model speed-up
        assert abs(float(cols[-3].rstrip("x")) - (N - 1) / led.mem / base) < 0.01, (name, cols)  # ... against drafter + full
        ended_lazy = led.lazy_tokens > led.lazy_checked  # then the last lazy tokens never got their full pass
        assert led.summary()["open_end"] == ended_lazy
        assert abs(float(cols[-2].rstrip("x")) - (N - 1) / (led.mem + ended_lazy)) < 0.01, (name, cols)  # ... with it charged
        assert abs(float(cols[-1].rstrip("x")) - (N - 1) / (led.mem + ended_lazy) / base) < 0.01, (name, cols)
    assert any(led.summary()["open_end"] for led in leds.values())  # at least one of these runs ended on lazy tokens
    # rows stored before ``open_end`` existed: the end pass is worked out from the lazy counts, both tables stay the same
    older = {name: {k: v for k, v in r.items() if k not in ("open_end", "speedup_mem_closed")} for name, r in runs.items()}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        summarize({"meta": res["meta"], "runs": {"0": older}}, list(setups))
    assert buf.getvalue() == text
    # a lazy run without any full pass still counts its tokens in the first table
    short = dict(runs[list(setups)[2]], full_passes=0, tokens_per_full_pass=float(N - 1))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        summarize({"meta": res["meta"], "runs": {"0": dict(runs, **{list(setups)[2]: short})}}, list(setups))
    row = [ln for ln in buf.getvalue().splitlines() if ln.startswith(list(setups)[2])][0][len(list(setups)[2]) :].split()
    assert abs(float(row[1]) - (N - 1)) < 0.01, row  # tokens per full pass: all N - 1 tokens, not 0
    print("  " + "\n  ".join(text.strip().splitlines()))


def test_run_chain_script_end_to_end():
    """scripts/run_chain.py from the command line down to the JSON file, with the tiny model in place of the loaders."""
    import json
    import tempfile

    import scripts.run_chain as rc
    from glimmer_moe.dflash2 import DFlash2Drafter

    G = glimmer()
    if G is None:
        return

    class Tok:
        eos_token_id = None

        def decode(self, ids, **kw):
            return " ".join(str(int(t)) for t in ids)

    calls = []
    old = rc.load_lm, rc.load_drafter, sys.argv
    rc.load_lm = lambda path, dtype, device: (tiny()[0], Tok())  # tiny() seeds itself: always the same weights
    rc.load_drafter = lambda path, model, target: calls.append(path) or DFlash2Drafter(G["dm"], model, target)  # a random drafter
    lazy = "keep=0.5,agree=0,override=0,min=1,max=6; source=draft,conf=0.3,max=3"
    names = ["full model only", "drafter + full", "drafter + lazy 50% agree 0 override 0 min 1 max 6 + full",
             "drafter-only lazy conf 0.3 max 3 + full"]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            MoE(tiny()[0], n_groups=8).save(f"{tmp}/experts.safetensors")
            torch.save([G["prompt"], torch.randint(3, 500, (17,))], f"{tmp}/prompts.pt")
            base = ["run_chain.py", "--model", "tiny", "--experts", f"{tmp}/experts.safetensors", "--drafter", "tiny-drafter",
                    "--prompts", f"{tmp}/prompts.pt", "--n-prompts", "2", "--max-new-tokens", "24", "--keep", "0.5",
                    "--variants", "pass", "--out", f"{tmp}/out.json"]
            buf = io.StringIO()
            sys.argv = base + ["--lazy-policies", lazy, "--only", "lazy,drafter + full"]
            with contextlib.redirect_stdout(buf):
                rc.main()
            res = json.loads(Path(f"{tmp}/out.json").read_text())
            assert res["meta"]["lazy_policies"] == rc.parse_lazy(lazy) and list(res["meta"]["lazy_fast_cost"]) == ["0.5"]
            assert sorted(res["runs"]) == ["0", "1"]
            for runs in res["runs"].values():
                assert list(runs) == names, list(runs)
                ref = runs["full model only"]["tokens"]
                for name, r in runs.items():
                    assert len(r["tokens"]) == 24 and r["identical"] == (r["tokens"] == ref), name  # tokens of every setup
                    assert abs(r["match"] - sum(a == b for a, b in zip(r["tokens"], ref)) / 24) < 1e-12, name
                    assert {"lazy_tokens", "lazy_checked", "lazy_ok", "kv_scrubs", "lazy_commits", "step_agree", "lazy_share"} <= set(r), name
                assert runs["drafter + full"]["identical"] and runs["drafter + full"]["lazy_tokens"] == 0
                assert runs[names[2]]["lazy_tokens"] > 0 and runs[names[2]]["fast_passes"] > 0
                assert runs[names[3]]["fast_passes"] == 0
            text = buf.getvalue()
            assert text.count("lazy setups:") == 1 and all(text.count(n) >= 2 for n in names[2:]), text
            assert "match=" in text and "scrubs" in text
            # a second call finds everything in the file: nothing runs again, the stored runs stay as they are
            before, n_loads = Path(f"{tmp}/out.json").read_text(), len(calls)
            sys.argv = base + ["--lazy-policies", lazy, "--only", "lazy"]
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc.main()
            assert json.loads(Path(f"{tmp}/out.json").read_text())["runs"] == json.loads(before)["runs"]
            assert "prompt  0" not in buf2.getvalue() and "lazy setups:" in buf2.getvalue()
            assert len(calls) == n_loads + 1
            # the settings are checked before anything is loaded
            for bad in (["--lazy-policies", "keep=0.5,agree=7"], ["--lazy-policies", "keep=0.5,what=1"]):
                sys.argv = base + bad
                try:
                    rc.main()
                except SystemExit:
                    assert len(calls) == n_loads + 1, bad
                    continue
                raise AssertionError(bad)
    finally:
        rc.load_lm, rc.load_drafter, sys.argv = old
    print("  " + "\n  ".join(text.strip().splitlines()[-12:]))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("ALL OK")
