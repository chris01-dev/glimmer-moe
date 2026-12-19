"""Replay chain policies on recorded traces (CPU only, no model needed).

    python -m glimmer_moe.chainsim results/traces_addon.pt --chain results/chain.json

Traces come from scripts/collect_traces.py: for positions along the true greedy sequence, what the drafter
proposed and what fast mode said when it was fed the true tokens on top of an exact prefix.

``summarize`` gives the conditional statistics that decide whether the middle tier can pay.
``simulate`` replays one policy and counts passes with the cost model (a pass costs the share of weights it
reads, however many tokens it carries).  ``sweep`` searches the policy knobs.

How the replay works
--------------------
It walks the true sequence.  One cycle = everything up to and including one full pass.  The guess handed to
the full model is right up to the first token that leaves the true sequence; the full model accepts that part,
supplies the true token at the miss for free, and everything after the miss is wasted.  So a cycle that hands
over ``good`` leading true tokens yields ``good + 1`` tokens.

Policies (``policy["kind"]``):
    full    the full model alone, one token per pass
    draft   drafter + full: the raw draft goes to the full model
    chain   drafter + fast + full, as cascade.Chain does it: rounds of (draft, fast pass); fast mode keeps the
            drafted tokens up to the first one it would not have picked and replaces that one; the next round
            drafts from the replacement; the chunk goes to the full model when it holds ``chunk`` tokens or when
            fast mode's top-1/top-2 margin at the replaced slot is below ``stop_margin`` (early handover:
            the replacement is then left out).
Knobs on top of ``chain``:
    trust        keep a drafted token unless p_fast(drafted) < trust * p_fast(top).  None or 0 = today's rule
                 (keep only fast mode's own top token); a tiny value = never overrule the drafter.
    max_rounds   at most this many drafter + fast rounds per full pass (None or 0 = no limit).
    pad          guesses added behind the part fast mode approved; they cost nothing in the cost model.
                 "unsure" (or True): when fast mode is unsure, the rest of that round's draft goes along, from
                 the unsure slot on (fast mode's own unsure token when no draft is left).
                 "cont": the same, and when the rounds end right after fast mode replaced a drafted token, the
                 drafter's free continuation for the replacement is appended.  This is cascade.Chain(pad=True)
                 with DFlash-2; it needs ``cont`` in the traces.
                 "tail": like "cont", but appends the drafted tokens that followed the replaced slot as they
                 were (cascade.Chain does not do this; it needs no lattice).
    skip_conf    when the drafter's confidence in the first draft of a cycle (mean over its first ``conf_slots``
                 slots, default 4 as in cascade.SKIP_SLOTS) is at least this, the raw draft goes to the full
                 model without a fast pass.  None or 0 = off.
    offpath      see approximation 4.
The knobs follow cascade.Chain(pad=, trust=, max_rounds=, skip_conf=) as of 19 Dec 2026.

Approximations (everything else is counted exactly)
---------------------------------------------------
1. Later rounds use records taken over an exact prefix.  In the real chain the second and later rounds of a
   cycle run on top of fast-mode cache entries, and the drafter sees fast-mode hidden states for those tokens.
   The replay is therefore a little optimistic for cycles with several rounds.  The first round is not affected.
2. Per-pass routing.  The recorded fast pass was fed 16 true tokens.  In the chain the pass holds the anchor and
   the 15 drafted tokens, wrong ones included, and the one expert choice of the pass is taken over all of them.
   Up to the first wrong drafted token the inputs are the same; the expert choice can differ.
3. Stride.  With a stride above 1, a round that starts at a position without a record uses the outcome pattern
   (which slots are right, margins) of the nearest recorded position, the earlier one on a tie.  With stride 1
   every position has its own record and nothing is borrowed.
4. Off the true sequence there are no records.  Token counts do not need them (all of it is wasted), but the
   chain keeps spending rounds until the chunk is full.  ``offpath="replay"`` (default) counts those rounds by
   reusing the recorded patterns of the matching positions as if the chunk were still right.
   ``offpath="stop"`` hands over at once: a lower bound on cost, so an upper bound on speed.
5. ``trust`` needs p_fast(drafted token).  It is exact up to and including the first wrong drafted slot, which
   is all the replay uses on the true sequence.  Traces without ``p_draft`` fall back to p_true when the draft
   is right, p_top when it is fast mode's top token, and the runner-up probability otherwise (an upper bound).
6. Ends.  A prompt counts len(continuation) - 1 tokens (the first one comes from the prompt pass, as in
   cascade.Ledger).  The real chain does not know where the sequence ends and still fills its chunk; a round
   that runs past the end of the recording borrows the pattern of the record one pass length (16 positions, or
   a multiple) earlier, costs its passes and gains nothing.  So the last cycle of a prompt has the right number
   of full passes, but its drafter and fast passes are an estimate.  A guess past the end of the recording
   counts neither as confirmed nor as rejected in full_accept.  End-of-sequence tokens are not treated specially.
7. A fast pass is charged the mean measured cost of the recorded passes (or what ``costs`` says), a drafter
   pass its pass cost, a full pass 1.

Bridge replay (``--bridge``)
----------------------------
    python -m glimmer_moe.chainsim results/traces_addon25b.pt --bridge --out results/bridge_phase1.json

One context-refresh step per cycle: when the first block looks good up to a refresh point k*, one context-only
fast pass over its first k* tokens (BRIDGE_COST) lets the drafter propose a second block from slot k* on, and
the full model checks [anchor + block 1 up to k* + block 2] in one pass.  Fast mode judges no token.
``bridge_oracle`` / ``bridge_gate`` / ``bridge_sweep`` score this over the recorded positions; ``simulate`` with
the kinds below replays it in chain order.
    tree    drafter + full, the full pass also checks the drafter's 1-level candidate tree (``tree_len``)
    bridge  dict(kind="bridge", gate=..., tree=False, oracle_k=None, borrow="earlier" | "later", branch="oracle")
Its approximations: the second block is the recorded draft of position anchor + k*, made on an exact context
(the provisional fast-mode states are taken to be as good); a position without a record borrows the nearest
record (``borrow`` picks the earlier or the later one on a tie); with ``tree`` and branch "oracle" the bridged
rows are taken to hold the branch that turns out right (upper bound), with "greedy" only the greedy row is
bridged (lower bound).

Lazy-KV replay (``--lazy``)
---------------------------
    python -m glimmer_moe.chainsim results/traces_addon25b.pt --lazy --chain results/chain.json \
        --stage2 results/chain_stage2.json --out results/lazykv_phase1.json

A decoding policy that is NOT lossless: tokens on which the drafter and fast mode agree are emitted without a
full pass ("lazy"), and the next full pass rewrites their cache entries and counts how many of them the full
model would have picked itself.  One cycle, from the anchor (the newest emitted token):
    1. the drafter proposes 15 tokens;
    2. pre-gate: when the drafter's confidence in slot 1 is below ``tau_hard``, no fast pass: full pass on the
       raw draft;
    3. one fast pass over [anchor + draft]; walk the slots in order (gap = p_top - p_runner-up of fast mode):
           drafted == fast top and (gap >= tau_agree or p_fast(drafted) >= tau_prob)   accept it, go on
           drafted != fast top and gap >= tau_override                                 accept fast top, stop
           otherwise                                                                   stop
    4. lazy commit when len(accepted) >= min_lazy and lazy tokens so far + len(accepted) < max_lazy: the accepted
       tokens are emitted, no full pass;
    5. otherwise one full pass that also scrubs the lazy tokens.  Its guesses:
           pre-gate fired                    the raw draft
           stuck (accepted < min_lazy)       the accepted tokens when the walk ended with an override, else the
                                             raw draft
           budget hit (accepted >= min_lazy) the accepted tokens are first emitted lazily, then the rest of the
                                             draft after them is checked (nothing after an override)
       The full pass accepts the leading right guesses and gives its own next token, as in the lossless chain.
Policies:
    lazy        dict(kind="lazy", fast=0.125, tau_agree=0.3, tau_prob=None, tau_override=None, min_lazy=2,
                max_lazy=32, tau_hard=0.0, borrow="earlier", final_scrub=True)
    lazy_draft  the ablation without fast mode: dict(kind="lazy_draft", tau_conf=0.9, max_lazy=32,
                borrow="earlier", rest=False).  The leading drafted tokens with confidence >= tau_conf (at most
                max_lazy) are emitted unchecked, then a full pass over [anchor + those tokens] gives exact cache
                entries and its own next token.  ``rest=True`` (not what the chain does) also lets that full
                pass check the rest of the draft.
Counted: tokens, full / fast / drafter passes, lazy commits, budget hits, scrubs (full passes that rewrote
lazy tokens), lazily emitted tokens and how many are right, cut walks (g. below).  agreement = 1 - wrong lazy
tokens / all tokens ("step-level agreement"); vs_draft = speed over the drafter + full replay under the same
stand-in rule.
What the replay does NOT see (read the numbers with this in mind):
 a. It walks the TRUE sequence.  A lazily emitted token that is not the true one counts as one error, the walk
    of that cycle ends there (the recorded rows after it saw other inputs), and the replay goes on along the
    true sequence as if the true token had been emitted.  The real chain goes on from the wrong token: its
    walk may accept more tokens in that cycle, and later tokens are judged against a different prefix.
 b. The recorded fast rows and drafts sit on an EXACT prefix.  In the real loop the fast pass of a lazy stretch
    runs on approximate cache entries and the drafter sees fast-mode tap states for the lazy tokens.  Neither
    drift is in the replay, so it is optimistic for long lazy stretches (large max_lazy).
 c. Per-pass routing: the recorded pass held 16 true tokens, the real one holds the draft (approximation 2).
 d. Stride: a position without a record uses a neighbour's record as a stand-in, ``borrow`` = "earlier" or
    "later".  The baseline is replayed under the same rule.  The stand-in is not neutral: after a miss the
    earlier record spends its first slot on the token that was just missed.  On the stride-2 traces the
    replay's drafter + full is about 10% slower than the measured one on the same prompts, so read ratios, and
    see ``lazy_positions`` for an estimate that needs no stand-in.  With stride 1 nothing is borrowed.
 e. Ends: a walk that runs out of recorded slots stops there.  A prompt that ends with lazy tokens outstanding
    is charged one more full pass (``final_scrub``, default on): a longer text would need it.
 f. After a wrong lazy token in a budget-hit cycle the rest of the draft is scored against the true sequence.
 g. Cut walks.  Because of a., a walk that accepts a wrong drafted token with fewer than min_lazy tokens accepted
    counts as stuck: the full pass checks the raw draft and removes the wrong token, so no error is counted.  The
    real walk goes on past that token and may still reach min_lazy and commit it.  ``lazy_cut`` counts these
    cycles and ``agreement_low`` = 1 - (wrong lazy tokens + cut walks) / tokens is the agreement if every one of
    them commits.  With min_lazy 2 or 3 there are as many cut walks as counted errors or more, so a larger
    min_lazy looks better in ``agreement`` than it is.
 h. At most one wrong token is counted per walk (a.), and b. and c. hide more.  ``agreement`` is therefore an
    upper bound.  In the first real runs on the same 10 prompts (results/chain_lazykv_125.json as of 19 Dec
    2026, fast 12.5%, two settings) the fast passes and lazy tokens were close to the replay (231 and 381
    against 226 and 398; 83 and 317 against 98 and 338), but about twice as many lazy tokens were wrong (52
    against 23, 26 against 12): 95.9% step-level agreement where the replay says 98.2%, 98.0% where it says
    99.1%.  Their speed against drafter + full was 0.90x and 0.98x; the later stand-in gives 0.91x and 0.98x,
    the earlier one 0.95x and 1.02x, so of the two rules of d. the later one is the one to read.
``lazy_tables`` gives the agreement tables, ``wall_fit`` seconds per pass from stored real runs, ``lazy_sweep``
the grid search, ``lazy_positions`` the same policy scored over the recorded positions instead of chain order,
and ``lazy_report`` prints all of it.  A policy with gate="oracle" runs the fast pass only in the cycles that
commit (hindsight: a bound for any pre-gate, not runnable).
The frontier of LAZY_GRID sits at its largest tau_hard, so ``lazy_report`` runs a second sweep with the stronger
pre-gates LAZY_HARD_MORE and answers the kill switch for both.  The speed does not stop at 1.00x of drafter +
full as tau_hard grows: a fast pass that is only run when the drafter is nearly sure of slot 1 can pay.
"""
from __future__ import annotations

import argparse
import bisect
import copy
import itertools
import json
import re

BUCKETS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)  # margin buckets for the calibration tables
DRAFT_COST = 0.151  # DFlash-2 pass on Glimmer 1.5, measured
BRIDGE_COST = 0.265  # context-only fast pass (layers 0..49, no output head), cost model
BRIDGE_KS = (4, 6, 8, 10, 12, 14)  # refresh points that traces with stride 2 replay exactly
BRIDGE_TAUS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)  # gate grid: cumulative confidence
BRIDGE_TAILS = (None, 0.9, 0.7, 0.5, 0.3, 0.1)  # gate grid: collapse of the confidence after the refresh point
BRIDGE_GO = dict(single=2.2, tree=3.0)  # Part A: tokens per fired bridge step a realisable gate must reach
BRIDGE_STOP = dict(single=1.6, tree=2.3)  # Part A: below this even with an oracle gate, stop


def _l(x):
    """Tensor, list or number -> list."""
    if x is None:
        return None
    x = x.tolist() if hasattr(x, "tolist") else x
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _mean(xs) -> float:
    return sum(xs) / len(xs)


def _lead(flags) -> int:
    n = 0
    for f in flags:
        if not f:
            break
        n += 1
    return n


class _Fast:
    __slots__ = ("L", "fr", "fa", "mg", "pt", "pd")


class _Rec:
    __slots__ = ("t", "nt", "nb", "nd", "m", "dr", "conf", "cont", "inc", "fast")


class _Prompt:
    __slots__ = ("T", "recs", "near", "full", "late", "at")


class Traces:
    """Traces turned into plain lists.  ``prompts[i].recs`` are sorted by position."""

    def __init__(self, raw):
        if isinstance(raw, str):
            import torch

            raw = torch.load(raw)
        self.meta = dict(raw.get("meta") or {}) if isinstance(raw, dict) else {}
        self.prompts = [self._prompt(p) for p in (raw["prompts"] if isinstance(raw, dict) else raw) if len(p)]
        keys = [set(r.fast) for p in self.prompts for r in p.recs]
        self.keys = sorted(set.intersection(*keys)) if keys else []
        self.has_conf = bool(keys) and all(r.conf for p in self.prompts for r in p.recs)
        self.has_cont = bool(keys) and all(r.cont is not None for p in self.prompts for r in p.recs)

    @staticmethod
    def _prompt(records):
        p = _Prompt()
        p.recs = []
        for r in sorted(records, key=lambda r: int(r["t"])):
            true, draft = _l(r["true"]), _l(r["draft"])
            q = _Rec()
            q.t, q.nt, q.nb = int(r["t"]), len(true), len(draft)  # position, known next tokens, drafted tokens
            q.nd = min(len(draft), len(true))  # drafted slots with a known true token
            q.dr = [draft[j] == true[j] for j in range(q.nd)]
            q.m = _lead(q.dr)
            q.conf = _l(r.get("conf"))
            q.cont, q.inc = _l(r.get("cont")), _l(r.get("in_cand"))
            q.fast = {}
            for k, f in (r.get("fast") or {}).items():
                top, pt, p2, ptrue = _l(f["top"]), _l(f["p_top"]), _l(f["p_2"]), _l(f["p_true"])
                g = _Fast()
                g.L = min(len(top), len(true))
                g.fr = [top[j] == true[j] for j in range(g.L)]
                g.fa = [top[j] == draft[j] for j in range(min(g.L, q.nd))]
                g.mg = [pt[j] - p2[j] for j in range(g.L)]
                g.pt = pt[: g.L]
                pd = _l(f.get("p_draft"))
                if pd is None:  # approximation 5
                    pd = [ptrue[j] if q.dr[j] else (pt[j] if g.fa[j] else p2[j]) for j in range(len(g.fa))]
                g.pd = pd[: len(g.fa)]
                q.fast[str(k)] = g
            p.recs.append(q)
        p.T = max(r.t + r.nt for r in p.recs) + 1  # tokens of the continuation
        ts = [r.t for r in p.recs]
        p.full = max(range(len(ts)), key=lambda i: (p.recs[i].nt, i))  # the last record that has every slot
        p.near, p.late = [], []
        for pos in range(p.T):  # nearest recorded position, the earlier one on a tie (``late``: the later one)
            i = bisect.bisect_right(ts, pos)
            cand = [j for j in (i - 1, i) if 0 <= j < len(ts)]
            p.near.append(min(cand, key=lambda j: (abs(ts[j] - pos), j)))
            p.late.append(min(cand, key=lambda j: (abs(ts[j] - pos), -j)))
        p.at = {r.t: r for r in p.recs}  # exact positions only
        return p

    def subset(self, idx) -> "Traces":
        """The same traces with only the prompts ``idx``."""
        sub = copy.copy(self)
        sub.prompts = [self.prompts[i] for i in idx]
        return sub

    def key(self, fast=None) -> str:
        if fast is None:
            if not self.keys:
                raise ValueError("the traces hold no fast-mode records")
            return self.keys[0]
        for k in self.keys:
            if k == str(fast) or abs(float(k) - float(fast)) < 1e-9:
                return k
        raise KeyError(f"no fast-mode records for {fast!r}; have {self.keys}")


def load(traces) -> Traces:
    """A path, the saved dict, or a bare list of per-prompt record lists -> Traces."""
    return traces if isinstance(traces, Traces) else Traces(traces)


def costs_for(traces, fast=None, **over) -> dict:
    """Pass costs in full passes: measured values from the traces' meta where present, ``over`` wins."""
    tr = load(traces)
    c = dict(full=1.0, draft=tr.meta.get("drafter_pass_cost") or DRAFT_COST, fast=None)
    if tr.keys:
        k = tr.key(fast)
        c["fast"] = (tr.meta.get("fast_cost") or {}).get(k)
        if c["fast"] is None:  # attention + head, the kept share of the feed-forward weights, router and add-on
            c["fast"] = 0.218 + 0.782 * float(k) + 0.01
    c.update({k: v for k, v in over.items() if v is not None})
    return c


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def _rate(pairs):
    pairs = list(pairs)
    return sum(pairs) / len(pairs) if pairs else None


def _one_fix(r: _Rec, f: _Fast):
    """Leading true tokens of round 1 as the chain builds it, and with the rest of the draft appended."""
    n = _lead(f.fa)
    if n > r.m:  # fast mode agreed with a wrong drafted token
        return r.m, r.m
    if n >= f.L or not f.fr[n]:
        return n, n
    return n + 1, n + 1 + _lead(r.dr[n + 1 :])


def summarize(traces) -> dict:
    """Conditional statistics of the drafter and fast mode on the same positions.

    draft:  right_by_slot (slot j right, whatever came before), lead_by_slot (slots 0..j all right), run_mean
            (leading right tokens per draft), accept (per-token acceptance as cascade.Ledger counts it) and, when
            a confidence was recorded, its calibration (accuracy of slot 0 by confidence bucket).
    fast[keep]:  right (top token = true token, over all recorded rows), right_by_slot, right_given_draft_right,
            right_given_draft_wrong, agrees_wrong_draft (top token = the wrong drafted token), run_mean (leading
            right rows of a pass), first_miss (at the first wrong drafted slot: spoiled = fast mode had already
            overruled a right drafted token, fixed = it gives the true token, agrees = it repeats the wrong
            draft, other = it gives a third token; the four add up to 1), round1_run / one_fix_run (leading true
            tokens after one round as the chain builds it / with the rest of the draft appended), calibration
            (accuracy by top-1/top-2 margin bucket) and cost.
    """
    tr = load(traces)
    recs = [r for p in tr.prompts for r in p.recs]
    nb = max((r.nb for r in recs), default=0)
    out = dict(prompts=len(tr.prompts), positions=len(recs), tokens=sum(p.T - 1 for p in tr.prompts), meta=tr.meta)
    ok = sum(r.m for r in recs)
    out["draft"] = dict(
        right_by_slot=[_rate(r.dr[j] for r in recs if r.nd > j) for j in range(nb)],
        lead_by_slot=[_rate(r.m > j for r in recs if r.nd > j) for j in range(nb)],
        run_mean=_rate(r.m for r in recs),
        accept=ok / max(ok + sum(1 for r in recs if r.m < r.nd), 1),
    )
    if tr.has_conf:
        out["draft"]["conf_calibration"] = _buckets((r.conf[0], r.dr[0]) for r in recs if r.nd)
        out["draft"]["lead4_by_conf4"] = _buckets((_mean(r.conf[:4]), r.m >= min(4, r.nd)) for r in recs if r.nd)
    miss = [r for r in recs if r.m < r.nd]  # drafts with a first wrong slot
    if tr.has_cont and miss:
        out["draft"]["first_miss_in_candidates"] = _rate(r.inc[r.m] for r in miss)
        out["draft"]["cont_run_after_fix"] = _rate(r.cont[r.m] for r in miss)
        out["draft"]["tail_run_after_fix"] = _rate(_lead(r.dr[r.m + 1 :]) for r in miss)
    out["fast"] = {}
    for k in tr.keys:
        fs = [(r, r.fast[k]) for r in recs]
        L = max((f.L for _, f in fs), default=0)
        both = [(f.fr[j], r.dr[j], f.fa[j]) for r, f in fs for j in range(len(f.fa))]
        miss = [(r, f, _lead(f.fa)) for r, f in fs if r.m < len(f.fa)]  # the draft has a first wrong slot
        fix = [_one_fix(r, f) for r, f in fs]
        out["fast"][k] = dict(
            cost=costs_for(tr, k)["fast"],
            right=_rate(x for _, f in fs for x in f.fr),
            right_by_slot=[_rate(f.fr[j] for _, f in fs if f.L > j) for j in range(L)],
            right_given_draft_right=_rate(a for a, d, _ in both if d),
            right_given_draft_wrong=_rate(a for a, d, _ in both if not d),
            agrees_wrong_draft=_rate(g for _, d, g in both if not d),
            run_mean=_rate(_lead(f.fr) for _, f in fs),
            first_miss=dict(
                n=len(miss),
                spoiled=_rate(n < r.m for r, f, n in miss),
                fixed=_rate(n == r.m and f.fr[r.m] for r, f, n in miss),
                agrees=_rate(n > r.m for r, f, n in miss),
                other=_rate(n == r.m and not f.fr[r.m] for r, f, n in miss),
            ),
            round1_run=_rate(a for a, _ in fix),
            one_fix_run=_rate(b for _, b in fix),
            calibration=_buckets((f.mg[j], f.fr[j]) for _, f in fs for j in range(f.L)),
        )
    return out


def _buckets(pairs):
    acc = [[0, 0] for _ in BUCKETS[:-1]]
    for x, right in pairs:
        i = min(max(bisect.bisect_right(BUCKETS, x) - 1, 0), len(acc) - 1)
        acc[i][0] += 1
        acc[i][1] += bool(right)
    return [dict(lo=BUCKETS[i], hi=BUCKETS[i + 1], n=n, acc=r / n if n else None) for i, (n, r) in enumerate(acc)]


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #
def plain() -> dict:
    return dict(kind="draft")


def today(fast=None, chunk: int = 16, stop_margin: float = 0.3, **knobs) -> dict:
    """The chain as cascade.Chain runs it (early handover when stop_margin > 0), plus any knobs."""
    return dict(kind="chain", fast=fast, chunk=chunk, stop_margin=stop_margin, **knobs)


def _borrow(p: _Prompt, pos: int) -> _Rec:
    """The record whose pattern stands in for a round that runs past the end of the recording (approximation 6):
    the one a whole pass length (or a multiple of it) earlier, among the last records that have every slot."""
    last = p.recs[p.full]
    return p.recs[p.near[max(last.t - (last.t - pos) % max(last.nt, 1), 0)]]


def _cycle(p: _Prompt, a: int, pol: dict, key, limit: int):
    """One cycle from anchor position ``a``.  Returns (tokens gained, drafter passes, fast passes, tokens the
    full model checked, of those confirmed, drafted tokens fast mode checked, of those kept).

    A miss of the full model is counted only where the recording still holds the true token: a guess that runs
    past the end of the recording is neither confirmed nor rejected."""
    left = limit - a  # tokens still to produce
    if pol["kind"] == "full":
        return 1, 0, 0, 0, 0, 0, 0
    if pol["kind"] == "draft":
        r = p.recs[p.near[a]]
        m = min(r.m, r.nd, p.T - 1 - a)
        return min(m + 1, left), 1, 0, m + (1 if m < r.nb and a + m < p.T - 1 else 0), m, 0, 0
    chunk, margin, trust = pol.get("chunk", 16), pol.get("stop_margin", 0.0), pol.get("trust")
    rounds_max, pad, skip = pol.get("max_rounds"), pol.get("pad"), pol.get("skip_conf")
    pad = "unsure" if pad is True else pad
    stop_off, slots = pol.get("offpath", "replay") == "stop", pol.get("conf_slots", 4)
    pos, good, clen, on = a, 0, 0, True
    nd_, nf, fc, fk = 0, 0, 0, 0

    def kept(f, nd):  # leading drafted tokens fast mode lets through
        n = 0
        if not trust:
            while n < nd and f.fa[n]:
                n += 1
        else:
            while n < nd and f.pd[n] >= trust * f.pt[n]:
                n += 1
        return n

    while True:
        lim = p.T - 1 - pos  # true tokens known after the round's first token
        r = p.recs[p.near[pos]] if lim > 0 else None
        if r is not None:
            f = r.fast[key]
            nd = min(r.nd, lim, len(f.fa))
            n = kept(f, nd)
            confident = bool(skip) and nd_ == 0 and _mean(r.conf[:slots]) >= skip
            if not confident and (n >= lim or n >= f.L):  # the recording ends inside this round: take what is known
                if on:
                    good += min(n, r.m)
                on, r = False, None
        if r is None:  # past the end (approximation 6): a borrowed pattern, nothing more to gain
            on, r = False, _borrow(p, pos)
            f = r.fast[key]
            nd = min(r.nd, len(f.fa))
            n = kept(f, nd)
            confident = bool(skip) and nd_ == 0 and _mean(r.conf[:slots]) >= skip
            if not confident and n >= f.L:
                break
        m = min(r.m, nd)
        nd_ += 1
        if confident:  # the raw draft goes to the full model, no fast pass for this round
            if on:
                good += m
            clen += r.nb
            break
        nf += 1
        fk += n
        fc += n + (1 if n < r.nb else 0)
        unsure = margin > 0 and f.mg[n] < margin
        fixed = False  # fast mode put the true token at slot n, on the true sequence
        if on:
            if n > m:  # it let a wrong drafted token through
                good += m
                on = False
            else:
                good += n
                if unsure:
                    if pad and n < r.nb:  # the rest of this draft goes along: slots n .. m - 1 are right
                        good += m - n
                    elif pad and f.fr[n]:  # no draft left: fast mode's own unsure token goes along
                        good += 1
                elif f.fr[n]:
                    good += 1
                    fixed = True
                else:
                    on = False
        if unsure:
            clen += max(r.nb, n + 1) if pad else n
            break
        clen += n + 1
        if clen >= chunk or (rounds_max and nd_ >= rounds_max) or (stop_off and not on):
            if pad in ("cont", "tail") and n + 1 < r.nb:  # guesses for the slots after the replaced one go along
                if fixed:
                    good += r.cont[n] if pad == "cont" else _lead(r.dr[n + 1 : nd])
                clen += r.nb - n - 1
            break
        pos += n + 1
    good = min(good, p.T - 1 - a)
    miss = good < clen and a + good < p.T - 1  # the token after the confirmed part is in the recording and is wrong
    return min(good + 1, left), nd_, nf, min(good, clen) + (1 if miss else 0), min(good, clen), fc, fk


def simulate(traces, policy: dict, costs: dict | None = None, max_tokens: int | None = None) -> dict:
    """Replay ``policy`` over every prompt.  ``costs``: dict(full, draft, fast) in full passes (default: measured,
    see costs_for).  ``max_tokens``: stop each prompt once that many new tokens exist (the first one, which comes
    from the prompt pass, included), as cascade.Chain.generate does; default: to the end of the recording.

    Returns tokens, the three pass counts, tokens_per_full_pass, passes_per_token (dict), rounds_per_full_pass,
    full_accept and fast_accept (as cascade.Ledger counts them), cost and speedup (tokens per unit of cost; plain
    decoding is 1.0).  The kinds "tree" and "bridge" (see the module text and ``_bridge_cycle``) count the
    context-only bridge passes in fast_passes, cost them with costs["fast"] (default BRIDGE_COST) and add per
    cycle: g (share of cycles in which the bridge fired), p_hit (block 1 held up to the refresh point, given a
    fire), delta_hit (tokens gained over the same cycle without the bridge, given a hit) and their product.
    """
    tr = load(traces)
    pol = dict(policy)
    if pol["kind"] in ("lazy", "lazy_draft"):  # not lossless: see "Lazy-KV replay" in the module text
        return _lazy_simulate(tr, pol, costs, max_tokens)
    key = None
    bridge = pol["kind"] in ("tree", "bridge")
    if bridge:
        _bridge_check(tr, pol["kind"] == "tree" or bool(pol.get("tree")), pol.get("branch", "oracle"),
                      bool(pol.get("gate")) and not pol.get("oracle_k"))
        if pol.get("borrow", "earlier") not in ("earlier", "later"):
            raise ValueError(f"unknown stand-in rule {pol.get('borrow')!r}")
    if pol["kind"] == "chain":
        key = tr.key(pol.get("fast"))
        if pol.get("skip_conf") and not tr.has_conf:
            raise ValueError("skip_conf needs traces with a drafter confidence")
        if pol.get("pad") == "cont" and not tr.has_cont:
            raise ValueError("pad='cont' needs traces with the drafter's continuation runs")
        if pol.get("pad") not in (None, False, True, "unsure", "cont", "tail"):
            raise ValueError(f"unknown pad mode {pol.get('pad')!r}")
    c = dict(costs_for(tr, key if key is not None else None)) if costs is None else dict(costs)
    if bridge and (costs is None or c.get("fast") is None):
        c["fast"] = BRIDGE_COST  # the pass counted in fast_passes is the context-only bridge pass
    tot = dict(tokens=0, full=0, draft=0, fast=0, fchk=0, fok=0, schk=0, sok=0, fire=0, hit=0, gain=0)
    for p in tr.prompts:
        limit = p.T - 1 if max_tokens is None else min(p.T - 1, max_tokens - 1)
        a = 0
        while a < limit:
            if bridge:
                g, nd, nf, chk, ok, fire, hit, gain = _bridge_cycle(p, a, pol, limit)
                schk = sok = 0
                tot["fire"] += fire
                tot["hit"] += hit
                tot["gain"] += gain
            else:
                g, nd, nf, chk, ok, schk, sok = _cycle(p, a, pol, key, limit)
            a += g
            tot["tokens"] += g
            tot["full"] += 1
            tot["draft"] += nd
            tot["fast"] += nf
            tot["fchk"] += chk
            tot["fok"] += ok
            tot["schk"] += schk
            tot["sok"] += sok
    n, full = max(tot["tokens"], 1), max(tot["full"], 1)
    cost = tot["full"] * c["full"] + tot["draft"] * c["draft"] + tot["fast"] * (c.get("fast") or 0.0)
    extra = {}
    if bridge:  # per cycle: how often the bridge fired, how often block 1 held up to k*, tokens gained when it did
        p_hit = tot["hit"] / tot["fire"] if tot["fire"] else None
        delta = tot["gain"] / tot["hit"] if tot["hit"] else None
        extra = dict(g=tot["fire"] / full, p_hit=p_hit, delta_hit=delta,
                     product=p_hit * delta if tot["hit"] else (0.0 if tot["fire"] else None))
    return dict(
        **extra,
        policy=pol, costs=c, tokens=tot["tokens"], full_passes=tot["full"], fast_passes=tot["fast"], draft_passes=tot["draft"],
        tokens_per_full_pass=tot["tokens"] / full,
        passes_per_token=dict(full=tot["full"] / n, fast=tot["fast"] / n, draft=tot["draft"] / n),
        rounds_per_full_pass=tot["draft"] / full,
        full_accept=tot["fok"] / tot["fchk"] if tot["fchk"] else None,
        fast_accept=tot["sok"] / tot["schk"] if tot["schk"] else None,
        cost=cost, speedup=tot["tokens"] / max(cost, 1e-9),
    )


def describe(pol: dict) -> str:
    if pol["kind"] in ("lazy", "lazy_draft"):
        return lazy_name(pol)
    if pol["kind"] == "tree" or (pol["kind"] == "bridge" and not pol.get("gate") and not pol.get("oracle_k")):
        tree = pol["kind"] == "tree" or pol.get("tree")
        return "drafter + full" + (", candidate tree" if tree else "") + (", later stand-in" if pol.get("borrow") == "later" else "")
    if pol["kind"] == "bridge":
        what = f"oracle k = {pol['oracle_k']}" if pol.get("oracle_k") else gate_name(pol.get("gate"))
        return (f"bridge {what}" + (", candidate tree" if pol.get("tree") else "")
                + (", later stand-in" if pol.get("borrow") == "later" else ""))
    if pol["kind"] != "chain":
        return {"full": "full model only", "draft": "drafter + full"}[pol["kind"]]
    s = f"chain fast={pol.get('fast')} chunk={pol.get('chunk', 16)} stop_margin={pol.get('stop_margin', 0.0)}"
    for k in ("trust", "max_rounds", "pad", "skip_conf", "offpath"):
        if pol.get(k):
            s += f" {k}={pol[k]}"
    return s


def _line(res: dict, base: float | None = None) -> str:
    ppt = res["passes_per_token"]
    rel = "" if base is None else f"  {res['speedup'] / base:5.2f}x drafter + full"
    return (f"{res['speedup']:5.2f}x plain{rel}  tok/full {res['tokens_per_full_pass']:5.2f}  passes/token full {ppt['full']:.3f} "
            f"fast {ppt['fast']:.3f} draft {ppt['draft']:.3f}  {describe(res['policy'])}")


GRID = dict(
    chunk=(2, 4, 8, 16),
    stop_margin=(0.0, 0.3, 0.6, 0.9),
    trust=(None, 0.3, 0.1, 0.03),
    max_rounds=(None, 1, 2),
    pad=(None, "unsure", "cont", "tail"),
)


def sweep(traces, fast=None, costs: dict | None = None, grid: dict | None = None, top: int = 5, offpath: str = "replay",
          log=print) -> dict:
    """Try every combination of the knobs in ``grid`` (default GRID; skip_conf thresholds are added from the
    recorded confidences) for the fast configuration ``fast`` (default: every recorded one).

    Prints drafter + full, today's chain and the best settings, and returns them:
    dict(base=..., today={key: ...}, best={key: [the ``top`` best results]}, held_out={key: ...}).

    The best of many settings flatters itself.  With 4 or more prompts the search is therefore repeated on every
    second prompt and its winner is scored on the other prompts (``held_out``); read that line, not the best one,
    as the estimate of what the setting is worth.
    """
    tr = load(traces)
    grid = dict(GRID if grid is None else grid)
    if not tr.has_cont:
        grid["pad"] = tuple(x for x in grid["pad"] if x != "cont")
    if "skip_conf" not in grid and tr.has_conf:
        conf = sorted(_mean(r.conf[:4]) for p in tr.prompts for r in p.recs)
        grid["skip_conf"] = (None,) + tuple(sorted({round(conf[int(q * (len(conf) - 1))], 4) for q in (0.25, 0.5, 0.75)}))
    base = simulate(tr, plain(), costs if costs is not None else costs_for(tr, None if not tr.keys else tr.keys[0]))
    out = dict(base=base, today={}, best={}, held_out={})
    n = len(tr.prompts)
    half_a, half_b = tr.subset(range(0, n, 2)), tr.subset(range(1, n, 2))
    log(f"{len(tr.prompts)} prompts, {base['tokens']} tokens, draft pass {base['costs']['draft']:.3f}")
    log("drafter + full        " + _line(base))
    names = list(grid)
    for key in ([tr.key(fast)] if fast is not None else tr.keys):
        c = costs_for(tr, key) if costs is None else dict(costs)
        out["today"][key] = simulate(tr, today(key, offpath=offpath), c)
        res = []
        for combo in itertools.product(*(grid[n] for n in names)):
            pol = dict(kind="chain", fast=key, offpath=offpath, **dict(zip(names, combo)))
            if pol.get("max_rounds") == 1 and pol.get("chunk") != grid["chunk"][-1]:
                continue  # with one round the chunk length does not matter
            res.append(simulate(tr, pol, c))
        res.sort(key=lambda r: -r["speedup"])
        out["best"][key] = res[:top]
        if n >= 4:
            tuned = max((simulate(half_a, r["policy"], c) for r in res), key=lambda r: r["speedup"])
            held, held_base = simulate(half_b, tuned["policy"], c), simulate(half_b, plain(), c)
            out["held_out"][key] = dict(result=held, base=held_base, tuned_on=len(half_a.prompts), scored_on=len(half_b.prompts))
        log(f"fast {key} (pass cost {c['fast']:.3f}), {len(res)} settings tried:")
        log("  today's chain       " + _line(out["today"][key], base["speedup"]))
        for i, r in enumerate(res[:top]):
            log(f"  {'best' if i == 0 else '    '} #{i + 1}             " + _line(r, base["speedup"]))
        best = res[0]
        verdict = "beats" if best["speedup"] > base["speedup"] else "does not beat"
        log(f"  => best setting {verdict} drafter + full: {best['speedup']:.2f}x against {base['speedup']:.2f}x plain "
            f"({best['speedup'] / base['speedup']:.2f}x)")
        if key in out["held_out"]:
            h = out["held_out"][key]
            log(f"  => held out (searched on {h['tuned_on']} prompts, scored on the other {h['scored_on']}): "
                f"{h['result']['speedup']:.2f}x against {h['base']['speedup']:.2f}x plain "
                f"({h['result']['speedup'] / h['base']['speedup']:.2f}x)  {describe(h['result']['policy'])}")
    return out


def compare_measured(traces, chain_json: str, log=print) -> dict:
    """Replay next to the measured chain runs in results/chain.json, over the same prompts.  Drafter + full must
    match exactly with stride 1 (nothing is approximated there); the chain rows show how far the approximations
    are off."""
    tr = load(traces)
    runs = json.loads(open(chain_json).read())["runs"]
    n = len(tr.prompts)
    addon = ", add-on" if tr.meta.get("addon") else ""
    want = {"drafter + full": plain()}
    for k in tr.keys:
        want[f"drafter + fast {float(k):.0%} early handover + per-pass{addon} + full"] = today(k, 16, 0.3)
    out = {}
    for name, pol in want.items():
        rows = [runs[str(i)][name] for i in range(n) if name in runs.get(str(i), {})]
        if len(rows) < n:
            continue
        toks = sum(r["tokens_per_full_pass"] * r["full_passes"] for r in rows)
        full, cost = sum(r["full_passes"] for r in rows), sum(r["cost_units"] for r in rows)
        fast = sum(r.get("fast_passes", 0) for r in rows)
        acc = {k: _rate(r[k] for r in rows if r.get(k) is not None) for k in ("full_accept", "fast_accept")}  # mean over prompts
        sim = simulate(tr, pol)
        out[name] = dict(measured=dict(tokens_per_full_pass=toks / full, speedup=toks / cost, full_passes=full, fast_passes=fast, **acc),
                         replay=sim)
        f3 = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
        log(f"{name}:")
        log(f"  measured {full} full / {fast} fast passes, {toks / full:.2f} tokens per full pass, {toks / cost:.2f}x, "
            f"accepted by full {f3(acc['full_accept'])}, by fast {f3(acc['fast_accept'])}")
        log(f"  replay   {sim['full_passes']} full / {sim['fast_passes']} fast passes, {sim['tokens_per_full_pass']:.2f} tokens per full pass, "
            f"{sim['speedup']:.2f}x, accepted by full {f3(sim['full_accept'])}, by fast {f3(sim['fast_accept'])}")
    return out


def print_summary(s: dict, log=print):
    f3 = lambda x: "  n/a" if x is None else f"{x:.3f}"  # noqa: E731
    d = s["draft"]
    log(f"{s['prompts']} prompts, {s['positions']} recorded positions, {s['tokens']} tokens")
    log(f"draft: per-token acceptance {f3(d['accept'])}, leading right tokens {f3(d['run_mean'])}")
    log("  right by slot      " + " ".join(f3(x) for x in d["right_by_slot"]))
    log("  all right up to it " + " ".join(f3(x) for x in d["lead_by_slot"]))
    lead4 = d.get("lead4_by_conf4", [])
    for i, row in enumerate(d.get("conf_calibration", [])):
        if row["n"] or lead4[i]["n"]:
            log(f"  confidence {row['lo']:.1f}-{row['hi']:.1f}: slot 0 right {f3(row['acc'])} ({row['n']} drafts); by the mean "
                f"over 4 slots: first 4 right {f3(lead4[i]['acc'])} ({lead4[i]['n']} drafts)")
    if "cont_run_after_fix" in d:
        log(f"  at the first wrong slot the true token is among the drafter's candidates {f3(d['first_miss_in_candidates'])}; "
            f"once it is fixed, right tokens that follow: {f3(d['cont_run_after_fix'])} by the drafter's continuation, "
            f"{f3(d['tail_run_after_fix'])} in the draft as it was")
    for k, f in s["fast"].items():
        fm = f["first_miss"]
        log(f"fast {k} (pass cost {f3(f['cost'])}): top token right {f3(f['right'])}, leading right rows {f3(f['run_mean'])}")
        log("  right by slot      " + " ".join(f3(x) for x in f["right_by_slot"]))
        log(f"  right when the drafted token is right {f3(f['right_given_draft_right'])}, when it is wrong "
            f"{f3(f['right_given_draft_wrong'])}; repeats a wrong drafted token {f3(f['agrees_wrong_draft'])}")
        log(f"  at the first wrong drafted slot ({fm['n']} drafts): already overruled a right token {f3(fm['spoiled'])}, "
            f"fixes it {f3(fm['fixed'])}, repeats the wrong token {f3(fm['agrees'])}, third token {f3(fm['other'])}")
        log(f"  leading true tokens after one round: {f3(f['round1_run'])} as the chain builds it, "
            f"{f3(f['one_fix_run'])} with the rest of the draft appended (raw draft: {f3(d['run_mean'])})")
        for row in f["calibration"]:
            if row["n"]:
                log(f"  margin {row['lo']:.1f}-{row['hi']:.1f}: {row['n']:6d} rows, right {f3(row['acc'])}")


# --------------------------------------------------------------------------- #
# Bridge replay: one context-refresh step per cycle
# --------------------------------------------------------------------------- #
def tree_len(r: _Rec) -> int:
    """Leading right tokens of a draft checked with the 1-level candidate tree: the greedy run and, when the true
    token of the first wrong slot is among the drafter's candidates, that token plus the lattice's free
    continuation after it (cut at the end of the block)."""
    f = r.m
    if f >= r.nd or not r.inc or f >= len(r.inc) or not r.inc[f]:
        return f
    return min(r.nd, f + 1 + int(r.cont[f]))


def gate_name(gate) -> str:
    if not gate:
        return "no gate"
    if gate.get("family", "knee") == "wall":
        return f"wall tau {gate.get('tau', 0.5):.2f}" + (f" k {gate['k']}" if gate.get("k") else "")
    s = f"knee tau {gate.get('tau', 0.5):.2f} kmin {gate.get('kmin') or BRIDGE_KS[0]}"
    return s + ("" if gate.get("tail") is None else f" tail {gate['tail']:.1f}")


def _bridge_check(tr, tree, branch, need_conf=False):
    if branch not in ("oracle", "greedy"):
        raise ValueError(f"unknown branch rule {branch!r}")
    if tree and not tr.has_cont:
        raise ValueError("the candidate tree needs traces with in_cand and cont")
    if need_conf and not tr.has_conf:
        raise ValueError("a gate needs traces with a drafter confidence")


def _complete(r: _Rec) -> bool:
    """Every drafted slot has a known true token, and so has the free token after the block (16 true tokens)."""
    return r.nd == r.nb and r.nt > r.nb


def _cum(conf):
    """c[j] = conf[0] * ... * conf[j - 1], the cumulative confidence through slot j; c[0] = 1."""
    c = [1.0]
    for x in conf or ():
        c.append(c[-1] * x)
    return c


def _point(c, gate, ks=BRIDGE_KS) -> int:
    if not gate or len(c) < 2:
        return 0
    tau, family = gate.get("tau", 0.5), gate.get("family", "knee")
    if family == "wall":  # the whole block looks right: refresh at its end (k = 14 is the last exact point)
        k = gate.get("k") or max(ks)
        return k if k < len(c) and c[k] >= tau else 0
    if family != "knee":
        raise ValueError(f"unknown gate family {family!r}")
    k = max((k for k in ks if k < len(c) and c[k] >= tau), default=0)
    tail = gate.get("tail")
    if k < (gate.get("kmin") or ks[0]) or (tail is not None and c[-1] > tail * c[k]):
        return 0
    return k


def bridge_point(conf, gate, ks=BRIDGE_KS) -> int:
    """Refresh point k* that ``gate`` picks from the slot confidences of one draft; 0 = no bridge.

    With c_j = conf[0] * ... * conf[j - 1]:
        dict(family="wall", tau=)                 k* = 14 (or gate["k"]) iff c_k* >= tau
        dict(family="knee", tau=, kmin=, tail=)   k* = the largest k in ``ks`` with c_k >= tau; no bridge when
                                                  k* < kmin or, with a tail, unless c_last / c_k* <= tail
    """
    return _point(_cum(_l(conf)), gate, ks)


def _second(p: _Prompt, t: int, run):
    """Leading right tokens of the block drafted at position ``t`` as (low, high, high cut at the block length),
    or None when the traces do not cover it.  Exact when ``t`` has a record.  Otherwise bracketed by its two
    neighbours: the draft one token earlier must spend its first slot on the token at ``t`` (low), the draft one
    token later is credited the token after ``t`` as if drafted right (high)."""
    q = p.at.get(t)
    if q is not None:
        return (run(q),) * 3 if _complete(q) else None
    a, b = p.at.get(t - 1), p.at.get(t + 1)
    if a is None or b is None or not (_complete(a) and _complete(b)):
        return None
    return max(run(a) - 1, 0), run(b) + 1, min(run(b) + 1, b.nb)


def _drafts(tr: Traces, ks, tree=False, branch="oracle") -> list:
    """The drafts that can use every refresh point in ``ks``: (prompt index, cumulative confidences, how far the
    bridged row stays right, leading right tokens without a bridge, {k: block 2 at position + k})."""
    run = tree_len if tree else (lambda r: r.m)
    out = []
    for i, p in enumerate(tr.prompts):
        for r in p.recs:
            if not _complete(r):
                continue
            t2 = {k: _second(p, r.t + k, run) for k in ks}
            if any(v is None for v in t2.values()):
                continue
            b = run(r)
            out.append((i, _cum(r.conf), b if branch == "oracle" else r.m, b, t2))
    return out


def _score(rows, pick, step_cost, cycle_cost) -> dict:
    """``pick(c, s)`` -> refresh point (0 = no bridge) for each draft in ``rows``; the gate statistics and the
    speed arithmetic of the cost model.  With a bracketed block 2, delta_hit / product / ratio are the low end
    and the ``_high`` (as bracketed) and ``_capped`` (block 2 cut at the block length) keys the high end."""
    n, fires, hits, lo, hi, cap = len(rows), 0, 0, 0, 0, 0
    for _, c, s, b, t2 in rows:
        k = pick(c, s)
        if not k:
            continue
        fires += 1
        if s >= k:  # block 1 holds up to the refresh point: block 2 replaces its tail
            hits += 1
            x = t2[k]
            lo, hi, cap = lo + x[0] - (b - k), hi + x[1] - (b - k), cap + x[2] - (b - k)
    if not n:
        return dict(n=0, fires=0, hits=0, g=None, p_hit=None, delta_hit=None, product=None, net_per_draft=None,
                    base_tokens=None, break_even=None, ratio=None)
    base = _mean([b for _, _, _, b, _ in rows]) + 1

    def end(d):
        delta = d / hits if hits else None
        product = hits / fires * delta if hits else (0.0 if fires else None)
        return delta, product, ((base + d / n) / (cycle_cost + fires / n * step_cost)) / (base / cycle_cost)

    delta, product, ratio = end(lo)
    res = dict(n=n, fires=fires, hits=hits, g=fires / n, p_hit=hits / fires if fires else None, delta_hit=delta, product=product,
               net_per_draft=lo / n, base_tokens=base, break_even=base / cycle_cost * step_cost, ratio=ratio)
    if hi != lo or cap != lo:
        res["delta_hit_high"], res["product_high"], res["ratio_high"] = end(hi)
        res["delta_hit_capped"], res["product_capped"], res["ratio_capped"] = end(cap)
    return res


def bridge_oracle(traces, ks=BRIDGE_KS, tree=False, branch="oracle", step_cost=BRIDGE_COST + DRAFT_COST) -> dict:
    """The oracle gate (fires exactly when block 1 survives to k, so p_hit = 1) for every refresh point.

    rows:  one per k: n (eligible pairs: the records at pos and pos + k both have every true token), survive
           (the unconditional rate of slots 1..k all right; this is the gate rate g), t2 (leading right tokens of
           block 2 when block 1 survived), tail (what block 1 would still have given after slot k), delta_hit
           (= t2 - tail, the net gain of a fired step), net_per_draft, base_tokens, break_even and ratio.
    wall:  k = the block length (15): n, survive, delta_low, delta_high (bracketed, see ``_second``; block 1 has
           no tail there), delta_high_capped (block 2 cut at the block length), exact (True when the traces hold
           the position itself and nothing is bracketed).
    knee:  the oracle that refreshes at the largest k in ``ks`` that block 1 survives to.
    tree=True counts with ``tree_len``; branch "oracle" then lets block 1 survive along the branch that turns out
    right (upper bound), "greedy" only along the greedy row (lower bound).
    """
    tr = load(traces)
    _bridge_check(tr, tree, branch)
    cyc = 1.0 + DRAFT_COST
    rows = []
    for k in ks:
        dr = _drafts(tr, (k,), tree, branch)
        res = _score(dr, lambda c, s, k=k: k if s >= k else 0, step_cost, cyc)
        hit = [(t2[k][0], b - k) for _, _, s, b, t2 in dr if s >= k]
        rows.append(dict(k=k, n=res["n"], survive=res["g"], t2=_rate(x for x, _ in hit), tail=_rate(y for _, y in hit),
                         delta_hit=res["delta_hit"], product=res["product"], net_per_draft=res["net_per_draft"],
                         base_tokens=res["base_tokens"], break_even=res["break_even"], ratio=res["ratio"]))
    nb = max((r.nb for p in tr.prompts for r in p.recs), default=0)
    dr = _drafts(tr, (nb,), tree, branch)
    res = _score(dr, lambda c, s: nb if s >= nb else 0, step_cost, cyc)
    wall = dict(k=nb, n=res["n"], survive=res["g"], delta_low=res["delta_hit"], delta_high=res.get("delta_hit_high", res["delta_hit"]),
                delta_high_capped=res.get("delta_hit_capped", res["delta_hit"]), exact="delta_hit_high" not in res,
                base_tokens=res["base_tokens"], ratio_low=res["ratio"], ratio_high=res.get("ratio_high", res["ratio"]),
                ratio_high_capped=res.get("ratio_capped", res["ratio"]))
    knee = _score(_drafts(tr, ks, tree, branch), lambda c, s: max((k for k in ks if k <= s), default=0), step_cost, cyc)
    return dict(rows=rows, wall=wall, knee=knee)


def bridge_gate(traces, gate, tree=False, branch="oracle", step_cost=BRIDGE_COST + DRAFT_COST, ks=BRIDGE_KS) -> dict:
    """A realisable gate (see ``bridge_point``) over the drafts that can use every refresh point in ``ks``.

    n (eligible drafts), g (fires / n), p_hit (block 1 survives to k*, given a fire), delta_hit (leading right
    tokens of block 2 minus the tail of block 1 it replaces, given a fire and survival), product (p_hit *
    delta_hit), net_per_draft (g * product), base_tokens (B: tokens per cycle without a bridge), break_even (the
    product above which a step pays) and ratio: (B + g * product) / (cycle cost + g * step_cost) over
    B / cycle cost.  A refresh point without a record (gate["k"] = 15 with stride 2) is bracketed: see ``_score``.
    """
    tr = load(traces)
    _bridge_check(tr, tree, branch, True)
    need = tuple(ks) + tuple(k for k in (gate.get("k"),) if k and k not in ks)
    rows = _drafts(tr, need, tree, branch)
    return dict(gate=dict(gate), **_score(rows, lambda c, s: _point(c, gate, ks), step_cost, 1.0 + DRAFT_COST))


def bridge_gates(ks=BRIDGE_KS) -> list:
    """The gates ``bridge_sweep`` tries, simplest first."""
    out = [dict(family="wall", tau=tau, kmin=max(ks), tail=None) for tau in BRIDGE_TAUS]
    return out + [dict(family="knee", tau=tau, kmin=kmin, tail=tail) for tail in BRIDGE_TAILS for kmin in ks for tau in BRIDGE_TAUS]


def bridge_sweep(traces, tree=False, branch="oracle", min_rate=0.12, step_cost=BRIDGE_COST + DRAFT_COST, top: int = 5) -> dict:
    """Search the gates of ``bridge_gates`` twice: for the largest product at a rate g >= ``min_rate`` and for the
    largest speed ratio.

    by_product / by_ratio:  all (the best gate on every prompt, with its statistics: in-sample, flatters itself),
        folds (the gate chosen on the first half of the prompts with its statistics there (``tuned``) and on the
        second half (``held``), and the reverse) and held_out (the mean of the two ``held`` scores).
    frontier: the best in-sample product for several minimum rates.  top: the ``top`` best products at min_rate.
    """
    tr = load(traces)
    _bridge_check(tr, tree, branch, True)
    cyc = 1.0 + DRAFT_COST
    rows, gates, n = _drafts(tr, BRIDGE_KS, tree, branch), bridge_gates(), len(tr.prompts)
    halves = [list(range(n // 2)), list(range(n // 2, n))] if n >= 2 else []
    parts = [rows] + [[x for x in rows if x[0] in h] for h in halves]
    scores = [[_score(part, lambda c, s, gate=gate: _point(c, gate), step_cost, cyc) for gate in gates] for part in parts]

    def best(sc, goal, rate=min_rate):
        if goal == "ratio":
            ok = [(s["ratio"], -i) for i, s in enumerate(sc) if s["ratio"] is not None]
        else:
            ok = [(s["product"], -i) for i, s in enumerate(sc) if s["product"] is not None and s["g"] >= rate]
        return -max(ok)[1] if ok else None

    out = dict(gates=len(gates), n=len(rows), min_rate=min_rate, tree=tree, branch=branch)
    for goal in ("product", "ratio"):
        i = best(scores[0], goal)
        e = dict(all=None if i is None else dict(gate=gates[i], **scores[0][i]), folds=[], held_out=None)
        for a, b in ((1, 2), (2, 1)) if halves else ():
            j = best(scores[a], goal)
            e["folds"].append(None if j is None else dict(gate=gates[j], tuned_on=halves[a - 1], scored_on=halves[b - 1],
                                                          tuned=scores[a][j], held=scores[b][j]))
        if e["folds"] and all(f is not None for f in e["folds"]):
            held = [f["held"] for f in e["folds"]]
            e["held_out"] = {k: _rate(h[k] for h in held if h[k] is not None) for k in ("g", "p_hit", "delta_hit", "net_per_draft", "ratio")}
            e["held_out"]["product"] = _mean([h["product"] or 0.0 for h in held])  # a half without a fire gains nothing
        out["by_" + goal] = e
    out["frontier"] = []
    for rate in (0.02, 0.05, 0.08, 0.12, 0.2, 0.3):
        i = best(scores[0], "product", rate)
        out["frontier"].append(dict(min_rate=rate, best=None if i is None else dict(gate=gates[i], **scores[0][i])))
    order = sorted((i for i, s in enumerate(scores[0]) if s["product"] is not None and s["g"] >= min_rate),
                   key=lambda i: (-scores[0][i]["product"], i))
    out["top"] = [dict(gate=gates[i], **scores[0][i]) for i in order[:top]]
    return out


def _bridge_cycle(p: _Prompt, a: int, pol: dict, limit: int):
    """One cycle of drafter + full from anchor position ``a`` with the candidate tree and / or one bridge step.
    Returns (tokens gained, drafter passes, bridge passes, tokens the full model checked, of those confirmed,
    bridge fired, block 1 held up to the refresh point, tokens gained over the same cycle without the bridge).

    The block is the record nearest to ``a``; when the bridge fires at k* it costs one context-only pass and one
    more drafter pass, and when block 1 holds up to k* the record nearest to a + k* supplies block 2, which
    replaces the tail of block 1.  A block that breaks before k* gives what it gives without the bridge.
    With the tree only the accepted path is counted in full_accept."""
    tree = pol["kind"] == "tree" or bool(pol.get("tree"))
    near = p.late if pol.get("borrow", "earlier") == "later" else p.near
    run = tree_len if tree else (lambda r: r.m)
    left, lim = limit - a, p.T - 1 - a
    r = p.recs[near[a]]
    b = min(run(r), lim)  # leading right tokens without a bridge
    s = b if pol.get("branch", "oracle") == "oracle" else min(r.m, lim)  # how far the bridged row stays right
    k = 0
    if pol["kind"] == "bridge":
        ks, want = pol.get("ks", BRIDGE_KS), pol.get("oracle_k")
        if want == "knee":
            k = max((x for x in ks if x <= s), default=0)
        elif want:
            k = want if s >= want else 0
        else:
            k = _point(_cum(r.conf), pol.get("gate"), ks)
    fired = 1 if k else 0
    if not k or s < k:
        return min(b + 1, left), 1 + fired, fired, b + (1 if b < r.nb and a + b < p.T - 1 else 0), b, fired, 0, 0
    r2 = p.recs[near[a + k]]
    good = k + min(run(r2), p.T - 1 - a - k)
    miss = good - k < r2.nb and a + good < p.T - 1
    return min(good + 1, left), 2, 1, good + (1 if miss else 0), good, 1, 1, min(good + 1, left) - min(b + 1, left)


def _f(x, w=5, d=2) -> str:
    return "n/a".rjust(w) if x is None else f"{x:{w}.{d}f}"


def _gate_line(s: dict) -> str:
    return (f"g {_f(s['g'], 5, 3)}  p_hit {_f(s['p_hit'], 5, 3)}  DeltaT_hit {_f(s['delta_hit'])}  product {_f(s['product'])}  "
            f"net/draft {_f(s.get('net_per_draft'), 6, 3)}  ratio {_f(s['ratio'], 5, 3)}")


def _bridge_mode(tr: Traces, title: str, tree: bool, branch: str, min_rate: float, log) -> dict:
    kind = "tree" if tree else "single"
    go, stop, cyc = BRIDGE_GO[kind], BRIDGE_STOP[kind], 1.0 + DRAFT_COST
    ora = bridge_oracle(tr, tree=tree, branch=branch)
    knee, wall = ora["knee"], ora["wall"]
    out = dict(tree=tree, branch=branch, oracle=ora, sweep=None, walls=[], replay={}, part_a={})
    log("")
    log(title)
    if knee["n"]:
        log(f"  without a bridge, over the {knee['n']} drafts that can use every refresh point: {knee['base_tokens']:.2f} tokens per cycle "
            f"= {knee['base_tokens'] / cyc:.2f}x plain; a bridge step pays above {knee['break_even']:.2f} tokens")
    log("  oracle gate by refresh point k (fires exactly when block 1 survives to k: g = survive, p_hit = 1, product = DeltaT_hit)")
    log("       k      n  survive     T2   tail  DeltaT_hit  net/draft  ratio")
    for row in ora["rows"]:
        log(f"    {row['k']:4d}  {row['n']:5d}  {_f(row['survive'], 7, 3)}  {_f(row['t2'])}  {_f(row['tail'])}  {_f(row['delta_hit'], 10)}  "
            f"{_f(row['net_per_draft'], 9, 3)}  {_f(row['ratio'], 5, 3)}")
    if wall["exact"]:
        log(f"    {wall['k']:4d}  {wall['n']:5d}  {_f(wall['survive'], 7, 3)}  DeltaT_hit {_f(wall['delta_low'])} (the position is recorded), "
            f"ratio {_f(wall['ratio_low'], 5, 3)}")
    else:
        log(f"    {wall['k']:4d}  {wall['n']:5d}  {_f(wall['survive'], 7, 3)}  bracket: DeltaT_hit {_f(wall['delta_low'])} .. {_f(wall['delta_high'])} "
            f"({_f(wall['delta_high_capped'])} with block 2 cut at {wall['k']} tokens), ratio {_f(wall['ratio_low'], 5, 3)} .. "
            f"{_f(wall['ratio_high'], 5, 3)} ({_f(wall['ratio_high_capped'], 5, 3)})")
    log(f"    knee  {knee['n']:5d}  refresh at the largest k block 1 survives to:  {_gate_line(knee)}")
    best = held = None
    if tr.has_conf:
        sw = out["sweep"] = bridge_sweep(tr, tree=tree, branch=branch, min_rate=min_rate)
        log(f"  realisable gates from the drafter's confidence ({sw['gates']} gates tried on {sw['n']} drafts)")
        for goal, text in (("product", f"best product at g >= {min_rate:.2f}"), ("ratio", "best speed ratio")):
            e = sw["by_" + goal]
            if e["all"] is None:
                log(f"    {text}: no gate fires that often")
                continue
            log(f"    {text}")
            log(f"      {'all prompts, in-sample':<34} {_gate_line(e['all'])}  [{gate_name(e['all']['gate'])}]")
            for f in e["folds"]:
                if f is None:
                    log("      (on one half of the prompts no gate fires that often)")
                    continue
                span = f"chosen on {f['tuned_on'][0]}-{f['tuned_on'][-1]}, scored on {f['scored_on'][0]}-{f['scored_on'][-1]}"
                log(f"      {span:<34} {_gate_line(f['held'])}  [{gate_name(f['gate'])}]")
            if e["held_out"]:
                log(f"      {'two-fold held out (mean)':<34} {_gate_line(e['held_out'])}")
        log("    best in-sample product by minimum rate")
        for row in sw["frontier"]:
            b = row["best"]
            log(f"      g >= {row['min_rate']:.2f}  " + ("no gate fires that often" if b is None else f"{_gate_line(b)}  [{gate_name(b['gate'])}]"))
        log(f"    wall gate W(tau): refresh at k = {max(BRIDGE_KS)} (exact) and at k = {wall['k']} (block 2 bracketed)")
        for tau in (0.1, 0.3, 0.5, 0.7, 0.9):
            w14 = bridge_gate(tr, dict(family="wall", tau=tau), tree, branch)
            w15 = bridge_gate(tr, dict(family="wall", tau=tau, k=wall["k"]), tree, branch)
            out["walls"].append(dict(tau=tau, k14=w14, k15=w15))
            log(f"      tau {tau:.1f}  k = {max(BRIDGE_KS)}: g {_f(w14['g'], 5, 3)} p_hit {_f(w14['p_hit'], 5, 3)} DeltaT_hit {_f(w14['delta_hit'])} "
                f"product {_f(w14['product'])} ratio {_f(w14['ratio'], 5, 3)}   k = {wall['k']}: g {_f(w15['g'], 5, 3)} p_hit {_f(w15['p_hit'], 5, 3)} "
                f"product {_f(w15['product'])} .. {_f(w15.get('product_high', w15['product']))} "
                f"({_f(w15.get('product_capped', w15['product']))} cut) ratio {_f(w15['ratio'], 5, 3)} .. "
                f"{_f(w15.get('ratio_high', w15['ratio']), 5, 3)}")
        best, held = sw["by_product"]["all"], sw["by_product"]["held_out"]
    costs = dict(full=1.0, draft=DRAFT_COST, fast=BRIDGE_COST)
    pols = []
    if out["sweep"]:
        for goal in ("product", "ratio"):
            if out["sweep"]["by_" + goal]["all"]:
                gate = out["sweep"]["by_" + goal]["all"]["gate"]
                pols.append((f"best {goal} gate [{gate_name(gate)}]", dict(gate=gate)))
    pols += [(f"oracle gate k = {k}", dict(oracle_k=k)) for k in BRIDGE_KS] + [("oracle gate knee", dict(oracle_k="knee"))]
    log("  chain-order replay (a cycle starts where the last one ended; the gates above were chosen on all prompts)")
    for rule in ("earlier", "later"):
        common = dict(kind="bridge", tree=tree, branch=branch, borrow=rule)
        base = simulate(tr, dict(common, gate=None), costs)
        rows = out["replay"][rule] = dict(base=base, runs=[])
        log(f"    a position without a record takes the {rule} record: no bridge {base['tokens_per_full_pass']:.2f} tokens per full pass, "
            f"{base['speedup']:.2f}x plain")
        for label, extra in pols:
            res = simulate(tr, dict(common, **extra), costs)
            rows["runs"].append(dict(label=label, ratio=res["speedup"] / base["speedup"], result=res))
            log(f"      {label:<46} tok/full {res['tokens_per_full_pass']:5.2f}  {res['speedup']:5.2f}x plain  ratio "
                f"{res['speedup'] / base['speedup']:5.3f}  g {_f(res['g'], 5, 3)}  p_hit {_f(res['p_hit'], 5, 3)}  "
                f"DeltaT_hit {_f(res['delta_hit'])}  product {_f(res['product'])}")
    exact = [(row["delta_hit"], row["k"], row["survive"]) for row in ora["rows"] if row["delta_hit"] is not None]
    top = max(exact, default=None)
    often = max((x for x in exact if x[2] >= min_rate), default=None)
    ceiling = max([x[0] for x in exact] + [x for x in (knee["product"], wall["delta_high"]) if x is not None], default=None)
    got = None if best is None else best["product"]
    got_held = None if held is None else held["product"]
    verdict = lambda x: "n/a" if x is None else ("met" if x >= go else "not met")  # noqa: E731
    out["part_a"] = dict(go=go, stop=stop, min_rate=min_rate, best_in_sample=got, best_held_out=got_held, go_in_sample=verdict(got),
                         go_held_out=verdict(got_held), oracle_best=top, oracle_best_at_rate=often, oracle_knee=knee["product"],
                         oracle_ceiling=ceiling, stop_applies=None if ceiling is None else ceiling < stop)
    log(f"  Part A, GO needs p_hit * DeltaT_hit >= {go:.1f} tokens at g >= {min_rate:.2f}: the best realisable gate gives {_f(got, 0)} "
        f"in-sample ({verdict(got)}) and {_f(got_held, 0)} two-fold held out ({verdict(got_held)})")
    text = "n/a" if top is None else f"{top[0]:.2f} at k = {top[1]} (g {top[2]:.3f})"
    text2 = "none" if often is None else f"{often[0]:.2f} at k = {often[1]} (g {often[2]:.3f})"
    log(f"  Part A, STOP below {stop:.1f} tokens even with an oracle gate: the best oracle refresh point gives {text}, the best with "
        f"g >= {min_rate:.2f} {text2}, the oracle knee {_f(knee['product'], 0)} (g {_f(knee['g'], 0, 3)}): STOP "
        f"{'n/a' if ceiling is None else ('applies' if ceiling < stop else 'does not apply')}")
    return out


def bridge_report(traces, min_rate: float = 0.12, log=print) -> dict:
    """The audit of the context-refresh bridge on recorded traces: Mode 1A (single stream) and Mode 1B (candidate
    tree; once with the bridged rows holding the right branch, once with the greedy row only).  Prints the oracle
    gate by refresh point, the bracket at the end of the block, the best realisable gates (in-sample and two-fold
    held out), the chain-order replay under both stand-in rules, and one line each against the Part A thresholds."""
    tr = load(traces)
    recs = [r for p in tr.prompts for r in p.recs]
    full = [r for r in recs if _complete(r)]
    ok = sum(r.m for r in recs)
    nb = max((r.nb for r in recs), default=0)
    sanity = dict(positions=len(recs), complete=len(full), accept=ok / max(ok + sum(1 for r in recs if r.m < r.nd), 1),
                  run_mean=_rate(r.m for r in recs), run_mean_complete=_rate(r.m for r in full),
                  lead={j: _rate(r.m >= j for r in recs if r.nd >= j) for j in BRIDGE_KS + (nb,)},
                  tree_mean_complete=_rate(tree_len(r) for r in full) if tr.has_cont else None)
    out = dict(meta=tr.meta, costs=dict(cycle=1.0 + DRAFT_COST, step=BRIDGE_COST + DRAFT_COST, bridge=BRIDGE_COST, draft=DRAFT_COST),
               ks=list(BRIDGE_KS), min_rate=min_rate, sanity=sanity, modes={})
    log(f"Bridge replay on recorded traces: {len(tr.prompts)} prompts, {len(recs)} recorded positions, {len(full)} complete drafts; "
        f"block 2 is drafted on an exact context")
    log(f"cost model: cycle {1.0 + DRAFT_COST:.3f}, bridge step {BRIDGE_COST + DRAFT_COST:.3f} (context-only pass {BRIDGE_COST:.3f} + "
        f"drafter pass {DRAFT_COST:.3f}); ratio = speed with the bridge over speed without it")
    log(f"drafts: per-token acceptance {sanity['accept']:.3f}, leading right tokens {_f(sanity['run_mean'], 0)} "
        f"({_f(sanity['run_mean_complete'], 0)} over complete drafts"
        + ("" if sanity["tree_mean_complete"] is None else f", {sanity['tree_mean_complete']:.2f} with the candidate tree") + "); "
        "slots 1..j all right, over the drafts that have slot j: " + " ".join(f"{j}: {_f(x, 0, 3)}" for j, x in sanity["lead"].items()))
    modes = [("1A", "Mode 1A (single stream)", False, "oracle")]
    if tr.has_cont:
        modes += [("1B", "Mode 1B (candidate tree; the bridged rows hold the branch that turns out right: upper bound)", True, "oracle"),
                  ("1B_greedy", "Mode 1B (candidate tree; only the greedy row is bridged: lower bound)", True, "greedy")]
    for key, title, tree, branch in modes:
        out["modes"][key] = _bridge_mode(tr, title, tree, branch, min_rate, log)
    if not tr.has_cont:
        log("")
        log("Mode 1B: skipped, the traces hold no candidate lattice (in_cand, cont)")
    return out


# --------------------------------------------------------------------------- #
# Lazy-KV replay: consensus tokens are emitted without a full pass, the next full pass scrubs them
# --------------------------------------------------------------------------- #
LAZY_GRID = dict(
    tau_agree=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9),
    tau_prob=(None, 0.5, 0.7, 0.9),
    tau_override=(None, 0.85, 0.9, 0.95),
    min_lazy=(1, 2, 3),
    max_lazy=(16, 32, 48),
    tau_hard=(0.0, 0.3, 0.5, 0.7),
)
LAZY_OVERRIDES = (0.85, 0.90, 0.95)  # gap thresholds of the override table
LAZY_POINTS = (("high fidelity", 0.99), ("max speed", 0.98))  # the fastest setting with at least this agreement
LAZY_CONF = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)  # tau_conf grid of the drafter-only ablation
MEASURED = dict(cost=3.32, wall=2.91)  # drafter + full on the real model, 20 prompts x 128 tokens
_STOP, _END, _WRONG, _OVR_OK, _OVR_BAD = range(5)  # how a walk ends; the last three accept one more token
LAZY_HARD_MORE = (0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)  # pre-gates stronger than the grid has (second sweep)
_LZ = ("tokens", "full", "fast", "draft", "commits", "hits", "scrubs", "ltok", "lbad", "cut")  # counters of one prompt


def lazy(fast=None, tau_agree: float = 0.3, tau_prob=None, tau_override=None, min_lazy: int = 2, max_lazy: int = 32,
         tau_hard: float = 0.0, borrow: str = "earlier", **knobs) -> dict:
    """The Lazy-KV policy with its defaults (see "Lazy-KV replay" in the module text)."""
    return dict(kind="lazy", fast=fast, tau_agree=tau_agree, tau_prob=tau_prob, tau_override=tau_override, min_lazy=min_lazy,
                max_lazy=max_lazy, tau_hard=tau_hard, borrow=borrow, **knobs)


def lazy_name(pol: dict) -> str:
    late = ", later stand-in" if pol.get("borrow") == "later" else ""
    if pol["kind"] == "lazy_draft":
        return (f"drafter only tau_conf={pol.get('tau_conf', 0.9):g} max_lazy={pol.get('max_lazy', 32)}"
                + (", rest of the draft checked" if pol.get("rest") else "") + late)
    g = lambda x: "off" if x is None else f"{x:g}"  # noqa: E731
    return (f"lazy fast={pol.get('fast')} tau_agree={pol.get('tau_agree', 0.3):g} tau_prob={g(pol.get('tau_prob'))} "
            f"tau_override={g(pol.get('tau_override'))} min_lazy={pol.get('min_lazy', 2)} max_lazy={pol.get('max_lazy', 32)} "
            f"tau_hard={pol.get('tau_hard') or 0.0:g}" + (", hindsight pre-gate" if pol.get("gate") == "oracle" else "")
            + ("" if pol.get("final_scrub", True) else ", no full pass at the end") + late)


def _lazy_walk(r: _Rec, f: _Fast, ta: float, tp, to):
    """The walk of one fast pass over the drafted slots of ``r``: (c, how it ended).

    c = the leading drafted tokens accepted by consensus that are right.  _STOP: slot c is not accepted.
    _END: the recording has no slot c.  _WRONG: slot c is a consensus on a wrong drafted token (it is accepted,
    and the replay's walk ends there: the rows after it saw other inputs).  _OVR_OK / _OVR_BAD: fast mode
    overrides slot c with the true / a wrong token (accepted, and the walk stops)."""
    n = min(r.nd, len(f.fa))
    fa, mg, pd, dr = f.fa, f.mg, f.pd, r.dr
    for j in range(n):
        if fa[j]:
            if mg[j] >= ta or (tp is not None and pd[j] >= tp):
                if dr[j]:
                    continue
                return j, _WRONG
            return j, _STOP
        if to is not None and mg[j] >= to:
            return j, (_OVR_OK if f.fr[j] else _OVR_BAD)
        return j, _STOP
    return n, _END


def _lazy_prompt(p: _Prompt, near, walks, min_lazy: int, max_lazy: int, tau_hard: float, limit: int, final_scrub: bool = True,
                 oracle: bool = False):
    """One prompt in chain order; the counters in the order of ``_LZ``.  ``walks[i]`` = _lazy_walk of record i;
    ``walks=None`` = no fast pass at all, which is drafter + full.  ``oracle``: a pre-gate with hindsight, no
    fast pass in a cycle whose walk would not reach min_lazy (a bound for any pre-gate, not runnable)."""
    recs, t1 = p.recs, p.T - 1
    a = lazy = full = fast = draft = commits = hits = scrubs = ltok = lbad = cut = 0
    while a < limit:
        ri = near[a]
        r = recs[ri]
        left, lim = limit - a, t1 - a  # tokens still to produce, true tokens known after the anchor
        draft += 1
        if walks is None or (tau_hard and r.conf[0] < tau_hard):  # pre-gate: the full model checks the raw draft
            full += 1
            scrubs += lazy > 0
            lazy = 0
            a += min(min(r.m, lim) + 1, left)
            continue
        c, kind = walks[ri]
        if c >= lim:  # a stand-in record can reach past the end of the recording
            c, kind = lim, _END
        n = c + (kind >= _WRONG)  # accepted tokens
        if oracle and n < min_lazy:
            full += 1
            scrubs += lazy > 0
            lazy = 0
            a += min(min(r.m, lim) + 1, left)
            continue
        fast += 1
        if n >= min_lazy:
            commit = lazy + n < max_lazy
            e = min(n, left)
            ltok += e
            lbad += (kind == _WRONG or kind == _OVR_BAD) and n <= left  # the wrong token is the last accepted one
            lazy += n
            a += e
            if commit:
                commits += 1
                continue
            hits += 1  # budget hit: the accepted tokens were emitted lazily, now the full pass
            if a >= limit:
                break
            if kind == _STOP:  # the rest of the draft goes along
                good = min(r.m, lim) - c
            elif kind == _WRONG:  # ... scored against the true sequence, as if the true token had been emitted
                good = _lead(r.dr[c + 1 : min(r.nd, lim)])
            else:  # an override or the end of the draft: nothing to check
                good = 0
            full += 1
            scrubs += 1
            lazy = 0
            a += min(good + 1, limit - a)
            continue
        if kind == _OVR_OK:  # stuck: the accepted tokens go to the full model, the override last
            good = c + 1
        elif kind == _OVR_BAD:
            good = c
        else:  # stuck without an override: the raw draft
            good = min(r.m, lim)
            cut += kind == _WRONG  # the walk was cut at a wrong accepted token: the real one goes on and may commit
        full += 1
        scrubs += lazy > 0
        lazy = 0
        a += min(good + 1, left)
    if lazy and final_scrub:  # the lazy tokens at the end of the prompt still need their full pass
        full += 1
        scrubs += 1
    return (a, full, fast, draft, commits, hits, scrubs, ltok, lbad, cut)


def _lazy_draft_prompt(p: _Prompt, near, tau_conf: float, max_lazy: int, rest: bool, limit: int):
    """The ablation without fast mode, one prompt in chain order; the counters in the order of ``_LZ``."""
    recs, t1 = p.recs, p.T - 1
    a = full = draft = commits = ltok = lbad = 0
    while a < limit:
        r = recs[near[a]]
        left, lim = limit - a, t1 - a
        draft += 1
        full += 1
        nd, m = min(r.nd, lim, max_lazy), min(r.m, lim)
        k = 0
        while k < nd and r.conf[k] >= tau_conf:
            k += 1
        if k > m:  # the first wrong drafted token is emitted: one error, and the replay's cycle ends there
            e, good = m + 1, (_lead(r.dr[m + 1 : min(r.nd, lim)]) if rest else 0)
            lbad += e <= left
        else:
            e, good = k, ((m - k) if rest else 0)
        commits += k > 0
        ltok += min(e, left)
        a += min(e + good + 1, left)
    return (a, full, 0, draft, commits, 0, 0, ltok, lbad, 0)


def _lazy_tot(rows, idx=None):
    """Counters summed over the prompts ``idx`` (default: all)."""
    rows = rows if idx is None else [rows[i] for i in idx]
    return tuple(map(sum, zip(*rows))) if rows else (0,) * len(_LZ)


def _lazy_result(pol: dict, c: dict, tot, base) -> dict:
    t, b = dict(zip(_LZ, tot)), dict(zip(_LZ, base))
    n, full = max(t["tokens"], 1), max(t["full"], 1)
    cost = t["full"] * c["full"] + t["draft"] * c["draft"] + t["fast"] * (c.get("fast") or 0.0)
    bcost = b["full"] * c["full"] + b["draft"] * c["draft"]
    speed, bspeed = t["tokens"] / max(cost, 1e-9), b["tokens"] / max(bcost, 1e-9)
    return dict(
        policy=pol, costs=c, tokens=t["tokens"], full_passes=t["full"], fast_passes=t["fast"], draft_passes=t["draft"],
        lazy_commits=t["commits"], budget_hits=t["hits"], scrubs=t["scrubs"], lazy_tokens=t["ltok"],
        lazy_right=t["ltok"] - t["lbad"], lazy_wrong=t["lbad"], agreement=1.0 - t["lbad"] / n, lazy_share=t["ltok"] / n,
        lazy_cut=t["cut"], agreement_low=1.0 - (t["lbad"] + t["cut"]) / n,
        lazy_accuracy=1.0 - t["lbad"] / t["ltok"] if t["ltok"] else None,
        passes_per_128=dict(full=128 * t["full"] / n, fast=128 * t["fast"] / n, draft=128 * t["draft"] / n),
        tokens_per_full_pass=t["tokens"] / full,
        passes_per_token=dict(full=t["full"] / n, fast=t["fast"] / n, draft=t["draft"] / n),
        rounds_per_full_pass=t["draft"] / full, full_accept=None, fast_accept=None, cost=cost, speedup=speed,
        base=dict(tokens=b["tokens"], full_passes=b["full"], fast_passes=0, draft_passes=b["draft"], cost=bcost, speedup=bspeed),
        vs_draft=speed / bspeed,
    )


def _lazy_near(tr: Traces, rule: str):
    if rule not in ("earlier", "later"):
        raise ValueError(f"unknown stand-in rule {rule!r}")
    return [p.late if rule == "later" else p.near for p in tr.prompts]


def _lazy_simulate(tr: Traces, pol: dict, costs, max_tokens) -> dict:
    """``simulate`` for the kinds "lazy" and "lazy_draft".  On top of the usual keys: lazy_commits, budget_hits,
    scrubs, lazy_tokens / lazy_right / lazy_wrong, agreement (1 - wrong lazy tokens / tokens), lazy_cut and
    agreement_low (cut walks counted as errors, see g. in the module text), lazy_share, passes_per_128, base
    (drafter + full under the same stand-in rule) and vs_draft (speed over that base)."""
    nears = _lazy_near(tr, pol.get("borrow", "earlier"))
    limits = [p.T - 1 if max_tokens is None else min(p.T - 1, max_tokens - 1) for p in tr.prompts]
    key = tr.key(pol.get("fast")) if pol["kind"] == "lazy" else None
    c = dict(costs_for(tr, key)) if costs is None else dict(costs)
    base = [_lazy_prompt(p, nr, None, 1, 1, 0.0, lim) for p, nr, lim in zip(tr.prompts, nears, limits)]
    if pol["kind"] == "lazy_draft":
        if not tr.has_conf:
            raise ValueError("the drafter-only ablation needs traces with a drafter confidence")
        rows = [_lazy_draft_prompt(p, nr, pol.get("tau_conf", 0.9), pol.get("max_lazy", 32), bool(pol.get("rest")), lim)
                for p, nr, lim in zip(tr.prompts, nears, limits)]
        return _lazy_result(pol, c, _lazy_tot(rows), _lazy_tot(base))
    hard = pol.get("tau_hard") or 0.0
    if hard and not tr.has_conf:
        raise ValueError("tau_hard needs traces with a drafter confidence")
    if pol.get("min_lazy", 2) < 1:
        raise ValueError("min_lazy must be at least 1")
    if pol.get("gate") not in (None, "oracle"):
        raise ValueError(f"unknown gate {pol.get('gate')!r}")
    ta, tp, to = pol.get("tau_agree", 0.3), pol.get("tau_prob"), pol.get("tau_override")
    rows = [_lazy_prompt(p, nr, [_lazy_walk(r, r.fast[key], ta, tp, to) for r in p.recs], pol.get("min_lazy", 2),
                         pol.get("max_lazy", 32), hard, lim, pol.get("final_scrub", True), pol.get("gate") == "oracle")
            for p, nr, lim in zip(tr.prompts, nears, limits)]
    return _lazy_result(pol, c, _lazy_tot(rows), _lazy_tot(base))


def lazy_tables(traces, taus=None) -> dict:
    """Agreement tables for the Lazy-KV walk, per fast budget, over the rows that are valid in a replay: slot j of
    a record counts when all earlier drafted slots are right (the recorded pass saw the true tokens, the real one
    sees the drafted ones; these are the same inputs up to and including the first wrong drafted slot).

    consensus  rows where the drafted token is fast mode's top token: n, acc (the token is the true one), by_gap
               (binned by p_top - p_2) and by_p (binned by p_fast(drafted token))
    override   rows where it is not, with gap >= t for t in LAZY_OVERRIDES: n, acc (fast mode's top is the true one)
    reached    {tau_agree: the same, counting slot j only when the walk gets to it: every slot before it is a
               consensus row with gap >= tau_agree.  ``accepted`` = the consensus rows the walk accepts (gap >=
               tau_agree): n, acc; 1 - acc is the share of wrong tokens among the lazily accepted ones}
    """
    tr = load(traces)
    taus = LAZY_GRID["tau_agree"] if taus is None else tuple(taus)
    out = {}

    def table(cons, over):
        return dict(rows=len(cons) + len(over), consensus=dict(n=len(cons), acc=_rate(x[2] for x in cons)),
                    by_gap=_buckets((g, ok) for g, _, ok in cons), by_p=_buckets((q, ok) for _, q, ok in cons),
                    override=[dict(t=t, n=sum(1 for g, _ in over if g >= t), acc=_rate(ok for g, ok in over if g >= t))
                              for t in LAZY_OVERRIDES])

    for k in tr.keys:
        cons, over = [], []  # (gap, p_fast(drafted), drafted token right), (gap, fast top right)
        reach = {tau: ([], []) for tau in taus}
        for p in tr.prompts:
            for r in p.recs:
                f = r.fast[k]
                low = 2.0  # the smallest gap among the slots before this one; below 0 once a slot was no consensus
                for j in range(min(len(f.fa), r.m + 1)):
                    row = (f.mg[j], f.pd[j], r.dr[j]) if f.fa[j] else (f.mg[j], f.fr[j])
                    (cons if f.fa[j] else over).append(row)
                    for tau in taus:
                        if low >= tau:
                            reach[tau][0 if f.fa[j] else 1].append(row)
                    low = min(low, f.mg[j]) if f.fa[j] else -1.0
        out[k] = table(cons, over)
        out[k]["reached"] = {}
        for tau in taus:
            t = table(*reach[tau])
            acc = [ok for g, _, ok in reach[tau][0] if g >= tau]
            t["accepted"] = dict(n=len(acc), acc=_rate(acc))
            out[k]["reached"][f"{tau:g}"] = t
    return out


# ------------------------------- wall-clock ---------------------------------- #
def _solve(a, y):
    """Least squares through the origin by the normal equations; None when the columns cannot be told apart."""
    n = len(a[0])
    m = [[sum(r[i] * r[j] for r in a) for j in range(n)] + [sum(r[i] * t for r, t in zip(a, y))] for i in range(n)]
    scale = max(abs(m[i][i]) for i in range(n)) or 1.0
    for i in range(n):
        piv = max(range(i, n), key=lambda k: abs(m[k][i]))
        if abs(m[piv][i]) < 1e-9 * scale:
            return None
        m[i], m[piv] = m[piv], m[i]
        for k in range(n):
            if k != i:
                q = m[k][i] / m[i][i]
                m[k] = [u - q * v for u, v in zip(m[k], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def fast_label(name: str):
    """The kind of fast pass a setup name of results/chain*.json stands for, e.g. "25%, add-on"; None without one."""
    hit = re.search(r"fast (\d+)%", name)
    if not hit:
        return None
    return hit.group(1) + "%" + ("" if "per-pass" in name else " per-token") + (", add-on" if "add-on" in name else "")


def _one(rows, col, sec) -> float:
    """Least squares for one kind of pass: the seconds of ``rows`` that are left after ``sec`` over the count ``col``."""
    left = [r["seconds"] - sum(v * r[k] for k, v in sec.items()) for r in rows]
    return sum(r[col] * x for r, x in zip(rows, left)) / sum(r[col] ** 2 for r in rows)


def wall_fit(paths) -> dict | None:
    """Seconds per pass by least squares from stored real runs (results/chain*.json: every run has full_passes,
    fast_passes, draft_passes and seconds).  One number per kind of pass: full, drafter, and fast per budget as
    the setup name tells it (``fast_label``).  A run that is in two files is used once.

    The fit goes in three steps (``how`` = "steps"): the full pass from the runs with full passes only (plain
    decoding), the drafter pass from the runs with full and drafter passes only (drafter + full), then every kind
    of fast pass from the runs that have it.  In most stored runs a drafter pass and a fast pass come as a pair,
    so one joint fit over all runs cannot split their times; it is still computed and returned as ``joint``, and
    it is the fit that is used (``how`` = "joint") when the runs for the first two steps are missing.

    Returns sec (dict(full, draft, fast={label: seconds})), how, runs, r2, rel_rms (RMS residual over the mean
    run time), by_setup (measured and fitted seconds per setup), worst (largest error of the summed seconds of a
    setup with at least 5 runs), check (drafter + full against plain decoding: measured and fitted wall-clock
    speed-up), joint and poor (True when rel_rms or worst is above 10%, or a pass got a time <= 0).  None without
    usable runs.

    A pass gets one time whatever it carries.  That is what the cost model says too, but the stored full passes
    carry at most 16 tokens, and a Lazy-KV full pass also carries the lazy tokens (up to max_lazy + 15 more),
    so the estimate is on the optimistic side there."""
    rows, seen = [], set()
    for path in paths or ():
        with open(path) as fh:
            runs = json.load(fh)["runs"]
        for i, by in runs.items():
            for name, r in by.items():
                if not r.get("seconds") or not r.get("full_passes"):
                    continue
                tag = (i, name, round(r["seconds"], 6))
                if tag in seen:
                    continue
                seen.add(tag)
                rows.append(dict(name=name, label=fast_label(name) if r.get("fast_passes") else None, full=r["full_passes"],
                                 draft=r.get("draft_passes") or 0, fast=r.get("fast_passes") or 0, seconds=r["seconds"],
                                 tokens=(r.get("tokens_per_full_pass") or 0.0) * r["full_passes"]))
    if not rows:
        return None
    labels = sorted({r["label"] for r in rows if r["label"]})
    has_draft = any(r["draft"] for r in rows)
    cols = ["full"] + (["draft"] if has_draft else []) + labels
    a = [[r["full"]] + ([r["draft"]] if has_draft else []) + [r["fast"] if r["label"] == lab else 0 for lab in labels] for r in rows]
    x = _solve(a, [r["seconds"] for r in rows])
    joint = None if x is None else dict(zip(cols, x))
    only_full = [r for r in rows if not r["draft"] and not r["fast"]]
    with_draft = [r for r in rows if r["draft"] and not r["fast"]]
    if only_full and (with_draft or not has_draft):
        how, sec = "steps", dict(full=_one(only_full, "full", {}))
        if has_draft:
            sec["draft"] = _one(with_draft, "draft", sec)
        fast = {lab: _one([r for r in rows if r["label"] == lab], "fast", sec) for lab in labels}
    elif joint is not None:
        how, sec = "joint", {k: joint[k] for k in ("full", "draft") if k in joint}
        fast = {lab: joint[lab] for lab in labels}
    else:
        return dict(sec=None, runs=len(rows), poor=True, note="the stored runs do not tell the kinds of pass apart")
    y = [r["seconds"] for r in rows]
    pred = [sec["full"] * r["full"] + sec.get("draft", 0.0) * r["draft"] + (fast[r["label"]] * r["fast"] if r["label"] else 0.0) for r in rows]
    mean = _mean(y)
    res, tot = sum((q - t) ** 2 for q, t in zip(pred, y)), sum((t - mean) ** 2 for t in y)
    by = {}
    for r, q in zip(rows, pred):
        e = by.setdefault(r["name"], dict(runs=0, seconds=0.0, fitted=0.0, tokens=0.0))
        e["runs"] += 1
        e["seconds"] += r["seconds"]
        e["fitted"] += q
        e["tokens"] += r["tokens"]
    for e in by.values():
        e["error"] = e["fitted"] / e["seconds"] - 1.0
    out = dict(sec=dict(full=sec["full"], draft=sec.get("draft"), fast=fast), how=how, runs=len(rows),
               r2=1.0 - res / tot if tot else None, rel_rms=(res / len(y)) ** 0.5 / mean, by_setup=by,
               worst=max((abs(e["error"]) for e in by.values() if e["runs"] >= 5), default=0.0), check=None, joint=joint)
    plain_, df = by.get("full model only"), by.get("drafter + full")
    if plain_ and df and plain_["tokens"] and df["tokens"]:
        out["check"] = dict(measured=(df["tokens"] / df["seconds"]) / (plain_["tokens"] / plain_["seconds"]),
                            fitted=(df["tokens"] / df["fitted"]) / (plain_["tokens"] / plain_["fitted"]))
    out["poor"] = bool(out["rel_rms"] > 0.10 or out["worst"] > 0.10 or min([sec["full"], sec.get("draft", 1.0)] + list(fast.values())) <= 0)
    return out


def wall_label(fit, tr: Traces, key):
    """The fitted kind of fast pass that stands for the recorded budget ``key`` (with the add-on when the traces
    were recorded with one), or None when no stored run has it."""
    if not fit or not fit.get("sec") or key is None:
        return None
    pct = f"{float(key):.0%}"
    for lab in ([pct + ", add-on", pct] if tr.meta.get("addon") else [pct, pct + ", add-on"]):
        if lab in fit["sec"]["fast"]:
            return lab
    return None


def wall_estimate(fit, res: dict, label=None) -> dict | None:
    """The fitted seconds per pass applied to the pass counts of a replay ``res`` (a result of ``simulate`` for a
    lazy kind): seconds, speedup against plain decoding (one full pass per token), base_speedup (the drafter +
    full replay) and vs_draft.  None when a kind of pass the replay uses has no fitted time."""
    if not fit or not fit.get("sec"):
        return None
    s, b = fit["sec"], res["base"]
    sf = s["fast"].get(label) if label else None
    if (res["fast_passes"] and sf is None) or s.get("draft") is None:
        return None
    sec = res["full_passes"] * s["full"] + res["draft_passes"] * s["draft"] + res["fast_passes"] * (sf or 0.0)
    bsec = b["full_passes"] * s["full"] + b["draft_passes"] * s["draft"]
    speed, bspeed = res["tokens"] * s["full"] / sec, b["tokens"] * s["full"] / bsec
    return dict(seconds=sec, speedup=speed, base_speedup=bspeed, vs_draft=speed / bspeed)


# --------------------------------- sweep ------------------------------------ #
def _lazy_canon(ta, tp, to):
    """Thresholds that give the same walk get the same key (gap <= p_top, so tau_prob <= tau_agree decides alone)."""
    if ta <= 0:
        return (0.0, None, to)
    if tp is not None and tp <= ta:
        return (2.0, tp, to)
    return (ta, tp, to)


def lazy_sweep(traces, grid: dict | None = None, costs: dict | None = None, borrow: str = "earlier", final_scrub: bool = True,
               oracle: bool = False) -> dict:
    """Every combination of ``grid`` (default LAZY_GRID) for every recorded fast budget, in chain order.
    ``final_scrub`` and ``oracle`` (the hindsight pre-gate) as in the policy; they go into every setting.

    Returns dict(borrow, base (the counters of drafter + full, per prompt), keys={budget: dict(costs, settings
    (the policies) and counts (per setting, the counters per prompt))}).  The counters are kept per prompt so
    that any subset of prompts can be scored without a new replay: ``lazy_score``, ``lazy_result``."""
    tr = load(traces)
    grid = dict(LAZY_GRID if grid is None else grid)
    if any(grid["tau_hard"]) and not tr.has_conf:
        raise ValueError("tau_hard needs traces with a drafter confidence")
    nears = _lazy_near(tr, borrow)
    limits = [p.T - 1 for p in tr.prompts]
    out = dict(borrow=borrow, keys={},
               base=[_lazy_prompt(p, nr, None, 1, 1, 0.0, lim) for p, nr, lim in zip(tr.prompts, nears, limits)])
    for key in tr.keys:
        walks, runs, settings, counts = {}, {}, [], []
        for ta, tp, to in itertools.product(grid["tau_agree"], grid["tau_prob"], grid["tau_override"]):
            w = _lazy_canon(ta, tp, to)
            if w not in walks:
                walks[w] = [[_lazy_walk(r, r.fast[key], *w) for r in p.recs] for p in tr.prompts]
            for mn, mx, th in itertools.product(grid["min_lazy"], grid["max_lazy"], grid["tau_hard"]):
                tag = (w, mn, mx, th)
                if tag not in runs:
                    runs[tag] = [_lazy_prompt(p, nr, wk, mn, mx, th or 0.0, lim, final_scrub, oracle)
                                 for p, nr, wk, lim in zip(tr.prompts, nears, walks[w], limits)]
                pol = dict(kind="lazy", fast=key, tau_agree=ta, tau_prob=tp, tau_override=to, min_lazy=mn, max_lazy=mx, tau_hard=th,
                           borrow=borrow)
                if not final_scrub:
                    pol["final_scrub"] = False
                if oracle:
                    pol["gate"] = "oracle"
                settings.append(pol)
                counts.append(runs[tag])
        out["keys"][key] = dict(costs=costs_for(tr, key) if costs is None else dict(costs), settings=settings, counts=counts)
    return out


def lazy_score(sw: dict, key, idx=None, low: bool = False) -> list:
    """(agreement, cost-model speed) of every setting of budget ``key`` over the prompts ``idx`` (default: all).
    ``low``: agreement_low instead (every walk the replay cut at a wrong token counts as one more error)."""
    k = sw["keys"][key]
    c = k["costs"]
    out = []
    for rows in k["counts"]:
        t = _lazy_tot(rows, idx)
        cost = t[1] * c["full"] + t[2] * c["fast"] + t[3] * c["draft"]
        out.append((1.0 - (t[8] + (t[9] if low else 0)) / max(t[0], 1), t[0] / max(cost, 1e-9)))
    return out


def lazy_result(sw: dict, key, i: int, idx=None) -> dict:
    """The full result (as ``simulate`` gives it) of setting ``i`` of budget ``key`` over the prompts ``idx``."""
    k = sw["keys"][key]
    return _lazy_result(k["settings"][i], k["costs"], _lazy_tot(k["counts"][i], idx), _lazy_tot(sw["base"], idx))


def lazy_frontier(scored) -> list:
    """Indices of the settings that no other one beats in both agreement and speed, fastest first."""
    out, best = [], -1.0
    for i in sorted(range(len(scored)), key=lambda i: (-scored[i][1], -scored[i][0], i)):
        if scored[i][0] > best:
            out.append(i)
            best = scored[i][0]
    return out


def lazy_pick(scored, floor: float):
    """Index of the fastest setting with agreement >= ``floor`` (the first one of the grid on a tie), or None."""
    ok = [(s[1], -i) for i, s in enumerate(scored) if s[0] >= floor]
    return -max(ok)[1] if ok else None


def _lazy_pos(pairs, c: dict, min_lazy: int, tau_hard: float) -> dict:
    """``pairs``: (record, its walk) for the complete records.  See ``lazy_positions``."""
    tok = cost = bad = ltok = btok = 0
    for r, (cnt, kind) in pairs:
        btok += r.m + 1
        cost += c["draft"]
        if tau_hard and r.conf[0] < tau_hard:
            tok += r.m + 1
            cost += c["full"]
            continue
        cost += c["fast"]
        n = cnt + (kind >= _WRONG)
        if n >= min_lazy:  # a commit: the accepted tokens, no full pass
            tok += n
            ltok += n
            bad += kind == _WRONG or kind == _OVR_BAD
        else:
            tok += (cnt + 1 if kind == _OVR_OK else (cnt if kind == _OVR_BAD else r.m)) + 1
            cost += c["full"]
    base = btok / max(len(pairs) * (c["full"] + c["draft"]), 1e-9)
    speed = tok / max(cost, 1e-9)
    return dict(positions=len(pairs), tokens=tok, agreement=1.0 - bad / max(tok, 1), lazy_share=ltok / max(tok, 1), speedup=speed,
                base_speedup=base, vs_draft=speed / base if base else None)


def lazy_positions(traces, policy: dict, costs: dict | None = None) -> dict:
    """The Lazy-KV policy scored without chain order: every complete recorded position starts one cycle with no
    lazy tokens outstanding.  A cycle whose walk commits gives its accepted tokens for a drafter and a fast pass;
    any other cycle ends in a full pass, as in the loop.  max_lazy plays no part, and the full pass that scrubs
    the lazy tokens is the one of a later cycle.  No stand-in record is needed, but the cycles do not start where
    a real chain would start them (right after a miss, or where a walk stopped), so both this number and its
    drafter + full (base_speedup) are higher than in chain order.  Returns positions, tokens, agreement,
    lazy_share, speedup, base_speedup and vs_draft."""
    tr = load(traces)
    key = tr.key(policy.get("fast"))
    hard = policy.get("tau_hard") or 0.0
    if hard and not tr.has_conf:
        raise ValueError("tau_hard needs traces with a drafter confidence")
    ta, tp, to = policy.get("tau_agree", 0.3), policy.get("tau_prob"), policy.get("tau_override")
    pairs = [(r, _lazy_walk(r, r.fast[key], ta, tp, to)) for p in tr.prompts for r in p.recs if _complete(r)]
    return dict(policy=dict(policy), **_lazy_pos(pairs, costs_for(tr, key) if costs is None else dict(costs), policy.get("min_lazy", 2), hard))


def _lazy_pos_best(tr: Traces, key, grid: dict, floors) -> dict:
    """The fastest setting of ``grid`` per agreement floor under ``lazy_positions``."""
    c = costs_for(tr, key)
    recs = [r for p in tr.prompts for r in p.recs if _complete(r)]
    best, seen = {fl: None for fl in floors}, {}
    for ta, tp, to in itertools.product(grid["tau_agree"], grid["tau_prob"], grid["tau_override"]):
        w = _lazy_canon(ta, tp, to)
        if w in seen:
            continue
        seen[w] = True
        pairs = [(r, _lazy_walk(r, r.fast[key], *w)) for r in recs]
        for mn, th in itertools.product(grid["min_lazy"], grid["tau_hard"]):
            res = _lazy_pos(pairs, c, mn, th or 0.0)
            for fl in floors:
                if res["agreement"] >= fl and (best[fl] is None or res["speedup"] > best[fl]["speedup"]):
                    best[fl] = dict(res, policy=dict(kind="lazy", fast=key, tau_agree=ta, tau_prob=tp, tau_override=to, min_lazy=mn, tau_hard=th))
    return best


def _measured_base(runs, n: int):
    """Drafter + full as measured on the first ``n`` prompts, from the stored runs: (full passes, cost-model speed)."""
    for path in runs or ():
        with open(path) as fh:
            by = json.load(fh)["runs"]
        rows = [by[str(i)]["drafter + full"] for i in range(n) if "drafter + full" in by.get(str(i), {})]
        if len(rows) == n and all(r.get("cost_units") for r in rows):
            tok = sum(r["tokens_per_full_pass"] * r["full_passes"] for r in rows)
            return sum(r["full_passes"] for r in rows), tok / sum(r["cost_units"] for r in rows)
    return None


def _pct(x, d=2) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def _lazy_line(res: dict, wall=None) -> str:
    pp = res["passes_per_128"]
    w = "" if wall is None else f"  wall est. {wall['speedup']:.2f}x plain {wall['vs_draft']:.2f}x d+f"
    return (f"agree {_pct(res['agreement'])}  {res['speedup']:.2f}x plain  {res['vs_draft']:.2f}x d+f replay  "
            f"{res['speedup'] / MEASURED['cost']:.2f}x of {MEASURED['cost']:.2f}x{w}  lazy share {res['lazy_share']:.2f}  "
            f"per 128 tok: {pp['full']:.1f} full {pp['fast']:.1f} fast {pp['draft']:.1f} draft")


def _lazy_knobs(pol: dict) -> str:
    g = lambda x: "off" if x is None else f"{x:g}"  # noqa: E731
    return (f"tau_agree {pol['tau_agree']:g} tau_prob {g(pol['tau_prob'])} tau_override {g(pol['tau_override'])} "
            f"min_lazy {pol['min_lazy']} max_lazy {pol['max_lazy']} tau_hard {pol['tau_hard']:g}")


def lazy_report(traces, runs=None, grid: dict | None = None, log=print) -> dict:
    """Phase 1 of the Lazy-KV plan on recorded traces: the agreement tables, the wall-clock fit from the stored
    real runs ``runs`` (paths of results/chain*.json; may be empty), the drafter-only ablation, the sweep with its
    Pareto frontier and operating points (all prompts, two-fold, and under the other stand-in rule), the same
    points for a second sweep with stronger pre-gates (LAZY_HARD_MORE) and the answer to the kill switch: does
    any setting with step-level agreement >= 98% beat drafter + full by the cost model.  Returns everything it
    prints as a dict."""
    tr = load(traces)
    n = len(tr.prompts)
    tokens = sum(p.T - 1 for p in tr.prompts)
    out = dict(meta=tr.meta, prompts=n, tokens=tokens, grid={k: list(v) for k, v in (LAZY_GRID if grid is None else grid).items()},
               measured=dict(MEASURED), costs={k: costs_for(tr, k) for k in tr.keys})
    log(f"Lazy-KV replay on recorded traces: {n} prompts, {sum(len(p.recs) for p in tr.prompts)} recorded positions, {tokens} tokens; "
        "NOT lossless: lazy tokens are emitted without a full pass")
    log(f"cost model: full pass 1.000, drafter pass {costs_for(tr)['draft']:.3f}"
        + "".join(f", fast {k} pass {out['costs'][k]['fast']:.3f}" for k in tr.keys))
    log("the replay walks the true sequence on exact prefixes: cache drift and the drafter's weaker context over a lazy stretch "
        "are NOT in it (optimistic for long stretches)")

    # 1. agreement tables
    tabs = out["tables"] = lazy_tables(tr)
    for k, t in tabs.items():
        log("")
        log(f"fast {k} (pass cost {out['costs'][k]['fast']:.3f}): {t['rows']} valid rows (all earlier drafted slots right); "
            f"{t['consensus']['n']} consensus rows (drafted = fast top), the token is the true one {_pct(t['consensus']['acc'])}")
        log("  consensus rows       by gap = p_top - p_2        by p_fast(drafted token)")
        log("    bin                   rows     true               rows     true")
        for g, q in zip(t["by_gap"], t["by_p"]):
            log(f"    {g['lo']:.1f}-{g['hi']:.1f}           {g['n']:7d}  {_pct(g['acc']):>7}            {q['n']:7d}  {_pct(q['acc']):>7}")
        log("  override rows (drafted != fast top): " + "; ".join(
            f"gap >= {o['t']:.2f}: {o['n']} rows, fast top true {_pct(o['acc'])}" for o in t["override"]))
        log("  as the walk reaches them (every slot before is a consensus row with gap >= tau_agree)")
        log("    tau_agree  reached  accepted     true  wrong  | override rows reached (rows, fast top true): "
            + "  ".join(f"gap >= {x:.2f}" for x in LAZY_OVERRIDES))
        for tau, rt in t["reached"].items():
            acc = rt["accepted"]
            wrong = 0 if not acc["n"] else round(acc["n"] * (1 - acc["acc"]))
            log(f"    {float(tau):9.1f}  {rt['rows']:7d}  {acc['n']:8d}  {_pct(acc['acc']):>7}  {wrong:5d}  |" + " " * 46
                + "  ".join(f"{o['n']:4d} {_pct(o['acc'], 1):>6}" for o in rt["override"]))

    # 2. seconds per pass
    fit = out["wall_fit"] = wall_fit(runs)
    log("")
    if not fit or not fit.get("sec"):
        log("wall-clock: no fit (" + ("no stored runs given" if not fit else fit["note"]) + "); only cost-model figures below")
    else:
        s = fit["sec"]
        log(f"wall-clock fit from {fit['runs']} stored runs (least squares, seconds = passes x seconds per pass"
            + (": the full pass from plain decoding, the drafter pass from drafter + full, each fast pass from the runs that have it):"
               if fit["how"] == "steps" else ", one joint fit):"))
        log(f"  full pass {s['full']:.3f} s"
            + ("" if s["draft"] is None else f", drafter pass {s['draft']:.3f} s ({s['draft'] / s['full']:.3f} of a full pass)")
            + "".join(f", fast {lab} {v:.3f} s ({v / s['full']:.3f})" for lab, v in s["fast"].items()))
        chk = fit["check"]
        log(f"  R^2 {fit['r2']:.4f}, RMS residual {_pct(fit['rel_rms'], 1)} of the mean run time, worst setup total (5 runs or more) off by {_pct(fit['worst'], 1)}"
            + ("" if chk is None else f"; drafter + full against plain: measured {chk['measured']:.2f}x, fitted {chk['fitted']:.2f}x"))
        log("  => the fit is POOR: read the wall-clock estimates as rough" if fit["poor"] else
            "  => the fit is good enough to turn pass counts into seconds")
        jt = fit["joint"]
        if fit["how"] == "steps" and jt:
            log("  not used: one joint fit over all runs gives " + ", ".join(f"{k} {v:.3f} s" for k, v in jt.items())
                + "; a drafter pass and a fast pass come as a pair in most runs, so it cannot split their times")
        log("  (one time per kind of pass whatever it carries; a Lazy-KV full pass also carries the lazy tokens, which no stored run did)")
    labels = {k: wall_label(fit, tr, k) for k in tr.keys}
    for k in tr.keys:
        if fit and fit.get("sec") and labels[k] is None:
            log(f"  no stored run with fast {k}: no wall-clock estimate for that budget")

    def est(res, key=None):
        return wall_estimate(fit, res, labels.get(key))

    # 3. baseline and the ablation without fast mode
    halves = [list(range(n // 2)), list(range(n // 2, n))] if n >= 2 else []
    sweeps = {rule: lazy_sweep(tr, grid, borrow=rule) for rule in ("earlier", "later")}
    g0 = dict(LAZY_GRID if grid is None else grid)
    variants = {  # two checks of the kill switch
        "without the full pass at the end of a prompt": lazy_sweep(tr, g0, final_scrub=False),
        "with a hindsight pre-gate (a fast pass only in the cycles that commit; a bound, not runnable)":
            lazy_sweep(tr, dict(g0, tau_hard=(0.0,)), oracle=True),
    }
    out["base"], out["ablation"], out["budgets"] = {}, {}, {}
    log("")
    log("drafter + full in the same replay (the baseline of every 'x d+f replay' figure below):")
    for rule in ("earlier", "later"):
        tot = _lazy_tot(sweeps[rule]["base"])
        b = _lazy_result(dict(kind="draft", borrow=rule), costs_for(tr), tot, tot)
        w = est(b)
        out["base"][rule] = dict(tokens=b["tokens"], full_passes=b["full_passes"], draft_passes=b["draft_passes"], speedup=b["speedup"],
                                 tokens_per_full_pass=b["tokens_per_full_pass"], wall=w)
        log(f"  a position without a record takes the {rule} record: {b['tokens_per_full_pass']:.2f} tokens per full pass, "
            f"{b['speedup']:.2f}x plain" + ("" if w is None else f", wall est. {w['speedup']:.2f}x plain")
            + f"   (measured on 20 prompts: {MEASURED['cost']:.2f}x, wall {MEASURED['wall']:.2f}x)")
    same = out["base"]["measured_same_prompts"] = _measured_base(runs, n)
    if same:
        log(f"  measured on the same {n} prompts: {same[0]} full passes, {same[1]:.2f}x plain; the replay has {out['base']['earlier']['full_passes']} / "
            f"{out['base']['later']['full_passes']} full passes: the stand-in for positions without a record costs the replay's baseline "
            f"{_pct(1 - out['base']['earlier']['speedup'] / same[1], 0)} / {_pct(1 - out['base']['later']['speedup'] / same[1], 0)}")
    if tr.has_conf:
        log("")
        log("ablation without fast mode (drafter only: the leading drafted tokens with confidence >= tau_conf are emitted unchecked, "
            "then a full pass); earlier stand-in")
        for rest in (False, True):
            log("  as the chain does it: the full pass holds [anchor + those tokens] only" if not rest else
                "  variant, not in the chain: the same full pass also checks the rest of the draft")
            for rule in ("earlier", "later"):
                rows = [simulate(tr, dict(kind="lazy_draft", tau_conf=tc, max_lazy=32, borrow=rule, rest=rest)) for tc in LAZY_CONF]
                for r in rows:
                    r["wall"] = est(r)
                out["ablation"][f"{'rest' if rest else 'chain'}_{rule}"] = rows
                if rule == "earlier":
                    for r in rows:
                        log(f"    tau_conf {r['policy']['tau_conf']:<5g}  " + _lazy_line(r, r["wall"]))

    def point(key, sws, floor) -> dict:
        """The fastest setting of the sweeps ``sws`` (one per stand-in rule) with agreement >= floor: printed and
        returned on all prompts, two-fold, and under the other stand-in rule."""
        sw, scored, later = sws["earlier"], lazy_score(sws["earlier"], key), lazy_score(sws["later"], key)
        i = lazy_pick(scored, floor)
        pt = dict(floor=floor, all=None, folds=[], held_out=None, later=None, later_own=None)
        if i is None:
            log("    no setting reaches it")
            return pt
        res = lazy_result(sw, key, i)
        res["wall"] = est(res, key)
        pt["all"] = res
        log(f"    {_lazy_knobs(res['policy'])}")
        log(f"    {'all prompts':<30} " + _lazy_line(res, res["wall"]))
        log(f"    {'':<30} {res['lazy_commits']} lazy commits, {res['budget_hits']} budget hits, {res['scrubs']} scrubs, {res['full_passes']} full "
            f"passes; {res['lazy_tokens']} lazy tokens: {res['lazy_right']} right, {res['lazy_wrong']} wrong")
        log(f"    {'':<30} {res['lazy_cut']} more walks were cut at a wrong token before min_lazy (no error counted; the real walk goes on): "
            f"agreement {_pct(res['agreement_low'])} if each of them commits")
        for a, b in ((0, 1), (1, 0)) if halves else ():
            j = lazy_pick(lazy_score(sw, key, halves[a]), floor)
            span = f"chosen on {halves[a][0]}-{halves[a][-1]}, scored on {halves[b][0]}-{halves[b][-1]}"
            if j is None:
                pt["folds"].append(None)
                log(f"    {span:<30} no setting reaches it on the first half")
                continue
            h = lazy_result(sw, key, j, halves[b])
            h["wall"] = est(h, key)
            pt["folds"].append(dict(chosen_on=halves[a], scored_on=halves[b], result=h))
            log(f"    {span:<30} " + _lazy_line(h, h["wall"]) + f"  [{_lazy_knobs(h['policy'])}]")
        if pt["folds"] and all(f is not None for f in pt["folds"]):
            hs = [f["result"] for f in pt["folds"]]
            ho = pt["held_out"] = dict(agreement=_mean([h["agreement"] for h in hs]), speedup=_mean([h["speedup"] for h in hs]),
                                       vs_draft=_mean([h["vs_draft"] for h in hs]))
            log(f"    {'two-fold held out (mean)':<30} agree {_pct(ho['agreement'])}  {ho['speedup']:.2f}x plain  {ho['vs_draft']:.2f}x d+f replay")
        lt = lazy_result(sws["later"], key, i)  # the same setting under the other stand-in rule
        lt["wall"] = est(lt, key)
        pt["later"] = lt
        log(f"    {'same setting, later stand-in':<30} " + _lazy_line(lt, lt["wall"]))
        j = lazy_pick(later, floor)
        if j is not None:
            own = lazy_result(sws["later"], key, j)
            own["wall"] = est(own, key)
            pt["later_own"] = own
            log(f"    {'best under the later stand-in':<30} " + _lazy_line(own, own["wall"]) + f"  [{_lazy_knobs(own['policy'])}]")
        return pt

    # 4. the sweep
    verdict = []
    for key in tr.keys:
        e = out["budgets"][key] = dict(cost=out["costs"][key]["fast"], wall_label=labels[key], frontier={}, points={})
        sw = sweeps["earlier"]
        scored = lazy_score(sw, key)
        front = lazy_frontier(scored)
        e["settings"] = len(scored)
        e["frontier"]["earlier"] = [dict(agreement=scored[i][0], speedup=scored[i][1], policy=sw["keys"][key]["settings"][i]) for i in front]
        later = lazy_score(sweeps["later"], key)
        e["frontier"]["later"] = [dict(agreement=later[i][0], speedup=later[i][1], policy=sweeps["later"]["keys"][key]["settings"][i])
                                  for i in lazy_frontier(later)]
        base = out["base"]["earlier"]["speedup"]
        shown = [i for i in front if scored[i][0] >= 0.95]
        log("")
        log(f"fast {key} (pass cost {e['cost']:.3f}): {len(scored)} settings, all prompts, earlier stand-in.  Pareto frontier of step-level "
            f"agreement against cost-model speed: {len(front)} points, {len(shown)} with agreement >= 95%"
            + (", every other one shown" if len(shown) > 30 else ""))
        log("    agreement   x plain   x d+f replay   setting")
        for i in (shown[::2] if len(shown) > 30 else shown):
            log(f"    {_pct(scored[i][0]):>9}   {scored[i][1]:6.2f}x   {scored[i][1] / base:6.2f}x        {_lazy_knobs(sw['keys'][key]['settings'][i])}")
        top = max(g0["tau_hard"])
        at_top = sum(1 for i in front if sw["keys"][key]["settings"][i]["tau_hard"] == top)
        e["frontier_at_largest_tau_hard"] = at_top
        if top and len(g0["tau_hard"]) > 1:
            log(f"    {at_top} of the {len(front)} frontier points use the largest tau_hard of the grid ({top:g})"
                + (": the less often the fast pass runs, the faster; the grid ends before that trend does (see the stronger pre-gates below)"
                   if at_top * 2 > len(front) else ""))
        for name, floor in LAZY_POINTS:
            log(f"  {name}: the fastest setting with step-level agreement >= {_pct(floor, 1)}")
            pt = e["points"][name] = point(key, sweeps, floor)
            verdict.append((key, floor, pt if pt["all"] is not None else None))

    # 4b. pre-gates stronger than the grid has: the frontier above sits at the edge of the grid
    more = None
    if tr.has_conf:
        mgrid = dict(g0, tau_hard=LAZY_HARD_MORE)
        more = {rule: lazy_sweep(tr, mgrid, borrow=rule) for rule in ("earlier", "later")}
        out["grid_stronger_gate"] = {k: list(v) for k, v in mgrid.items()}
        log("")
        log("stronger pre-gates than the grid has (tau_hard in " + ", ".join(f"{x:g}" for x in LAZY_HARD_MORE)
            + "; the other knobs as in the grid; earlier stand-in unless said)")
        for key in tr.keys:
            e = out["budgets"][key]
            e["stronger_gate"] = {}
            for name, fl in LAZY_POINTS:
                log(f"  fast {key}, {name}: the fastest setting with step-level agreement >= {_pct(fl, 1)}")
                e["stronger_gate"][name] = point(key, more, fl)

    # 5. the kill switch
    floor = LAZY_POINTS[-1][1]
    log("")
    log(f"KILL SWITCH (cost model): does any setting with step-level agreement >= {_pct(floor, 1)} beat drafter + full?")
    ks = out["kill_switch"] = dict(floor=floor, budgets={}, ablation={}, any_in_sample=False, any_held_out=False, any_vs_measured=False)
    for key, fl, pt in verdict:
        if fl != floor:
            continue
        if pt is None:
            ks["budgets"][key] = None
            log(f"  fast {key}: no setting reaches {_pct(floor, 1)}: NO")
            continue
        r, ho, lt = pt["all"], pt["held_out"], pt["later"]
        own, meas = r["vs_draft"] > 1.0, r["speedup"] > MEASURED["cost"]
        hold = None if ho is None else bool(ho["agreement"] >= floor and ho["vs_draft"] > 1.0)
        ks["budgets"][key] = dict(speedup=r["speedup"], agreement=r["agreement"], vs_draft=r["vs_draft"], vs_measured=r["speedup"] / MEASURED["cost"],
                                  beats_replay=own, beats_measured=meas, held_out=ho, holds_held_out=hold, later_vs_draft=lt["vs_draft"],
                                  later_agreement=lt["agreement"], wall=r.get("wall"), policy=r["policy"])
        ks["any_in_sample"] |= own
        ks["any_vs_measured"] |= meas
        ks["any_held_out"] |= bool(hold)
        log(f"  fast {key}: best such setting {r['speedup']:.2f}x plain = {r['vs_draft']:.2f}x the replay's own drafter + full: {'YES' if own else 'NO'}; "
            f"{r['speedup'] / MEASURED['cost']:.2f}x of the measured {MEASURED['cost']:.2f}x: {'YES' if meas else 'NO'}")
        log(f"    same setting, later stand-in: agreement {_pct(lt['agreement'])}, {lt['vs_draft']:.2f}x d+f replay"
            + ("" if ho is None else f"; two-fold held out: agreement {_pct(ho['agreement'])} "
               f"({'keeps' if ho['agreement'] >= floor else 'misses'} the floor), {ho['vs_draft']:.2f}x d+f replay "
               f"({'beats' if ho['vs_draft'] > 1.0 else 'does not beat'} it)"))
        if r.get("wall"):
            log(f"    wall-clock estimate: {r['wall']['speedup']:.2f}x plain = {r['wall']['vs_draft']:.2f}x drafter + full "
                f"(fitted drafter + full {r['wall']['base_speedup']:.2f}x; measured {MEASURED['wall']:.2f}x)")
    ks["stronger_gate"] = {}  # the same question outside the grid: the pre-gate fires more often
    ks.update(any_stronger_gate=False, any_stronger_gate_later=False, any_stronger_gate_held_out=False)
    for key in tr.keys if more else ():
        pt = out["budgets"][key]["stronger_gate"][LAZY_POINTS[-1][0]]
        r, ho, own = pt["all"], pt["held_out"], pt["later_own"]
        if r is None:
            ks["stronger_gate"][key] = None
            continue
        win, win_l = r["vs_draft"] > 1.0, bool(own and own["vs_draft"] > 1.0)
        hold = None if ho is None else bool(ho["agreement"] >= floor and ho["vs_draft"] > 1.0)
        ks["stronger_gate"][key] = dict(speedup=r["speedup"], agreement=r["agreement"], agreement_low=r["agreement_low"], vs_draft=r["vs_draft"],
                                        vs_measured=r["speedup"] / MEASURED["cost"], beats_replay=win, held_out=ho, holds_held_out=hold,
                                        later_own_vs_draft=None if own is None else own["vs_draft"], beats_replay_later=win_l,
                                        wall=r.get("wall"), policy=r["policy"])
        ks["any_stronger_gate"] |= win
        ks["any_stronger_gate_later"] |= win_l
        ks["any_stronger_gate_held_out"] |= bool(hold)
        log(f"  fast {key} with a stronger pre-gate (tau_hard {r['policy']['tau_hard']:g}, outside the grid): {r['speedup']:.2f}x plain = "
            f"{r['vs_draft']:.3f}x the replay's own drafter + full: {'YES' if win else 'NO'}"
            + ("" if ho is None else f"; two-fold held out {ho['vs_draft']:.3f}x at {_pct(ho['agreement'])}: {'YES' if hold else 'NO'}")
            + ("" if own is None else f"; best under the later stand-in {own['vs_draft']:.3f}x: {'YES' if win_l else 'NO'}")
            + f"; {r['speedup'] / MEASURED['cost']:.2f}x of the measured {MEASURED['cost']:.2f}x: {'YES' if r['speedup'] > MEASURED['cost'] else 'NO'}"
            + ("" if not r.get("wall") else f"; wall est. {r['wall']['vs_draft']:.2f}x drafter + full"))
    ks["cut_as_errors"], parts = {}, []
    for tag, sws in (("grid", sweeps), ("stronger pre-gate", more)):
        for key in tr.keys if sws else ():
            i = lazy_pick(lazy_score(sws["earlier"], key, low=True), floor)
            r = None if i is None else lazy_result(sws["earlier"], key, i)
            ks["cut_as_errors"][f"{tag}, fast {key}"] = None if r is None else dict(
                agreement=r["agreement"], agreement_low=r["agreement_low"], speedup=r["speedup"], vs_draft=r["vs_draft"], policy=r["policy"])
            parts.append(f"{tag}, fast {key}: " + ("none" if r is None else f"{r['speedup']:.2f}x plain = {r['vs_draft']:.3f}x d+f replay"))
    log(f"  with every walk that was cut at a wrong token before min_lazy counted as one more error, >= {_pct(floor, 1)} in that count: "
        + "; ".join(parts))
    ks["variants"] = {}
    for text, sw2 in variants.items():
        parts, ks["variants"][text] = [], {}
        for key in tr.keys:
            sc, got = lazy_score(sw2, key), {}
            for name, fl in LAZY_POINTS[::-1]:
                i = lazy_pick(sc, fl)
                r = None if i is None else lazy_result(sw2, key, i)
                got[name] = None if r is None else dict(floor=fl, agreement=r["agreement"], speedup=r["speedup"], vs_draft=r["vs_draft"],
                                                        lazy_share=r["lazy_share"], policy=r["policy"])
                parts.append(f"fast {key} at >= {_pct(fl, 1)}: " + ("none" if r is None else f"{r['speedup']:.2f}x plain = {r['vs_draft']:.2f}x d+f replay"))
            ks["variants"][text][key] = got
        log(f"  {text}: " + "; ".join(parts))
    ks["positions"] = {}
    floors = [fl for _, fl in LAZY_POINTS[::-1]]
    parts = []
    for key in tr.keys:
        got = ks["positions"][key] = _lazy_pos_best(tr, key, g0, floors)
        for fl in floors:
            r = got[fl]
            parts.append(f"fast {key} at >= {_pct(fl, 1)}: " + ("none" if r is None else f"{r['speedup']:.2f}x plain = {r['vs_draft']:.2f}x d+f"))
        ks["positions"][key] = {f"{fl:g}": v for fl, v in got.items()}
    if parts:
        some = next((v for k in ks["positions"].values() for v in k.values() if v), None)
        log("  every complete recorded position as the start of a cycle, instead of chain order (no stand-in records; "
            + ("" if some is None else f"{some['positions']} positions, drafter + full {some['base_speedup']:.2f}x plain; ")
            + "optimistic: cycles do not start where the last one stopped): " + "; ".join(parts))
    for tag, text in (("chain_earlier", "as the chain does it"), ("rest_earlier", "rest of the draft checked, not in the chain")):
        rows = [r for r in out["ablation"].get(tag, []) if r["agreement"] >= floor]
        if rows:
            b = max(rows, key=lambda r: r["speedup"])
            ks["ablation"][tag] = dict(tau_conf=b["policy"]["tau_conf"], agreement=b["agreement"], speedup=b["speedup"], vs_draft=b["vs_draft"])
            log(f"  without fast mode ({text}) at >= {_pct(floor, 1)}: best {b['speedup']:.2f}x plain = {b['vs_draft']:.2f}x d+f replay "
                f"(tau_conf {b['policy']['tau_conf']:g}, agreement {_pct(b['agreement'])})")
    log(f"  => in the grid of the plan, in the replay's own baseline: {'YES' if ks['any_in_sample'] else 'NO'}; against the measured {MEASURED['cost']:.2f}x: "
        f"{'YES' if ks['any_vs_measured'] else 'NO'}; two-fold held out: {'YES' if ks['any_held_out'] else 'NO'}")
    if more:
        yes = ks["any_stronger_gate"], ks["any_stronger_gate_later"], ks["any_stronger_gate_held_out"]
        log(f"  => with a stronger pre-gate (outside the grid): earlier stand-in: {'YES' if yes[0] else 'NO'}; later stand-in: "
            f"{'YES' if yes[1] else 'NO'}; two-fold held out: {'YES' if yes[2] else 'NO'}"
            + (": the two stand-in rules do not agree, so the replay cannot tell this from a tie" if yes[0] != yes[1] else ""))
    log("  (the replay leaves out cache drift over a lazy stretch and counts at most one wrong token per walk, so it flatters lazy "
        "commits and their agreement: a YES would be the go-ahead for a real run, not a result; a NO stands unless the stand-in "
        "records hide a gain)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", help="file written by scripts/collect_traces.py")
    ap.add_argument("--fast", default=None, help="fast configuration to sweep (default: every recorded one)")
    ap.add_argument("--chain", default=None, help="results/chain.json: print the measured runs next to their replay")
    ap.add_argument("--draft-cost", type=float, default=None)
    ap.add_argument("--fast-cost", type=float, default=None)
    ap.add_argument("--offpath", default="replay", choices=["replay", "stop"])
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--out", default=None, help="write the statistics and the sweep to this JSON file")
    ap.add_argument("--bridge", action="store_true",
                    help="print the bridge replay (Mode 1A and 1B) instead of the chain sweep; --out gets it under 'bridge'")
    ap.add_argument("--lazy", action="store_true",
                    help="print the Lazy-KV replay (tables, wall-clock fit, sweep) instead of the chain sweep; --out gets it "
                         "under 'lazy'.  --chain and --stage2 are then the stored real runs the wall-clock fit reads")
    ap.add_argument("--stage2", default=None, help="results/chain_stage2.json: more stored runs for the wall-clock fit of --lazy")
    a = ap.parse_args(argv)
    tr = load(a.traces)
    if a.lazy:
        rep = lazy_report(tr, [x for x in (a.chain, a.stage2) if x])
        if a.out:
            with open(a.out, "w") as fh:
                json.dump(dict(lazy=rep), fh, indent=1)
        return
    if a.bridge:
        rep = bridge_report(tr)
        if a.out:
            with open(a.out, "w") as fh:
                json.dump(dict(bridge=rep), fh, indent=1)
        return
    s = summarize(tr)
    print_summary(s)
    print()
    cmp = compare_measured(tr, a.chain) if a.chain else None
    costs = None
    if a.draft_cost is not None or a.fast_cost is not None:
        costs = costs_for(tr, a.fast, draft=a.draft_cost, fast=a.fast_cost)
    sw = sweep(tr, a.fast, costs, top=a.top, offpath=a.offpath)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(summary=s, measured=cmp, sweep=sw), fh, indent=1)


if __name__ == "__main__":
    main()
