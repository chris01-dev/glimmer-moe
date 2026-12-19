"""Does a fast middle tier pay for itself?  A small cost model for the chain.

Costs are in units of one full-model pass on memory-bound hardware (a GPU decoding
one stream), where a pass costs the share of weights it reads no matter how many
tokens it checks.

    python -m glimmer_moe.economics --fast-cost 0.41 --fast-agree 0.95
"""
from __future__ import annotations

import argparse

import numpy as np

# Muse Glimmer 1.5 30B text stack, from its published config.json (weights read per token).
# Checked on 19 Dec 2026 by building the structure from that config: 29.777B parameters in total.
GLIMMER = dict(d=6656, inter=19968, layers=52, heads=32, kv_heads=2, head_dim=128, vocab=202_048)
# DFlash-2 drafter: 5 layers, block of 16, 5.54 GB in BF16 = 2.77B parameters; it reuses the main model's output head.
DFLASH = dict(layers=5, kv_heads=8, targets=5, block=16, params=2_772_164_212)


def glimmer_costs():
    g, a = GLIMMER, DFLASH
    q = g["d"] * g["heads"] * g["head_dim"]
    attn = 3 * q + 2 * g["d"] * g["kv_heads"] * g["head_dim"]  # q, o, output gate + k, v
    mlp = 3 * g["d"] * g["inter"]
    head = g["vocab"] * g["d"]
    token = g["layers"] * (attn + mlp) + head
    drafter = a["params"] + head
    return dict(token=token, mlp=g["layers"] * mlp, mlp_share=g["layers"] * mlp / token, drafter_pass=drafter / token)


def glimmer_fast_cost(active_frac: float) -> float:
    """Share of a full pass that fast mode reads when ``active_frac`` of the feed-forward groups run."""
    c = glimmer_costs()
    return 1 - c["mlp_share"] * (1 - active_frac)


def two_tier(draft_accept: float, block: int, draft_cost: float) -> float:
    """Tokens per unit cost for drafter + full model (drafter proposes ``block`` tokens per pass)."""
    a = draft_accept
    tokens = (1 - a ** (block + 1)) / (1 - a) if a < 1 else block + 1
    return tokens / (1 + draft_cost)


def three_tier(draft_accept, block, draft_cost, fast_cost, fast_agree, chunk, n=200_000, seed=0) -> float:
    """Tokens per unit cost for drafter + fast + full, by simulation (independent per-token outcomes)."""
    rng = np.random.default_rng(seed)
    length = np.zeros(n, dtype=np.int64)
    cost = np.ones(n)  # the full pass
    active = np.ones(n, dtype=bool)
    while active.any():
        k = np.minimum(rng.geometric(1 - draft_accept, n) - 1, block) if draft_accept < 1 else np.full(n, block)
        length += np.where(active, k + 1, 0)
        cost += np.where(active, draft_cost + fast_cost, 0.0)
        active &= length < chunk
    lead = rng.geometric(1 - fast_agree, n) - 1 if fast_agree < 1 else length
    return float((np.minimum(lead, length) + 1).mean() / cost.mean())


def best_three_tier(draft_accept, block, draft_cost, fast_cost, fast_agree):
    best = max(
        ((three_tier(draft_accept, block, draft_cost, fast_cost, fast_agree, L, n=40_000), L) for L in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96)),
    )
    return best  # (rate, chunk)


def breakeven_agreement(draft_accept, block, draft_cost, fast_cost, margin: float = 1.0) -> float | None:
    """Smallest fast-vs-full agreement at which the chain beats drafter + full by ``margin``x."""
    base = two_tier(draft_accept, block, draft_cost) * margin
    lo, hi = 0.5, 0.9999
    if best_three_tier(draft_accept, block, draft_cost, fast_cost, hi)[0] <= base:
        return None
    for _ in range(18):
        mid = (lo + hi) / 2
        if best_three_tier(draft_accept, block, draft_cost, fast_cost, mid)[0] > base:
            hi = mid
        else:
            lo = mid
    return hi


# --------------------------------------------------------------------------- #
# Pass counts -> cost-model speed (one place for the arithmetic of chain runs and replays)
# --------------------------------------------------------------------------- #
FULL_COST = 1.0
DRAFT_COST = 0.151  # one DFlash-2 pass on Glimmer 1.5 (proposes 15 tokens), measured
FAST_COST = {0.125: 0.327, 0.25: 0.425}  # ordinary fast pass (with output head and add-on), one expert choice per pass
DRAFTER_FULL = 3.32  # drafter + full against plain decoding, 20 prompts x 128 tokens: the number to beat


def fast_pass_cost(keep: float) -> float:
    """Cost of an ordinary fast pass that runs ``keep`` of the experts: the measured value where there is one,
    else the share of weights it reads (no router, no add-on)."""
    for k, v in FAST_COST.items():
        if abs(k - keep) < 1e-6:
            return v
    return glimmer_fast_cost(keep)


def pass_speed(tokens, full=0, fast=0, draft=0, fast_cost=0.0, draft_cost=DRAFT_COST, full_cost=FULL_COST, base=None) -> dict:
    """Cost-model speed of a run from its pass counts.

    A pass costs the share of weights it reads, however many tokens it carries.  Plain greedy decoding makes one
    full pass per token, so ``speedup`` (tokens per unit of cost) is the speed-up against plain decoding.
    ``tokens``: generated tokens; ``full`` / ``fast`` / ``draft``: passes of each kind; ``fast_cost``: cost of one
    fast pass, or the summed cost of all fast passes when ``fast`` is None (passes that did not all cost the same).
    ``base``: the speed-up of the setup to compare with (drafter + full: DRAFTER_FULL); adds ``vs_base``.
    """
    fast_total = fast_cost if fast is None else fast * fast_cost
    cost = full * full_cost + fast_total + draft * draft_cost
    out = dict(
        tokens=tokens, full_passes=full, fast_passes=fast, draft_passes=draft,
        costs=dict(full=full_cost, fast=fast_cost, draft=draft_cost),
        cost=cost,
        speedup=tokens / max(cost, 1e-9),
        tokens_per_full_pass=tokens / max(full, 1),
        fast_per_full=(fast or 0) / max(full, 1),
    )
    if base:
        out["vs_base"] = out["speedup"] / base
    return out


def main():
    c = glimmer_costs()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast-cost", type=float, help="fast pass cost as a share of a full pass (default: from --active)")
    ap.add_argument("--active", type=float, default=0.25, help="share of feed-forward groups a fast pass touches")
    ap.add_argument("--fast-agree", type=float, default=None, help="how often fast mode picks the full model's token")
    ap.add_argument("--draft-cost", type=float, default=round(c["drafter_pass"], 3))
    ap.add_argument("--draft-accept", type=float, default=0.85, help="per-token chance a drafted token is accepted")
    ap.add_argument("--block", type=int, default=DFLASH["block"] - 1, help="tokens drafted per drafter pass")
    a = ap.parse_args()
    fc = a.fast_cost if a.fast_cost is not None else glimmer_fast_cost(a.active)
    print(f"Glimmer: feed-forward blocks are {c['mlp_share']:.1%} of the weights a token reads; DFlash drafter pass = {c['drafter_pass']:.3f} of a full pass")
    print(f"fast pass cost = {fc:.3f} of a full pass")
    base = two_tier(a.draft_accept, a.block, a.draft_cost)
    print(f"drafter + full:        {base:.2f} tokens per full-pass of compute")
    be = breakeven_agreement(a.draft_accept, a.block, a.draft_cost, fc)
    print("chain breaks even at fast/full agreement of", "never (fast pass too expensive)" if be is None else f"{be:.3f}")
    if a.fast_agree is not None:
        r, L = best_three_tier(a.draft_accept, a.block, a.draft_cost, fc, a.fast_agree)
        print(f"drafter + fast + full: {r:.2f} tokens per full-pass of compute (best chunk {L})  ->  {r / base:.2f}x drafter + full")


if __name__ == "__main__":
    main()
