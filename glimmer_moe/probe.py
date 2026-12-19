"""Measure how often a fast mode picks the same next token as the full model, and what it costs."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F

from .mlp import MoE
from .nvfp4 import n_weights
from .stream import Stream


@contextmanager
def skip_layers(moe: MoE, skip):
    """Make the given decoder layers pass their input straight through (depth-wise fast mode, for comparison)."""
    handles = []

    def hook(mod, args, kwargs, out):
        x = args[0] if args else kwargs["hidden_states"]
        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x

    for i in skip:
        handles.append(moe.layers[i].register_forward_hook(hook, with_kwargs=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def applied(moe: MoE, cfg: dict):
    """cfg keys: keep (int or per-layer list), selector, scope, impl, skip (layer indices). No ``keep`` = full mode."""
    with ExitStack() as es:
        if cfg.get("skip"):
            es.enter_context(skip_layers(moe, cfg["skip"]))
        keep = cfg.get("keep")
        if keep is None:
            es.enter_context(moe.full())
        else:
            sel = cfg.get("selector", "router")
            impl = cfg.get("impl", "gather" if sel == "router" else "mask")
            es.enter_context(moe.using(mode="fast", selector=sel, impl=impl, scope=cfg.get("scope", "token")))
            old = [b.keep for b in moe.blocks]
            ks = keep if isinstance(keep, (list, tuple)) else [keep] * len(moe.blocks)
            for b, k in zip(moe.blocks, ks):
                b.keep = int(k)
            es.callback(lambda: [setattr(b, "keep", k) for b, k in zip(moe.blocks, old)])
        yield


def config_cost(moe: MoE, cfg: dict, active: float | None = None) -> float:
    """Fraction of a full pass's weights that one token reads under ``cfg``."""
    keep = cfg.get("keep")
    skip = set(cfg.get("skip") or [])
    p = moe.p_token
    for i in skip:
        p -= n_weights(moe.layers[i])
    if keep is not None:
        ks = keep if isinstance(keep, (list, tuple)) else [keep] * len(moe.blocks)
        for i, (b, k) in enumerate(zip(moe.blocks, ks)):
            if i not in skip:
                p -= b.ad.n_params() * (1 - k / b.G)
                if cfg.get("selector", "router") == "router":
                    p += b.router_w.numel()
        p += moe.p_addon
    return p / moe.p_token


def _split(batch):
    """A batch is either a LongTensor of ids or (ids, mask); mask marks the positions that count."""
    if torch.is_tensor(batch):
        return batch, None
    return batch


@torch.no_grad()
def evaluate(model, moe: MoE, batches, configs: list[dict], rows_per_pass: int = 4):
    """Whole-stream test: the entire sequence runs in fast mode (no exact prefix). Pessimistic for the chain."""
    dev = next(model.parameters()).device
    acc = {c["name"]: [0, 0.0, 0] for c in configs}
    for batch in batches:
        ids_all, mask_all = _split(batch)
        rpp = max(1, min(rows_per_pass, 1100 // ids_all.shape[1]))  # bound the logits held in memory
        for r0 in range(0, ids_all.shape[0], rpp):
            ids = ids_all[r0 : r0 + rpp].to(dev)
            mask = None if mask_all is None else mask_all[r0 : r0 + rpp].to(dev)
            pick = (lambda t: t.reshape(-1, t.shape[-1])) if mask is None else (lambda t: t[mask])
            with moe.full():
                ref = pick(model(input_ids=ids).logits).float()
            ref_lp, ref_top = F.log_softmax(ref, -1), ref.argmax(-1)
            del ref
            for c in configs:
                with applied(moe, c):
                    lg = pick(model(input_ids=ids).logits).float()
                a = acc[c["name"]]
                a[0] += int((lg.argmax(-1) == ref_top).sum())
                a[1] += float(F.kl_div(F.log_softmax(lg, -1), ref_lp, log_target=True, reduction="sum"))
                a[2] += ref_top.numel()
                del lg
            del ref_lp
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return [
        dict(name=c["name"], agree=acc[c["name"]][0] / acc[c["name"]][2], kl=acc[c["name"]][1] / acc[c["name"]][2], cost=config_cost(moe, c))
        for c in configs
    ]


@torch.no_grad()
def chunked_batches(model, moe: MoE, batches, configs: list[dict], chunk: int = 16, min_prefix: int = 64, max_tokens: int | None = None, log=None):
    """Chain-shaped test on parallel streams: fast mode only ever runs on ``chunk`` unverified tokens per stream,
    on top of an exact (full-mode) prefix.  All configs are measured on the same chunks against one full pass.

    ``batches``: (ids, mask) with equal-length rows; the exact prefix is everything up to the first column that
    counts in every row (at least ``min_prefix``), chunks run until the first row ends.
    A config may carry ``split=n`` to feed its chunk in pieces of n tokens (full mode, different pass shape:
    the numerical noise floor).  Returns {name: dict(agree, run, whole, kl, by_pos, union, tokens)}.
    """
    acc = {c["name"]: dict(by_pos=torch.zeros(chunk), runs=0.0, whole=0, kl=0.0, union=0.0, passes=0, rows=0) for c in configs}
    hist = any(str(c.get("selector", "")).endswith("history") for c in configs)  # routing from the tokens verified last
    done = 0
    for bi, batch in enumerate(batches):
        ids, mask = _split(batch)
        if mask is None:
            mask = torch.ones_like(ids, dtype=torch.bool)
        first = int(mask.long().argmax(1).max())  # first column counted in every row
        last = int((mask.long().cumsum(1).argmax(1) + 1).min())  # first row to end
        P = max(first, min_prefix)
        n_chunks = (last - P) // chunk
        if n_chunks <= 0:
            continue
        st = Stream(model)
        with moe.using(mode="full", track=hist):
            st.feed(ids[:, :P], last_only=True)
        st.trim()
        if hist:
            moe.commit_history()  # history = the last tokens of the exact prefix
        for ci in range(n_chunks):
            seg = ids[:, P + ci * chunk : P + (ci + 1) * chunk]
            snap = st.snapshot()
            with moe.using(mode="full", track=hist):
                ref = st.feed(seg).float()
            after = st.snapshot()
            ref_top, ref_lp = ref.argmax(-1), F.log_softmax(ref, -1)
            del ref
            for c in configs:
                st.restore(snap)
                a = acc[c["name"]]
                with applied(moe, c):
                    step = c.get("split") or chunk
                    lg = torch.cat([st.feed(seg[:, j : j + step]) for j in range(0, chunk, step)], 1).float()
                    if c.get("keep") is not None:
                        a["union"] += moe.last_pass()[2]
                        a["passes"] += 1
                m = lg.argmax(-1) == ref_top  # (B, chunk)
                a["by_pos"] += m.float().sum(0).cpu()
                a["runs"] += float(m.long().cumprod(1).sum())
                a["whole"] += int(m.all(1).sum())
                a["kl"] += float(F.kl_div(F.log_softmax(lg, -1), ref_lp, log_target=True, reduction="sum"))
                a["rows"] += m.shape[0]
                del lg
            st.restore(after)  # continue from the exact (full-mode) state
            st.trim()
            if hist:
                moe.commit_history()  # the chunk just verified becomes the history for the next one
            del ref_lp
            done += seg.numel()
        del st
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # keep the allocator's cache from growing into shared GPU memory
        if log:
            log(f"  batch {bi + 1}/{len(batches)}: {done} tokens")
        if max_tokens and done >= max_tokens:
            break
    out = {}
    for c in configs:
        a = acc[c["name"]]
        n = max(a["rows"], 1)
        out[c["name"]] = dict(
            agree=float(a["by_pos"].sum()) / (n * chunk), run=a["runs"] / n, whole=a["whole"] / n, kl=a["kl"] / (n * chunk),
            by_pos=(a["by_pos"] / n).tolist(), union=a["union"] / a["passes"] if a["passes"] else 1.0, tokens=n * chunk,
        )
    return out


@torch.no_grad()
def chunked(model, moe: MoE, ids: torch.Tensor, cfg: dict, chunk: int = 16, prompt: int = 64, window: int = 768, max_tokens: int = 4096):
    """Chain-shaped test: fast mode only runs on ``chunk`` unverified tokens on top of an exact (full-mode) prefix.

    The text is cut into independent windows of ``window`` tokens (keep it below the
    model's context limit).  Returns agreement by position inside the chunk, the mean
    number of leading agreements, and the share of feed-forward groups a fast pass touches.
    """
    by_pos = torch.zeros(chunk)
    runs, unions, n = [], [], 0
    for w0 in range(0, min(ids.numel(), max_tokens) - window + 1, window):
        win = ids[w0 : w0 + window]
        st = Stream(model)
        with moe.full():
            st.feed(win[:prompt])
        st.trim()
        pos = prompt
        while pos + chunk <= win.numel():
            seg = win[pos : pos + chunk]
            snap = st.snapshot()
            with applied(moe, cfg):
                fast = st.feed(seg).argmax(-1)
                if cfg.get("keep") is not None:
                    unions.append(moe.last_pass()[2])
            st.restore(snap)
            with moe.full():
                full = st.feed(seg).argmax(-1)
            st.trim()
            m = (fast == full).cpu()
            by_pos += m.float()
            miss = (~m).nonzero()
            runs.append(int(miss[0]) if len(miss) else chunk)
            n += 1
            pos += chunk
    return dict(
        agree=float(by_pos.sum() / max(n * chunk, 1)),
        by_pos=(by_pos / max(n, 1)).tolist(),
        mean_run=sum(runs) / max(n, 1),
        union=sum(unions) / len(unions) if unions else 1.0,
        chunks=n,
    )


def layer_sensitivity(model, moe: MoE, batches, levels=None, selector: str = "router"):
    """KL from the full model when one layer alone runs in fast mode, per layer and keep level."""
    G, L = moe.G, len(moe.blocks)
    levels = sorted(set(levels or [max(1, G // 8), G // 4, G // 2, G]))
    cfgs = []
    for li in range(L):
        for k in levels[:-1]:
            ks = [G] * L
            ks[li] = k
            cfgs.append(dict(name=f"{li}:{k}", keep=ks, selector=selector))
    res = {r["name"]: r["kl"] for r in evaluate(model, moe, batches, cfgs)}
    kl = torch.zeros(L, len(levels))
    for li in range(L):
        for j, k in enumerate(levels[:-1]):
            kl[li, j] = res[f"{li}:{k}"]
    return levels, kl


def allocate_budget(model, moe: MoE, batches, total_keep: float, table=None, selector: str = "router"):
    """Spend the group budget where it matters: per-layer keep counts minimising summed KL (greedy).

    Starts every layer at the lowest level and repeatedly upgrades the layer whose
    KL drops most per group added, until ``total_keep`` of all groups are in use.
    """
    levels, kl = table if table is not None else layer_sensitivity(model, moe, batches, selector=selector)
    L = len(moe.blocks)
    cur = [0] * L
    budget = total_keep * moe.G * L - levels[0] * L
    while True:
        best, gain = None, 0.0
        for li in range(L):
            if cur[li] + 1 < len(levels):
                step = levels[cur[li] + 1] - levels[cur[li]]
                g = float(kl[li, cur[li]] - kl[li, cur[li] + 1]) / step
                if step <= budget and g > gain:
                    best, gain = li, g
        if best is None:
            break
        budget -= levels[cur[best] + 1] - levels[cur[best]]
        cur[best] += 1
    return [levels[c] for c in cur]


@torch.no_grad()
def tap_fidelity(st: Stream, moe: MoE, drafter, tokens, anchor: int, cfg: dict, base: int | None = None):
    """One position of the tap-fidelity probe (context-refresh bridge): what does the drafter draft when its
    context for ``tokens`` comes from a context-only pass under ``cfg`` instead of the exact model?

    ``st`` holds the exact context right before ``tokens`` (at absolute position ``base``, default ``st.n``) and
    the drafter holds the same context, all of it verified.  ``tokens`` run as ONE context-only pass
    (``Stream.feed_context``: the tapped depth only, no output head) inside ``applied(moe, cfg)``; the tap states
    go to the drafter as provisional context and the drafter drafts from ``anchor``, the token after ``tokens``.
    Stream and drafter are put back before returning, so the next variant starts from the same exact state.

    Returns dict(draft, conf, touched, cost, seconds, draft_seconds): ``touched`` is the share of experts the
    pass read (1.0 without ``keep``), ``cost`` its cost-model share of a full pass, ``seconds`` the time of the
    context-only pass and ``draft_seconds`` that of the drafter pass (which also takes in the new context).
    """
    import time

    cuda = st.device.type == "cuda"

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    tokens = torch.as_tensor(tokens).view(-1)
    base = st.n if base is None else base
    depth = st.context_depth()
    snap, hidden = st.snapshot(), st.last_hidden
    try:
        t0 = clock()
        with applied(moe, cfg):
            feats = st.feed_context(tokens)
        t1 = clock()
        touched = float(moe.last_pass(depth)[2]) if cfg.get("keep") is not None else 1.0
        drafter.sync(tokens.tolist(), feats, base, False)
        draft = drafter.draft(int(anchor))[0].cpu()
        t2 = clock()
        conf = getattr(drafter, "last_conf", None)
    finally:
        st.restore(snap)  # the cache holds exact entries only again
        st.last_hidden = hidden
        drafter.drop_provisional()
    return dict(draft=draft, conf=None if conf is None else conf.clone(), touched=touched,
                cost=moe.cost_context(touched, depth), seconds=t1 - t0, draft_seconds=t2 - t1)
