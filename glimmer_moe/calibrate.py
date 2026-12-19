"""Build the experts: group neurons that fire together, then train the routers.

Everything here only needs forward passes of the frozen model.  Statistics are
streamed, so memory does not grow with the amount of calibration text.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .mlp import MoE


def _input_device(model):
    return model.get_input_embeddings().weight.device


def _release():
    """Give cached GPU blocks back, so the allocator's cache cannot grow into (slow) shared GPU memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _split(batch, dev):
    """A batch is a LongTensor of ids, or (ids, mask) where mask marks the positions that count."""
    if torch.is_tensor(batch):
        return batch.to(dev), None, batch.numel()
    ids, mask = batch
    return ids.to(dev), mask.reshape(-1).to(dev), int(mask.sum())


# --------------------------------------------------------------------------- #
# 0. Mean activations (what a skipped neuron is replaced with)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_means(model, moe: MoE, batches):
    dev = _input_device(model)
    tot = [torch.zeros(b.H, device=b.ad.device, dtype=torch.float64) for b in moe.blocks]
    n = 0

    def rec(layer, xf, h, sel):
        tot[layer.index].add_(h.double().sum(0))

    for batch in batches:
        ids, mask, cnt = _split(batch, dev)
        with moe.using(mode="full", recorder=rec, rec_mask=mask):
            model(input_ids=ids)
        n += cnt
        _release()
    for b, t in zip(moe.blocks, tot):
        mu = (t / max(n, 1)).float()
        b.set_means(mu[b.perm.argsort()] if b.layout == "grouped" else mu)


# --------------------------------------------------------------------------- #
# 1. Co-activation statistics
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_coactivation(model, moe: MoE, batches, proj_dim: int = 256, top_frac: float = 0.25, seed: int = 0):
    """For each layer, a random projection of every neuron's firing pattern over the calibration tokens.

    A neuron "fires" on a token when its contribution |h_i - mean_i|*||w_out_i|| is in
    the top ``top_frac`` for that token (run ``collect_means`` first).  Row i of the returned matrix is neuron i's
    firing pattern projected to ``proj_dim`` dimensions (inner products between
    rows approximate co-firing counts).
    """
    dev = _input_device(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    feats = [torch.zeros(b.H, proj_dim, device=b.ad.device) for b in moe.blocks]
    rate = [torch.zeros(b.H, device=b.ad.device) for b in moe.blocks]
    seen = [0]

    def rec(layer, xf, h, sel):
        c = (h - layer.mu_h.to(h.dtype)).abs().float() * layer.out_norms
        k = max(1, int(top_frac * layer.H))
        thr = c.topk(k, dim=-1).values[:, -1:]
        fire = (c >= thr).float()
        R = (torch.randn(fire.shape[0], proj_dim, generator=gen) / math.sqrt(proj_dim)).to(fire.device)
        feats[layer.index].add_(fire.T @ R)
        rate[layer.index].add_(fire.sum(0))

    for batch in batches:
        ids, mask, cnt = _split(batch, dev)
        with moe.using(mode="full", recorder=rec, rec_mask=mask):
            model(input_ids=ids)
        seen[0] += cnt
        _release()
    return feats, [r / max(seen[0], 1) for r in rate]


# --------------------------------------------------------------------------- #
# 2. Balanced clustering of neurons into equal-sized groups
# --------------------------------------------------------------------------- #
def _balanced_assign(sim: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Give every neuron its most similar group that still has room (vectorised rounds of proposals)."""
    H, G = sim.shape
    pref = np.argsort(-sim, axis=1)
    ptr = np.zeros(H, dtype=np.int64)
    assign = -np.ones(H, dtype=np.int64)
    room = caps.copy()
    un = np.arange(H)
    while un.size:
        g = pref[un, ptr[un]]
        order = np.lexsort((-sim[un, g], g))  # by group, best fit first
        gs, us = g[order], un[order]
        start = np.searchsorted(gs, np.arange(G), side="left")
        ok = (np.arange(gs.size) - start[gs]) < room[gs]
        assign[us[ok]] = gs[ok]
        np.subtract.at(room, gs[ok], 1)
        un = us[~ok]
        ptr[un] += 1
    return assign


def group_neurons(feat: torch.Tensor, n_groups: int, iters: int = 12, seed: int = 0):
    """Balanced spherical k-means over neuron firing patterns -> (perm, sizes)."""
    H = feat.shape[0]
    X = F.normalize(feat.float().cpu(), dim=-1)
    base, extra = divmod(H, n_groups)
    caps = np.array([base + (1 if g < extra else 0) for g in range(n_groups)])
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(H, generator=g)[:n_groups]].clone()
    assign = None
    for _ in range(iters):
        new = _balanced_assign((X @ C.T).numpy(), caps)
        if assign is not None and (new == assign).all():
            break
        assign = new
        a = torch.from_numpy(assign)
        C = F.normalize(torch.zeros(n_groups, X.shape[1]).index_add_(0, a, X), dim=-1)
    a = torch.from_numpy(assign)
    perm = torch.argsort(a, stable=True)
    return perm, caps.tolist()


def regroup(moe: MoE, feats, n_groups: int, layout: str = "original", iters: int = 12, log=None):
    for b, f in zip(moe.blocks, feats):
        perm, sizes = group_neurons(f, n_groups, iters=iters, seed=b.index)
        b.set_groups(perm, sizes, layout=layout)
        if log:
            log(f"  layer {b.index}: {n_groups} groups of ~{sizes[0]} neurons")
    moe._count_params()


# --------------------------------------------------------------------------- #
# 3. Routers
# --------------------------------------------------------------------------- #
def train_routers(
    model,
    moe: MoE,
    make_batches,
    epochs: int = 3,
    lr: float = 2e-3,
    steps_per_pass: int = 8,
    on_policy_keep: int | None = None,
    on_policy_from: int = 2,
    log=None,
):
    """Train each layer's router to predict how much of the block's output each group carries.

    Target for a token: each group's share of the output energy.  Loss: cross-entropy
    between softmax(router scores) and that share, so top-k of the scores tracks the
    top-k groups by energy.  From epoch ``on_policy_from`` on, the forward pass runs
    in fast mode so routers also see the slightly-off inputs they will meet in use.

    ``lr`` is per 1024 input dimensions: an Adam step moves every score by about lr * sum|x|, which grows with
    the layer width, so wider layers get a proportionally smaller rate (2e-3 at width 1024 is 3e-4 at 6656).
    The log shows the loss next to its floor (the entropy of the targets) and how much of the oracle's
    choice of half the groups the router recovers.
    """
    dev = _input_device(model)
    W = [b.router_w.clone().float().requires_grad_() for b in moe.blocks]
    B = [b.router_b.clone().float().requires_grad_() for b in moe.blocks]
    lrs = [lr * min(1.0, 1024 / b.ad.d_in) for b in moe.blocks]
    opts = [torch.optim.Adam([w, bb], lr=l) for w, bb, l in zip(W, B, lrs)]
    stats = {"loss": 0.0, "n": 0, "floor": 0.0, "overlap": 0.0}

    def rec(layer, xf, h, sel):
        i = layer.index
        e = layer.group_energy(h)
        tgt = e / e.sum(-1, keepdim=True).clamp_min(1e-30)
        x = xf.detach().float()
        n = x.shape[0]
        order = torch.randperm(n, device=x.device)
        with torch.enable_grad():
            for part in order.chunk(steps_per_pass):
                s = F.linear(x[part], W[i], B[i])
                loss = -(tgt[part] * F.log_softmax(s, dim=-1)).sum(-1).mean()
                opts[i].zero_grad(set_to_none=True)
                loss.backward()
                opts[i].step()
        layer.router_w, layer.router_b = W[i].detach(), B[i].detach()
        stats["loss"] += float(loss.detach())
        stats["n"] += 1
        t = tgt[part]
        stats["floor"] += float(-(t * t.clamp_min(1e-30).log()).sum(-1).mean())
        k = max(1, layer.G // 2)
        hit = torch.zeros_like(t, dtype=torch.bool).scatter_(1, s.detach().topk(k, -1).indices, True)
        stats["overlap"] += float(hit.gather(1, t.topk(k, -1).indices).float().mean())

    total = None
    step = 0
    for ep in range(epochs):
        on_policy = on_policy_keep is not None and ep + 1 >= on_policy_from
        batches = list(make_batches(ep))
        total = total or len(batches) * epochs
        stats.update(loss=0.0, n=0, floor=0.0, overlap=0.0)
        for batch in batches:
            for o, l in zip(opts, lrs):  # cosine decay
                o.param_groups[0]["lr"] = l * 0.5 * (1 + math.cos(math.pi * step / total))
            step += 1
            ids, mask, _ = _split(batch, dev)
            kw = dict(mode="fast", keep=on_policy_keep, selector="router", impl="mask") if on_policy else dict(mode="full")
            with torch.no_grad(), moe.using(recorder=rec, rec_mask=mask, **kw):
                model(input_ids=ids)
            _release()
        if log:
            n = max(stats["n"], 1)
            log(f"  router epoch {ep + 1}/{epochs}{' (on-policy)' if on_policy else ''}: loss {stats['loss'] / n:.4f} "
                f"(floor {stats['floor'] / n:.4f}, uniform {math.log(moe.G):.4f}); recovers {stats['overlap'] / n:.1%} of the oracle's top half")
    for b, w, bb in zip(moe.blocks, W, B):
        b.router_w, b.router_b = w.detach(), bb.detach()
    moe._count_params()


# --------------------------------------------------------------------------- #
# Data helper
# --------------------------------------------------------------------------- #
def token_batches(ids: torch.Tensor, seq_len: int, batch_size: int, max_tokens: int | None = None, offset: int = 0):
    """Slice a long 1-D token tensor into (batch, seq_len) pieces."""
    ids = ids[offset:]
    if max_tokens:
        ids = ids[:max_tokens]
    n = ids.numel() // seq_len
    ids = ids[: n * seq_len].view(n, seq_len)
    for i in range(0, n, batch_size):
        yield ids[i : i + batch_size]
