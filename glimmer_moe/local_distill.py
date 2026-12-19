"""Train the fast-mode add-on layer by layer, from ordinary forward passes only.

``addon.train`` matches fast mode's next-token distribution to the full model's.  That needs a backward pass
through every layer: about a second per step of a few dozen tokens, and memory that grows with the context.
Here every block's add-on gets a target of its own instead: what that block loses when fast mode skips experts,

    target = full output - fast output = W_out @ ((h - mean) * skipped)

so one forward pass over a big batch trains all layers at the same time and nothing is backpropagated through
the model.  A layer's loss is the mean squared error between its add-on's output and that target, divided by
the mean squared size of the block's full output.  That makes layers comparable: 0.1 means the error left
after the add-on is a tenth of the block's output energy.

Two phases:

* off-policy: the model runs in full mode, so every block sees exact inputs.  The experts fast mode would
  pick are worked out on the side from the routers, one choice per pass of ``window`` tokens.
* on-policy: the model itself runs in fast mode with the add-ons on, so blocks see the slightly-off inputs
  of real use.  Whole rows run in fast mode here, which is harsher than the chain (a short unverified chunk
  on top of an exact prefix).

The result can be used as it is, or as a starting point for the end-to-end trainer
(``scripts/train_addon.py --init``).
"""
from __future__ import annotations

import inspect
import math
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .calibrate import _input_device, _release
from .mlp import MoE
from .probe import _split, applied

HID0 = 0.5965  # typical size of one add-on neuron's activation, silu(g) * u, for a fresh add-on on inputs of size 1


def body(model):
    """The model without its output head (the head is not needed here and is 5% of a pass on Glimmer)."""
    return model.model if hasattr(model, "model") else model


def choose(layer, xf, h, window: int):
    """(N, G) bool: the experts fast mode would run for these tokens, with the layer's current keep, selector and scope.

    With scope "pass" every ``window`` consecutive tokens share one choice, exactly as ``RoutedMLP`` does with its
    ``window`` switch; N must then be a multiple of ``window`` (rows flattened one after the other).
    """
    N, G, k = xf.shape[0], layer.G, min(layer.keep, layer.G)
    if layer.selector == "router":
        s = F.linear(xf.to(layer.router_w.dtype), layer.router_w, layer.router_b)
    elif layer.selector == "oracle":
        s = layer.group_energy(h)
    else:
        raise ValueError(f"local training cannot follow selector {layer.selector!r}")
    if layer.scope == "pass":
        s = s.view(N // window, window, G).mean(1, keepdim=True).expand(N // window, window, G).reshape(N, G)
    top = s.topk(k, dim=-1).indices
    return torch.zeros(N, G, dtype=torch.bool, device=xf.device).scatter_(1, top, True)


def skip_target(layer, h, sel):
    """(what the block loses by skipping, the block's full output), both (n, d_out) float32.

    h: (n, H) activations of every neuron, sel: (n, G) experts that run.  Both come out of one product, so the
    output weights are unpacked once.
    """
    n = h.shape[0]
    lost = (h - layer.mu_h.to(h.dtype)).masked_fill_(sel[:, layer.gid], 0)  # skipped neurons: activation minus its mean
    both = layer.ad.out(torch.cat([lost, h]), bias=False).float()
    full = both[n:]
    b = layer.ad.out_bias()
    return both[:n], full if b is None else full + b.float()


def pieces(batches, window: int, rows_per_pass: int, whole_windows: bool = True):
    """Cut batches into passes: at most ``rows_per_pass`` rows, row length a multiple of ``window``.

    Returns [(ids, counted)].  ``counted`` is the batch's mask; with ``whole_windows`` a position only counts when
    every position of its window counts.  A fast pass in the chain holds nothing but generated tokens, so a window
    that also covers BOS, a prompt template or padding would be trained for a choice of experts that never happens.
    """
    out = []
    for batch in batches:
        ids, mask = _split(batch)
        mask = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.bool()
        B, T = ids.shape[0], ids.shape[1] // window * window
        if T == 0:
            continue
        ids, mask = ids[:, :T], mask[:, :T]
        if whole_windows:
            mask = mask.view(B, T // window, window).all(-1, keepdim=True).expand(B, T // window, window).reshape(B, T)
        for r in range(0, B, rows_per_pass):
            if bool(mask[r : r + rows_per_pass].any()):
                out.append((ids[r : r + rows_per_pass], mask[r : r + rows_per_pass]))
    return out


@contextmanager
def _idle_addons_off(moe: MoE):
    """Take the add-ons off the layers that run every expert, for one on-policy pass.

    Fast mode runs the stock block there and never calls the add-on.  With a recorder set the block takes its
    general path, which would add it (it is not zero when the add-on was trained for a smaller budget), and the
    layers after it would then see inputs that real fast mode never produces.
    """
    held = [(b, b.addon) for b in moe.blocks if b.addon is not None and min(b.keep, b.G) >= b.G]
    for b, _ in held:
        object.__setattr__(b, "addon", None)  # as addon.attach does: never a sub-module
    try:
        yield
    finally:
        for b, m in held:
            object.__setattr__(b, "addon", m)


def _forward(model, moe: MoE, ids, counted, cfg: dict, window: int, on_policy: bool, visit):
    """One forward pass without the head.  Calls ``visit(layer, x, target, size)`` for every block that skips
    something: x (n, d_in) block inputs at the counted positions, target (n, d_out), size = mean squared norm of the
    block's full output there."""
    dev = _input_device(model)
    net = body(model)
    kw = {"use_cache": False} if "use_cache" in inspect.signature(net.forward).parameters else {}
    idx = counted.reshape(-1).nonzero().flatten().to(dev)

    def rec(layer, xf, h, sel):
        if min(layer.keep, layer.G) >= layer.G:
            return  # nothing is skipped here: fast mode runs the stock block and never calls this layer's add-on
        if sel is None:  # full mode: work out what fast mode would have picked
            sel = choose(layer, xf, h, window)
        j = idx.to(xf.device)
        target, full = skip_target(layer, h[j], sel[j])
        visit(layer, xf[j].float(), target, full.pow(2).sum(-1).mean().clamp_min(1e-20))

    # applied() sets keep / selector / scope for fast mode; off-policy then switches the blocks back to full mode
    sw = dict(impl="mask", window=window) if on_policy else dict(mode="full")
    with torch.no_grad(), applied(moe, cfg), moe.using(recorder=rec, rec_mask=None, **sw):
        if on_policy:  # entered after applied() has set every layer's budget
            with _idle_addons_off(moe):
                net(input_ids=ids.to(dev), **kw)
        else:
            net(input_ids=ids.to(dev), **kw)
    _release()


def _check(moe: MoE, mods, cfg: dict):
    if cfg.get("keep") is None:
        raise ValueError("cfg needs 'keep' (a fast-mode config as used by probe.applied)")
    if cfg.get("skip"):
        raise ValueError("layer skipping cannot be combined with local training")
    if len(mods) != len(moe.blocks) or any(b.addon is not m for b, m in zip(moe.blocks, mods)):
        raise ValueError("mods must be the add-ons attached to this model (addon.attach or addon.load)")


def train_local(model, moe: MoE, mods, batches, cfg: dict, window: int = 16, lr: float = 1e-3, epochs: int = 1,
                steps_per_pass: int = 4, on_policy_from: int | None = None, rows_per_pass: int = 4, log=None,
                log_every: int = 20, whole_windows: bool = True):
    """Train every layer's add-on on its own skip error.  Returns the training curve, one dict per ``log_every`` passes.

    ``cfg``: the fast mode to train for, e.g. ``dict(keep=[per-layer group counts], scope="pass")``.
    Epochs are numbered from 1; from epoch ``on_policy_from`` on the forward pass runs in fast mode (None = never).
    Each forward pass (``rows_per_pass`` rows) is followed by ``steps_per_pass`` Adam steps per layer on random
    parts of its counted positions.  One optimizer per layer, a short warm-up, then cosine decay over the run.

    ``lr`` is for a layer 1024 wide with inputs and outputs of size 1, as in ``train_routers``: an Adam step moves a
    pre-activation by about lr * sum|x|, so the input side's rate shrinks with the layer width, and the output
    side's rate is multiplied by the typical size of one coordinate of the block's output and divided by the
    typical size of the add-on's own neurons (both measured on the layer's first pass).  An output step moves the
    add-on's output by about rate * sum|neurons|, and the neurons grow with the square of the block inputs, so
    without this a model whose block inputs are 6 times larger overshoots (loss twice the no-add-on value early
    on, measured on a tiny model) and one with small inputs learns slowly.

    Curve entries: ``loss`` = normalised loss measured on each pass *before* that pass's updates (in the first
    epoch that is text the add-on has not seen yet), ``base`` = the same with no add-on at all, both averaged
    over layers; ``by_layer`` / ``base_by_layer`` hold the per-layer values (None for layers that skip nothing).
    """
    _check(moe, mods, cfg)
    L = len(mods)
    plan = pieces(batches, window, rows_per_pass, whole_windows and cfg.get("scope", "token") == "pass")
    total = len(plan) * epochs
    warm = min(20, max(1, total // 20))
    opts, rates = [], []
    for b, m in zip(moe.blocks, mods):
        # eps far below any gradient here: the loss is a ratio, so its gradients shrink with the layer width and the output size
        opts.append(torch.optim.Adam([dict(params=[m.a_gate, m.a_up]), dict(params=[m.b]), dict(params=[m.c])], lr=lr, eps=1e-12))
        rates.append((lr * min(1.0, 1024 / b.ad.d_in), lr * min(1.0, 1024 / m.b.shape[1])))
    coord = [None] * L  # typical size of one output coordinate of each block
    gain = [1.0] * L  # HID0 / typical size of one of the add-on's neurons: 1 for a fresh add-on on inputs of size 1
    acc = dict(loss=[0.0] * L, base=[0.0] * L, n=[0] * L)
    run = dict(f=1.0, step=0, seen=0, t0=time.time())
    hist = []

    def visit(layer, x, target, size):
        i = layer.index
        mod, opt = mods[i], opts[i]
        if coord[i] is None:
            coord[i] = float((size / target.shape[1]).sqrt())
            hid = float((F.silu(F.linear(x, mod.a_gate)) * F.linear(x, mod.a_up)).pow(2).mean().sqrt())
            gain[i] = HID0 / max(hid, 1e-12)
        opt.param_groups[0]["lr"] = rates[i][0] * run["f"]
        opt.param_groups[1]["lr"] = rates[i][1] * coord[i] * gain[i] * run["f"]  # output weights
        opt.param_groups[2]["lr"] = rates[i][1] * coord[i] * run["f"]  # output bias
        acc["base"][i] += float(target.pow(2).sum(-1).mean() / size)
        acc["loss"][i] += float((mod(x) - target).pow(2).sum(-1).mean() / size)  # before this pass's updates
        acc["n"][i] += 1
        with torch.enable_grad():  # the model's forward pass runs without gradients
            for part in torch.randperm(x.shape[0], device=x.device).chunk(steps_per_pass):
                loss = (mod(x[part]) - target[part]).pow(2).sum(-1).mean() / size
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

    def flush(ep, on_policy):
        done = [i for i in range(L) if acc["n"][i]]
        if not done:
            return
        by = [acc["loss"][i] / acc["n"][i] if acc["n"][i] else None for i in range(L)]
        base = [acc["base"][i] / acc["n"][i] if acc["n"][i] else None for i in range(L)]
        loss, b0 = sum(by[i] for i in done) / len(done), sum(base[i] for i in done) / len(done)
        worst = max(done, key=lambda i: by[i])
        hist.append(dict(passes=run["step"], epoch=ep + 1, on_policy=on_policy, loss=loss, base=b0, by_layer=by, base_by_layer=base,
                         tokens=run["seen"], seconds=time.time() - run["t0"]))
        if log:
            mem = f", peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if torch.cuda.is_available() else ""
            bad = sum(1 for i in done if not by[i] <= base[i])  # also counts a loss that is not a number
            log(f"  pass {run['step']}/{total} (epoch {ep + 1}{', on-policy' if on_policy else ''}): loss {loss:.4f}, no add-on {b0:.4f} "
                f"({1 - loss / max(b0, 1e-20):.0%} of the skip error removed); worst layer {worst}: {by[worst]:.4f}; "
                f"{run['seen']:,} tokens, {time.time() - run['t0']:.0f}s{mem}"
                + (f"; {bad} of {len(done)} layers are WORSE than no add-on (if that lasts, lower --lr)" if bad else ""))
        for k in acc:
            acc[k] = [0] * L

    for ep in range(epochs):
        on_policy = on_policy_from is not None and ep + 1 >= on_policy_from
        for n, (ids, counted) in enumerate(plan):
            s = run["step"]
            run["f"] = min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / total))
            _forward(model, moe, ids, counted, cfg, window, on_policy, visit)
            run["step"] += 1
            run["seen"] += int(counted.sum())
            if run["step"] % log_every == 0 or n == len(plan) - 1:
                flush(ep, on_policy)
    return hist


@torch.no_grad()
def local_error(model, moe: MoE, batches, cfg: dict, window: int = 16, on_policy: bool = False, rows_per_pass: int = 4,
                whole_windows: bool = True):
    """The normalised loss of ``train_local`` on ``batches`` without training, with whatever add-on is attached.

    Returns dict(loss, base, by_layer, base_by_layer, tokens): ``loss`` with the add-on, ``base`` without it, both
    averaged over the layers that skip something.  Layers without an add-on count as "no add-on".
    """
    if cfg.get("keep") is None:
        raise ValueError("cfg needs 'keep' (a fast-mode config as used by probe.applied)")
    L = len(moe.blocks)
    acc = dict(loss=[0.0] * L, base=[0.0] * L, n=[0] * L)

    def visit(layer, x, target, size):
        i = layer.index
        pred = layer.addon(x) if layer.addon is not None else torch.zeros_like(target)
        acc["base"][i] += float(target.pow(2).sum(-1).mean() / size)
        acc["loss"][i] += float((pred - target).pow(2).sum(-1).mean() / size)
        acc["n"][i] += 1

    plan = pieces(batches, window, rows_per_pass, whole_windows and cfg.get("scope", "token") == "pass")
    for ids, counted in plan:
        _forward(model, moe, ids, counted, cfg, window, on_policy, visit)
    done = [i for i in range(L) if acc["n"][i]]
    by = [acc["loss"][i] / acc["n"][i] if acc["n"][i] else None for i in range(L)]
    base = [acc["base"][i] / acc["n"][i] if acc["n"][i] else None for i in range(L)]
    return dict(loss=sum(by[i] for i in done) / max(len(done), 1), base=sum(base[i] for i in done) / max(len(done), 1),
                by_layer=by, base_by_layer=base, tokens=sum(int(c.sum()) for _, c in plan))
