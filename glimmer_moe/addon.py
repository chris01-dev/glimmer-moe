"""A small trainable add-on that is active only in fast mode.

Each routed block gets ``r`` extra SwiGLU neurons of its own (a tiny always-on expert plus a bias).  Their
output is added to the block's fast-mode output; full mode never touches them, so the normal model stays
bit-identical.  They are trained end to end to make fast mode's next-token distribution match the full
model's, in the setting the chain uses: a short unverified chunk on top of an exact prefix.

The frozen 4-bit weights are re-dequantized in backward (see ``nvfp4._RecomputeLinear``), so no dense copy
of any layer is kept alive for autograd.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mlp import MoE
from .probe import _split, applied
from .stream import Stream


class FastAddon(nn.Module):
    def __init__(self, d_in: int, d_out: int, r: int, device=None):
        super().__init__()
        self.a_gate = nn.Parameter(torch.randn(r, d_in, device=device) / math.sqrt(d_in))
        self.a_up = nn.Parameter(torch.randn(r, d_in, device=device) / math.sqrt(d_in))
        self.b = nn.Parameter(torch.zeros(d_out, r, device=device))  # zero: the add-on starts as a no-op
        self.c = nn.Parameter(torch.zeros(d_out, device=device))

    def forward(self, x):
        x = x.float()
        return F.linear(F.silu(F.linear(x, self.a_gate)) * F.linear(x, self.a_up), self.b, self.c)


def attach(moe: MoE, r: int):
    """Give every routed block an add-on of ``r`` neurons. Returns the add-ons (not registered on the model)."""
    mods = []
    for b in moe.blocks:
        m = FastAddon(b.ad.d_in, b.ad.d_out, r, device=b.ad.device)
        object.__setattr__(b, "addon", m)  # deliberately not a sub-module: the model's own parameters stay as they are
        mods.append(m)
    moe.p_addon = sum(p.numel() for m in mods for p in m.parameters())
    return mods


def detach(moe: MoE):
    for b in moe.blocks:
        object.__setattr__(b, "addon", None)
    moe.p_addon = 0


def save(moe: MoE, path: str, meta: dict | None = None):
    from safetensors.torch import save_file

    t = {}
    for i, b in enumerate(moe.blocks):
        for k, v in b.addon.state_dict().items():
            t[f"L{i}.{k}"] = v.detach().float().cpu().contiguous()
    save_file(t, path, metadata={"format": "glimmer-moe-addon-v1", **{k: str(v) for k, v in (meta or {}).items()}})


def load(moe: MoE, path: str):
    from safetensors.torch import load_file

    t = load_file(path)
    r = t["L0.b"].shape[1]
    mods = attach(moe, r)
    for i, m in enumerate(mods):
        m.load_state_dict({k: t[f"L{i}.{k}"].to(m.b.device) for k in ("a_gate", "a_up", "b", "c")})
    return mods


def train(model, moe: MoE, mods, batches, cfg: dict, chunk: int = 16, min_prefix: int = 64, lr: float = 1e-3, epochs: int = 1,
          max_steps: int | None = None, log=None, log_every: int = 25, stream_tokens: int = 2400):
    """Distil the full model into fast mode + add-on.

    For every 16-token chunk of every stream: fast mode (config ``cfg``, with gradients) runs the chunk on top of the
    exact prefix, the full model runs the same chunk, and the loss is KL(full || fast) over the chunk's next-token
    distributions.  Only the add-ons receive gradients.

    With gradients on, every layer keeps its keys and values for the whole context, so the memory of a step grows
    with streams x context length; batches longer than ``stream_tokens / rows`` are split into fewer streams.
    """
    params = [p for m in mods for p in m.parameters()]
    opt = torch.optim.Adam(params, lr=lr)
    plan = []  # (ids, exact prefix length, chunks) per batch
    for batch in batches:
        ids, mask = _split(batch)
        if mask is None:
            mask = torch.ones_like(ids, dtype=torch.bool)
        P = max(int(mask.long().argmax(1).max()), min_prefix)  # first column that counts in every row
        last = int((mask.long().cumsum(1).argmax(1) + 1).min())  # first row to end
        rows = max(1, min(ids.shape[0], stream_tokens // ids.shape[1]))
        if (last - P) // chunk > 0:
            plan += [(ids[r : r + rows], P, (last - P) // chunk) for r in range(0, ids.shape[0], rows)]
    steps_total = sum(n for _, _, n in plan) * epochs
    if max_steps:
        steps_total = min(steps_total, max_steps)
    step, hist = 0, []
    track = str(cfg.get("selector", "")).endswith("history")  # routing from the tokens verified last needs their activations
    run = dict(loss=0.0, agree=0.0, n=0)
    for ep in range(epochs):
        for ids, P, n_chunks in plan:
            if step >= steps_total:
                break
            st = Stream(model)
            with moe.using(mode="full", track=track):
                st.feed(ids[:, :P], last_only=True)
            st.trim()
            if track:
                moe.commit_history()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for ci in range(n_chunks):
                if step >= steps_total:
                    break
                seg = ids[:, P + ci * chunk : P + (ci + 1) * chunk]
                snap = st.snapshot()
                for g in opt.param_groups:  # cosine decay with a short warm-up
                    g["lr"] = lr * min(1.0, (step + 1) / 20) * 0.5 * (1 + math.cos(math.pi * step / steps_total))
                with torch.enable_grad(), applied(moe, cfg):
                    lg = st.feed_grad(seg).float()
                st.restore(snap)
                with moe.using(mode="full", track=track):
                    ref = st.feed(seg).float()
                st.trim()
                if track:
                    moe.commit_history()
                with torch.enable_grad():
                    loss = F.kl_div(F.log_softmax(lg, -1), F.log_softmax(ref, -1), log_target=True, reduction="sum") / seg.numel()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                run["loss"] += float(loss.detach())
                run["agree"] += float((lg.argmax(-1) == ref.argmax(-1)).float().mean())
                run["n"] += 1
                step += 1
                del lg, ref, loss
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()  # pass sizes vary from step to step; do not let the allocator's cache pile up
                if step % log_every == 0 or step == steps_total:
                    hist.append(dict(step=step, kl=run["loss"] / run["n"], agree=run["agree"] / run["n"]))
                    if log:
                        mem = f", peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if torch.cuda.is_available() else ""
                        log(f"  step {step}/{steps_total}: KL {hist[-1]['kl']:.4f}, agreement while training {hist[-1]['agree']:.3f}{mem}")
                    run = dict(loss=0.0, agree=0.0, n=0)
            del st
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return hist
