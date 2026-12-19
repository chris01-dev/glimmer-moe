"""Feed-forward blocks regrouped into routed "experts", without changing the function.

A feed-forward block computes ``out = W_out @ act(W_in @ x)``, a sum over hidden
neurons.  Any partition of the neurons into groups is therefore exact when all
groups run.  ``RoutedMLP`` wraps a stock block and adds a second way to run it:

* ``mode="full"``  - calls the untouched stock module (bit-identical to stock
  when ``layout="original"``).
* ``mode="fast"``  - a tiny linear router scores the groups for each token and
  only the top ``keep`` groups are computed.

Supported block shapes: SwiGLU (``gate_proj/up_proj/down_proj``: Llama, Qwen,
Muse Glimmer text layers) and GPT-2 (``c_fc/c_proj``).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nvfp4 import PackedLinear, n_weights


# --------------------------------------------------------------------------- #
# Adapters: one uniform view over the two block shapes
# --------------------------------------------------------------------------- #
class _SwiGLU:
    kind = "swiglu"

    def __init__(self, m: nn.Module):
        self.m = m
        self.H = m.gate_proj.out_features
        self.d_in = m.gate_proj.in_features
        self.d_out = m.down_proj.out_features

    @staticmethod
    def matches(m: nn.Module) -> bool:
        return all(isinstance(getattr(m, n, None), nn.Linear) for n in ("gate_proj", "up_proj", "down_proj")) and hasattr(
            m, "act_fn"
        )

    def hidden(self, x, idx=None):
        m = self.m
        if idx is None:
            return m.act_fn(m.gate_proj(x)) * m.up_proj(x)
        bg, bu = m.gate_proj.bias, m.up_proj.bias
        g = F.linear(x, m.gate_proj.weight[idx], None if bg is None else bg[idx])
        u = F.linear(x, m.up_proj.weight[idx], None if bu is None else bu[idx])
        return m.act_fn(g) * u

    def out(self, h, idx=None, bias=True):
        m = self.m
        if idx is None and bias:
            return m.down_proj(h)
        w = m.down_proj.weight if idx is None else m.down_proj.weight[:, idx]
        return F.linear(h, w, m.down_proj.bias if bias else None)

    def out_bias(self):
        return self.m.down_proj.bias

    def out_norms(self):
        return self.m.down_proj.weight.detach().float().norm(dim=0)

    def permute_(self, perm):
        m = self.m
        for lin in (m.gate_proj, m.up_proj):
            lin.weight.data = lin.weight.data[perm].contiguous()
            if lin.bias is not None:
                lin.bias.data = lin.bias.data[perm].contiguous()
        m.down_proj.weight.data = m.down_proj.weight.data[:, perm].contiguous()

    def n_params(self):
        return sum(p.numel() for p in self.m.parameters())

    def out_dense(self):
        """The output projection as a (d_out, H) matrix."""
        return self.m.down_proj.weight

    @property
    def device(self):
        return self.m.down_proj.weight.device

    @property
    def dtype(self):
        return self.m.down_proj.weight.dtype


class _PackedSwiGLU:
    """SwiGLU block whose three projections are packed NVFP4 (see nvfp4.py). Only the rows / columns that are
    asked for get dequantized, so fast mode really reads fewer weights."""

    kind = "swiglu"

    def __init__(self, m: nn.Module):
        self.m = m
        self.H = m.gate_proj.out_features
        self.d_in = m.gate_proj.in_features
        self.d_out = m.down_proj.out_features

    @staticmethod
    def matches(m: nn.Module) -> bool:
        return all(isinstance(getattr(m, n, None), PackedLinear) for n in ("gate_proj", "up_proj", "down_proj")) and hasattr(
            m, "act_fn"
        )

    @staticmethod
    def _idx(idx):
        if isinstance(idx, slice):
            raise NotImplementedError("packed weights cannot be physically regrouped; use layout='original'")
        return idx

    def hidden(self, x, idx=None):
        m, idx = self.m, self._idx(idx)
        return m.act_fn(m.gate_proj.linear(x, rows=idx)) * m.up_proj.linear(x, rows=idx)

    def out(self, h, idx=None, bias=True):
        return self.m.down_proj.linear(h, cols=self._idx(idx))

    def out_bias(self):
        return None

    def out_norms(self):
        return self.m.down_proj.dense().float().norm(dim=0)

    def permute_(self, perm):
        raise NotImplementedError("packed weights cannot be physically regrouped; use layout='original'")

    def n_params(self):
        return n_weights(self.m)

    def out_dense(self):
        return self.m.down_proj.dense()

    @property
    def device(self):
        return self.m.down_proj.device

    @property
    def dtype(self):
        return self.m.down_proj.dtype


class _GPT2:
    kind = "gpt2"

    def __init__(self, m: nn.Module):
        self.m = m
        self.d_in, self.H = m.c_fc.weight.shape  # Conv1D stores (in, out)
        self.d_out = m.c_proj.weight.shape[1]

    @staticmethod
    def matches(m: nn.Module) -> bool:
        cf, cp = getattr(m, "c_fc", None), getattr(m, "c_proj", None)
        return (
            cf is not None
            and cp is not None
            and hasattr(m, "act")
            and getattr(getattr(cf, "weight", None), "ndim", 0) == 2
            and getattr(getattr(cp, "weight", None), "ndim", 0) == 2
            and cf.weight.shape[1] == cp.weight.shape[0]
            and not isinstance(cf, nn.Linear)
        )

    def hidden(self, x, idx=None):
        m = self.m
        if idx is None:
            return m.act(m.c_fc(x))
        return m.act(x @ m.c_fc.weight[:, idx] + m.c_fc.bias[idx])

    def out(self, h, idx=None, bias=True):
        m = self.m
        if idx is None and bias:
            return m.dropout(m.c_proj(h))
        w = m.c_proj.weight if idx is None else m.c_proj.weight[idx]
        o = h @ w
        return o + m.c_proj.bias if bias else o

    def out_bias(self):
        return self.m.c_proj.bias

    def out_norms(self):
        return self.m.c_proj.weight.detach().float().norm(dim=1)

    def permute_(self, perm):
        m = self.m
        m.c_fc.weight.data = m.c_fc.weight.data[:, perm].contiguous()
        m.c_fc.bias.data = m.c_fc.bias.data[perm].contiguous()
        m.c_proj.weight.data = m.c_proj.weight.data[perm].contiguous()

    def n_params(self):
        return sum(p.numel() for p in self.m.parameters())

    def out_dense(self):
        return self.m.c_proj.weight.T

    @property
    def device(self):
        return self.m.c_proj.weight.device

    @property
    def dtype(self):
        return self.m.c_proj.weight.dtype


ADAPTERS = (_PackedSwiGLU, _SwiGLU, _GPT2)


def find_blocks(model: nn.Module):
    """[(module_name, adapter_class)] for every routable feed-forward block, in layer order."""
    found = []
    for name, mod in model.named_modules():
        if isinstance(mod, RoutedMLP) or name.endswith(".orig"):
            continue
        for A in ADAPTERS:
            if A.matches(mod):
                found.append((name, A))
                break
    return found


# --------------------------------------------------------------------------- #
# The routed block
# --------------------------------------------------------------------------- #
class RoutedMLP(nn.Module):
    def __init__(self, orig: nn.Module, adapter_cls, n_groups: int, index: int):
        super().__init__()
        self.orig = orig
        self.ad = adapter_cls(orig)
        self.index = index
        self.H = self.ad.H
        dev = self.ad.device
        self.layout = "original"
        self.router_w = torch.zeros(n_groups, self.ad.d_in, device=dev)
        self.router_b = torch.zeros(n_groups, device=dev)
        self.mu_orig = torch.zeros(self.H, device=dev)  # mean activation per neuron, original neuron order
        self._out_norms = None
        # run-time switches (set through MoE.set)
        self.mode = "full"  # full | fast
        self.keep = n_groups  # groups computed per token in fast mode
        self.selector = "router"  # router | oracle | random | neuron_oracle
        self.impl = "gather"  # gather (really skips work) | mask (reference)
        self.scope = "token"  # token | pass (one shared route for the whole forward call)
        self.recorder = None
        self.rec_mask = None  # optional (N,) bool: which positions of the pass the recorder sees
        self.exact_when_all = True  # fast mode with every expert on runs the stock block (tests switch this off)
        self.addon = None  # optional trained add-on, used in fast mode only (see addon.py)
        self.window = None  # treat every `window` consecutive tokens of a row as one pass (long rows standing in for chain passes)
        # routing from history: remember what the last verified tokens used (full mode computes every neuron for them anyway)
        self.track = False  # full mode keeps the per-token importance of the last tokens of each pass
        self.hist_window = 16  # how many verified tokens the history averages over
        self.hist_n = self.hist_g = None  # (streams, H) neuron importance / (streams, G) group energy in use
        self._pend = None  # (per-token neuron importance, per-token group energy, tokens in the pass) of the latest full pass
        self.last = (0, 0, 0)  # tokens, (token, group) pairs, distinct groups per stream in the last fast call
        even = torch.arange(self.H, device=dev)
        base, extra = divmod(self.H, n_groups)
        sizes = [base + (1 if g < extra else 0) for g in range(n_groups)]
        self.set_groups(even, sizes)

    # -- grouping ---------------------------------------------------------- #
    def set_groups(self, perm: torch.Tensor, sizes, layout: str | None = None):
        """perm[j] = original neuron index stored at grouped position j; sizes = neurons per group."""
        if self.layout == "grouped":
            raise RuntimeError("weights were already physically regrouped; reload the model to regroup again")
        dev = self.ad.device
        perm = perm.to(dev).long()
        assert perm.numel() == self.H and sum(sizes) == self.H
        self.G = len(sizes)
        self.sizes = list(int(s) for s in sizes)
        self.perm = perm
        offs = [0]
        for s in self.sizes:
            offs.append(offs[-1] + s)
        self.offsets = offs
        gid_sorted = torch.repeat_interleave(
            torch.arange(self.G, device=dev), torch.tensor(self.sizes, device=dev), output_size=self.H
        )
        if layout == "grouped":
            self.ad.permute_(perm)
            self.layout = "grouped"
            self.gid = gid_sorted
            self.ids = [slice(offs[g], offs[g + 1]) for g in range(self.G)]
        else:
            self.gid = torch.empty(self.H, dtype=torch.long, device=dev)
            self.gid[perm] = gid_sorted
            self.ids = [perm[offs[g] : offs[g + 1]] for g in range(self.G)]
        self._out_norms = None
        self._gram = None
        smax = max(self.sizes)  # (G, smax) neuron ids per group, padded with H (an all-zero dummy neuron)
        self.pad_ids = torch.full((self.G, smax), self.H, dtype=torch.long, device=dev)
        for g in range(self.G):
            self.pad_ids[g, : self.sizes[g]] = self._ids_tensor(g)
        if self.router_w.shape[0] != self.G:
            self.router_w = torch.zeros(self.G, self.ad.d_in, device=dev)
            self.router_b = torch.zeros(self.G, device=dev)
        self.keep = min(self.keep, self.G)
        self.set_means(self.mu_orig)

    def _ids_tensor(self, g: int) -> torch.Tensor:
        ids = self.ids[g]
        return torch.arange(ids.start, ids.stop, device=self.ad.device) if isinstance(ids, slice) else ids

    @torch.no_grad()
    def set_means(self, mu_orig: torch.Tensor):
        """Mean activation of every neuron.  A skipped group is replaced by its mean output, not by zero."""
        dev = self.ad.device
        self.mu_orig = mu_orig.to(dev).float()
        self.mu_h = self.mu_orig[self.perm] if self.layout == "grouped" else self.mu_orig
        self.mu_out = torch.zeros(self.G, self.ad.d_out, device=dev)
        if bool(self.mu_h.any()):  # mean output of each group = W_out[:, group] @ mean[group]
            contrib = self.ad.out_dense().float() * self.mu_h[None, :]
            self.mu_out.index_add_(0, self.gid, contrib.T)
        self.mu_total = self.mu_out.sum(0)

    @property
    def out_norms(self):
        if self._out_norms is None:
            self._out_norms = self.ad.out_norms()
        return self._out_norms

    @torch.no_grad()
    def gram(self) -> torch.Tensor:
        """(G, S, S) Gram matrices W_g^T W_g of each group's output weights (float32), cached."""
        if self._gram is None:
            W = self.ad.out_dense().float()
            W = torch.cat([W, W.new_zeros(W.shape[0], 1)], 1)[:, self.pad_ids]  # (d_out, G, S)
            W = W.permute(1, 0, 2)
            self._gram = W.transpose(1, 2) @ W
        return self._gram

    @torch.no_grad()
    def group_energy(self, h: torch.Tensor) -> torch.Tensor:
        """How far each group's contribution is from its average, squared. h: (N, H) -> (N, G).

        This is exactly the squared error made by skipping that group alone:
        ||W_g (h_g - mean_g)||^2 = (h_g - mean_g)^T (W_g^T W_g) (h_g - mean_g).
        """
        hc = h.float() - self.mu_h
        hc = torch.cat([hc, hc.new_zeros(hc.shape[0], 1)], 1)[:, self.pad_ids]  # (N, G, S)
        return (torch.einsum("ngi,gij->ngj", hc, self.gram()) * hc).sum(-1).clamp_min_(0)

    # -- forward ----------------------------------------------------------- #
    def forward(self, x):
        if self.mode == "full":
            if self.recorder is None and not self.track:
                return self.orig(x)
            h = self.ad.hidden(x)  # the same operations as the stock block, with the neuron activations kept
            if self.track:
                self._remember(x, h)
            if self.recorder is not None:
                self._record(x.reshape(-1, x.shape[-1]), h.reshape(-1, self.H), None)
            return self.ad.out(h)
        return self._fast(x)

    @torch.no_grad()
    def _remember(self, x, h):
        """Keep, for the last tokens of this (exact) pass, how much every neuron and every group mattered."""
        streams = x.shape[0] if x.dim() == 3 else 1
        hs = h.reshape(streams, -1, self.H)
        T = hs.shape[1]
        hs = hs[:, -(self.hist_window + 1):]
        imp = (hs - self.mu_h.to(hs.dtype)).abs().float() * self.out_norms  # (streams, S, H)
        eng = self.group_energy(hs.reshape(-1, self.H)).view(streams, -1, self.G)
        self._pend = (imp, eng, T)

    def commit(self, upto: int | None = None):
        """Make the latest full pass the routing history. ``upto``: only its first ``upto`` tokens were verified."""
        if self._pend is None:
            return
        imp, eng, T = self._pend
        S = imp.shape[1]
        hi = S if upto is None else max(0, min(S, upto - (T - S)))
        lo = max(0, hi - self.hist_window)
        if hi > lo:
            self.hist_n, self.hist_g = imp[:, lo:hi].mean(1), eng[:, lo:hi].mean(1)

    def _record(self, xf, h, sel):
        m = self.rec_mask
        if m is not None:
            xf, h, sel = xf[m], h[m], None if sel is None else sel[m]
        self.recorder(self, xf, h, sel)

    def _select(self, xf, h, streams: int = 1):
        N, G, m = xf.shape[0], self.G, min(self.keep, self.G)
        if self.selector == "router":
            s = F.linear(xf.to(self.router_w.dtype), self.router_w, self.router_b)
        elif self.selector == "oracle":
            s = self.group_energy(h)
        elif self.selector == "random":
            s = torch.rand(N, G, device=xf.device)
        elif self.selector == "history":  # the groups that mattered most for the tokens verified last (one choice per stream)
            s = self.hist_g[:, None, :].expand(streams, N // streams, G).reshape(N, G)
        else:
            raise ValueError(self.selector)
        if self.scope == "pass":  # one shared choice for all tokens a stream has in this pass
            s = s.view(streams, N // streams, G).mean(1, keepdim=True).expand(streams, N // streams, G).reshape(N, G)
        top = s.topk(m, dim=-1).indices
        return torch.zeros(N, G, dtype=torch.bool, device=xf.device).scatter_(1, top, True)

    def _fast(self, x):
        shp = x.shape
        xf = x.reshape(-1, shp[-1])
        N = xf.shape[0]
        streams = shp[0] if len(shp) == 3 else 1  # (batch, tokens, d): every row is its own stream
        if self.window and len(shp) == 3 and shp[1] > self.window and shp[1] % self.window == 0:
            streams *= shp[1] // self.window  # row-major flattening keeps each window's tokens together
        if self.keep >= self.G and self.exact_when_all and not self.selector.startswith("neuron_") and self.recorder is None:
            self.last = (N, N * self.G, self.G)  # every expert on: this is the stock block, bit for bit
            return self.orig(x)
        if self.selector == "neuron_history" and self.impl == "gather" and self.recorder is None:
            # read only the chosen neurons' weights (this is the path that saves work); with several streams, read
            # the union of their choices once and give each stream the mean for neurons it did not choose
            k = max(1, round(self.H * self.keep / self.G))
            top = self.hist_n.topk(k, dim=-1).indices  # (streams, k)
            if streams == 1:
                ids, mine = top[0], None
            else:
                chosen = torch.zeros(streams, self.H, dtype=torch.bool, device=xf.device).scatter_(1, top, True)
                ids = chosen.any(0).nonzero().flatten()
                mine = chosen[:, ids][:, None, :].expand(streams, N // streams, ids.numel()).reshape(N, ids.numel())
            hs = self.ad.hidden(xf, ids) - self.mu_h[ids].to(xf.dtype)
            if mine is not None:
                hs = hs * mine
            out = self.ad.out(hs, ids, bias=False) + self.mu_total.to(hs.dtype)
            b = self.ad.out_bias()
            if b is not None:
                out = out + b
            if self.addon is not None:
                out = out + self.addon(xf).to(out.dtype)
            self.last = (N, N * self.keep, self.keep)
            return out.reshape(*shp[:-1], -1)
        need_h = self.impl == "mask" or self.selector != "router" or self.recorder is not None
        h = self.ad.hidden(xf) if need_h else None
        if self.selector in ("neuron_oracle", "neuron_history"):
            k = max(1, round(self.H * self.keep / self.G))
            mu = self.mu_h.to(h.dtype)
            if self.selector == "neuron_history":  # the neurons that mattered most for the tokens verified last
                c = self.hist_n[:, None, :].expand(streams, N // streams, self.H).reshape(N, self.H)
            else:
                c = (h - mu).abs().float() * self.out_norms
                if self.scope == "pass":  # one hindsight choice shared by the tokens a stream has in this pass
                    c = c.view(streams, N // streams, self.H).mean(1, keepdim=True).expand(streams, N // streams, self.H).reshape(N, self.H)
            thr = c.topk(k, dim=-1).values[:, -1:]
            shared = self.selector == "neuron_history" or self.scope == "pass"
            self.last = (N, N * self.keep, self.keep if shared else self.G)  # a shared choice reads only the chosen neurons
            out = self.ad.out(torch.where(c >= thr, h, mu))
            if self.addon is not None:
                out = out + self.addon(xf).to(out.dtype)
            if self.recorder is not None:
                self._record(xf, h, None)
            return out.reshape(*shp[:-1], -1)
        sel = self._select(xf, h, streams)
        self.last = (N, int(sel.sum()), float(sel.view(streams, N // streams, self.G).any(1).sum(-1).float().mean()))
        if self.recorder is not None:
            self._record(xf, h, sel)
        if need_h:
            out = self.ad.out(torch.where(sel[:, self.gid], h, self.mu_h.to(h.dtype)))
        else:
            out = self._gather(xf, sel, streams)
        if self.addon is not None:
            out = out + self.addon(xf).to(out.dtype)
        return out.reshape(*shp[:-1], -1)

    def _gather(self, xf, sel, streams: int = 1):
        """Compute only the groups this pass uses (this is the path that actually saves work).

        The weights of every group some token selected are read once; a token that did not select one of
        them gets that group's mean activation, exactly as in the reference ("mask") implementation.
        """
        N, ad = xf.shape[0], self.ad
        union = sel.any(0)
        groups = union.nonzero().flatten().tolist()
        shared = N == 1 or (self.scope == "pass" and streams == 1)  # every token uses the same groups
        if shared and self.layout == "grouped":  # experts are contiguous in memory: merge neighbours into runs and slice
            out, i = None, 0
            while i < len(groups):
                j = i
                while j + 1 < len(groups) and groups[j + 1] == groups[j] + 1:
                    j += 1
                run = slice(self.offsets[groups[i]], self.offsets[groups[j] + 1])
                o = ad.out(ad.hidden(xf, run), run, bias=False)
                out = o if out is None else out + o
                i = j + 1
        else:
            ids = torch.cat([self._ids_tensor(g) for g in groups])
            h = ad.hidden(xf, ids)
            if not shared:
                h = torch.where(sel[:, self.gid[ids]], h, self.mu_h[ids].to(h.dtype))
            out = ad.out(h, ids, bias=False)
        skipped = self.mu_total - union.to(self.mu_out.dtype) @ self.mu_out  # mean output of the groups not read
        out = out + skipped.to(out.dtype)
        b = ad.out_bias()
        return out if b is None else out + b


# --------------------------------------------------------------------------- #
# Controller
# --------------------------------------------------------------------------- #
class MoE:
    """Attaches routed blocks to a model and switches them between full and fast mode."""

    def __init__(self, model: nn.Module, n_groups: int = 32):
        self.model = model
        self.meta: dict = {}
        self.blocks: list[RoutedMLP] = []
        self._parents = []
        self.p_addon = 0  # weights of a fast-mode add-on, if one is attached
        found = find_blocks(model)
        if not found:
            raise ValueError("no routable feed-forward blocks found (expected SwiGLU or GPT-2 style)")
        for i, (name, A) in enumerate(found):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            routed = RoutedMLP(getattr(parent, attr), A, n_groups, i)
            setattr(parent, attr, routed)
            self.blocks.append(routed)
            self._parents.append((parent, attr, parent_name))
        stack_name = self._parents[0][2].rpartition(".")[0]
        self.layer_stack = model.get_submodule(stack_name)
        self.layers = [p for p, _, _ in self._parents]
        self._count_params()

    def _count_params(self):
        head = self.model.get_output_embeddings()
        self.p_mlp = sum(b.ad.n_params() for b in self.blocks)
        self.p_stack = n_weights(self.layer_stack)
        self.p_head = n_weights(head) if head is not None else 0
        self.p_token = self.p_stack + self.p_head  # weights one token's forward pass reads
        self.p_router = sum(b.router_w.numel() + b.router_b.numel() for b in self.blocks)

    def cost(self, active_frac: float) -> float:
        """Fraction of a full pass's weights read when ``active_frac`` of the feed-forward groups run."""
        return (self.p_token - self.p_mlp * (1.0 - active_frac) + self.p_router + self.p_addon) / self.p_token

    def cost_context(self, active_frac: float, depth: int | None) -> float:
        """Fraction of a full pass's weights read by a context-only fast pass: the first ``depth`` layers with
        ``active_frac`` of their feed-forward groups (plus their routers and add-on), and no output head.
        ``depth=None`` (no shortcut for this model) is an ordinary fast pass."""
        if depth is None:
            return self.cost(active_frac)
        share = depth / len(self.blocks)
        read = (self.p_stack - self.p_mlp) * share + self.p_mlp * share * active_frac + (self.p_router + self.p_addon) * share
        return read / self.p_token

    @property
    def G(self):
        return self.blocks[0].G

    def set(self, **kw):
        for b in self.blocks:
            for k, v in kw.items():
                if not hasattr(b, k):
                    raise AttributeError(k)
                setattr(b, k, v)
        return self

    @contextmanager
    def using(self, **kw):
        """Temporarily set switches on every block; whatever was set before is restored afterwards."""
        old = [{k: getattr(b, k) for k in kw} for b in self.blocks]
        self.set(**kw)
        try:
            yield self
        finally:
            for b, o in zip(self.blocks, old):
                for k, v in o.items():
                    setattr(b, k, v)

    def fast(self, keep: int, **kw):
        return self.using(mode="fast", keep=keep, **kw)

    def full(self):
        return self.using(mode="full")

    def commit_history(self, upto: int | None = None):
        """After a full (verifying) pass: use its first ``upto`` tokens (default: all) as the routing history."""
        for b in self.blocks:
            b.commit(upto)

    def last_pass(self, depth: int | None = None):
        """(tokens, mean active group fraction per token, mean fraction of groups one stream's pass touches).

        ``depth``: only the first ``depth`` blocks ran in the last fast call (a context-only pass)."""
        blocks = self.blocks if depth is None else self.blocks[:depth]
        n = blocks[0].last[0]
        if n == 0:
            return 0, 0.0, 0.0
        act = sum(b.last[1] / (b.last[0] * b.G) for b in blocks) / len(blocks)
        uni = sum(b.last[2] / b.G for b in blocks) / len(blocks)
        return n, act, uni

    def schedule(self, frac: float):
        """Per-layer keep counts for a budget of ``frac`` of all groups: the stored allocation if there is one, else uniform."""
        import json

        sched = json.loads(self.meta.get("schedules", "{}"))
        key = min(sched, key=lambda k: abs(float(k) - frac), default=None)
        if key is not None and abs(float(key) - frac) < 1e-6:
            return sched[key]
        return [max(1, round(b.G * frac)) for b in self.blocks]

    def detach(self):
        for (parent, attr, _), b in zip(self._parents, self.blocks):
            setattr(parent, attr, b.orig)

    # -- sidecar (groups + routers; the model weights are not part of it) --- #
    def save(self, path: str, meta: dict | None = None):
        from safetensors.torch import save_file

        t = {}
        for i, b in enumerate(self.blocks):
            t[f"L{i}.perm"] = b.perm.to(torch.int32).cpu()
            t[f"L{i}.sizes"] = torch.tensor(b.sizes, dtype=torch.int32)
            t[f"L{i}.router_w"] = b.router_w.float().cpu().contiguous()
            t[f"L{i}.router_b"] = b.router_b.float().cpu().contiguous()
            t[f"L{i}.mu"] = b.mu_orig.float().cpu().contiguous()
        import json

        md = {"format": "glimmer-moe-v1", "layers": str(len(self.blocks)), "groups": str(self.G)}
        md.update({k: v if isinstance(v, str) else json.dumps(v) for k, v in {**self.meta, **(meta or {})}.items()})
        save_file(t, path, metadata=md)

    def load(self, path: str, layout: str = "original"):
        from safetensors import safe_open
        from safetensors.torch import load_file

        t = load_file(path)
        with safe_open(path, "pt") as f:
            self.meta = dict(f.metadata() or {})
        n = sum(1 for k in t if k.endswith(".perm"))
        if n != len(self.blocks):
            raise ValueError(f"sidecar has {n} layers, model has {len(self.blocks)}")
        for i, b in enumerate(self.blocks):
            dev = b.ad.device
            b.set_groups(t[f"L{i}.perm"].long(), t[f"L{i}.sizes"].tolist(), layout=layout)
            b.router_w = t[f"L{i}.router_w"].to(dev)
            b.router_b = t[f"L{i}.router_b"].to(dev)
            b.set_means(t[f"L{i}.mu"])
        self._count_params()
        return self
