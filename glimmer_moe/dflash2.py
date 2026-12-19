"""DFlash-2, the block drafter that ships with Muse Glimmer 1.5, as plain PyTorch.

Ported from the SGLang reference (``python/sglang/srt/models/dflash.py`` and the speculative worker
``dflash_worker_v2.py``, branch ``muse-glimmer-1.5``); only the Glimmer 1.5 path is covered: plain RMSNorm,
no MLA, no hyper-connections, no Domino head, no head of its own.

One drafter pass
----------------
Inputs: the anchor token (the main model's latest, not yet processed token), the main model's hidden states
for every token it has processed, and the main model's embedding table and output head.

* Context.  For each processed token the outputs of main-model layers ``target_layer_ids`` are concatenated,
  projected by ``fc`` and normalised by ``hidden_norm``.  Each drafter layer turns that same vector straight
  into a key and a value (its ``k_proj`` / ``v_proj``, ``k_norm``, rotary embedding at the token's position;
  no layer norm, no convolution).  Context never runs through the layers, so its keys/values are cached.
* Noise block.  ``block_size`` tokens ``[anchor, mask, mask, ...]`` at positions ``n_ctx .. n_ctx + block - 1``,
  embedded with the main model's table *without* its embedding norm.  These run through the layers; every
  block token attends to the cached context and to the whole block (not causal).  With a sliding window a
  key at position ``j`` is visible to a query at position ``p`` when ``j >= p - (sliding_window - 1)``.
* Each sub-layer (attention, feed-forward) is wrapped in a grouped dynamic convolution over the block, see
  ``GroupedConv``.
* Output: ``norm`` of the residual stream; rows 1.. are the predictions for the ``block_size - 1`` tokens
  after the anchor.  The main model's output head gives ``selector_top_k`` candidates per row, the candidate
  selector scores every (previous candidate, candidate) pair, and a greedy walk from the anchor picks one
  token per row.

``target_layer_ids`` are layer-*output* ids: id ``i`` is the output of main decoder layer ``i`` (0-based), i.e.
``hidden_states[i + 1]`` of a transformers model.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cascade import DFlashDrafter


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class DFlash2Config:
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    vocab_size: int = 202048
    sliding_window: int | None = 2048  # counts the current token (transformers convention); None = no window
    block_size: int = 16
    mask_token_id: int = 201818
    target_layer_ids: tuple = (1, 13, 25, 37, 49)
    conv_kernel_size: int = 2  # taps of the grouped convolution; 0 = none (the DFlash-1 backbone)
    conv_group_size: int = 16
    selector_rank: int = 256  # 0 = no candidate selector (plain argmax over the head)
    selector_top_k: int = 16
    output_multiplier: float = 1.0  # applied to the head logits of the candidates before the selector
    final_logit_softcapping: float | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "DFlash2Config":
        """From a checkpoint ``config.json`` (DFlash fields may sit in ``dflash_config`` or at the top level)."""
        df = d.get("dflash_config") or {}

        def get(key, default=None):
            return df.get(key, d.get(key, default))

        bad = [k for k in ("use_hc", "mtp_t1_residual", "attention_sink_bias", "use_gemma_norm", "has_own_lm_head",
                           "is_causal", "attention_bias") if get(k)]
        bad += [k for k in ("attention_value_scale", "projector_type", "attention_modes") if get(k) is not None]
        if str(get("attention_mode", "gqa")).lower() == "mla":
            bad.append("attention_mode")
        if d.get("hidden_act", "silu") != "silu":
            bad.append("hidden_act")
        if d.get("target_hidden_size") not in (None, d["hidden_size"]):
            bad.append("target_hidden_size")
        if bad:
            raise NotImplementedError(f"DFlash-2 port does not cover these config features: {bad}")
        layer_types = d.get("layer_types") or []  # the window applies only to layers declared "sliding_attention"
        window = None
        if "sliding_attention" in layer_types:
            if any(t != "sliding_attention" for t in layer_types):
                raise NotImplementedError("mixed sliding / full attention drafter layers")
            window = d.get("sliding_window")
            if window is None:
                raise ValueError("sliding_attention layers need config.sliding_window")
        ids = get("target_layer_ids")
        if ids is None:
            raise ValueError("config has no target_layer_ids")
        heads = d["num_attention_heads"]
        softcap = float(get("final_logit_softcapping") or 0.0)
        return cls(
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=heads,
            num_key_value_heads=d.get("num_key_value_heads", heads),
            head_dim=d.get("head_dim") or d["hidden_size"] // heads,
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=(d.get("rope_parameters") or {}).get("rope_theta", d.get("rope_theta", 10000.0)),
            vocab_size=d.get("vocab_size", 0),  # only the selector codebooks need it
            sliding_window=window,
            block_size=int(get("block_size", 16)),
            mask_token_id=int(get("mask_token_id")),
            target_layer_ids=tuple(int(i) for i in ids),
            conv_kernel_size=int(get("conv_kernel_size", 0)),
            conv_group_size=int(get("conv_group_size", 0)),
            selector_rank=int(get("selector_rank", 0)),
            selector_top_k=int(get("selector_top_k", 0)),
            output_multiplier=float(get("output_multiplier", 1.0)),
            final_logit_softcapping=softcap if softcap > 0 else None,
        )


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def _f32(x):
    """Work precision: float32 for half-precision tensors (float64 stays float64, for tests)."""
    return x if x.dtype == torch.float64 else x.float()


def _param(*shape, device=None, dtype=None):
    return nn.Parameter(torch.empty(*shape, device=device, dtype=dtype), requires_grad=False)


class Linear(nn.Module):
    """Bias-free linear layer (no default initialisation, so a 2.8B-weight model can be built empty)."""

    def __init__(self, d_in: int, d_out: int, **kw):
        super().__init__()
        self.weight = _param(d_out, d_in, **kw)

    def forward(self, x):
        return F.linear(x, self.weight)


class RMSNorm(nn.Module):
    """``weight * x / rms(x)``, computed in float32."""

    def __init__(self, dim: int, eps: float, **kw):
        super().__init__()
        self.weight = _param(dim, **kw)
        self.eps = eps

    def forward(self, x, dtype=None):
        y = _f32(x)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight).to(dtype or x.dtype)


def _add_norm(norm: RMSNorm, x, resid):
    """``norm(resid + x)`` and the new residual stream; the sum is taken in float32 as in the reference."""
    if x is None:
        return norm(resid), resid
    s = _f32(resid) + _f32(x)
    return norm(s, resid.dtype), s.to(resid.dtype)


def _rope(x, pos, inv_freq):
    """Rotary embedding, half-split ("NeoX") layout: x is (N, heads, D), pos is (N,)."""
    ang = pos.to(torch.float32)[:, None] * inv_freq[None]  # (N, D / 2)
    cos, sin = ang.cos()[:, None], ang.sin()[:, None]
    x1, x2 = _f32(x).chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class GroupedConv(nn.Module):
    """Grouped dynamic depthwise convolution along the noise block.

    One projection of the sub-layer's (normalised) input x gives two sets of kernel offsets,
    ``delta[i, side, tap, group]`` (side 0: for the sub-layer input, side 1: for its output).  For block row i,
    channel c in group g = c // group_size and a tensor y (the input, or the sub-layer's output):

        out[i, c] = sum_t (base_kernel[side, t, c] + delta[i, side, t, g]) * y[i - t, c]      (terms with
                                                                    i mod block_size < t are dropped)

    so each position mixes in its ``taps - 1`` left neighbours inside the block, never across blocks.
    """

    def __init__(self, hidden: int, block: int, taps: int, group: int, **kw):
        super().__init__()
        assert hidden % group == 0
        self.block, self.taps, self.group, self.n_groups = block, taps, group, hidden // group
        self.base_kernel = _param(2, taps, hidden, **kw)  # [input / output, tap, channel]
        self.kernel_projection = Linear(hidden, 2 * taps * self.n_groups, **kw)

    def deltas(self, x):
        """(T, hidden) -> (T, 2, taps, groups)."""
        return self.kernel_projection(x).view(x.shape[0], 2, self.taps, self.n_groups)

    def apply(self, y, delta, side: int):
        """y: (T, hidden); delta: (T, taps, groups)."""
        T = y.shape[0]
        blocks = y.view(T, self.n_groups, self.group)
        coef = self.base_kernel[side].view(1, self.taps, self.n_groups, self.group) + delta.unsqueeze(-1)
        out = coef[:, 0] * blocks
        row = torch.arange(T, device=y.device) % self.block
        for t in range(1, min(self.taps, T)):
            shifted = torch.zeros_like(blocks)
            shifted[t:] = blocks[:-t]
            shifted = shifted * (row >= t).view(T, 1, 1).to(blocks.dtype)
            out = out + coef[:, t] * shifted
        return out.reshape(T, -1)


class Attention(nn.Module):
    def __init__(self, cfg: DFlash2Config, **kw):
        super().__init__()
        self.nh, self.kvh, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        assert self.nh % self.kvh == 0
        self.window = cfg.sliding_window
        self.scale = self.d**-0.5
        self.q_proj = Linear(cfg.hidden_size, self.nh * self.d, **kw)
        self.k_proj = Linear(cfg.hidden_size, self.kvh * self.d, **kw)
        self.v_proj = Linear(cfg.hidden_size, self.kvh * self.d, **kw)
        self.o_proj = Linear(self.nh * self.d, cfg.hidden_size, **kw)
        self.q_norm = RMSNorm(self.d, cfg.rms_norm_eps, **kw)
        self.k_norm = RMSNorm(self.d, cfg.rms_norm_eps, **kw)

    def kv(self, x, pos, inv_freq):
        """Keys (normalised, rotated) and values of rows x at positions pos: each (N, kv_heads, D)."""
        N = x.shape[0]
        k = self.k_norm(self.k_proj(x).view(N, self.kvh, self.d))
        return _rope(k, pos, inv_freq), self.v_proj(x).view(N, self.kvh, self.d)

    def forward(self, x, pos, ctx_kv, ctx_pos, inv_freq):
        """x: (T, hidden) block rows at positions pos; ctx_kv: (2, S, kv_heads, D) cached context or None."""
        T = x.shape[0]
        q = _rope(self.q_norm(self.q_proj(x).view(T, self.nh, self.d)), pos, inv_freq)
        k, v = self.kv(x, pos, inv_freq)
        kpos = pos
        if ctx_kv is not None and ctx_kv.shape[1] > 0:
            k, v = torch.cat([ctx_kv[0].to(k.dtype), k]), torch.cat([ctx_kv[1].to(v.dtype), v])
            kpos = torch.cat([ctx_pos, pos])
        g = self.nh // self.kvh  # query head h uses key/value head h // g
        qg = _f32(q.view(T, self.kvh, g, self.d).permute(1, 2, 0, 3))  # (kvh, g, T, D)
        att = (qg @ _f32(k.permute(1, 2, 0)[:, None])) * self.scale  # (kvh, g, T, S)
        if self.window is not None:
            visible = kpos[None, :] >= pos[:, None] - (self.window - 1)  # left edge only: the block is not causal
            att = att.masked_fill(~visible, float("-inf"))
        out = att.softmax(-1) @ _f32(v.permute(1, 0, 2)[:, None])  # (kvh, g, T, D)
        return self.o_proj(out.permute(2, 0, 1, 3).reshape(T, self.nh * self.d).to(x.dtype))


class MLP(nn.Module):
    def __init__(self, cfg: DFlash2Config, **kw):
        super().__init__()
        self.gate_proj = Linear(cfg.hidden_size, cfg.intermediate_size, **kw)
        self.up_proj = Linear(cfg.hidden_size, cfg.intermediate_size, **kw)
        self.down_proj = Linear(cfg.intermediate_size, cfg.hidden_size, **kw)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: DFlash2Config, **kw):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, **kw)
        self.self_attn = Attention(cfg, **kw)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, **kw)
        self.mlp = MLP(cfg, **kw)
        conv = lambda: (  # noqa: E731
            GroupedConv(cfg.hidden_size, cfg.block_size, cfg.conv_kernel_size, cfg.conv_group_size, **kw)
            if cfg.conv_kernel_size
            else None
        )
        self.attention_conv, self.mlp_conv = conv(), conv()

    def forward(self, x, resid, pos, ctx_kv, ctx_pos, inv_freq):
        """x: the previous sub-layer's output, not yet added to the residual stream ``resid`` (None at the start)."""
        x, resid = _add_norm(self.input_layernorm, x, resid)
        if self.attention_conv is not None:
            d = self.attention_conv.deltas(x)
            x = self.attention_conv.apply(x, d[:, 0], 0)
        x = self.self_attn(x, pos, ctx_kv, ctx_pos, inv_freq)
        if self.attention_conv is not None:
            x = self.attention_conv.apply(x, d[:, 1], 1)
        x, resid = _add_norm(self.post_attention_layernorm, x, resid)
        if self.mlp_conv is not None:
            d = self.mlp_conv.deltas(x)
            x = self.mlp_conv.apply(x, d[:, 0], 0)
        x = self.mlp(x)
        if self.mlp_conv is not None:
            x = self.mlp_conv.apply(x, d[:, 1], 1)
        return x, resid


class CandidateSelector(nn.Module):
    """Scores the K x K transitions between the candidates of adjacent draft slots.

        score[e, p, c] = unary[e, c] + < A[pred[e, p]] * W h[e] , B[cand[e, c]] >

    ``cand[e]`` are slot e's K candidate tokens (top-K of the main head), ``unary`` their head logits, ``h[e]``
    the drafter's hidden state of the slot, ``pred[e]`` the candidates of slot e - 1 (for slot 0: the anchor,
    K times), A / B the predecessor / successor codebooks (vocab x rank) and W ``hidden_projection``.
    """

    def __init__(self, cfg: DFlash2Config, **kw):
        super().__init__()
        self.top_k = cfg.selector_top_k
        self.predecessor_codebook = _param(cfg.vocab_size, cfg.selector_rank, **kw)
        self.successor_codebook = _param(cfg.vocab_size, cfg.selector_rank, **kw)
        self.hidden_projection = Linear(cfg.hidden_size, cfg.selector_rank, **kw)

    def lattice(self, cand, unary, hidden, anchor: int):
        """cand, unary: (E, K); hidden: (E, hidden) -> scores (E, K, K) float32, indexed [slot, previous, candidate]."""
        h = self.hidden_projection(hidden)  # (E, rank)
        keys = self.successor_codebook[cand]  # (E, K, rank)
        pred_ids = torch.cat([torch.full_like(cand[:1], int(anchor)), cand[:-1]])
        pred = self.predecessor_codebook[pred_ids] * h[:, None]
        return _f32(unary)[:, None, :] + _f32(torch.einsum("epr,ecr->epc", pred, keys))

    @staticmethod
    def greedy_walk(cand, scores):
        """Greedy decoding: best candidate of slot 0 given the anchor, then the best of each slot given the last pick."""
        idx = int(scores[0, 0].argmax())
        path = [idx]
        for e in range(1, scores.shape[0]):
            idx = int(scores[e, idx].argmax())
            path.append(idx)
        return cand.gather(1, torch.tensor(path, device=cand.device)[:, None])[:, 0]


def _dev_dtype(module):
    if hasattr(module, "packed"):  # nvfp4.PackedLinear / PackedEmbedding
        return module.packed.device, module.dtype
    p = next(module.parameters())
    return p.device, p.dtype


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class DFlash2Model(nn.Module):
    """Parameter names equal the checkpoint's tensor names."""

    def __init__(self, config, device=None, dtype=torch.float32, init: bool = True):
        super().__init__()
        cfg = self.cfg = config if isinstance(config, DFlash2Config) else DFlash2Config.from_dict(config)
        kw = dict(device=device, dtype=dtype)
        H = cfg.hidden_size
        self.fc = Linear(len(cfg.target_layer_ids) * H, H, **kw)
        self.hidden_norm = RMSNorm(H, cfg.rms_norm_eps, **kw)
        self.layers = nn.ModuleList(DecoderLayer(cfg, **kw) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(H, cfg.rms_norm_eps, **kw)
        self.candidate_selector = CandidateSelector(cfg, **kw) if cfg.selector_rank else None
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        self.register_buffer("inv_freq", inv.to(device) if device is not None else inv, persistent=False)
        self.unused_checkpoint_tensors: list[str] = []
        if init:
            self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        """Random weights for tests (everything non-trivial, including the convolution kernels)."""
        for name, p in self.named_parameters():
            if name.endswith("base_kernel"):
                p.copy_(0.2 * torch.randn_like(p))
                p[:, 0] += 1.0
            elif "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "codebook" in name:
                p.normal_(0.0, 1.0)
            else:
                p.normal_(0.0, p.shape[-1] ** -0.5)
        return self

    @property
    def device(self):
        return self.fc.weight.device

    @property
    def dtype(self):
        return self.fc.weight.dtype

    def n_dense_weights(self) -> int:
        """Weights a pass multiplies with: everything except the selector codebooks (those are row look-ups)."""
        return sum(p.numel() for n, p in self.named_parameters() if "codebook" not in n)

    # -- context ------------------------------------------------------------ #
    def project_context(self, feats):
        """Main-model features (N, n_target_layers * hidden) -> context vectors (N, hidden)."""
        return self.hidden_norm(self.fc(feats.to(self.device, self.dtype)))

    def context_kv(self, ctx, positions):
        """Context vectors at absolute ``positions`` -> keys / values of every layer: (layers, 2, N, kv_heads, D)."""
        return torch.stack([torch.stack(layer.self_attn.kv(ctx, positions, self.inv_freq)) for layer in self.layers])

    # -- noise block ---------------------------------------------------------- #
    def forward(self, noise_embeds, positions, ctx_kv=None, ctx_positions=None):
        """noise_embeds: (block, hidden) raw embeddings of [anchor, mask, ...]; positions: (block,) absolute.

        ctx_kv: (layers, 2, S, kv_heads, D) from ``context_kv`` with their positions ``ctx_positions`` (S,).
        Returns the final hidden states (block, hidden); row 0 belongs to the anchor.
        """
        x, resid = None, noise_embeds.to(self.device, self.dtype)
        for i, layer in enumerate(self.layers):
            x, resid = layer(x, resid, positions, None if ctx_kv is None else ctx_kv[i], ctx_positions, self.inv_freq)
        return _add_norm(self.norm, x, resid)[0]

    def candidates(self, hidden, lm_head):
        """Top-K tokens of the main head for each row and their (transformed) logits, on the drafter's device."""
        dev, dt = _dev_dtype(lm_head)
        logits = lm_head(hidden.to(dev, dt))
        if self.candidate_selector is None:
            return logits.argmax(-1, keepdim=True).to(self.device), None
        vals, ids = logits.topk(self.candidate_selector.top_k, dim=-1)
        vals = _f32(vals)
        if self.cfg.output_multiplier != 1.0:
            vals = vals * self.cfg.output_multiplier
        if self.cfg.final_logit_softcapping is not None:
            cap = self.cfg.final_logit_softcapping
            vals = torch.tanh(vals / cap) * cap
        return ids.to(self.device), vals.to(self.device)

    def propose(self, block_hidden, anchor: int, lm_head, return_lattice: bool = False):
        """Greedy draft tokens (block - 1,) for the positions after the anchor."""
        pred = block_hidden[1:]  # row 0 is the anchor itself
        cand, unary = self.candidates(pred, lm_head)
        if self.candidate_selector is None:
            return (cand[:, 0], cand, None) if return_lattice else cand[:, 0]
        scores = self.candidate_selector.lattice(cand, unary, pred, anchor)
        tokens = self.candidate_selector.greedy_walk(cand, scores)
        return (tokens, cand, scores) if return_lattice else tokens

    # -- loading ---------------------------------------------------------------- #
    @classmethod
    def from_checkpoint(cls, path, device="cpu", dtype=torch.bfloat16):
        """Load ``config.json`` + ``*.safetensors`` from ``path``; packed NVFP4 linears are dequantized to dense."""
        from .nvfp4 import SafetensorsDir, dequant

        cfg = DFlash2Config.from_dict(json.loads((Path(path) / "config.json").read_text()))
        model = cls(cfg, device=device, dtype=dtype, init=False)
        st, used = SafetensorsDir(path), set()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # read-only memory maps
            for name, p in model.named_parameters():
                if name not in st:
                    raise KeyError(f"checkpoint has no tensor {name!r}")
                if st.info(name)["dtype"] == "U8":  # packed NVFP4: weight, weight_scale, weight_scale_2
                    w, s = st.get(name, device), st.get(name + "_scale", device)
                    s2 = st.get(name + "_scale_2").reshape(()).to(device)
                    assert (w.shape[0], w.shape[1] * 2) == tuple(p.shape) and w.shape[1] * 2 == s.shape[1] * 16, name
                    step = max(1, (1 << 25) // p.shape[1])  # bound the float32 temporaries
                    for a in range(0, w.shape[0], step):
                        p.data[a : a + step] = dequant(w[a : a + step], s[a : a + step], s2, dtype=dtype)
                    used |= {name, name + "_scale", name + "_scale_2"}
                    del w, s
                else:
                    t = st.get(name, device)
                    assert tuple(t.shape) == tuple(p.shape), (name, tuple(t.shape), tuple(p.shape))
                    p.data.copy_(t.to(dtype))
                    used.add(name)
        model.unused_checkpoint_tensors = sorted(set(st.keys()) - used)
        st.close()
        return model.eval()


# --------------------------------------------------------------------------- #
# Driver for the chain
# --------------------------------------------------------------------------- #
class DFlash2Drafter(DFlashDrafter):
    """Drives ``DFlash2Model`` with the interface of ``cascade.DFlashDrafter``.

    (It subclasses ``DFlashDrafter`` only so that the chain's cost accounting treats both block drafters the
    same way; nothing is inherited except the raw-embedding helper.)

    One ``draft`` call is one drafter pass and returns ``block_size - 1`` tokens; ``n`` is ignored, as in
    ``DFlashDrafter``.  The context keys/values of every layer are cached (``self.kv``).  A cached row depends
    only on that token's features and position, so dropping provisional (fast-mode) context is a truncation
    back to the verified length and is exact.  With a sliding window, rows that can never be seen again are
    dropped at verified points (``prune``).

    The candidates of the last pass are kept (``last_cand``, ``last_scores``): ``continuation`` reads another
    draft out of them without a pass, and ``last_conf`` says how sure the drafter was of each drafted token.
    """

    def __init__(self, drafter_model: DFlash2Model, main_model, target_token_params: int, prune: bool = True):
        self.model = self.asst = drafter_model
        cfg = drafter_model.cfg
        self.hidden_layers = list(cfg.target_layer_ids)  # id i = output of main decoder layer i
        self.block, self.mask_id = cfg.block_size, cfg.mask_token_id
        self.embed = main_model.get_input_embeddings()
        self.head = main_model.get_output_embeddings()
        self.dev = drafter_model.device
        self.kv = None  # (layers, 2, capacity, kv_heads, D): context keys / values for positions off .. n_ctx - 1
        self.off = 0  # absolute position of the first cached row
        self.n_ctx = 0  # context tokens inside the cache (absolute count)
        self.pending: list[torch.Tensor] = []  # features not yet turned into keys / values
        self.snap = None  # n_ctx at the last verified point, while provisional context is present
        self.keep = cfg.sliding_window if prune else None  # rows that can still be attended to
        self.raw_embed = True  # embed the noise block without the main model's embedding norm (as the reference does)
        self.last_cand = self.last_scores = self.last_conf = None  # candidate lattice of the last pass, see _keep_lattice
        head_n = getattr(self.head, "logical_numel", None)
        if head_n is None:
            head_n = self.head.out_features * self.head.in_features
        self.pass_cost = (drafter_model.n_dense_weights() + head_n) / target_token_params
        self.token_cost = self.pass_cost  # per draft pass; a block is one pass

    def reset(self):
        """Forget all context (start a new sequence)."""
        self.kv, self.off, self.n_ctx, self.pending, self.snap = None, 0, 0, [], None
        self.last_cand = self.last_scores = self.last_conf = None

    # -- context cache ---------------------------------------------------------- #
    def _rows(self) -> int:
        return self.n_ctx - self.off

    @torch.no_grad()
    def _flush(self):
        """Turn pending features into cached keys / values."""
        if not self.pending:
            return
        feats = torch.cat([p.to(self.dev) for p in self.pending], dim=0)
        self.pending = []
        k = feats.shape[0]
        if self.keep is not None and self.snap is None and self.kv is not None and self._rows() > 2 * self.keep:
            drop = self._rows() - self.keep  # only rows no later block can see; never past a verified point
            self.kv[:, :, : self.keep] = self.kv[:, :, drop : drop + self.keep].clone()
            self.off += drop
        pos = torch.arange(self.n_ctx, self.n_ctx + k, device=self.dev)
        new = self.model.context_kv(self.model.project_context(feats), pos)
        n = self._rows()
        if self.kv is None or n + k > self.kv.shape[2]:
            grown = new.new_empty(new.shape[0], 2, max(2 * (n + k), 64), *new.shape[3:])
            if n:
                grown[:, :, :n] = self.kv[:, :, :n]
            self.kv = grown
        self.kv[:, :, n : n + k] = new
        self.n_ctx += k

    def _truncate(self, n: int):
        """Forget context from absolute position ``n`` on."""
        have = self.n_ctx + sum(p.shape[0] for p in self.pending)
        assert self.off <= n <= have, (self.off, n, have)
        if n >= self.n_ctx:
            cut, kept = n - self.n_ctx, []
            for p in self.pending:
                if cut > 0:
                    kept.append(p[:cut])
                cut -= p.shape[0]
            self.pending = kept
        else:
            self.n_ctx, self.pending = n, []

    def sync(self, tokens, feats, base, verified):
        """Main-model features ``feats`` (len(tokens), n_layers * hidden) for the tokens at positions ``base ..``.

        ``verified=False`` marks fast-mode context; the next ``verified=True`` call first drops all of it.
        """
        assert feats is not None, "DFlash-2 needs the main model's hidden states"
        if verified:
            if self.snap is not None:  # drop the provisional context added since the last verified point
                self._truncate(self.snap)
                self.snap = None
        elif self.snap is None:
            self._flush()  # what is pending here is verified
            self.snap = self.n_ctx
        self._truncate(base)  # a no-op in the chain: ``base`` is always the current context length
        self.pending.append(feats)

    def drop_provisional(self):
        """Forget the provisional context added since the last verified point (exact, see the class notes).

        ``sync(..., True)`` does the same before it adds verified context; this is for a caller that has no
        verified context to add yet (a probe that tries several provisional contexts from one position).
        """
        if self.snap is not None:
            self._truncate(self.snap)
            self.snap = None

    @torch.no_grad()
    def draft(self, anchor: int, n: int = 0):
        """One drafter pass: (draft tokens (block - 1,), 1, block)."""
        self._flush()
        ids = torch.tensor([int(anchor)] + [self.mask_id] * (self.block - 1), device=_dev_dtype(self.embed)[0])
        pos = torch.arange(self.n_ctx, self.n_ctx + self.block, device=self.dev)
        rows = self._rows()
        hidden = self.model(
            self._embed_raw(ids) if self.raw_embed else self.embed(ids),
            pos,
            None if self.kv is None else self.kv[:, :, :rows],
            torch.arange(self.off, self.n_ctx, device=self.dev),
        )
        self.last_hidden = hidden  # for inspection
        tokens, cand, scores = self.model.propose(hidden, anchor, self.head, return_lattice=True)
        self._keep_lattice(tokens, cand, scores)
        return tokens.cpu(), 1, self.block

    # -- candidate lattice of the last pass ------------------------------------- #
    def _keep_lattice(self, tokens, cand, scores):
        """Remember the last pass (on the CPU): candidates (E, K) and scores (E, K, K) [slot, previous, candidate].

        ``last_conf[e]`` is the softmax probability of the drafted token of slot e among that slot's candidates,
        given the token drafted before it.  Without a candidate selector there is no lattice (all None).
        """
        self.last_cand = self.last_scores = self.last_conf = None
        if scores is None:
            return
        tokens, cand, scores = tokens.cpu(), cand.cpu(), scores.cpu()
        idx, conf = 0, []
        for e in range(cand.shape[0]):
            row = scores[e, idx]
            hit = (cand[e] == tokens[e]).nonzero()
            idx = int(hit[0]) if hit.numel() else int(row.argmax())
            conf.append(row.softmax(-1)[idx])
        self.last_cand, self.last_scores, self.last_conf = cand, scores, torch.stack(conf).float()

    def continuation(self, slot: int, token: int) -> torch.Tensor:
        """The greedy walk for the slots after ``slot`` of the last pass, given that ``token`` was chosen at ``slot``.

        Costs no pass.  Empty if ``token`` is not among that slot's candidates (or there is no lattice).
        """
        cand, scores, out = self.last_cand, self.last_scores, []
        if cand is not None and 0 <= slot < cand.shape[0]:
            hit = (cand[slot] == int(token)).nonzero()
            if hit.numel():
                idx = int(hit[0])
                for e in range(slot + 1, cand.shape[0]):
                    idx = int(scores[e, idx].argmax())
                    out.append(int(cand[e, idx]))
        return torch.tensor(out, dtype=torch.long)


def load_dflash2(path, main_model, target_token_params: int, device=None, dtype=torch.bfloat16) -> DFlash2Drafter:
    """The checkpoint at ``path`` as a drafter for ``cascade.Chain`` (dense weights: about 5.5 GB in bfloat16).

    The drafter only proposes tokens, so it runs in bfloat16 whatever precision the main model uses.
    """
    dev, _ = _dev_dtype(main_model.get_output_embeddings())
    model = DFlash2Model.from_checkpoint(path, device=device or dev, dtype=dtype)
    return DFlash2Drafter(model, main_model, target_token_params)
