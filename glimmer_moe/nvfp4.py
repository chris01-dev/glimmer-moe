"""Muse Glimmer 1.5 NVFP4 (NVIDIA ModelOpt) checkpoints, run as W4A16 without ever holding a dense copy.

Layout of a quantized linear in the checkpoint (verified from the safetensors headers):

    weight          uint8   (out, in / 2)    two FP4 E2M1 codes per byte, low nibble = even input index
    weight_scale    e4m3    (out, in / 16)   one FP8 scale per block of 16 weights along the input axis
    weight_scale_2  float32 scalar           per-tensor scale (amax / 2688)

    dense[o, i] = e2m1(code[o, i]) * weight_scale[o, i // 16] * weight_scale_2

The packed tensors stay on the GPU (about 15 GB for the 52 text layers) and each linear is
dequantized inside ``forward``.  The activation scales (``input_scale``) are ignored: activations are
not quantized, which the model card allows (W4A16).

Activation precision is a switch.  ``float32`` (default here) evaluates the 4-bit weights exactly; the
logits then do not depend on how a sequence is split into passes (differences around 1e-4), so "identical
greedy output" can be tested.  ``bfloat16`` is what W4A16 engines run: the dense weight is rounded once to
bfloat16, and logits move by up to a few units between pass shapes, with exact ties between the top two
tokens on about 2.6% of positions (measured), so greedy output is only defined up to those ties.
"""
from __future__ import annotations

import json
import struct
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # magnitude for the low 3 bits; bit 3 is the sign
_LUTS: dict = {}


def e4m3_table() -> torch.Tensor:
    """All 256 FP8 E4M3 (fn) values as float32."""
    b = torch.arange(256)
    e, m = (b >> 3) & 15, (b & 7).float()
    v = torch.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * torch.pow(2.0, (e - 7).float()))
    v = torch.where(b >= 128, -v, v)
    v[0x7F] = v[0xFF] = float("nan")
    return v


def _luts(device):
    key = str(device)
    if key not in _LUTS:
        mag = torch.tensor(E2M1)
        val = torch.cat([mag, -mag])  # 16 codes
        b = torch.arange(256)
        pair = torch.stack([val[b & 15], val[b >> 4]], -1)  # byte -> (first weight, second weight)
        _LUTS[key] = (pair.to(device), val.to(device), e4m3_table().to(device))
    return _LUTS[key]


def dequant(packed, scale, scale2, rows=None, cols=None, dtype=torch.bfloat16):
    """Dense weights from packed NVFP4.  ``rows`` / ``cols`` (index tensors) select a subset first, so the cost
    is proportional to what is asked for."""
    pair, val, e4 = _luts(packed.device)
    if isinstance(rows, slice):
        packed, scale = packed[rows], scale[rows]
    elif rows is not None:
        packed, scale = packed.index_select(0, rows), scale.index_select(0, rows)
    if cols is None:
        o, half = packed.shape
        v = F.embedding(packed.int(), pair)  # (o, in/2, 2) float32
        s = F.embedding(scale.int(), e4[:, None]).squeeze(-1) * scale2  # (o, in/16)
        return v.view(o, half // 8, 16).mul_(s[..., None]).view(o, half * 2).to(dtype)
    byte = packed.index_select(1, cols >> 1)
    code = torch.bitwise_right_shift(byte, ((cols & 1) * 4).to(torch.uint8)[None]) & 15
    v = F.embedding(code.int(), val[:, None]).squeeze(-1)
    s = F.embedding(scale.index_select(1, cols >> 4).int(), e4[:, None]).squeeze(-1) * scale2
    return v.mul_(s).to(dtype)


def quantize_nvfp4(w: torch.Tensor):
    """Round a dense (out, in) weight to NVFP4 -> (packed, scale, scale2).  Simple nearest rounding; used by the tests
    to make small packed models (the real checkpoints come already quantized)."""
    o, i = w.shape
    assert i % 16 == 0
    w = w.float()
    scale2 = (w.abs().max().clamp_min(1e-12) / 2688.0).reshape(())
    blocks = w.view(o, i // 16, 16)
    want = blocks.abs().amax(-1) / (6.0 * scale2)  # block scale that maps the block's largest weight to 6
    table = e4m3_table()[:127]  # non-negative codes
    scale = (want[..., None] - table).abs().argmin(-1).clamp_min(1).to(torch.uint8)
    s = table[scale.long()] * scale2
    mag = torch.tensor(E2M1)
    code = ((blocks / s[..., None]).abs()[..., None] - mag).abs().argmin(-1)
    code = (code + 8 * (blocks < 0)).to(torch.uint8).view(o, i)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed, scale, scale2


class _RecomputeLinear(torch.autograd.Function):
    """``x @ W.T`` for a constant packed ``W``, without keeping the dense ``W`` alive for backward."""

    @staticmethod
    def forward(ctx, x, mod, rows, cols):
        ctx.mod, ctx.rows, ctx.cols = mod, rows, cols
        return F.linear(x, mod.dense(rows, cols))

    @staticmethod
    def backward(ctx, g):
        w = ctx.mod.dense(ctx.rows, ctx.cols)
        return g @ w, None, None, None


class PackedLinear(nn.Module):
    """A bias-free linear layer whose weight is stored as packed NVFP4."""

    def __init__(self, packed, scale, scale2, dtype=torch.bfloat16):
        super().__init__()
        self.register_buffer("packed", packed, persistent=False)
        self.register_buffer("scale", scale, persistent=False)
        self.register_buffer("scale2", scale2.reshape(()).float(), persistent=False)
        self.out_features, self.in_features = packed.shape[0], packed.shape[1] * 2
        self.bias = None
        self.dtype = dtype
        self.row_chunk = None  # dequantize this many output rows at a time in forward (bounds memory for the output head)

    @property
    def logical_numel(self) -> int:
        return self.out_features * self.in_features

    @property
    def device(self):
        return self.packed.device

    def dense(self, rows=None, cols=None):
        return dequant(self.packed, self.scale, self.scale2, rows, cols, self.dtype)

    @property
    def weight(self):  # for generic code; costs one dequantization per access
        return self.dense()

    def linear(self, x, rows=None, cols=None):
        if x.requires_grad:
            return _RecomputeLinear.apply(x, self, rows, cols)
        return F.linear(x, self.dense(rows, cols))

    def forward(self, x):
        if self.row_chunk is None:
            return self.linear(x)
        if x.requires_grad:
            return torch.cat([self.linear(x, rows=slice(a, a + self.row_chunk)) for a in range(0, self.out_features, self.row_chunk)], -1)
        out = x.new_empty(*x.shape[:-1], self.out_features, dtype=self.dtype)
        for a in range(0, self.out_features, self.row_chunk):
            out[..., a : a + self.row_chunk] = F.linear(x, self.dense(rows=slice(a, a + self.row_chunk)))
        return out

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, nvfp4"


class PackedEmbedding(nn.Module):
    """Token embedding stored as packed NVFP4; rows are dequantized on lookup."""

    def __init__(self, packed, scale, scale2, embed_norm=None, dtype=torch.bfloat16):
        super().__init__()
        self.register_buffer("packed", packed, persistent=False)
        self.register_buffer("scale", scale, persistent=False)
        self.register_buffer("scale2", scale2.reshape(()).float(), persistent=False)
        self.num_embeddings, self.embedding_dim = packed.shape[0], packed.shape[1] * 2
        self.embed_norm = embed_norm if embed_norm is not None else nn.Identity()
        self.dtype = dtype

    @property
    def logical_numel(self) -> int:
        return self.num_embeddings * self.embedding_dim

    @property
    def weight(self):  # only meaningful for ``.device``; the dense table is never materialised
        return self.packed

    def forward(self, input_ids):
        flat = input_ids.reshape(-1)
        rows = dequant(self.packed, self.scale, self.scale2, rows=flat, dtype=self.dtype)
        return self.embed_norm(rows.view(*input_ids.shape, self.embedding_dim))


def n_weights(module: nn.Module) -> int:
    """Number of (logical) weights in a module: ordinary parameters plus packed tensors at their dense size."""
    n = sum(p.numel() for p in module.parameters())
    return n + sum(m.logical_numel for m in module.modules() if isinstance(m, (PackedLinear, PackedEmbedding)))


# --------------------------------------------------------------------------- #
# Reading safetensors without the library (it would need the fp8 dtype; we want the raw bytes)
# --------------------------------------------------------------------------- #
_NP = {"U8": np.uint8, "F8_E4M3": np.uint8, "F32": np.float32, "BF16": np.int16, "F16": np.float16, "I64": np.int64}


class SafetensorsDir:
    """All tensors of the ``*.safetensors`` files in a directory, read lazily through memory maps."""

    def __init__(self, path):
        self.index = {}
        self._mm = {}
        for f in sorted(Path(path).glob("*.safetensors")):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                head = json.loads(fh.read(n))
            head.pop("__metadata__", None)
            for k, v in head.items():
                self.index[k] = (f, 8 + n, v)

    def __contains__(self, k):
        return k in self.index

    def keys(self):
        return self.index.keys()

    def info(self, k):
        return self.index[k][2]

    def get(self, k, device="cpu"):
        f, base, v = self.index[k]
        if f not in self._mm:
            self._mm[f] = np.memmap(f, mode="r")
        a, b = v["data_offsets"]
        arr = np.frombuffer(self._mm[f], dtype=_NP[v["dtype"]], count=(b - a) // np.dtype(_NP[v["dtype"]]).itemsize, offset=base + a)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the memory map is read-only; the tensor is copied to the device right away
            t = torch.from_numpy(np.array(arr, copy=True) if arr.nbytes < 1 << 20 else arr).reshape(v["shape"])
        if v["dtype"] == "BF16":
            t = t.view(torch.bfloat16)
        return t.to(device)

    def close(self):
        self._mm.clear()


def _packed(st: SafetensorsDir, name: str, device):
    w, s, s2 = st.get(name + ".weight", device), st.get(name + ".weight_scale", device), st.get(name + ".weight_scale_2")
    assert st.info(name + ".weight")["dtype"] == "U8" and st.info(name + ".weight_scale")["dtype"] == "F8_E4M3", name
    assert w.shape[1] * 2 == s.shape[1] * 16, name
    return w, s, s2.reshape(()).to(device)


def load_glimmer_nvfp4(path: str, device: str = "cuda", dtype=torch.float32, log=None):
    """Build transformers' Muse Glimmer text model around the packed 4-bit weights (vision tower dropped).

    ``dtype`` is the activation precision: float32 (exact evaluation of the 4-bit weights) or bfloat16 (W4A16).
    """
    import warnings

    from accelerate import init_empty_weights
    from transformers import AutoConfig, MuseGlimmerForConditionalGeneration

    cfg = AutoConfig.from_pretrained(path)
    with init_empty_weights(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MuseGlimmerForConditionalGeneration(cfg)
    core = model.model
    core.vision_tower = core.vision_adapter = core.vision_projection = None  # text only
    st = SafetensorsDir(path)
    lm = core.language_model
    pre = "model.language_model."

    for name, mod in list(lm.named_modules()):
        if isinstance(mod, nn.Linear):
            parent = lm.get_submodule(name.rpartition(".")[0])
            setattr(parent, name.rpartition(".")[2], PackedLinear(*_packed(st, pre + name, device), dtype=dtype))
    lm.embed_tokens = PackedEmbedding(*_packed(st, pre + "embed_tokens", device), embed_norm=lm.embed_tokens.embed_norm, dtype=dtype)
    for name, p in list(lm.named_parameters()):  # what is left are the (unquantized) norm weights
        parent = lm.get_submodule(name.rpartition(".")[0])
        setattr(parent, name.rpartition(".")[2], nn.Parameter(st.get(pre + name, device).to(dtype), requires_grad=False))

    w, s, s2 = _packed(st, "lm_head", device)
    if dtype == torch.bfloat16:  # the head runs on every pass: keep it dense (2.7 GB) rather than re-dequantizing 1.3B weights
        head = nn.Linear(w.shape[1] * 2, w.shape[0], bias=False, device="meta")
        dense = torch.empty(w.shape[0], w.shape[1] * 2, dtype=dtype, device=device)
        for a in range(0, w.shape[0], 16384):
            dense[a : a + 16384] = dequant(w[a : a + 16384], s[a : a + 16384], s2, dtype=dtype)
        head.weight = nn.Parameter(dense, requires_grad=False)
        model.lm_head = head
        del w, s
    else:  # a dense float32 head would be 5.4 GB: keep it packed and dequantize it in pieces on every pass
        model.lm_head = PackedLinear(w, s, s2, dtype=dtype)
        model.lm_head.row_chunk = 16384
    st.close()
    left = [n for n, p in model.named_parameters() if p.is_meta]
    assert not left, f"unloaded parameters: {left[:5]}"
    if log:
        log(f"loaded {n_weights(lm) / 1e9:.2f}B text weights (packed NVFP4) + output head, activations {str(dtype).split('.')[-1]}; "
            f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB on {device}")
    return model.eval()


def is_nvfp4_dir(path: str) -> bool:
    cfg = Path(path) / "config.json"
    if not cfg.is_file():
        return False
    q = json.loads(cfg.read_text()).get("quantization_config") or {}
    return q.get("quant_method") == "modelopt"
