"""Loading helpers shared by the scripts."""
from __future__ import annotations

import re

import torch

from .nvfp4 import is_nvfp4_dir, load_glimmer_nvfp4


def load_lm(path: str, dtype: str = "auto", device: str | None = None):
    """Load a causal LM + tokenizer.  Muse Glimmer loads through its own class; everything else via Auto.

    A local directory holding an NVFP4 ModelOpt checkpoint (Muse Glimmer 1.5 4-bit) takes the packed-weight path.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if is_nvfp4_dir(path):  # Muse Glimmer 1.5 NVFP4 (ModelOpt) checkpoint: packed 4-bit weights, dequantized inside forward
        from transformers import AutoTokenizer

        act = torch.float32 if dtype == "auto" else getattr(torch, dtype)  # activation precision; see nvfp4.py
        model = load_glimmer_nvfp4(path, device, dtype=act, log=lambda *a: print(*a, flush=True))
        return model, AutoTokenizer.from_pretrained(path)
    kw = {}
    if dtype != "auto":
        kw["dtype"] = getattr(torch, dtype)
    elif device == "cuda":
        kw["dtype"] = torch.bfloat16
    cfg = AutoConfig.from_pretrained(path)
    if cfg.model_type == "muse_glimmer":
        from transformers import MuseGlimmerForConditionalGeneration as Cls
    else:
        Cls = AutoModelForCausalLM
    if device == "cuda":
        kw["device_map"] = "auto"
    model = Cls.from_pretrained(path, **kw).eval()
    if device != "cuda":
        model.to(device)
    tok = AutoTokenizer.from_pretrained(path)
    return model, tok


def load_drafter(path: str, main_model, target_token_params: int, device: str | None = None):
    """A drafter for the chain: Glimmer's DFlash assistant, or any small causal LM sharing the tokenizer."""
    import json
    from pathlib import Path

    from .cascade import CausalLMDrafter, DFlashDrafter

    local = Path(path) / "config.json"
    if local.is_file() and "DFlash2DraftModel" in (json.loads(local.read_text()).get("architectures") or []):
        # DFlash-2 (Muse Glimmer 1.5): transformers has no class for it; dflash2.py is a port of the SGLang reference
        from .dflash2 import load_dflash2

        return load_dflash2(path, main_model, target_token_params, device)
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(path)
    main_p = next(main_model.parameters())
    if cfg.model_type == "muse_glimmer_assistant":
        from transformers import MuseGlimmerAssistantModel

        asst = MuseGlimmerAssistantModel.from_pretrained(path, dtype=main_p.dtype).eval().to(device or main_p.device)
        return DFlashDrafter(asst, main_model, target_token_params)
    from transformers import AutoModelForCausalLM

    small = AutoModelForCausalLM.from_pretrained(path, dtype=main_p.dtype).eval().to(device or main_p.device)
    return CausalLMDrafter(small, target_token_params)


def clean_wikitext(text: str) -> str:
    """Undo the tokenisation artefacts of the classic WikiText dumps."""
    text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".").replace("<unk>", "unknown")
    text = re.sub(r" ([.,;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[$]) ", r"\1", text)
    text = text.replace(" 's", "'s").replace(" n't", "n't").replace(' " ', ' "')
    return re.sub(r"\n\s*\n", "\n", text)


def encode_file(tok, path: str, max_chars: int | None = None) -> torch.Tensor:
    with open(path, encoding="utf-8") as f:
        text = f.read() if max_chars is None else f.read(max_chars)
    if "@-@" in text:
        text = clean_wikitext(text)
    return torch.tensor(tok(text, add_special_tokens=False)["input_ids"], dtype=torch.long)
