"""Structural checks against the real Muse Glimmer layer code, using tiny randomly initialised models.

Random weights say nothing about quality, but they do prove the plumbing:
  * the routed blocks attach to Glimmer's text layers (and not its vision tower),
  * full mode is bit-identical to the stock model,
  * every chain variant reproduces the stock greedy output, including past the
    sliding-attention window, and
  * our driver for the shipped DFlash drafter proposes exactly the tokens that
    transformers' own DFlash candidate generator proposes.

Run:  python tests/test_glimmer_structure.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_moe.cascade import Chain, DFlashDrafter  # noqa: E402
from glimmer_moe.mlp import MoE  # noqa: E402


def tiny():
    from transformers import (
        MuseGlimmerAssistantConfig,
        MuseGlimmerAssistantModel,
        MuseGlimmerConfig,
        MuseGlimmerForConditionalGeneration,
    )

    torch.manual_seed(0)
    text = dict(
        vocab_size=512, hidden_size=64, intermediate_size=192, num_hidden_layers=8, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, sliding_window=16, max_position_embeddings=512,
        bos_token_id=0, eos_token_id=1, pad_token_id=2, initializer_range=0.2,
    )
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)
    cfg = MuseGlimmerConfig(text_config=text, vision_config=vision, out_hidden_size=128, projector_hidden_size=64,
                            image_token_id=510, video_token_id=509)
    model = MuseGlimmerForConditionalGeneration(cfg).eval()
    acfg = MuseGlimmerAssistantConfig(
        hidden_size=64, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, sliding_window=16, max_position_embeddings=512, block_size=8, mask_token_id=511,
        target_layer_ids=[1, 3, 5], bos_token_id=0, eos_token_id=1, pad_token_id=2,
    )
    asst = MuseGlimmerAssistantModel(acfg).eval()
    return model, asst


@torch.no_grad()
def main():
    model, asst = tiny()
    prompt = torch.randint(3, 500, (24,))
    N = 72  # well past the 16-token sliding window
    gen = dict(max_new_tokens=N, do_sample=False, eos_token_id=None, pad_token_id=2)
    ref = model.generate(prompt[None], **gen)[0]
    ref_logits = model(input_ids=ref[None]).logits

    # transformers' own DFlash path, recording what its drafter proposes
    from transformers.generation.candidate_generator import DFlashTokenCandidateGenerator as CG

    hf_drafts, orig = [], CG.get_candidates

    def spy(self, input_ids, *a, **k):
        cand, logits = orig(self, input_ids, *a, **k)
        if cand.shape[1] > input_ids.shape[1]:
            hf_drafts.append(cand[0, input_ids.shape[1]:].tolist())
        return cand, logits

    CG.get_candidates = spy
    try:
        hf = model.generate(prompt[None], assistant_model=asst, speculation_type="dflash", **gen)[0]
    finally:
        CG.get_candidates = orig
    print("transformers DFlash output == greedy:", torch.equal(hf, ref))

    moe = MoE(model, n_groups=8)
    names = [n for n, _ in model.named_modules() if n.endswith(".mlp.orig")]
    assert len(moe.blocks) == 8 and all("language_model" in n for n in names), names
    print("attached to", len(moe.blocks), "text feed-forward blocks; vision tower untouched")
    assert torch.equal(model(input_ids=ref[None]).logits, ref_logits)
    print("full mode bit-identical to stock: True")
    print(f"feed-forward share of per-token weights (tiny config): {moe.p_mlp / moe.p_token:.2f}")

    # give the routers something non-trivial so fast mode really differs
    for b in moe.blocks:
        b.router_w = torch.randn_like(b.router_w)

    def run(name, **kw):
        out, led = Chain(model, moe, **kw).generate(prompt, max_new_tokens=N)
        ok = torch.equal(out, ref)
        s = led.summary()
        print(f"{name:26s} identical={ok}  full={s['full_passes']} fast={s['fast_passes']} draft={s['draft_passes']}")
        assert ok, name
        return led

    D = lambda: DFlashDrafter(asst, model, moe.p_token)  # noqa: E731
    run("plain")
    drafts = []
    d0 = D()
    orig_draft = d0.draft
    d0.draft = lambda a, n: (lambda r: (drafts.append(r[0].tolist()), r)[1])(orig_draft(a, n))
    run("dflash + full", drafter=d0)
    same = sum(a == b for a, b in zip(drafts, hf_drafts))
    print(f"drafter proposals identical to transformers' DFlash: {same}/{min(len(drafts), len(hf_drafts))}")
    assert same == min(len(drafts), len(hf_drafts)) and same > 5
    run("fast + full (self)", fast=dict(keep=4), chunk=6)
    run("dflash + fast + full", drafter=D(), fast=dict(keep=4), chunk=12)
    run("dflash + fast(pass) + full", drafter=D(), fast=dict(keep=4, scope="pass"), chunk=12)
    with moe.fast(4):
        assert not torch.equal(model(input_ids=ref[None]).logits, ref_logits)
    print("fast mode really differs from full mode: True")
    print("ALL OK")


if __name__ == "__main__":
    main()
