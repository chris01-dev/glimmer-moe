# glimmer-moe

**This is an experiment.** The question: can regrouping a dense model's feed-forward neurons into routed experts, with no change to the weights, make Muse Glimmer 1.5 decode faster on one RTX 5090? **Result: not on this setup; the model's own drafter + full pair stays ahead.** On the real Muse Glimmer 1.5 (official 4-bit release) on an RTX 5090, a fast mode made by regrouping the feed-forward neurons into routed experts agrees with the full model on only 70% of tokens at 50% of the experts and 50% at 25%, where about 98% and 95% are needed just to tie, so the three-step chain ran 2.4 to 3.2 times slower than the drafter + full pair Glimmer already ships with (which is 2.9 times faster than plain decoding here), and still 2.2 times slower after training a small add-on for fast mode. The mechanics work exactly as designed (full mode is bit-identical, and every chain run reproduced plain greedy output, 20 of 20 prompts), but the speed-up comes from the drafter, not from the experts.

> **Stage 2 (19 Dec 2026): a second round inside the same design gives the same result.** Better selection, a longer-trained fast mode and a leaner chain were all measured on the real model. The best MoE chain gets to 0.92 of drafter + full's speed by the cost model (0.88 wall-clock), and only by calling fast mode as rarely as possible. The reason is measured directly: where the drafter's guess is wrong, fast mode has the right token 29 to 38% of the time, and it would need roughly 55 to 95% or more to pay for its own pass. Section 7 has the numbers; `HANDOFF.md` is a complete brief for anyone who wants to continue.

> **Stage 3 (19 Dec 2026): a "context-refresh bridge" for the lossless chain is worth about 1 to 2% at best.** The proposal, made from `HANDOFF.md`: when a whole drafted block looks right, run a cheap fast pass without the output head so the drafter can draft a second block before the full pass. Replayed on the recorded traces it clears the proposal's own bar when drafts are counted one by one, but in the order a real chain meets them the drafter gets a whole block right at only about 3% of cycle starts, and the gain is +0.3 to +0.5% for one stream (+0.9 to +1.6% on top of a candidate-tree chain) with a gate that could be built, and +2 to +4% with a gate that knows the answer in advance. Section 8.
>
> **Stage 4 (19 Dec 2026): with the rule relaxed to "near-lossless", Lazy-KV consensus verification ties drafter + full at best, and the MoE is not what helps.** For this stage output no longer has to be identical to plain greedy (target: 98.5 to 99.5% of tokens equal to the full model's own choice, at most 0.05 nats per token worse under the full model). In the new chain, tokens on which the drafter and fast mode agree are emitted with no full pass, and a full pass runs only when they are stuck. Measured on the real model, 20 prompts x 128 tokens: the one setting that meets the quality target reaches 3.27x plain against 3.32x for drafter + full (0.99x; 0.98x on the clock), and it gets there by running fast mode in only 20% of the cycles. The settings the trace sweep picked run at 0.88x to 0.90x and miss the quality target. With fast mode switched off and the drafter's own confidence used in its place, the same tolerance gives 1.02x at 99.7% agreement and 1.03x at 99.1% (10 prompts), better on both counts. Section 9.

## At a glance

| | |
|---|---|
| ![How the experts are made and chained](docs/figures/architecture.png) | ![Measured decode speed against plain greedy](docs/figures/decode_speed.png) |
| ![The two bars the fast mode has to clear](docs/figures/why_it_does_not_pay.png) | ![Draft, fast check, full verify](docs/figures/chain.png) |

All numbers in these figures are measured on the real model; the sections below give the full tables.

## What was tested

The idea: without changing any weights, regroup each layer's feed-forward neurons into "experts" by which ones fire together, and train a tiny router that picks a few groups per token. Router on = fast mode (cheaper, slightly worse). Everything on = the normal model, bit for bit. Then chain them: a drafter guesses tokens, fast mode throws out bad guesses, the full model verifies a chunk in one pass. Output must equal normal greedy decoding, with more tokens approved per full pass.

**"Normal Glimmer" here means** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (the official 4-bit release; the 60 GB full-precision weights do not fit a 5090), text only, every weight on, greedy decoding, run in this same PyTorch harness. The 4-bit weights stay packed on the GPU (14.9 GiB) and each layer is unpacked inside forward. Activation scales in the checkpoint are ignored (activations are not quantized, which the model card allows). Activations run in **float32** for the main results and in BF16 for a cross-check; the reason is in [Decisions](#decisions).

Setup: RTX 5090 32 GB, Windows 11, torch 2.16.0 (CUDA 13.2 build), transformers 5.27.1. In this harness plain greedy decoding runs at about 2.5 tokens/s, because every pass unpacks all 26.5B weights. That is slow in absolute terms, but it makes a pass cost what the cost model says it costs: the share of weights it reads.

## Results

Every number below is **measured** on the real model unless its column says **modelled**. Modelled numbers come from `glimmer_moe/economics.py`, which assumes the drafter's guesses are accepted 85% of the time.

### 1. Loader and exactness (measured)

| Check | Result |
|---|---|
| Unpacking of the 4-bit format against an independent reference formula, on real weights | bit-identical |
| Perplexity on WikiText-2 test (4 x 256 tokens, BF16 run) | 11.3 |
| Greedy output on chat-templated prompts | coherent |
| Experts attached, everything on, vs the unpatched model: logits on 3,864 tokens of prose, code and chat | **bit-identical** |
| Same after loading the trained experts (groups, routers, means) | **bit-identical** |
| Fast mode with every expert switched on | **bit-identical** |
| The chain's KV-cache path (prompt, then 16-token chunks) | **bit-identical** |
| The full model against itself with a chunk fed as 16 tokens or as 2 x 8 (4-bit weights, float32) | same top token on 100% of 13,568 tokens |

### 2. Ceilings before any training (measured; last two columns modelled)

Agreement = how often fast mode's top token is the full model's top token, when fast mode runs only a 16-token chunk on top of an exact prefix (the chain's setting). "Oracle" rows choose with hindsight, so no router can beat them. Oracle groups = the best of the 128 co-firing groups per layer; oracle neurons = the best individual neurons, the ceiling for *any* grouping. Per-pass = one shared choice for the 16 tokens of a pass. Held-out data: 13,568 tokens (prose 4,608, code 4,608, the model's own chat output 4,352).

| Fast mode | Cost of one fast pass (share of a full pass) | Agreement with the full model | prose | code | chat | Leading tokens matched, of 16 | Agreement needed to tie (modelled) | ...to be 20% faster (modelled) |
|---|---|---|---|---|---|---|---|---|
| oracle groups 0.5 | 0.98 | **0.760** | 0.733 | 0.804 | 0.743 | 4.2 | never | never |
| oracle groups 0.5 per-pass | 0.61 | **0.731** | 0.687 | 0.795 | 0.710 | 4.1 | 0.986 | 0.996 |
| oracle neurons 0.5 | 0.61 | **0.948** | 0.945 | 0.958 | 0.941 | 11.0 | 0.986 | 0.996 |
| oracle groups 0.25 | 0.88 | **0.553** | 0.516 | 0.629 | 0.511 | 2.0 | 0.999 | never |
| oracle groups 0.25 per-pass | 0.42 | **0.510** | 0.457 | 0.625 | 0.443 | 1.9 | 0.968 | 0.983 |
| oracle neurons 0.25 | 0.41 | **0.868** | 0.860 | 0.888 | 0.854 | 6.8 | 0.967 | 0.983 |
| oracle groups 0.125 | 0.69 | **0.315** | 0.290 | 0.375 | 0.278 | 0.9 | 0.991 | 0.999 |
| oracle groups 0.125 per-pass | 0.32 | **0.285** | 0.265 | 0.363 | 0.223 | 0.9 | 0.955 | 0.973 |
| oracle neurons 0.125 | 0.32 | **0.748** | 0.728 | 0.793 | 0.721 | 4.1 | 0.954 | 0.973 |
| skip 21 of 52 layers | 0.62 | **0.004** | 0.004 | 0.003 | 0.003 | 0.0 | 0.987 | 0.996 |
| skip 32 of 52 layers | 0.42 | **0.005** | 0.003 | 0.005 | 0.007 | 0.0 | 0.968 | 0.983 |
| skip 37 of 52 layers | 0.32 | **0.003** | 0.002 | 0.003 | 0.005 | 0.0 | 0.956 | 0.974 |

- Picking the best individual neurons with hindsight gives 0.948 / 0.868 / 0.748. Break-even needs 0.986 / 0.967 / 0.954. **No way of choosing which existing neurons to run can reach break-even at these budgets.**
- The best possible groups are far lower still. A token's feed-forward output is spread over about 58 of the 128 groups, so there is no small set of experts that carries it.
- Per-token routing does not save weights in a multi-token pass: 16 tokens that each pick half the groups touch 97% of them (cost 0.98). Only per-pass routing is cheap.
- Skipping layers at the same cost is useless on this model (under 1% agreement). The oracle rows use the same budget in every layer.

### 3. The trained router (measured; last two columns modelled)

Experts built as `scripts/build_experts.py` does, on 235,344 calibration tokens (prose 87,720, code 87,720, the model's own chat-formatted output 59,904): 52 layers x 128 groups of 156 neurons, routers of 44.3M weights in total, per-layer budgets. Same held-out data as above. "uniform" = the same budget in every layer instead of the per-layer budgets.

| Fast mode | Cost of one fast pass (share of a full pass) | Agreement with the full model | prose | code | chat | Leading tokens matched, of 16 | Agreement needed to tie (modelled) | ...to be 20% faster (modelled) |
|---|---|---|---|---|---|---|---|---|
| router 0.5 | 0.85 | **0.761** | 0.680 | 0.822 | 0.781 | 4.6 | 0.998 | never |
| router 0.5 per-pass | 0.61 | **0.702** | 0.607 | 0.793 | 0.707 | 3.8 | 0.986 | 0.996 |
| router 0.5 uniform | 0.97 | **0.717** | 0.663 | 0.785 | 0.702 | 3.9 | never | never |
| router 0.5 uniform per-pass | 0.61 | **0.679** | 0.608 | 0.768 | 0.660 | 3.4 | 0.986 | 0.996 |
| router 0.25 | 0.77 | **0.572** | 0.497 | 0.684 | 0.532 | 2.4 | 0.995 | never |
| router 0.25 per-pass | 0.42 | **0.496** | 0.417 | 0.640 | 0.429 | 2.0 | 0.968 | 0.983 |
| router 0.25 uniform | 0.83 | **0.540** | 0.484 | 0.646 | 0.486 | 2.1 | 0.997 | never |
| router 0.25 uniform per-pass | 0.42 | **0.480** | 0.423 | 0.610 | 0.404 | 1.9 | 0.968 | 0.983 |
| router 0.125 | 0.62 | **0.374** | 0.343 | 0.471 | 0.304 | 1.3 | 0.987 | 0.996 |
| router 0.125 per-pass | 0.32 | **0.322** | 0.284 | 0.431 | 0.245 | 1.2 | 0.955 | 0.973 |

(At 12.5% the per-layer budget equals the uniform one.)

- The router is not the problem: it gets close to the best possible choice of groups (0.702 vs 0.731 per pass at 50%), and with per-layer budgets it even edges past the uniform-budget oracle per token (0.761 vs 0.760).
- The gap to break-even is large at every budget: **0.70 vs 0.986, 0.50 vs 0.968, 0.32 vs 0.955.**
- Whole-sequence agreement, the cost-model projection and the per-position numbers are in `results/*.json` and `RESULTS.md`.

### 4. BF16 cross-check (measured; last two columns of the first table modelled)

The same test with BF16 activations (W4A16, the setting the brief asked for), same experts, same held-out data:

| Fast mode | Cost of one fast pass (share of a full pass) | Agreement with the full model | prose | code | chat | Leading tokens matched, of 16 | Agreement needed to tie (modelled) | ...to be 20% faster (modelled) |
|---|---|---|---|---|---|---|---|---|
| router 0.5 | 0.85 | **0.761** | 0.676 | 0.826 | 0.784 | 4.7 | 0.998 | never |
| router 0.5 per-pass | 0.61 | **0.704** | 0.608 | 0.791 | 0.713 | 3.8 | 0.986 | 0.996 |
| router 0.25 | 0.77 | **0.572** | 0.500 | 0.677 | 0.539 | 2.4 | 0.995 | never |
| router 0.25 per-pass | 0.42 | **0.494** | 0.416 | 0.637 | 0.426 | 2.1 | 0.968 | 0.983 |
| router 0.125 | 0.62 | **0.374** | 0.344 | 0.470 | 0.304 | 1.2 | 0.987 | 0.996 |
| router 0.125 per-pass | 0.32 | **0.320** | 0.286 | 0.431 | 0.239 | 1.1 | 0.955 | 0.973 |
| full model, same pass again | 1.00 | **1.000** | 1.000 | 1.000 | 1.000 | 16.0 | - | - |
| full model, chunk fed as 2 x 8 | 1.00 | **0.995** | 0.994 | 0.995 | 0.995 | 15.3 | - | - |

- The router numbers are the same as in float32 to within 0.3 points, so the result does not depend on the activation precision.
- In BF16 the full model agrees with *itself* on only 99.5% of tokens when the same chunk is fed as 2 x 8 instead of 16 tokens, and only 92% of 16-token chunks come out identical. That is rounding, not the experts, and it is why the main runs use float32: in BF16 no fast mode, however good, could be shown to be lossless, and 99.5% is already below the 99.6% needed for a 20% gain at 50% of experts.

The chain in BF16, 6 prompts x 128 new tokens:

| Setup | Prompts | Output identical to plain greedy | Tokens approved per full pass | Passes full / fast / draft | Guesses accepted by full | Drafts accepted by fast | Cost-model speed-up | Tokens/s here | Wall-clock speed-up here |
|---|---|---|---|---|---|---|---|---|---|
| full model only | 20 | 20/20 | 1.00 | 2540 / 0 / 0 | n/a | n/a | 1.00x | 2.42 | 1.00x |
| drafter + full | 20 | 20/20 | 3.82 | 665 / 0 / 665 | 0.748 | n/a | 3.32x | 7.04 | 2.91x |
| drafter + fast 50% + full | 1 | 1/1 | 3.97 | 32 / 218 / 218 | 0.752 | 0.598 | 0.52x | 0.91 | 0.37x |
| drafter + fast 50% early handover + per-pass + full | 20 | 20/20 | 3.54 | 718 / 1303 / 1303 | 0.857 | 0.690 | 1.48x | 2.97 | 1.23x |
| drafter + fast 25% early handover + per-pass + full | 20 | 20/20 | 2.35 | 1083 / 1978 / 1978 | 0.722 | 0.587 | 1.15x | 2.17 | 0.90x |
| drafter + fast 25% early handover + per-pass, add-on + full | 20 | 20/20 | 2.87 | 886 / 1140 / 1140 | 0.860 | 0.679 | 1.65x | 3.19 | 1.32x |
| drafter + fast 50% early handover + per-pass, chunk 4 + full | 20 | 20/20 | 3.36 | 757 / 1054 / 1054 | 0.862 | 0.695 | 1.63x | 3.31 | 1.37x |
| drafter + fast 25% early handover + per-pass, chunk 4 + full | 20 | 20/20 | 2.34 | 1086 / 1627 / 1627 | 0.726 | 0.589 | 1.27x | 2.43 | 1.01x |
| fast 50% + full | 1 | 1/1 | 3.53 | 36 / 288 / 0 | 0.762 | n/a | 0.60x | 1.18 | 0.47x |
| fast 25% + full | 1 | 1/1 | 2.35 | 54 / 432 / 0 | 0.586 | n/a | 0.54x | 0.91 | 0.37x |

- **Every run reproduced plain greedy output exactly.**
- **Drafter + full: 2.9x faster than plain here, 3.3x by the cost model**, with 75% of drafted tokens accepted (the cost model assumed 85%; with the measured 75% it predicts 3.4x, close to the 3.3x counted).
- **The three-step chain is slower than drafter + full in every variant**: between 0.90x and 1.37x plain against 2.91x, including the trained add-on of section 6 (1.32x). It does not even approve more tokens per full pass once early handover is on (3.54 and 2.35 against 3.82).
- Without early handover and per-pass routing (one prompt so far) the chain does approve more tokens per full pass (3.97 against 2.95 for drafter + full on that prompt), which is what the idea predicts, but it needs 218 fast passes and 218 drafter passes for 32 full passes and ends at 0.37x plain.
- With the measured 75% draft acceptance, the agreement needed to tie drops to 0.976 / 0.946 / 0.924 at 50 / 25 / 12.5% (modelled). Measured agreement is 0.702 / 0.496 / 0.322.
- **A shorter chunk helps a little.** The cost model says 4 tokens is the best chunk length at this agreement; with it the chain reaches 1.37x plain at 50% and 1.01x at 25% (from 1.23x and 0.90x with 16).
- Fast + full without a drafter and the chain without early handover were stopped after one prompt each (rows with "1" in the Prompts column) to free the GPU for stage 2: both were far below drafter + full on that prompt, as the cost model predicts.

### 6. Trained fast mode (measured; last column modelled)

Because the untrained version does not break even, a small add-on was trained: 256 extra neurons per layer (266M weights, 1.0% of what a token reads) that run only in fast mode, so full mode stays bit-identical. It was trained for 900 steps (44,160 tokens, in 16-token chunks over an exact prefix) to match the full model's next-token distribution, with fast mode at 25% of experts and one choice per pass. Same held-out data as sections 2 and 3.

| Fast mode | Cost of one fast pass with the add-on | Agreement before | Agreement with the add-on | Leading tokens matched before | ...with the add-on | Agreement needed to tie (modelled) |
|---|---|---|---|---|---|---|
| router 0.5 | 0.87 | 0.761 | **0.764** | 4.6 | 4.6 | 0.998 |
| router 0.5 per-pass | 0.62 | 0.702 | **0.733** | 3.8 | 4.2 | 0.987 |
| router 0.25 | 0.79 | 0.572 | **0.653** | 2.4 | 3.1 | 0.996 |
| router 0.25 per-pass | 0.43 | 0.496 | **0.618** | 2.0 | 2.9 | 0.969 |
| router 0.125 | 0.65 | 0.374 | **0.556** | 1.3 | 2.3 | 0.989 |
| router 0.125 per-pass | 0.33 | 0.322 | **0.527** | 1.2 | 2.3 | 0.956 |

- **The add-on helps, and most where fast mode is cheapest: +12 points at 25% per pass (0.496 to 0.618), +20 points at 12.5% (0.322 to 0.527).** It was trained at 25% per pass; the other rows reuse it unchanged.
- **It is still nowhere near break-even** (0.969 and 0.956 at those two budgets).
- Training curve (on training chunks, so only a rough guide): KL to the full model 1.79 over the first 100 steps, 0.89 over the last 100; agreement 0.52 and 0.69. Training took 19 minutes.
- Memory: the 4-bit weights are re-unpacked in backward, so no dense copy of any layer is kept for autograd. What does grow is the attention graph (every layer keeps its keys and values for the whole context), so a training step is limited to 1,200 stream-tokens of context on this card. Peak GPU memory was 23.2 GiB.
- **In the chain** (table in section 5, last row) the add-on raises the 25% chain from 2.35 to 2.87 tokens per full pass and from 0.90x to 1.32x plain, with output still identical on 20 of 20 prompts. Drafter + full is at 2.91x.

### 7. Stage 2: trying to fix it inside the same design (measured unless marked modelled)

The rule for this stage: keep the MoE, keep base weights and full mode untouched, keep the output identical to plain greedy. Three levers were tried.

**a. Is there any selection left to gain? No.**

| Fast mode, one choice per pass | 50% | 25% | 12.5% |
|---|---|---|---|
| Trained router on the 128 groups (from section 3) | 0.702 | 0.496 | 0.322 |
| No router: the single neurons that mattered for the 16 tokens verified last | 0.707 | 0.517 | 0.321 |
| Ceiling: the best single neurons with hindsight, shared by the pass | 0.840 | 0.691 | 0.470 |

Sharing one choice across a pass is what makes a pass cheap, and it caps agreement at 0.84 / 0.69 / 0.47 for any grouping and any router.

**b. Can training carry it? It plateaus.**

| Add-on (extra neurons that run only in fast mode) | 50% | 25% | 12.5% |
|---|---|---|---|
| None | 0.702 | 0.496 | 0.322 |
| 256 neurons per layer, 900 end-to-end steps | 0.733 | 0.618 | 0.527 |
| the same, 1,800 steps | 0.739 | 0.629 | 0.538 |

Doubling the training bought one point. A twice larger add-on trained layer by layer (a much faster method, 388 tokens/s) removed only 9% of the error left by skipped experts in its first 40,000 tokens.

**c. Where exactly does fast mode fall short?** Recorded along the true sequence on 10 prompts (640 drafts), fast mode with the 1,800-step add-on:

| | Fast 12.5% (pass cost 0.33) | Fast 25% (pass cost 0.43) |
|---|---|---|
| Fast mode's top token is right, all positions | 0.574 | 0.674 |
| ...at the drafter's first wrong token (the only place a fast pass can help) | **0.287** | **0.377** |
| Needed there to tie drafter + full (modelled, three independent estimates) | 0.53 to 0.82 | 0.69 to above 0.97 |
| Fast mode is right there and the drafter's own 16 candidates do not contain the token | 0.040 | 0.061 |
| Speed against drafter + full if every disagreement were a free side branch for the full model (modelled) | 0.85x to 0.93x | 0.84x to 0.93x |

The full model already corrects the drafter's first wrong token for free in every cycle. A fast pass only pays if it corrects that token first, often enough to cover its own cost. It does not come close. The measured rows were reproduced to the digit by three independent reviewers who were asked to break the conclusion; the best they could construct for any use of fast mode was about a tie (1.0x to 1.1x with a gate that knows in hindsight when fast mode helps).

**d. The best chain policy, on the real model.** A replay of 2,304 chain policies on the traces picked: one fast pass per cycle at most, pad the chunk with unchecked guesses, let fast mode overrule the drafter only when it is confident, and skip fast mode when the drafter is confident.

<!-- stage2 table -->
| Setup | Prompts | Identical to plain greedy | Tokens per full pass | Fast passes per full pass | Cost-model speed-up | ...against drafter + full on the same prompts | Wall-clock speed-up |
|---|---|---|---|---|---|---|---|
| drafter + full | 20 | 20/20 | 3.82 | 0.00 | 3.32x | 1.00x | 2.91x |
| drafter + fast 25% per-pass, add-on, pad, trust 0.3, max rounds 1, skip 0.64 + full | 20 | 20/20 | 3.85 | 0.27 | 3.04x | 0.92x | 2.56x |
| drafter + fast 25% per-pass, add-on, pad, trust 0.3, max rounds 1 + full | 20 | 20/20 | 3.86 | 1.00 | 2.45x | 0.74x | 1.91x |
| drafter + fast 12.5% per-pass, add-on, pad, trust 0.1, max rounds 1, skip 0.64 + full | 20 | 20/20 | 3.79 | 0.28 | 3.05x | 0.92x | 2.58x |
<!-- end stage2 table -->

All outputs are identical to plain greedy. The best policy is the one that uses fast mode least (about one cycle in four), and it ends at 0.92 of drafter + full by the cost model at either budget; the replay had predicted 0.94 to 0.95.

**What the same measurements point to instead (not MoE, not run):** at the drafter's first wrong token, the right token is among the drafter's own 16 candidates 78.6% of the time. In this cost model extra candidates in a full pass are free, so letting the full model verify those as side branches is modelled at 1.3x to 1.6x over drafter + full. It needs multi-row verification, which this harness does not have yet. Any future MoE design has to beat that as well.

### 8. Stage 3: the context-refresh bridge (replayed on measured traces; real-model timings measured)

A proposal made from `HANDOFF.md`, still under the lossless rule. Today every cycle is one drafted block (15 tokens) and one full pass. The bridge adds a step for the rare case that the whole block is right: run a fast pass over the block that stops at the last layer the drafter reads and has no output head, hand its hidden states to the drafter, draft a second block, and let one full pass verify both.

What was built: the context-only pass (`Stream.feed_context`), its replay on the traces (`python -m glimmer_moe.chainsim <traces> --bridge`), and a probe for how well the drafter drafts from fast-mode context (`scripts/probe_bridge.py`, tested on tiny models, **not run on the real model**).

| The context-only fast pass on the real model (measured) | 12.5% of experts | 25% of experts |
|---|---|---|
| Layers run | 50 of 52, no output head | 50 of 52, no output head |
| Hidden states against an ordinary fast pass | bit-identical | bit-identical |
| Wall-clock against a full pass (0.483 s) | 0.45 | 0.57 |
| Cost model | 0.27 | 0.36 |
| Cosine to the exact hidden states, per layer the drafter reads | 0.86, 0.74, 0.62, 0.67, 0.67 | 0.86, 0.74, 0.72, 0.80, 0.75 |

| Replay on the traces (10 prompts, 640 drafts; modelled from measured traces, second block drafted from **exact** context) | One stream | With a one-level candidate tree |
|---|---|---|
| Drafts whose first 14 tokens are all right, positions spread evenly | 8.8% (43 of 490) | 12.2% |
| ...the same at the positions where a real chain starts a cycle | about 3% | about 3% |
| Tokens gained when that happens (a gate that knows in advance) | 4.2 | 4.8 |
| Best gate that could be built (fires on 12% of drafts): hit rate x tokens gained | 2.98 (2.6 to 2.9 on held-out prompts) | 3.55 (3.1 to 3.5 held out) |
| The proposal's bar for going on | 2.2 | 3.0 |
| Speed against the same chain without the bridge, replayed in chain order, a gate that could be built | 1.003x to 1.005x | 1.009x to 1.016x |
| ...a gate that knows in advance, refresh at a fixed slot | up to 1.02x | up to 1.04x |
| ...a gate that knows in advance and also picks the best slot for each draft | 1.02x to 1.04x | 1.03x to 1.04x |

So the bar is met on paper and the gain is still about 1%. (The tree column is measured against a candidate-tree chain without the bridge, which this harness does not have; if the tree branch is also picked with hindsight the last row becomes 1.11x to 1.13x.) The bar counts drafts one by one at evenly spread positions. A real chain starts every cycle right after the full model had to correct the drafter, which is a hard spot, and there the drafter almost never gets 14 tokens in a row right. The replay also gives the drafter exact context for the second block; the real one would get fast-mode context with cosine 0.62 to 0.86 to it, which can only lower the gain. Three independent recomputations from the raw traces gave the same reading. The GPU steps of the proposal (the probe, the chain integration, the 20-prompt benchmark) were not run: the work moved to stage 4 first.

### 9. Stage 4: Lazy-KV consensus verification (measured on the real model; the replay is modelled from measured traces)

Why the lossless chains did not get ahead: a full pass in every cycle fixes the cost at 1.15 per cycle, and the full pass corrects the drafter for free. To beat drafter + full, fast mode has to make some full passes unnecessary. That is only possible if a token may be emitted without the full model checking it, so for this stage the requirement was changed from "identical to plain greedy" to **near-lossless**: 98.5 to 99.5% of emitted tokens equal to the full model's own top token given the text so far, the full model's negative log-likelihood (NLL) of the output at most 0.05 nats per token above plain greedy's, and readable output side by side. Unchanged: base weights untouched, full mode bit-identical, float32 activations, the speed-up has to come from the MoE fast mode (shown by switching it off), and the number to beat is drafter + full (3.32x by the cost model, 2.91x wall-clock, 20 prompts x 128 tokens).

The loop ("anchor" = the newest emitted token):

1. The drafter drafts 15 tokens (cost 0.151). If its confidence for the first slot is below the pre-gate, go to step 4.
2. One per-pass fast pass over the anchor and the draft (cost 0.327 at 12.5% of experts, 0.425 at 25%, with the add-on). Walk the slots: accept the drafted token if it is fast mode's top token and fast mode's margin over the runner-up (or its probability) is high enough; if they differ and fast mode's margin is very high, accept fast mode's token and stop ("override"); otherwise stop.
3. If enough tokens were accepted and the budget of unchecked tokens is not full: emit them with no full pass, keep their fast-mode cache entries, give the drafter fast mode's hidden states for them, and go to step 1.
4. Otherwise run one full pass over the tokens emitted since the last full pass, the anchor and the draft. It rewrites exact cache entries for those tokens, verifies the draft as the lossless chain does, and gives the drafter exact hidden states. The same pass shows how many of the unchecked tokens the full model would have picked itself.

The existing lossless chain is unchanged and stays the default; this policy is opt-in (`scripts/run_chain.py --lazy-policies`).

**a. Replay on the traces first.** When the drafter and fast mode agree on a token and fast mode is very sure, the token is almost always right; when fast mode is less sure it often is not:

| Fast mode's margin (probability of its top token minus the runner-up) | 12.5% of experts: rows | drafted token is right | 25%: rows | drafted token is right |
|---|---|---|---|---|
| 0.0 to 0.1 | 150 | 74.0% | 143 | 71.3% |
| 0.1 to 0.2 | 165 | 77.0% | 178 | 76.4% |
| 0.2 to 0.3 | 135 | 86.7% | 125 | 79.2% |
| 0.3 to 0.5 | 260 | 85.0% | 262 | 88.5% |
| 0.5 to 0.7 | 198 | 84.8% | 224 | 92.4% |
| 0.7 to 0.9 | 231 | 95.7% | 206 | 96.1% |
| 0.9 to 1.0 | 1,076 | 99.8% | 1,189 | 99.8% |
| All rows where drafter and fast mode agree | 2,215 of 3,039 | 92.1% | 2,327 of 3,039 | 92.9% |

Where they disagree and fast mode is very sure of its own token, which is the only case that can get past a token the drafter has wrong, there are 17 such rows at 12.5% (right 76%) and 18 at 25% (right 83%), out of 824 and 712 disagreements. The replay of the whole loop over 4,032 settings per budget:

| Replay, against drafter + full in the same replay (modelled from measured traces) | 12.5% of experts | 25% of experts |
|---|---|---|
| Fastest setting of the plan's grid with replay agreement of at least 98.0% | 0.95x | 0.92x |
| ...at least 99.0% | 0.92x | 0.88x |
| ...thresholds chosen on half of the prompts, scored on the other half (98%) | 0.93x | 0.91x |
| ...estimated on the clock (98%) | 0.86x | 0.85x |
| A stricter pre-gate than the grid allows (fast pass only when the drafter's first-slot confidence is 0.95 to 0.999) | 1.02x or 0.995x | 1.015x or 0.99x |
| A pre-gate with hindsight: a fast pass only in the cycles that end up committing (a bound, cannot be built) | 1.04x | 1.05x to 1.06x |
| No fast mode: confident drafted tokens emitted unchecked, the full pass checks the rest of the draft | 1.03x to 1.05x at 98.3 to 99.0% | the same (no fast mode) |
| A perfect fast mode that only confirms drafted tokens, at the same pass cost | 0.86x to 0.98x | 0.80x to 0.88x |
| A perfect fast mode that also corrects every wrong drafted token | 1.5x to 2.1x | 1.4x to 1.8x |

In the plan's grid no setting with at least 98% agreement beats drafter + full, which was the plan's stop rule. The real runs were made anyway as a check (decision 18 in `RESULTS.md`): the code was built, and the replay's baseline is about 10% off the measured one.

**b. On the real model (measured).** Fast mode with the 1,800-step add-on, one expert choice per pass, 128 new tokens per prompt:

| Setup | Prompts | Identical to plain greedy | Tokens emitted with no full pass | Tokens per full pass | Fast passes per full pass | Cost-model speed-up | ...against drafter + full on the same prompts | Wall-clock speed-up | ...against drafter + full |
|---|---|---|---|---|---|---|---|---|---|
| drafter + full (measured again in this session) | 20 | 20/20 | 0% | 3.82 | 0.00 | 3.32x | 1.00x | 2.91x | 1.00x |
| Lazy-KV, 12.5% of experts, the sweep's "max speed" setting | 20 | 2/20 | 29% | 4.17 | 0.72 | 2.93x | 0.88x | 2.44x | 0.84x |
| Lazy-KV, 12.5%, the sweep's "high fidelity" setting | 10 | 0/10 | 24% | 3.91 | 0.69 | 2.80x | 0.88x | 2.23x | 0.81x |
| Lazy-KV, 12.5%, strict pre-gate (outside the plan's grid) | 20 | 4/20 | 24% | 4.13 | 0.24 | 3.27x | 0.99x | 2.85x | 0.98x |
| Lazy-KV, 25% of experts, the sweep's "max speed" setting | 10 | 0/10 | 39% | 4.28 | 0.71 | 2.86x | 0.90x | 2.24x | 0.81x |

**c. Quality (measured: one full-model scoring pass over every output).**

| Setup | Prompts | Unchecked tokens that were the full model's choice (counted in the next full pass) | All tokens: equal to the full model's top token | ...in its top 5 | NLL per token under the full model | Above plain greedy | Target met (98.5%, 0.05) |
|---|---|---|---|---|---|---|---|
| plain greedy, and drafter + full | 20 | none unchecked | 100% | 100% | 0.309 | 0 | yes |
| Lazy-KV, 12.5% of experts, the sweep's "max speed" setting | 20 | 654 of 707 (92.5%) | 97.8% | 99.6% | 0.376 | +0.066 | no |
| Lazy-KV, 12.5%, the sweep's "high fidelity" setting | 10 | 265 of 286 (92.7%) | 98.2% | 99.6% | 0.355 | +0.047 | no |
| Lazy-KV, 12.5%, strict pre-gate (outside the plan's grid) | 20 | 577 of 607 (95.1%) | 98.8% | 99.9% | 0.332 | +0.023 | yes |
| Lazy-KV, 25% of experts, the sweep's "max speed" setting | 10 | 442 of 483 (91.5%) | 96.6% | 99.7% | 0.349 | +0.041 | no |

The texts stay on topic and read like the model's own; the differences are small rewordings, for example a dropped article. Three prompts side by side are in [results/lazykv_side_by_side.md](results/lazykv_side_by_side.md). On the ten prompts the replay used, 1.4 to 2.3 times as many tokens are wrong as the replay said (34 against 23 for the "max speed" setting, 23 against 10 for "high fidelity", 17 against 12 for the strict pre-gate): the replay counts at most one wrong token per walk and cannot see the cache entries and the drafter's context drifting over an unchecked stretch.

**d. With the MoE switched off (measured).** No fast pass: drafted tokens the drafter itself is confident about are emitted unchecked.

| Setup | Prompts | Identical to plain greedy | Tokens emitted with no full pass | Tokens per full pass | Fast passes per full pass | Cost-model speed-up | ...against drafter + full on the same prompts | Wall-clock speed-up | ...against drafter + full |
|---|---|---|---|---|---|---|---|---|---|
| drafter + full (measured again in this session) | 20 | 20/20 | 0% | 3.82 | 0.00 | 3.32x | 1.00x | 2.91x | 1.00x |
| MoE off, as the plan words it: drafter confidence 0.98, a full pass after every cycle | 5 | 2/5 | 36% | 1.57 | 0.00 | 1.36x | 0.44x | 1.37x | 0.51x |
| MoE off: drafter confidence 0.98, the full pass also checks the rest of the draft | 10 | 6/10 | 15% | 3.71 | 0.00 | 3.22x | 1.02x | 2.78x | 1.00x |
| MoE off: drafter confidence 0.9, the full pass also checks the rest of the draft | 10 | 3/10 | 22% | 3.77 | 0.00 | 3.27x | 1.03x | 2.82x | 1.02x |
| MoE off: drafter confidence 0.8, the full pass also checks the rest of the draft | 10 | 1/10 | 31% | 3.93 | 0.00 | 3.41x | 1.08x | 2.95x | 1.06x |

| Setup | Prompts | Unchecked tokens that were the full model's choice (counted in the next full pass) | All tokens: equal to the full model's top token | ...in its top 5 | NLL per token under the full model | Above plain greedy | Target met (98.5%, 0.05) |
|---|---|---|---|---|---|---|---|
| plain greedy, and drafter + full | 20 | none unchecked | 100% | 100% | 0.309 | 0 | yes |
| MoE off, as the plan words it: drafter confidence 0.98, a full pass after every cycle | 5 | 216 of 218 (99.1%) | 99.5% | 100.0% | 0.310 | +0.009 | yes |
| MoE off: drafter confidence 0.98, the full pass also checks the rest of the draft | 10 | 177 of 180 (98.3%) | 99.7% | 100.0% | 0.314 | +0.005 | yes |
| MoE off: drafter confidence 0.9, the full pass also checks the rest of the draft | 10 | 252 of 261 (96.6%) | 99.1% | 99.9% | 0.331 | +0.023 | yes |
| MoE off: drafter confidence 0.8, the full pass also checks the rest of the draft | 10 | 347 of 376 (92.3%) | 97.6% | 99.7% | 0.396 | +0.088 | no |

The drafter needs the full model's hidden states before it can draft again, so without fast mode every cycle still has a full pass. Done the plain way, that full pass only covers the unchecked tokens and the chain is slow. If the same full pass also checks the rest of the draft, the chain is drafter + full with a tolerance: at a confidence of 0.9 or more it is as fast as drafter + full or slightly faster, and closer to the full model than any Lazy-KV setting. So the ablation does not show what the plan hoped: the drafter's own confidence is the better filter, and the small gain there is comes from the tolerance, not from the MoE.

**e. Why.** A full pass checks every drafted token for free. Tokens on which fast mode agrees with the drafter are almost all tokens the drafter already had right, so emitting them early saves nothing unless the next full pass can be skipped altogether, and that needs something that gets past the token the drafter has wrong. Fast mode does that rarely: it is sure of a different token in about 2% of disagreements. On the 20 prompts drafter + full needs 665 full passes. The strict setting needs 615 full passes, 150 fast passes and 78 more drafter passes: 50 full passes saved for 61 cost units of fast and drafter passes. The sweep's setting saves 56 full passes and pays for 441 fast passes. The last two rows of the replay table show the same thing from the other side: a perfect fast mode that only confirms the drafter still stays behind, and one that corrects the drafter would win by 1.4x to 2.1x.

**f. Where the time of a fast pass goes (measured).** The plan's third phase, making the fast pass cheaper on the clock, was only to run if the cost model showed a win; it did not, so nothing was changed. One profile was taken:

| Part of a pass over 16 tokens (seconds, measured) | Full pass | Fast pass, 12.5% | Fast pass, 25% |
|---|---|---|---|
| Attention | 0.121 | 0.111 | 0.095 |
| Feed-forward | 0.368 | 0.117 | 0.184 |
| ...of that: router | | 0.012 | 0.010 |
| ...reading and applying the chosen experts | | 0.075 | 0.147 |
| ...add-on | | 0.011 | 0.010 |
| ...the rest (means of skipped groups, reshapes) | | 0.020 | 0.017 |
| Output head | 0.024 | 0.028 | 0.023 |
| Everything else (norms, cache, Python) | 0.052 | 0.038 | 0.029 |
| Whole pass, timed without the per-part synchronisation | 0.482 | 0.240 | 0.311 |
| Share of a full pass on the clock | 1.00 | 0.50 | 0.64 |
| Share of a full pass in the cost model | 1.00 | 0.33 | 0.43 |

Attention is not routed, and it is almost half of a fast pass. Even a feed-forward that cost nothing would leave a fast pass at about 0.35 of a full pass on the clock.

## What the experiment found, and what was skipped

- **The idea, as an untrained regrouping, does not reach break-even** (sections 2 and 3), and a small trained add-on does not change that (section 6). Neither did a second round inside the same design (section 7), a lossless "bridge" proposal (section 8, about +1%), or a chain that is allowed to be near-lossless (section 9, a tie at best).
- **The trained fast mode is a first attempt, not a tuned one**: one size (256 neurons per layer), one learning rate, 19 minutes of training on 44,160 tokens. A larger add-on trained for longer would do better; nothing measured here suggests it could reach the 95 to 98% that break-even needs.
- **Sampling.** Glimmer samples by default (temperature 1.0, top-p 0.95, top-k 64). The chain is lossless for greedy decoding only, and everything here is greedy.
- **The vision tower** is not loaded; text only.
- **Activation quantization** (the checkpoint's `input_scale`, i.e. 4-bit feed-forward inputs) is not applied.
- **Speed in a real engine was not measured.** Wall-clock numbers are from this PyTorch harness, where unpacking weights dominates. They show relative cost between setups, not what SGLang, vLLM or llama.cpp would reach.
- Runs that had to be redone: router training with the learning rate from the GPT-2 experiments ended worse than a uniform guess on Glimmer's wider layers (fixed by scaling the rate with the layer width); the first ceilings run filled GPU memory through PyTorch's allocator cache (fixed by releasing the cache between batches); the add-on training stalled twice because a training step needed more memory than the card has (fixed by using fewer streams per step); and one data-generation run collided with a job from another project that used the GPU for four minutes (left alone, then rerun).

## Decisions

Made without asking, as instructed. The full list with reasons is at the top of `RESULTS.md`; the ones that change how to read the numbers:

0. **Three steering points, all logged in `RESULTS.md` (decisions 13, 15 and 17), and one stop rule that was overridden for a check (decision 18: the Lazy-KV replay said stop; the real runs were made anyway).** The third, on 19 Dec at 10:45: the lossless bridge of stage 3 was stopped after its replay (about +1% in chain order with a gate that could be built) and the work moved to Lazy-KV consensus verification with the rule on identical output relaxed (stage 4). The first two: After stage 1 the work moved from choosing neurons to training fast mode and trimming the chain, because the hindsight ceilings were conclusive that selection cannot break even. After the traces of stage 2 it stopped training fast mode, because they were conclusive that fast mode cannot correct enough of the drafter's misses to pay.
1. **Float32 activations for the main runs.** The brief said BF16. Measured first: in BF16 the full model run 16 tokens per pass picks a different top token than the same model run 1 token per pass on 2 to 4 of 388 positions, and 2.6% of positions have an exact tie between the top two logits. So in BF16 "identical to normal greedy" cannot be tested, and agreement carries about 1% of noise, as large as the break-even margins. With float32 activations over the same 4-bit weights there were no flips and no ties, and decoding was no slower in this harness.
2. **The DFlash-2 drafter was ported, not skipped.** No released `transformers` has a class for it, so `glimmer_moe/dflash2.py` is a PyTorch port of the SGLang reference implementation. It reproduces plain greedy output through the chain and gets 75% of its drafted tokens accepted on the real model.
3. **Per-pass routing is per stream**, and a pass that routes per token reads the union of the chosen experts once. Costs in the tables are the weights actually read.
4. **Calibration counts only tokens fast mode would see**: generated tokens of chat samples, not the fixed prompt template.
5. **Chain runs were ordered by importance.** The plain three-step chain takes over two minutes per prompt in this harness, so the four key setups ran on all 20 prompts first; the slower variants follow and are reported with the number of prompts they covered.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
.venv/Scripts/pip install transformers==5.27.1 safetensors numpy huggingface_hub accelerate datasets

# models (19.3 GB) into ./models
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir models/glimmer15-nvfp4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir models/glimmer15-nvfp4-assistant

M=models/glimmer15-nvfp4; E=glimmer15.experts.safetensors
for t in tests/test_*.py; do python $t; done      # eight files, tiny random models, CPU

python scripts/make_data.py --model $M --out data                      # prose, code, the model's own chat output
python scripts/exactness.py --model $M --data data/heldout.pt          # step 2
python scripts/build_experts.py --model $M --batches data/calib.pt --out $E --stage groups \
    --mean-tokens 32768 --stat-tokens 65536 --router-tokens 126000 --held-tokens 2100
python scripts/probe.py --model $M --experts $E --data data/heldout.pt --no-router --oracle --layer-skip \
    --noise-floor --tokens 4000 --out results/ceilings.json            # step 3
python scripts/build_experts.py --model $M --batches data/calib.pt --out $E --epochs 5 \
    --mean-tokens 32768 --stat-tokens 65536 --router-tokens 126000 --held-tokens 2100   # step 4 (resumes)
python scripts/probe.py --model $M --experts $E --data data/heldout.pt --uniform --tokens 4000 \
    --out results/agreement.json                                       # step 5
python scripts/run_chain.py --model $M --experts $E --drafter models/glimmer15-nvfp4-assistant \
    --prompts data/chain_prompts.pt --n-prompts 20 --out results/chain.json   # step 6
python scripts/train_addon.py --model $M --experts $E --batches data/calib.pt --keep 0.25 --per-pass \
    --neurons 256 --lr 3e-4 --max-steps 900 --out glimmer15.addon25.safetensors   # step 7
python scripts/probe.py --model $M --experts $E --addon glimmer15.addon25.safetensors --data data/heldout.pt \
    --tokens 4000 --out results/agreement_addon.json
python scripts/run_chain.py --model $M --experts $E --drafter models/glimmer15-nvfp4-assistant \
    --addon glimmer15.addon25.safetensors --prompts data/chain_prompts.pt --n-prompts 20 --keep 0.25 \
    --variants stop+pass --only "drafter + fast" --out results/chain.json
python scripts/tables.py chain results/chain.json

# stage 2
python scripts/probe.py --model $M --experts $E --data data/heldout.pt --no-router --history --oracle-pass \
    --tokens 2500 --stream-rows 0 --out results/agreement_history.json
python scripts/train_addon_local.py --model $M --experts $E --batches data/calib.pt --keep 0.125 --neurons 512 \
    --max-batches 20 --out addon_local_try.safetensors --log results/addon_local_try.json
python scripts/collect_traces.py --model $M --experts $E --addon glimmer15.addon25b.safetensors \
    --drafter models/glimmer15-nvfp4-assistant --chain results/chain.json --n-prompts 10 --keep 0.125,0.25 \
    --stride 2 --out results/traces_addon25b.pt
python -m glimmer_moe.chainsim results/traces_addon25b.pt --chain results/chain.json --out results/chainsim_addon25b.json
python scripts/run_chain.py --model $M --experts $E --drafter models/glimmer15-nvfp4-assistant \
    --addon glimmer15.addon25b.safetensors --prompts data/chain_prompts.pt --n-prompts 20 --keep 0.25 --variants pass \
    --only "drafter + f" --policies "pad,trust=0.3,max_rounds=1,skip_conf=0.64;pad,trust=0.3,max_rounds=1" \
    --out results/chain_stage2.json
# stage 3 (replay only)
python -m glimmer_moe.chainsim results/traces_addon25b.pt --bridge --out results/bridge_phase1.json
# stage 4: replay, real runs, audit, bound, profile
python -m glimmer_moe.chainsim results/traces_addon25b.pt --lazy --chain results/chain.json --stage2 results/chain_stage2.json \
    --out results/lazykv_phase1.json
python scripts/run_chain.py --model $M --experts $E --drafter models/glimmer15-nvfp4-assistant \
    --addon glimmer15.addon25b.safetensors --prompts data/chain_prompts.pt --n-prompts 20 --keep 0.125 --variants pass \
    --only "drafter + full,lazy" --out results/chain_lazykv_125.json \
    --lazy-policies "keep=0.125,agree=0.1,prob=0.5,override=0.95,min=2,max=16,hard=0.7;keep=0.125,agree=0,override=0.7,min=1,max=16,hard=0.995"
python scripts/run_chain.py --model $M --experts $E --drafter models/glimmer15-nvfp4-assistant \
    --addon glimmer15.addon25b.safetensors --prompts data/chain_prompts.pt --n-prompts 10 --keep 0.125 --variants pass \
    --only lazy --lazy-policies "source=draft,conf=0.98,max=15,rest=1;source=draft,conf=0.9,max=15,rest=1" \
    --out results/chain_lazykv_ablation.json
python scripts/audit_quality.py --model $M --results results/chain_lazykv_125.json --baseline results/chain.json \
    --prompts data/chain_prompts.pt --n-prompts 20 --show 3 --out results/audit_lazykv_125.json
python scripts/lazykv_bound.py results/traces_addon25b.pt
python scripts/profile_pass.py --model $M --experts $E --addon glimmer15.addon25b.safetensors \
    --prompts data/chain_prompts.pt --chain results/chain.json --out results/profile_pass.json
python scripts/tables.py brief results/agreement.json                  # the tables above
```

The chain runner takes `--variants` (base, stop = early handover, pass = one expert choice per pass, stop+pass), `--only` (a name filter) and `--chunk`; results of several invocations collect in the same JSON file. Add `--dtype bfloat16` to any script for BF16 activations. Long jobs are resumable: the data builder caches each piece, the expert builder saves after each stage, the probe saves after each data set, the chain runner after each prompt. The code calibration text is the Python standard library and CPython's C headers of the Python that runs the script, so it differs slightly between Python versions.

## How it works

| Piece | File | What it does |
|---|---|---|
| 4-bit loader | `glimmer_moe/nvfp4.py` | Reads the NVFP4 checkpoint, keeps weights packed on the GPU, unpacks rows or columns on demand inside forward. |
| Routed blocks | `glimmer_moe/mlp.py` | Wraps each feed-forward block. Full mode calls the untouched stock module. Fast mode computes only the chosen experts and substitutes each skipped expert's average output. |
| Calibration | `glimmer_moe/calibrate.py` | Streams co-firing statistics, clusters neurons into equal-sized experts, trains the routers to predict each expert's share of the block's output. |
| Shared cache | `glimmer_moe/stream.py` | One KV cache for both modes. Verified tokens keep exact full-mode entries; fast-mode entries are provisional and rolled back before the full model verifies. |
| Chain | `glimmer_moe/cascade.py` | Lossless greedy decoding with any subset of tiers, and cost accounting. |
| Drafter | `glimmer_moe/dflash2.py` | Port of Glimmer 1.5's DFlash-2 drafter: one pass proposes 15 tokens. |
| Measurement | `glimmer_moe/probe.py` | Agreement with the full model, per-layer budget allocation, layer skipping for comparison. |
| Cost model | `glimmer_moe/economics.py` | When a middle tier pays, using Glimmer's real dimensions. |
| Add-on | `glimmer_moe/addon.py`, `glimmer_moe/local_distill.py` | Optional trained neurons that run only in fast mode; end-to-end and layer-local trainers. |
| Traces and replay | `scripts/collect_traces.py`, `glimmer_moe/chainsim.py` | Record where the drafter and fast mode miss together on the real model; replay chain policies on the CPU. |

The sidecar file holds, per layer: the neuron grouping, the router (`hidden_size x groups`) and each neuron's mean activation. It is 186 MB for Glimmer 1.5 and is not in this repository; the model weights are never written.

## Limits

- A PyTorch research prototype. Its absolute speed is far below a real engine's.
- Only feed-forward blocks are routed. Attention and the output head always run in full; on Glimmer they are 22% of the weights a token reads, which is the floor for fast mode.
- "Identical output" means identical to plain greedy decoding of the same 4-bit model in the same harness. Verifying several tokens in one pass rounds floats differently from one-at-a-time decoding; with float32 activations no such difference showed up, with BF16 it does (see Decisions).
- The earlier measurements on GPT-2 stand-ins are kept at the bottom of `RESULTS.md`. They pointed the same way: about 73% agreement at 50% of experts there, 70% here.
