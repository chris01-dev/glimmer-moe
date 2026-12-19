# Design brief: making the MoE fast mode pay on Muse Glimmer 1.5

**What is asked of you: a design, not code.** You are not expected to write or run anything. Read this brief, then propose a change to the approach that could make it work, while keeping the MoE idea (section 1). Your proposal will be handed back to the person who built this harness, who will implement and measure it on the real model. Everything you need is in this file: the idea, the fixed constraints, how the system is built, every number measured so far, exactly why it loses today, what has already been ruled out, and what is cheap or expensive to try.

**Status in one paragraph.** On the real Muse Glimmer 1.5 (official 4-bit release) on an RTX 5090, the mechanics are exact and lossless, but the MoE fast mode does not make decoding faster. Drafter + full is 3.32x plain decoding by the cost model (2.91x wall-clock in this harness). The best chain that uses the MoE fast mode reaches 0.92 of that speed by the cost model (0.88 wall-clock), and only by calling fast mode as rarely as possible. Two attempts to fix it inside the same design (better selection, a trained fast mode, a leaner chain) did not close the gap, and the measurements say why.

**Update, 19 Dec 2026, noon:** two proposals made from this brief have since been built and measured. Section 11 has the results and what they add to the constraints.

## 0. What to send back

Please answer in this shape, so the proposal can be built without guessing. One to three proposals, best first.

1. **Name and one-sentence summary.**
2. **Mechanism.** What changes, step by step: what a fast pass reads and computes, what is trained (if anything) and on what signal, and how the chain uses the result in each cycle.
3. **Why it is still the MoE idea** (section 1), and where exactly the speed-up comes from. If the gain would also appear with the fast tier switched off, it does not count (see "a stronger competitor" in section 7).
4. **Why the output stays identical to plain greedy.** Which pass decides each emitted token.
5. **The numbers.** Using the cost model of section 3 and the measurements of section 6: the pass costs per cycle, the tokens per full pass you expect, and the resulting speed-up against drafter + full (3.32x plain). State which measured numbers you rely on and which you are assuming. Show the arithmetic. A proposal must explain how it clears **bar 2** of section 7, or why that bar does not apply to it.
6. **The first measurement.** The cheapest experiment on the real model that would confirm or kill the idea before any large build, the value that means "go", and the value that means "stop". Section 9 lists what experiments cost.
7. **What has to be built**, in terms of the pieces in section 4 (which switch, which module, what new data to record). No code needed; name the hooks.
8. **Risks and what could make the estimate wrong.**

If, after reading, your honest view is that nothing inside the constraints can win, say so and give the argument: that is a useful answer too. In that case, say which single constraint, if relaxed, would open a real gain, and by how much.

---

## 1. The idea, and what must be kept

1. **Experts without changing weights.** In every layer, the feed-forward (FFN) neurons are regrouped into "experts" by which ones fire together. A small router picks a few experts. Skipped experts are replaced by their average output. Base weights are never modified.
2. **Two modes of one model.** Router on = **fast mode** (reads fewer weights, slightly worse). Everything on = **full mode** = the normal model, bit for bit.
3. **A chain.** A drafter guesses tokens -> fast mode throws out or replaces bad guesses -> the full model verifies a whole chunk in one pass.
4. **Lossless.** The output must be identical to the normal model's greedy output. So the full model verifies every token that is emitted.

**Hard constraints for any fix:**

- Keep the MoE: the speed-up has to come from the fast mode built out of regrouped FFN neurons plus routing. Parameters that exist only in fast mode may be added and trained.
- Base weights unchanged; full mode bit-identical to the unpatched model.
- Output identical to plain greedy decoding of the same model in the same harness.
- One RTX 5090 (32 GB). The 60 GB full-precision weights do not fit, so "normal Glimmer" means the official 4-bit (NVFP4) release with everything on.
- Greedy decoding only (the model samples by default; the chain is lossless for greedy only).

**What "it works" means:** on at least 20 chat-templated prompts x 128 new tokens, greedy, outputs identical to plain decoding on all prompts, and faster than **drafter + full** (3.32x plain by the cost model, 2.91x wall-clock here), with the gain disappearing when the fast tier is switched off.

---

## 2. Environment and files

**Machine:** RTX 5090 32 GB, Windows 11, Python 3.12, torch 2.16.0 (CUDA 13.2 wheels), transformers 5.27.1, accelerate, safetensors, datasets, numpy. Virtual environment in `.venv/`. Shell commands below are Git Bash.

**Not in git (too large; rebuild or re-download):**

| Path | What | Size |
|---|---|---|
| `models/glimmer15-nvfp4/` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (5 shards, ModelOpt NVFP4 checkpoint) | 17.4 GB |
| `models/glimmer15-nvfp4-assistant/` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (DFlash-2 drafter) | 1.9 GB |
| `glimmer15.experts.safetensors` | the experts: per layer the neuron grouping, router, neuron means; per-layer budgets in the metadata | 186 MB |
| `glimmer15.addon25.safetensors` | trained fast-mode add-on, 256 neurons per layer, 900 steps | 1.07 GB |
| `glimmer15.addon25b.safetensors` | the same add-on trained 900 more steps (the best one) | 1.07 GB |
| `data/calib.pt` | calibration batches: 235,344 counted tokens (prose 87,720, code 87,720, the model's own chat output 59,904) | small |
| `data/heldout.pt` | held-out batches: prose, code, chat (the model's own greedy chat output) | small |
| `data/chain_prompts.pt` | 24 chat-templated prompts as token tensors (20 used) | small |
| `results/traces_addon25b.pt` | recorded drafter and fast-mode behaviour along the true sequence (section 6.6) | small |

**In git:** all code, tests, and every result as JSON under `results/`.

**Practical limits (they bound what a proposal can ask for):**

- The model takes 14.9 GiB on the GPU, the drafter 5.5 GiB more. **Two model processes do not fit; run GPU jobs one at a time.**
- PyTorch's allocator cache grows until it spills into slow shared GPU memory. Long loops call `torch.cuda.empty_cache()` per batch or per pass; keep doing that.
- Other jobs on the same machine sometimes use the GPU. If a run suddenly crawls, check `nvidia-smi` before debugging the code.
- All long jobs are resumable (data pieces, expert-building stages, probe per data set, chain per prompt, traces per prompt).

---

## 3. The model and the harness

**Muse Glimmer 1.5 text stack:** 52 layers, hidden size 6656, SwiGLU FFN with 19,968 neurons per layer, 32 attention heads with 2 key/value heads (head size 128), gated attention output, layer pattern [local, local, local, global] with a 2048-token sliding window on local layers, rotary positions on local layers only. Every block's output is RMS-normalised before it is added to the residual stream (so only the direction of a block's output matters). Vocabulary 202,048. Logits are soft-capped: `20 * tanh(head(h) * 0.196 / 20)`.

**Weights a token reads:** 26.51B. FFN 78.2%, attention 16.7%, output head 5.1%. Attention + head = 21.8% is the floor for any fast mode that only routes the FFN.

**The 4-bit format** (verified from the file headers, decoded bit-identically to a reference formula): per quantized linear, `weight` uint8 `(out, in/2)` holds two FP4 codes per byte, low nibble first; `weight_scale` FP8-E4M3 `(out, in/16)` is one scale per 16 weights along the input axis; `weight_scale_2` is a float32 per-tensor scale. `dense = e2m1(code) * weight_scale * weight_scale_2`. Embedding and head are quantized too; norms are not. Activation scales (`input_scale`) are ignored: activations are not quantized.

**The harness** (`glimmer_moe/nvfp4.py`): transformers' own `MuseGlimmerForConditionalGeneration` is built with empty weights, the vision tower is dropped, and every quantized linear is replaced by a `PackedLinear` that keeps the packed bytes on the GPU and unpacks rows or columns on demand inside forward. Consequence: **the wall-clock of a pass is roughly proportional to the weights it reads**, which is the regime the cost model describes. A full pass takes about 0.41 s; plain greedy decoding runs at 2.42 tokens/s. This is far below a real engine's absolute speed, but the ratios between setups are what matter.

**Activation precision: float32, on purpose.** With BF16 activations the full model disagrees with itself when the same tokens are fed in a different pass shape (99.5% token agreement, 2.6% of positions have an exact tie between the top two logits), so "identical to greedy" cannot even be tested: plain drafter + full matched plain greedy on only 4 of 6 prompts in BF16. With float32 activations over the same 4-bit weights there are no flips (20 of 20 identical in every setup). Agreement numbers are the same in both precisions. Use `--dtype bfloat16` on any script for BF16.

**Cost model** (`glimmer_moe/economics.py`): a pass costs the share of weights it reads, however many tokens it carries (one stream on a GPU).

| Pass | Cost |
|---|---|
| Full pass | 1.0 |
| Drafter pass (DFlash-2, proposes 15 tokens) | 0.151 |
| Fast pass, 50% / 25% / 12.5% of experts, one expert choice per pass | 0.61 / 0.42 / 0.32 |
| Fast-mode add-on, 256 / 512 neurons per layer | +0.01 / +0.02 |
| Extra tokens or extra rows in any pass | 0 |

Caveat: in this harness a 16-token fast pass at 25% takes about 0.25 s against 0.41 s for a full pass, i.e. about 0.6 to 0.7 of a full pass rather than 0.42 (index gathers and fixed overheads). Wall-clock numbers are therefore a little harder on fast mode than the cost model.

---

## 4. Code map

| File | What it holds |
|---|---|
| `glimmer_moe/nvfp4.py` | NVFP4 reader, `dequant`, `PackedLinear` (rows/columns on demand, backward re-unpacks instead of keeping dense weights), `PackedEmbedding`, `load_glimmer_nvfp4`, `n_weights`. |
| `glimmer_moe/mlp.py` | `RoutedMLP` wraps every FFN block; `MoE` attaches them and switches modes; adapters for packed SwiGLU, plain SwiGLU and GPT-2 blocks. |
| `glimmer_moe/calibrate.py` | Neuron means, co-firing statistics, balanced clustering into equal experts, router training. |
| `glimmer_moe/probe.py` | `applied(moe, cfg)` (apply a fast-mode config), `chunked_batches` (agreement in the chain's setting), `evaluate` (whole-sequence), layer sensitivity and per-layer budgets, layer skipping. |
| `glimmer_moe/stream.py` | `Stream`: one KV cache shared by both modes, with snapshot / restore / truncate / trim. One row per stream object, or B parallel rows of equal length; **it cannot yet feed several rows on top of a one-row cache.** |
| `glimmer_moe/cascade.py` | `Chain.generate` (the lossless chain), drafters, the `Ledger` that counts passes and costs. |
| `glimmer_moe/dflash2.py` | PyTorch port of the DFlash-2 drafter (from the SGLang reference): `DFlash2Model`, `DFlash2Drafter`. |
| `glimmer_moe/addon.py` | `FastAddon` (extra fast-mode-only SwiGLU neurons per layer), attach / save / load, end-to-end distillation trainer. |
| `glimmer_moe/local_distill.py` | Layer-local trainer for the add-on (forward passes only). |
| `glimmer_moe/chainsim.py` | Reads recorded traces, computes the conditional statistics, replays chain policies on the CPU. |
| `glimmer_moe/economics.py` | The cost model and break-even calculations. |
| `glimmer_moe/data.py` | Prompts, text sources, batched greedy generation, batch helpers. |
| `scripts/` | `make_data.py`, `exactness.py`, `build_experts.py`, `probe.py`, `run_chain.py`, `train_addon.py`, `train_addon_local.py`, `collect_traces.py`, `tables.py`. |
| `tests/` | Eight CPU test files on tiny random models; all pass. Run them after any change to core files. |

### 4.1 `RoutedMLP` switches (set through `moe.using(...)` or `probe.applied`)

| Switch | Values | Meaning |
|---|---|---|
| `mode` | `full`, `fast` | Full calls the untouched stock block. |
| `keep` | int, or per-layer list | Experts computed in fast mode (out of 128). `keep = G` runs the stock block exactly. |
| `selector` | `router`, `oracle`, `random`, `history`, `neuron_oracle`, `neuron_history` | Who chooses. `oracle` / `neuron_oracle` use hindsight (ceilings, not runnable). `history` / `neuron_history` use the exact activations of the tokens verified last. |
| `scope` | `token`, `pass` | One choice per token, or one shared by all tokens a stream has in the pass. |
| `impl` | `gather`, `mask` | `gather` reads only the chosen weights (the path that saves work); `mask` computes everything and substitutes (reference). |
| `window` | int | Treat every N consecutive tokens of a long row as one pass (for training on long rows). |
| `recorder`, `rec_mask` | callable, bool mask | Streaming statistics and local training. |
| `addon` | module | Trained fast-mode-only neurons, added to the block's fast-mode output. |
| `track` | bool | Full mode remembers how much each neuron and group mattered for the last tokens; `moe.commit_history(upto)` makes that the routing history. |

A pass that routes per token reads the **union** of the chosen experts once: 16 tokens that each pick half the experts touch 85 to 97% of them. Only per-pass routing is cheap.

### 4.2 How the experts were built (`scripts/build_experts.py`)

1. Mean activation of every neuron (33,960 tokens).
2. Co-firing statistics (67,392 tokens): a neuron "fires" on a token when `|h - mean| * ||w_out||` is in the top 25% for that token; each neuron's firing pattern is randomly projected to 256 dimensions.
3. Balanced spherical k-means: 128 groups of 156 neurons per layer.
4. Routers: one linear map 6656 -> 128 per layer (44.3M weights in all), trained to predict each group's share of the block's output energy, 5 epochs over 127,344 tokens, the last one with the forward pass in fast mode. Learning rate is per 1024 input dimensions (a rate tuned on GPT-2 diverged here).
5. Per-layer budgets: greedy allocation that minimises summed KL. Result: layers 0 to 17 get the minimum (16 of 128), layers 21 to 33 need nearly everything.

### 4.3 The chain (`Chain.generate`)

Per cycle: the drafter proposes 15 tokens from the newest token ("anchor"); fast mode runs `[anchor + drafts]` on top of the exact KV cache; the chunk gets the leading drafts fast mode agrees with plus fast mode's own token at the first disagreement; rounds repeat until the chunk has `chunk` tokens; then the full model verifies `[anchor + chunk]` in one pass, accepts the longest correct prefix and supplies its own next token. Fast-mode KV entries are rolled back before the full pass, so the cache only ever holds exact entries. The drafter gets fast-mode hidden states as provisional context and exact ones after verification.

Policy switches (all default to off, which reproduces the original chain exactly):

| Switch | Effect |
|---|---|
| `stop_margin` | Hand over to the full model early when fast mode's top-1 / top-2 probability gap is below this ("early handover"). |
| `chunk` | Guesses to collect before the full pass. |
| `pad` | Pad the chunk with unchecked guesses (the drafter's remaining tokens, or the drafter's continuation after a replaced token): extra guesses are free in a full pass. |
| `trust` | Fast mode overrides a drafted token only when `p_fast(draft) < trust * p_fast(top)`. |
| `max_rounds` | At most this many drafter + fast rounds per full pass. |
| `skip_conf` | No fast pass in a cycle where the drafter's own confidence (mean over its first 4 slots) is at least this. |

### 4.4 The drafter (DFlash-2)

One pass proposes 15 tokens. It is not autoregressive: a block of `[anchor, mask x 15]` is processed by 5 layers that attend to cached context built from the main model's hidden states (outputs of layers 1, 13, 25, 37, 49, concatenated, projected). A candidate selector keeps the top 16 tokens per slot and scores pairs of neighbouring slots; the draft is a greedy walk through that lattice. `DFlash2Drafter.continuation(slot, token)` re-walks the lattice from a different token for free; `last_conf` is the walk's per-slot confidence. Measured acceptance by the full model: 0.748 per token in chain runs.

---

## 5. How things are run (for reference; you do not need to run anything)

```bash
M=models/glimmer15-nvfp4; E=glimmer15.experts.safetensors; D=models/glimmer15-nvfp4-assistant; PY=.venv/Scripts/python.exe
for t in tests/test_*.py; do CUDA_VISIBLE_DEVICES=-1 $PY $t; done            # CPU, tiny models

$PY scripts/make_data.py --model $M --out data
$PY scripts/exactness.py --model $M --data data/heldout.pt --experts $E
$PY scripts/build_experts.py --model $M --batches data/calib.pt --out $E --epochs 5 \
    --mean-tokens 32768 --stat-tokens 65536 --router-tokens 126000 --held-tokens 2100
$PY scripts/probe.py --model $M --experts $E --data data/heldout.pt --uniform --oracle --oracle-pass --history \
    --layer-skip --noise-floor --tokens 4000 --out results/x.json           # any subset of the flags
$PY scripts/train_addon.py --model $M --experts $E --batches data/calib.pt --keep 0.25 --per-pass \
    --neurons 256 --lr 3e-4 --max-steps 900 --out glimmer15.addon25.safetensors
$PY scripts/train_addon_local.py --model $M --experts $E --batches data/calib.pt --keep 0.125 --neurons 512 \
    --epochs 2 --out addon_local.safetensors
$PY scripts/run_chain.py --model $M --experts $E --drafter $D --addon glimmer15.addon25b.safetensors \
    --prompts data/chain_prompts.pt --n-prompts 20 --keep 0.25 --variants pass --only "drafter + f" \
    --policies "pad,trust=0.3,max_rounds=1,skip_conf=0.64" --out results/chain_stage2.json
$PY scripts/collect_traces.py --model $M --experts $E --addon glimmer15.addon25b.safetensors --drafter $D \
    --chain results/chain.json --n-prompts 10 --keep 0.125,0.25 --stride 2 --out results/traces_addon25b.pt
CUDA_VISIBLE_DEVICES=-1 $PY -m glimmer_moe.chainsim results/traces_addon25b.pt --chain results/chain.json
$PY scripts/tables.py brief results/agreement.json; $PY scripts/tables.py chain results/chain.json
```

---

## 6. Everything measured

All numbers are measured on the real model with float32 activations unless marked "modelled". "Agreement" = how often fast mode's top token equals the full model's, with fast mode running one 16-token chunk on top of an exact prefix (the chain's setting), on held-out prose, code and the model's own chat output.

### 6.1 Exactness

Experts attached, everything on: logits bit-identical to the unpatched model (3,864 tokens), also with the trained experts loaded, with every expert on in fast mode, and along the chain's cache path. Every float32 chain run reproduced plain greedy output exactly.

### 6.2 Baseline (20 prompts x 128 tokens)

| Setup | Tokens per full pass | Cost-model speed-up | Wall-clock speed-up |
|---|---|---|---|
| Plain greedy | 1.00 | 1.00x | 1.00x (2.42 tokens/s) |
| **Drafter + full** | **3.82** | **3.32x** | **2.91x** |

### 6.3 Fast-mode agreement

| Fast mode (one expert choice per pass unless noted) | 50% | 25% | 12.5% |
|---|---|---|---|
| Pass cost | 0.61 | 0.42 | 0.32 |
| Trained router on the 128 groups | 0.702 | 0.496 | 0.322 |
| Same, one choice per token (pass then reads 85% / 77% / 62% of weights) | 0.761 | 0.572 | 0.374 |
| + add-on, 256 neurons, 900 steps | 0.733 | 0.618 | 0.527 |
| + add-on, 1,800 steps | 0.739 | 0.629 | 0.538 |
| No router: groups that mattered for the last 16 verified tokens | 0.669 | 0.446 | 0.279 |
| No router: single neurons that mattered for the last 16 verified tokens | 0.707 | 0.517 | 0.321 |
| Ceiling: best groups per pass (hindsight) | 0.731 | 0.510 | 0.285 |
| Ceiling: best single neurons per pass (hindsight) | 0.840 | 0.691 | 0.470 |
| Ceiling: best single neurons per token (hindsight) | 0.948 | 0.868 | 0.748 |
| Skipping whole layers at the same cost | 0.004 | 0.005 | 0.003 |

Other facts: agreement falls only slowly with position inside the chunk (25%: 0.60 at the first token, 0.47 at the sixteenth). A token's FFN output energy is spread over about 58 of the 128 groups. Code is easiest (router 25%: 0.64), prose hardest (0.42). BF16 gives the same numbers.

### 6.4 Chain runs (20 prompts x 128 tokens; all outputs identical to plain greedy)

| Setup | Tokens per full pass | Fast passes per full pass | Cost-model speed-up | Wall-clock |
|---|---|---|---|---|
| Drafter + full | 3.82 | 0 | 3.32x | 2.91x |
| Drafter + fast 50% + full, early handover, per-pass | 3.54 | 1.8 | 1.48x | 1.23x |
| Drafter + fast 25% + full, early handover, per-pass | 2.35 | 1.8 | 1.15x | 0.90x |
| Same at 25% with the add-on | 2.87 | 1.3 | 1.65x | 1.32x |
| Chunk 4 instead of 16, 50% / 25% | 3.36 / 2.34 | 1.4 / 1.5 | 1.63x / 1.27x | 1.37x / 1.01x |
| Fast 50% / 25% + full, no drafter (1 prompt) | 3.53 / 2.35 | 8 | 0.60x / 0.54x | 0.47x / 0.37x |
| Drafter + fast 50% + full, no early handover, per-token (1 prompt) | 3.97 | 6.8 | 0.52x | 0.37x |

### 6.5 Best chain policy found (stage 2)

The best policy from a replay of 2,304 settings is: one round per full pass, pad, fast mode overrides only when confident (`trust 0.3`), and no fast pass when the drafter is confident (`skip_conf 0.64`). On the real model (20 prompts x 128 tokens), fast mode at 25% and at 12.5% with the 1,800-step add-on:

<!-- stage2 table -->
| Setup | Prompts | Identical to plain greedy | Tokens per full pass | Fast passes per full pass | Cost-model speed-up | ...against drafter + full on the same prompts | Wall-clock speed-up |
|---|---|---|---|---|---|---|---|
| drafter + full | 20 | 20/20 | 3.82 | 0.00 | 3.32x | 1.00x | 2.91x |
| drafter + fast 25% per-pass, add-on, pad, trust 0.3, max rounds 1, skip 0.64 + full | 20 | 20/20 | 3.85 | 0.27 | 3.04x | 0.92x | 2.56x |
| drafter + fast 25% per-pass, add-on, pad, trust 0.3, max rounds 1 + full | 20 | 20/20 | 3.86 | 1.00 | 2.45x | 0.74x | 1.91x |
| drafter + fast 12.5% per-pass, add-on, pad, trust 0.1, max rounds 1, skip 0.64 + full | 20 | 20/20 | 3.79 | 0.28 | 3.05x | 0.92x | 2.58x |
<!-- end stage2 table -->

So the best the MoE chain does is to **call fast mode as rarely as possible** (the rows with `skip` run it in about one cycle out of four), and it still ends at 0.92 of drafter + full, at either budget. Calling it every cycle costs a quarter of the speed. The replay had predicted 0.94 to 0.95 for these policies.

### 6.6 Where fast mode falls short: recorded traces (10 prompts, 640 drafts)

`scripts/collect_traces.py` walks the true (plain greedy) sequence with the exact model and records, at every second position, the drafter's 15 tokens and one fast pass over the true tokens.

| | Fast 12.5% (cost 0.327) | Fast 25% (cost 0.425) |
|---|---|---|
| Fast mode's top token right, all rows | 0.574 | 0.674 |
| ...where the drafted token is right | 0.826 | 0.876 |
| ...where the drafted token is wrong | 0.456 | 0.581 |
| **At the drafter's first wrong token: fast mode has the right one** | **0.287** | **0.377** |
| ...if only fast mode's first disagreement is followed | 0.155 | 0.243 |
| Before reaching that token, fast mode has already overruled a right drafted token | 0.443 | 0.357 |
| At that token, fast mode repeats the drafter's wrong token | 0.180 | 0.188 |

Drafter facts from the same traces: a drafted token is right 0.836 of the time in slot 1, falling to 0.11 in slot 15 (each slot depends on the ones before); mean leading right tokens 3.83; **at the drafter's first wrong slot the true token is among the drafter's own 16 candidates 78.6% of the time**; once that slot holds the true token, the drafter's lattice continuation gets the following tokens right at a rate of 0.873.

Fast mode's confidence is a weak signal except at the extremes: when its top-1 / top-2 gap is above 0.9 it is right 99.4% of the time; below 0.3 it is right 27 to 54%.

---

## 7. Why it does not pay yet: the two bars

**Bar 1, for the chain as built** (fast mode filters the draft and its mistakes cut the chunk): with the measured draft acceptance of 0.748, fast mode needs agreement of 0.976 at pass cost 0.61, 0.946 at 0.42, 0.924 at 0.32 just to tie. It has 0.74 / 0.63 / 0.54. Even hindsight choice of single neurons per pass (0.84 / 0.69 / 0.47) is below the bar, so **no grouping and no router can get there**.

**Bar 2, for any use of fast mode at all.** The drafter is right about 4 tokens in a row and then wrong. The full model already fixes that one wrong token for free each cycle. A fast pass can only pay by fixing the drafter's first wrong token *before* the full pass, so that the full pass gets further. In the most generous design, every disagreement of fast mode is handed to the full model as a free side branch (so false alarms cost nothing):

| | Fast 12.5% (cost 0.327) | Fast 25% (cost 0.425) |
|---|---|---|
| Fast mode's top token is right at the drafter's first wrong token (measured) | 0.287 | 0.377 |
| The right token is within fast mode's top two there (measured) | 0.476 | 0.629 |
| Fix rate needed to tie drafter + full (modelled; range over three independent estimates) | 0.53 to 0.82 | 0.69 to above 0.97 (unreachable in one estimate) |
| Fast mode has the right token **and** the drafter's own 16 candidates do not (measured) | 0.040 | 0.061 |
| Speed against drafter + full, every top-token disagreement a free side branch (modelled) | 0.85x to 0.93x | 0.84x to 0.93x |
| Same with fast mode's top two as side branches (modelled) | 0.89x to 1.02x | 0.89x to 1.02x |

These modelled figures were re-derived independently from the traces by three reviewers who were asked to break the conclusion. The measured rows reproduced to the digit. The ranges come from the choice of baseline (averaging over all recorded positions, or replaying cycles in sequence, where the drafter does worse because cycles start right after a miss). The best honest result for any use of fast mode is about a tie: even a gate that, with hindsight, runs fast mode only in the cycles where it adds tokens reaches 1.0x to 1.1x, and a realisable gate does best by almost never running it. One caveat on the measured rows: the recorded fast pass was fed true tokens, and with one expert choice per pass that choice is an average over the pass, so in a real chain (where the pass holds the draft's wrong tokens after the first miss) the row at the first miss could differ slightly.

Rule of thumb from the cost model: even a controller that knew in advance when a fix would work can gain only if the **fix rate at the drafter's misses is larger than the pass cost** (plus about 0.1 for a 10% gain). Fast mode is at 0.29 with cost 0.33, and 0.38 with cost 0.43.

**The underlying reason.** Fast mode agrees with the full model less often (0.63) than the drafter does (0.75), at three times the drafter's cost. A tier that is weaker than the one below it can only help by being right where the drafter is wrong, and those are exactly the hard tokens.

**A stronger competitor than drafter + full.** In this cost model extra candidates in a full pass are free. The drafter's own candidate list contains the true token at 78.6% of its first misses. Handing those to the full model as side branches is modelled at 1.3x to 1.6x over drafter + full with all 16 candidates per slot and one level of branches (1.31x averaged over recorded positions, 1.40x to 1.62x replaying cycles in sequence; more if a branch may branch again; not run, needs multi-row verification, uses no MoE). Fast mode adds almost nothing to it: it has a right token that the candidates lack at only 4 to 6% of first misses, so adding a fast pass makes that design slower (0.72x to 0.87x of it). **Any MoE design has to beat this too**, because whatever alternatives fast mode can suggest, the drafter's own runner-ups are free.

---

## 8. What has been tried and ruled out

| Tried | Result | Evidence |
|---|---|---|
| Better routing (trained router, per-layer budgets, per-token vs per-pass) | Router is already near the group ceiling | 0.702 vs 0.731 |
| Better grouping / finer experts / any selection of existing neurons | Capped far below the bar | per-pass neuron ceiling 0.84 / 0.69 / 0.47 |
| Routing from the exact activations of just-verified tokens (free) | Same as the router | 0.707 / 0.517 / 0.321 |
| Layer skipping instead of experts | Useless on this model | below 0.01 |
| Trained add-on, 256 neurons per layer, end-to-end KD (900 steps) | +12 to +20 points, then plateau | 0.618 -> 0.629 after doubling the training |
| Larger add-on (512), layer-local training | Removes 9% of the skip error in 40k tokens | `results/addon_local_try.json` |
| Shorter chunks | Small gain | 1.48x -> 1.63x |
| Early handover, per-pass routing | Needed to avoid 0.5x, not enough | section 6.4 |
| Pad, trust, one round per cycle, skip when the drafter is confident | Best MoE chain, still below drafter + full | section 6.5 |
| Fast + full without a drafter | Slower than plain decoding at chunk 8 | 0.60x / 0.54x |
| BF16 activations | Same agreement; "identical output" untestable | section 3 |
| Nine alternative uses of fast mode proposed by an independent panel, each checked by a second reviewer | None survived | bounds in section 7 |

---

## 9. What a fix would have to do, what experiments cost, and where there may still be room

**The target.** A fix must raise **fast mode's fix rate at the drafter's first wrong token** well above its pass cost (measured: 0.29 at cost 0.33, 0.38 at cost 0.43; needed to tie: roughly 0.5 to 0.8, and 0.7 to above 0.97), or make the fast pass much cheaper at the same fix rate, or find a role for fast mode to which bar 2 does not apply. It also has to be right where the drafter's own candidates are not (today: 4 to 6% of first misses), because those candidates are free. And it must stay an MoE.

**What an experiment costs on this machine** (one GPU job at a time):

| Experiment | GPU time |
|---|---|
| Load the model | about 30 s |
| Agreement table for about 6 fast-mode configurations on held-out data (`probe.py`) | 5 to 10 min |
| Hindsight ceilings (any new selection rule can be measured the same way) | 5 to 10 min |
| Rebuild experts with a different grouping (statistics + clustering + routers + budgets) | about 35 min; grouping alone about 4 min |
| End-to-end add-on training | 1.3 s per step of 32 to 64 tokens; 900 steps = 20 min |
| Layer-local add-on training | 388 tokens/s; 235k tokens = 10 min per epoch |
| Record traces (drafter + fast mode along the true sequence), 10 prompts | 8 min per add-on |
| Replay any chain policy on recorded traces | seconds, on the CPU |
| Real chain run, 20 prompts x 128 tokens | 2 to 8 min per setup (plain decoding alone: 17 min, already stored) |

Memory: 14.9 GiB for the model, 5.5 GiB for the drafter, about 12 bytes per trainable weight while training. Roughly 1,000 add-on neurons per layer is the limit with end-to-end training.

**Recorded and available without the GPU:** per position, the drafter's 15 tokens and confidence, whether the true token is among its 16 candidates per slot, how far its lattice continuation would get after a fix, and fast mode's top token, top probability, runner-up probability and probability of the true token for 16 rows (12.5% and 25%). Not recorded yet: the drafter's candidate ids and scores per slot, fast mode's probabilities for those candidates, hidden states.

**Ideas that have not been tried**, with an honest view of each:

1. **Train fast mode for the fix, not for average agreement.** Today's add-on was trained on KL over all positions. The number that matters is accuracy at the drafter's misses. Weight the loss on positions where the drafter is wrong (the traces give them), or train on those positions only. Unknown gain; the plateau at 0.63 overall agreement suggests capacity is the limit, not the objective.
2. **Much more fast-mode-only capacity.** Capacity could be concentrated in layers 21 to 33, which are the sensitive ones. Each 512 neurons per layer cost +0.02 per pass. A tier would need a fix rate of roughly 0.8 or more at cost 0.4 to tie; it is at 0.38.
3. **Let fast mode choose among the drafter's 16 candidates instead of the whole vocabulary.** The true token is among them at 78.6% of first misses. Fast mode would then solve a 16-way choice, and the output head (5% of the weights) could be skipped in fast passes. Not measured: the traces store fast mode's top token over the full vocabulary, not its ranking of the candidates. This is the cheapest open measurement (record the candidate ids and fast mode's probabilities for them).
4. **Multi-row verification.** The stream cannot yet feed several rows on top of a one-row cache. Building that lets side branches (fast mode's fixes, the drafter's runner-ups) be verified in the same full pass. Needed for idea 3 to pay, and for the non-MoE competitor of section 7. On a tiny model, rows give the same top tokens as single feeds; logits differ by about 1e-5.
5. **A cheaper fast pass.** The floor today is 0.218 (attention + head). Skipping the head saves 0.05. Routing attention heads the same way as FFN neurons is untried. Fewer experts (6%) with a larger add-on is untried. At cost 0.23 the fix rate needed to tie drops to roughly 0.35 to 0.45 in the cost model (not re-derived from the traces).
6. **Use the MoE where compute, not memory, is the limit.** Everything here assumes one stream on a GPU, where a pass costs the weights it reads and extra tokens are free. With many streams in one batch, or on a CPU, a pass costs per token, and per-token routing (0.76 agreement at 50%) saves real work. That is a different setting from the one tested.
7. **Apply the MoE to the drafter.** Its 5 FFN layers are most of its 0.151 pass cost. Halving that is worth about 5%, if acceptance holds.
8. **A different definition of an expert.** Experts here are fixed groups of 156 neurons chosen by co-firing. The per-pass neuron ceiling (0.84 / 0.69 / 0.47) bounds every fixed or dynamic grouping of *existing* neurons with mean substitution. A design that changes what stands in for a skipped expert (something better than its mean, computed cheaply) is not bounded by that ceiling; the trained add-on is one crude example.

**Things that look promising but are not:** more router training, different clustering, routing from history, layer budgets, longer chunks, and any scheme whose gain comes from handing the full model more candidates (that gain is available without fast mode).

---

## 10. Things to know when the proposal is implemented

- **Per-stream handling.** In batched evaluation each row is its own stream: per-pass routing and the "experts touched" count are per row. A config with `scope="pass"` on a long row without `window` shares one choice across the whole row.
- **`keep = G` is the stock block.** Tests that want the regrouped code path with all groups on must set `exact_when_all=False`.
- **Memory of training steps.** With gradients on, every layer keeps its repeated keys and values for the whole context: about 2.5 GB per 184 tokens of context for 8 streams. `addon.train` limits a step to 1,200 stream-tokens.
- **Prefix passes** should use `Stream.feed(..., last_only=True)`: float32 logits for every prefix position are the largest allocation of a pass.
- **Router learning rate** is per 1024 input dimensions; an unscaled 2e-3 diverged at width 6656.
- **Trace statistics.** Fast-mode rows in the traces come from a pass over the *true* tokens. They are valid up to and including the drafter's first wrong slot (everything before it is true), not after.
- **The drafter runs in BF16** (it only proposes). Its checkpoint has no embedding or head; it uses the main model's, and embeds without the main model's embedding norm.
- **Setup names** in `results/chain*.json` encode the policy; two different add-on files both show as ", add-on", so use separate output files for different add-ons.

## 11. After this brief: two proposals that were built (19 Dec 2026)

**A lossless "context-refresh bridge"** (when a whole drafted block looks right, a head-less fast pass over 50 of the 52 layers gives the drafter context for a second block before the full pass). Replayed on the traces it meets its own go bar at evenly spread positions, but a real chain starts each cycle right after a token the drafter got wrong, where the first 14 drafted tokens are all right in about 3% of cycles. Gain in chain order: +0.3 to +0.5% for one stream, +0.9 to +1.6% on top of a candidate tree; +2 to +4% with a gate that knows the answer. The context-only pass exists (`Stream.feed_context`): 0.27 of a full pass by the cost model, 0.45 on the clock at 12.5% of experts; its hidden states have cosine 0.62 to 0.86 to the exact ones at the layers the drafter reads.

**Lazy-KV consensus verification, with output allowed to be near-lossless** (tokens on which drafter and fast mode agree are emitted with no full pass; a later full pass rewrites their cache entries). Measured on 20 prompts x 128 tokens:

| Setup | Prompts | Identical to plain greedy | Tokens emitted with no full pass | Tokens per full pass | Fast passes per full pass | Cost-model speed-up | ...against drafter + full on the same prompts | Wall-clock speed-up | ...against drafter + full |
|---|---|---|---|---|---|---|---|---|---|
| drafter + full (measured again in this session) | 20 | 20/20 | 0% | 3.82 | 0.00 | 3.32x | 1.00x | 2.91x | 1.00x |
| Lazy-KV, 12.5% of experts, the sweep's "max speed" setting | 20 | 2/20 | 29% | 4.17 | 0.72 | 2.93x | 0.88x | 2.44x | 0.84x |
| Lazy-KV, 12.5%, the sweep's "high fidelity" setting | 10 | 0/10 | 24% | 3.91 | 0.69 | 2.80x | 0.88x | 2.23x | 0.81x |
| Lazy-KV, 12.5%, strict pre-gate (outside the plan's grid) | 20 | 4/20 | 24% | 4.13 | 0.24 | 3.27x | 0.99x | 2.85x | 0.98x |
| Lazy-KV, 25% of experts, the sweep's "max speed" setting | 10 | 0/10 | 39% | 4.28 | 0.71 | 2.86x | 0.90x | 2.24x | 0.81x |
| MoE off, as the plan words it: drafter confidence 0.98, a full pass after every cycle | 5 | 2/5 | 36% | 1.57 | 0.00 | 1.36x | 0.44x | 1.37x | 0.51x |
| MoE off: drafter confidence 0.98, the full pass also checks the rest of the draft | 10 | 6/10 | 15% | 3.71 | 0.00 | 3.22x | 1.02x | 2.78x | 1.00x |
| MoE off: drafter confidence 0.9, the full pass also checks the rest of the draft | 10 | 3/10 | 22% | 3.77 | 0.00 | 3.27x | 1.03x | 2.82x | 1.02x |
| MoE off: drafter confidence 0.8, the full pass also checks the rest of the draft | 10 | 1/10 | 31% | 3.93 | 0.00 | 3.41x | 1.08x | 2.95x | 1.06x |

| Setup | Prompts | Unchecked tokens that were the full model's choice (counted in the next full pass) | All tokens: equal to the full model's top token | ...in its top 5 | NLL per token under the full model | Above plain greedy | Target met (98.5%, 0.05) |
|---|---|---|---|---|---|---|---|
| plain greedy, and drafter + full | 20 | none unchecked | 100% | 100% | 0.309 | 0 | yes |
| Lazy-KV, 12.5% of experts, the sweep's "max speed" setting | 20 | 654 of 707 (92.5%) | 97.8% | 99.6% | 0.376 | +0.066 | no |
| Lazy-KV, 12.5%, the sweep's "high fidelity" setting | 10 | 265 of 286 (92.7%) | 98.2% | 99.6% | 0.355 | +0.047 | no |
| Lazy-KV, 12.5%, strict pre-gate (outside the plan's grid) | 20 | 577 of 607 (95.1%) | 98.8% | 99.9% | 0.332 | +0.023 | yes |
| Lazy-KV, 25% of experts, the sweep's "max speed" setting | 10 | 442 of 483 (91.5%) | 96.6% | 99.7% | 0.349 | +0.041 | no |
| MoE off, as the plan words it: drafter confidence 0.98, a full pass after every cycle | 5 | 216 of 218 (99.1%) | 99.5% | 100.0% | 0.310 | +0.009 | yes |
| MoE off: drafter confidence 0.98, the full pass also checks the rest of the draft | 10 | 177 of 180 (98.3%) | 99.7% | 100.0% | 0.314 | +0.005 | yes |
| MoE off: drafter confidence 0.9, the full pass also checks the rest of the draft | 10 | 252 of 261 (96.6%) | 99.1% | 99.9% | 0.331 | +0.023 | yes |
| MoE off: drafter confidence 0.8, the full pass also checks the rest of the draft | 10 | 347 of 376 (92.3%) | 97.6% | 99.7% | 0.396 | +0.088 | no |

**What this adds to the constraints of section 7.**

1. A full pass checks every drafted token for free. A fast pass that confirms tokens the drafter already has right saves nothing; it only pays where it gets past a token the drafter has wrong. In a replay, a perfect fast mode that only confirms the drafter gives 0.80x to 0.98x of drafter + full; one that also corrects every wrong drafted token gives 1.4x to 2.1x.
2. This fast mode is right at the drafter's first wrong token in 29% (12.5%) and 38% (25%) of cases, and sure of it (margin of at least 0.85) in about 2% of disagreements.
3. Agreement between drafter and fast mode is a weaker filter than the drafter's own confidence: unchecked tokens chosen by agreement were the full model's choice 93 to 95% of the time on the real model, tokens chosen by drafter confidence of 0.98 about 99%.
4. Approximate cache entries and the drafter's weaker context over an unchecked stretch cost accuracy: on the same prompts 1.4 to 2.3 times as many tokens were wrong on the real model as in the replay on exact prefixes (which also counts at most one wrong token per walk).
5. On the clock a fast pass costs 0.50 (12.5%) and 0.64 (25%) of a full pass, not 0.33 and 0.43. Attention is not routed and takes 0.11 s of the 0.24 s; a free feed-forward would still leave about 0.35.
6. If output may differ slightly, the simplest thing that helps needs no MoE: emit the drafter's confident tokens unchecked and let the full pass check the rest of the draft (1.02x of drafter + full at 99.7% agreement, 1.03x at 99.1%). Any MoE proposal for the near-lossless setting has to beat that.

New code since this brief: `Chain(lazy=dict(...))` and `scripts/run_chain.py --lazy-policies` (the policy above, opt-in), `scripts/audit_quality.py` (NLL and top-1 agreement of any stored output under the full model), `glimmer_moe/chainsim.py --bridge` and `--lazy` (replays), `scripts/lazykv_bound.py`, `scripts/profile_pass.py`, `scripts/probe_bridge.py` (built, not run on the real model).
