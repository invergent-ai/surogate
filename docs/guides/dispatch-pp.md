# Dispatch Pipeline Parallelism (dispatch-PP)

Dispatch Pipeline Parallelism lets you train a model whose base weights do not fit on one GPU,
on a single PCIe-only multi-GPU machine. It is a model-parallel mode and needs no NVLink or
GPU-to-GPU P2P. The data-parallel paths ([Multi-GPU / ZeRO](multi-gpu.md)) need the base weights to
fit on each GPU; dispatch-PP covers the case where they don't.

The node's GPUs act as a stateless round-robin compute pool. The model's transformer blocks are
grouped into small contiguous *stages*, and each stage runs on whichever GPU is next. Its weights
stream from pinned CPU memory on demand, and activations and gradients pass from one stage to the
next through host memory. A model that runs out of memory under DDP/ZeRO can then train on a box of
consumer cards.

## When to use it

Use dispatch-PP when the base model weights alone are larger than one GPU's memory:

- ZeRO (even ZeRO-3) can't train such a model. It rebuilds the full weights with an all-gather
  during forward/backward, so each GPU has to hold full weight tensors for a moment (see the
  limitations in [Multi-GPU Training](multi-gpu.md)).
- Tensor parallelism is the usual answer, but it needs a fast GPU-to-GPU interconnect.
- Dispatch-PP needs neither. Stage boundaries cross GPUs through host memory, so it runs on
  PCIe-only and retail multi-GPU systems without NVLink or P2P.

Validated on:

- Qwen3.6-27B (~54 GB in BF16, cannot fit on a 32 GB card) trains across 4× 32 GB RTX 5090 with
  LoRA + FP8 weight streaming.
- A Qwen3.5-35B-A3B model, from an NVFP4 (compressed-tensors) export, runs GRPO at 131k tokens per row across
  8× 32 GB RTX 5090 with stage-local LoRA on the routed and shared experts (see
  [Long sequences](#long-sequences-chunked-up-to-131k)).

## How it works

- **Round-robin stages.** Layers are split into *small* contiguous stages (4 blocks each by default,
  or an explicit plan). A whole stage stays resident across its microbatches and fits the VRAM
  budget. Stage `s` runs on GPU `s % gpus`, and stages pipeline across the GPUs (N parallel PCIe
  links). With more stages than GPUs, each GPU interleaves the units of its stages.
- **Per-stage weight streaming.** With `offload_master` (see [Offloading](offloading.md#offloading-master-weights)),
  the frozen base weights live in pinned CPU RAM. They stream to the GPU once per step and are reused
  across all of the step's microbatches. The trainers size the resident window (`SUROGATE_DISPATCH_PREFETCH_BLOCKS`) to the
  layers each GPU runs plus two, so a GPU's stages stay resident while their units run.
- **Host-staged boundaries.** Each stage's output activations (forward) and input gradients
  (backward) are copied GPU→host→GPU to the next stage. There is no NCCL or P2P on the hot path,
  which is why it works without NVLink.
- **Bounded memory.** Activation memory is one stage's worth, and resident base weights are one GPU's
  stages. Only the small LoRA adapters stay resident and get optimized, each GPU
  holding the adapters of its own stages ([stage-local LoRA](#stage-local-lora)). Peak memory is
  independent of model depth.

## Configuration

A minimal dispatch-PP run (all keys are in the [config reference](../reference/config.md#pipeline-parallelism-dispatch-pp-options)):

```yaml
parallelism: dispatch_pp     # opt in to model-parallel mode
offload_master: true         # stream the frozen base from pinned CPU per block (required)
gpus: 4                       # the round-robin GPU pool

sample_packing: false        # or true: see "Packed documents" below
recipe: fp8_hybrid           # or bf16

lora: true                   # frozen base + trained adapters (the supported mode)
lora_rank: 16
lora_alpha: 32
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

### Key parameters

| Key | Meaning |
| --- | --- |
| `parallelism: dispatch_pp` | Enables the mode. Mutually exclusive with ZeRO sharding, `cpu_training`, and MoE expert parallelism. |
| `offload_master: true` | Streams the frozen base weights from pinned CPU per block. Required for models that can't sit resident; the same scheduler runs without it for models that fit. |
| `gpus` | Size of the round-robin pool. More GPUs pipeline more stages concurrently for throughput. `gpus: 1` also works (single-GPU streaming). |
| `recipe` | `bf16` or `fp8_hybrid` (see below). The online NVFP4 recipe is deferred; a pre-quantized NVFP4 checkpoint loads under `bf16` (see [Constraints](#constraints)). |
| `gradient_accumulation_steps` | Microbatch count. See [Effective batch](#effective-batch-and-throughput). |
| `SUROGATE_DISPATCH_STAGE_BLOCKS` | Env var; blocks per stage (default `4`). Larger stages mean fewer cross-stage handoffs but more resident VRAM per stage. |
| `SUROGATE_DISPATCH_STAGE_PLAN` | Env var; explicit stage sizes, comma-separated, summing to the layer count (e.g. `6,5,5,5,5,5,5,4`). Overrides `SUROGATE_DISPATCH_STAGE_BLOCKS`, for example to give the stage that also runs the lm-head fewer blocks. A plan may have more stages than GPUs: one task per GPU then interleaves the units of all its stages, taking whichever ready stage is furthest behind. |
| `SUROGATE_DISPATCH_LORA_LOCAL` | Env var; `1` (set by both trainers unless already set): [stage-local LoRA](#stage-local-lora). `0` replicates every adapter on every GPU. |
| `SUROGATE_DISPATCH_PREFETCH_BLOCKS` | Env var; the resident weight window in layers. Both trainers set it to the most layers any GPU runs plus two; the GRPO trainer keeps a value you set yourself, the SFT trainer always sets it. The window must hold all of a GPU's stages, or each stage re-streams its weights for every microbatch. |
| `SUROGATE_DISPATCH_STAGE_RESIDENCY` | Env var; `1`: with stage-local LoRA on more than one GPU, each GPU imports and keeps resident only its own stages' weights (plus the embedding with stage 0 and the lm-head with the last stage), and nothing streams. Its stages must fit on the GPU. Off by default; set for Qwen4-35B-A3B by the IR builder. |
| `SUROGATE_LOGPROB_NO_GRAD` | Env var; `1`: the log-prob pass keeps no saves for a backward and scores through the lm-head's log-prob kernels (the train step re-forwards each stage anyway), and also returns each position's top-1 token (`last_logprob_argmax()`). Off by default; set for Qwen4-35B-A3B. |
| `SUROGATE_LOGPROB_ARGMAX` | Env var; `1`: `compute_logprobs` also returns each position's top-1 token (`last_logprob_argmax()`), at the cost of one more pass over the vocabulary. Off by default. |
| `SUROGATE_NO_GRAD_RETIRE` | Env var; `1`: a forward that keeps no saves (log-prob scoring) recycles a layer's op buffers once the next layer ran. Off by default; set for Qwen4-35B-A3B. Not for models whose later layers read an earlier layer's buffers (shared K/V). These Qwen4 switches are set once per process by the IR builder. |
| `SUROGATE_TRAIN_KV_FP4_ROUND_TRIP` | Env var; `0` switches Qwen4-35B-A3B's K/V FP4 round trip off (on / off comparisons only; the model is trained with it). |
| `SUROGATE_TRAIN_QSA` | Env var, read when the graph is built: unset trains Qwen4-35B-A3B's full attention sparse past 2,051 positions, as served; `0` builds it dense; `1` turns each dense fallback past 2,051 positions, and an indexer or attention geometry the training kernels do not cover, into an error. Other values are refused. See [Qwen4-35B-A3B: sparse attention as served](#qwen4-35b-a3b-sparse-attention-as-served). |
| `SUROGATE_TRAIN_DSA` | Env var, read when the graph is built: the same switch for NemoChonk-Nano's DSA sparse attention. Unset trains its MQA layers sparse past 2,048 positions, as served; `0` builds them dense; `1` turns each dense fallback into an error. See [NemoChonk-Nano: DSA sparse attention as served](#nemochonk-nano-dsa-sparse-attention-as-served). |
| `SUROGATE_TRAIN_W4A4_EMULATION` | Env var; `1`: routed NVFP4 experts read their inputs after the serving engine's W4A4 activation quantization (per-expert static input scales via `set_moe_act_input_scales`), so trainer log-probs match a W4A4-served model. Off by default. |
| `sequence_chunks` | Runs each row as windows of `sequence_len / sequence_chunks` tokens through every stage. See [Long sequences](#long-sequences-chunked-up-to-131k). |

### Stage-local LoRA

With `SUROGATE_DISPATCH_LORA_LOCAL=1` (the default under dispatch-PP), each GPU allocates, trains and
checkpoints only the adapters of the stages it runs (stage `s` on GPU `s % gpus`). Replicated LoRA
(`0`) keeps every layer's adapter on every GPU, collects every stage's gradients on GPU 0, runs the
optimizer there and copies the weights back to all GPUs through the host. Its checkpoint holds one shared
optimizer-state file, which every GPU reads back on resume: GPU 0 writes it alone while only GPU 0 holds optimizer
state, and every GPU takes part once all of them hold it (after such a resume).

- **What it saves.** Adapter weights, gradients and optimizer state for the other GPUs' layers, plus the
  host round trip on every step. On Qwen3.5-35B-A3B at 131k with expert LoRA (8× RTX 5090), the peak per
  card goes from 27.3 to 23.9 GB at r8, and r16, out of memory replicated, fits at 24.5 GB. At 4k the
  r16 train step goes from 5.2 to 1.65 s.
- **What stays the same.** Log-probs and exported adapters match the replicated run bit for bit, and
  grad norms to 6e-7. The LoRA grad norm is summed across the GPUs inside the step: each GPU's share is
  gathered exactly and summed on the host in GPU order, so the norm (and the clip it sets) does not depend
  on the NCCL topology. Every GPU applies its own update.
- **Files.** The exported adapter is one PEFT file: rank 0 writes the tensors that every rank
  contributes. A checkpoint holds that adapter plus the optimizer state as one file per rank, and a
  resume reproduces the next steps exactly.
- **When to use it.** Always, with the [SFT](../reference/cli.md#sft) and [GRPO](rl-training.md) trainers. Only the native API's one-step-stale mode
  (`dispatch_pp_train_step_multigpu(stale=True)`, which the trainers do not use) needs replicated LoRA.
  The stage plan is part of the adapter layout: keep `SUROGATE_DISPATCH_STAGE_PLAN` (or
  `SUROGATE_DISPATCH_STAGE_BLOCKS`) fixed for a run and its resumes. The dispatch-PP entry points refuse
  a plan whose layers would run on a GPU that does not hold their adapters.

### Long sequences (chunked, up to 131k)

`sequence_chunks: N` runs each row as `N` windows of `sequence_len / N` tokens. Every window passes
through every stage, and each stage carries the row's chunk state from window to window on its own
GPU: the attention K/V of the earlier windows, plus the Gated DeltaNet state (kept in FP32) and conv tails of
hybrid models (in the activation dtype; their gradient carry is FP32). Gradients are exact. The backward walks each row's windows last to first and
accumulates dK/dV. A row only costs the windows up to its last target; later windows are skipped in
every stage and pass. Models with Mamba2 layers (Nemotron-H) are refused: their scan state is not carried.

```yaml
sequence_len: 131072
sequence_chunks: 32           # 32 windows of 4,096 tokens
per_device_train_batch_size: 1
single_sample_bins: true      # GRPO: one sample per row (the GRPO trainer passes no position ids)
lora_dropout: 0.0
```

- **Requirements.** The same as for [chunked training](../reference/config.md#chunked-sequence-training-long-sequences) in general: `per_device_train_batch_size: 1`,
  `lora_dropout: 0` and BF16 attention. CUDA graphs are off under dispatch-PP anyway.
- **Chunk state for the backward.** Each stage needs a row's chunk state again before it runs that
  row's windows backward, but by then the forward of the later rows has overwritten it. A GRPO log-prob pass
  that keeps its boundaries also copies each row's chunk state to pinned host memory, and the train
  step copies it back. That budget is `SUROGATE_DISPATCH_CHUNK_SNAPSHOT_GIB` per GPU (default 4; about
  0.74 GB per 131k row for a stage with two attention layers). Rows past the budget, and steps without
  a kept log-prob pass, re-run the stage over the earlier windows instead (`SUROGATE_DISPATCH_KV_SWEEP=1`
  forces that). Both give bit-identical results.
- **Attention backward.** The kv-prefix attention backward sums each dQ element over its key blocks in
  a fixed order (ordered dQ), so chunked steps are bit-reproducible run to run.
- **Memory.** The stack also reserves the attention backward's dK/dV expansion over the whole row:
  about 2 GiB at 131k.

Production setting on 32 GB cards (a Qwen3.5-35B-A3B model's NVFP4 export, 8× RTX 5090, GRPO), with the base loaded as described in [QLoRA: compressed-tensors NVFP4](qlora.md#compressed-tensors-nvfp4-llm-compressor-exports):

```yaml
model: <path to the NVFP4 checkpoint>   # pre-quantized base, see QLoRA: compressed-tensors NVFP4
recipe: bf16
parallelism: dispatch_pp
offload_master: true
gpus: 8
sequence_len: 131072
sequence_chunks: 32
single_sample_bins: true
pad_to_multiple_of: 4096
lmhead_chunks: 32
per_device_train_batch_size: 1
lora: true
lora_rank: 16
lora_alpha: 32
lora_dtype: fp32                     # see "Adapter precision" below
lora_dropout: 0.0
lora_target_modules: [gate_proj, up_proj, down_proj]
recompute: false
qlora_recompute: false
fp8_weight_cache: off
```

```bash
export SUROGATE_DISPATCH_STAGE_PLAN=6,5,5,5,5,5,5,4   # the lm-head stage keeps one attention layer
export SUROGATE_DISPATCH_PREFETCH_BLOCKS=6            # resident window = the largest stage
export SUROGATE_DISPATCH_LORA_LOCAL=1
```

| | 32k | 64k | 131k |
| --- | --- | --- | --- |
| Warm step, 2 rows (log-prob pass + train step) | 5.48 s | 11.23 s | 29.53 s (8,876 tok/s) |

The step times were measured with bf16 LoRA; fp32 LoRA steps take the same time.

- **GPU memory.** Peaks at 131k are 28.4-30.5 GB per card with bf16 LoRA and 28.8-31.1 GB with fp32 LoRA
  (the fullest cards keep about 1.5 GB free).
- **Host memory.** About 77 KB per token of a dispatch call (see [GRPO steps](#grpo-steps)), on top of
  the pinned base.
- **End to end.** A GRPO step of ten 131k rows (1.3M tokens, two dispatch calls, `teacher_from_base`
  on, fp32 LoRA) took 186 s.

The stage plan is the setting that matters most. With 8 stages on 8 GPUs, the 6-block first stage and the 4-block
lm-head stage balance the critical path. A 16-stage plan (two stages per GPU) needs about 2 GB less
memory per card at 131k, but it is not faster at 32-64k.

### Qwen4-35B-A3B: sparse attention as served

Qwen4-35B-A3B is served with QSA sparse attention on its full-attention layers. A frozen indexer scores blocks of
4 cached positions, and once a query sees more than 2,051 positions it attends only to the 512 highest-scoring
complete blocks plus its own open tail block. Dense attention is the served function only up to 2,051 positions,
so by default the trainer computes the same selection and attends sparsely past it:

- **Rows up to 2,051 positions**, and windows whose prefix is within that length, run the dense kernels unchanged.
- **The sparse route** covers one unpacked row per micro-batch of at most 262,144 positions, whole or in windows;
  the row's length, or each window's length, must be a multiple of 4. A chunked row carries the block keys of its earlier windows, in the chunk-state
  snapshots too. The indexer weights (`self_attn.indexer.*`) are frozen.
- **Other layouts attend densely past 2,051 positions**, as without QSA, with one warning per layout: micro-batches
  of several rows, packed documents (a padding segment counts as one: the window holding a padded sample's end, or
  a dispatch-PP row given position ids), rows of more than 262,144 positions, other window lengths, in-process decoding and
  rollout-parity forwards. An indexer or attention geometry the training kernels do not cover trains dense with a
  warning.
- **`SUROGATE_TRAIN_QSA`.** `0` builds the dense graph, for on / off comparisons; `1` turns each of those dense
  fallbacks into an error, for runs that must train the served function everywhere.
- **Memory.** The saved selection costs 2 KB per token per full-attention layer.

To match a model served on the W4A4 expert route as well, add `SUROGATE_TRAIN_W4A4_EMULATION=1` (see
[Key parameters](#key-parameters)).

### NemoChonk-Nano: DSA sparse attention as served

NemoChonk-Nano's MQA layers are served with DSA sparse attention. A frozen indexer scores every earlier position,
and once a query sees more than 2,048 positions, it attends only to the 2,048 highest-scoring ones. By default the
trainer computes the same selection and attends sparsely past it, the same way as for Qwen4-35B-A3B above:

- **The selection** runs the serving engine's indexer kernels: the LayerNorm'd queries, the e4m3 queries and keys
  under power-of-two scales, the FP8 tensor-core scores, and the top 2,048 with ties to the lower position. The
  indexer's projections run through cuBLASLt. The engine uses its own batch-invariant GEMM there, so a query or key
  can differ from the engine's in its last BF16 bit.
- **The attention** runs the QSA kernels above with a block of one position: a deterministic backward, and the indexer
  keys of a chunked row's earlier windows carried in its chunk state (256 bytes per position and MQA layer).
- **Layouts** are as for QSA: rows of up to 2,048 positions and the windows within that length run the dense kernels
  unchanged; one unpacked row per micro-batch of at most 262,144 positions attends sparsely; other layouts attend
  densely with one warning each, or fail under `SUROGATE_TRAIN_DSA=1`.
- **Memory.** The saved selection costs 8 KB per token per MQA layer. A window's sparse backward reserves a bitmask
  of 32 KB per row of the window, sized for a 262,144-position history. Use windows of 1,024 tokens on 32 GB cards.

### Packed documents

With `sample_packing: true`, a row holds several documents back to back, and its position ids restart at each one.
The SFT trainer hands those position ids to every dispatch-PP call. Each stage then keeps the documents apart, as the
one-GPU path does:

- Attention is masked per document.
- The gated delta rule and the causal convolutions of hybrid models restart at every document. That includes
  NemoChonk-Nano's gated delta product, whose recurrence runs three steps per token.
- A model with sparse attention as served (QSA or DSA) attends densely within each document. Past the indexer budget
  that is not the served function, so the layer warns once.

These limits apply:

- **Sequence chunks.** Under `sequence_chunks > 1`, only attention keeps documents apart, window by window. A packed row
  with supervised tokens after a document start is refused on models with gated-delta-rule or causal-convolution
  layers, unless `allow_packed_chunked_gdn` is set. Train long rows one document per row (`sample_packing: false`).
- **Mamba2 models** (Nemotron-H) refuse packed rows, as on the one-GPU path, because their scan carries its state
  across documents.
- **Qwen4-35B-A3B** refuses packed rows too: its per-layer n-gram embeddings do not support them.
- **The native API** (`dispatch_pp_forward_logprobs_multigpu`, `dispatch_pp_train_step_multigpu`) takes the same
  position ids as an optional `position_ids` argument. Without it, each row is one sequence for every layer, as before.
  The GRPO trainer passes none, so set `single_sample_bins: true` for GRPO under dispatch-PP.

### FP8 weight streaming (`recipe: fp8_hybrid`)

Dispatch-PP on the 27B is transfer-bound: streaming the base weights over PCIe takes most of each
step. With `recipe: fp8_hybrid` (see [Precision & recipes](precision-and-recipes.md#fp8-hybrid)), the
frozen matmul base weights are quantized to FP8-E4M3 once, at load, and streamed as FP8. That halves
the bytes on the wire and feeds the FP8 GEMM directly. Only the matmul weights are quantized. Conv,
norm, `A_log` and other non-matmul parameters stay BF16, so those kernels lose no precision.

- The step is ~1.45× faster on the 27B (4× RTX 5090, seq 2048) than with BF16 streaming.
- Loss matches: FP8-E4M3 base quantization is near-lossless. It also halves the pinned host RAM
  needed for the base.
- Set `recipe: bf16` to disable and stream BF16 weights.

### Effective batch and throughput

A dispatch-PP step runs `M = gpus × gradient_accumulation_steps` microbatches, all accumulated into
one optimizer step:

```
Effective batch = gpus × per_device_train_batch_size × gradient_accumulation_steps
```

The weight stream costs the same per step, because each stage streams once and every microbatch
reuses it. Raising `gradient_accumulation_steps` spreads that cost over more tokens and keeps the
pipeline fuller (fewer bubbles) with no extra peak memory. It sets both your effective batch and your
throughput.

### GRPO steps

[GRPO](rl-training.md) drives the two halves of a dispatch-PP step itself. A staged forward through the loss stage returns
the per-token log-probs, Python forms the GRPO per-token gradients from them, and the staged backward is
seeded with those gradients. They are normalized by the step's loss tokens (`loss_scale`), as on the
standard path; the optimizer applies no second token scale.
With `teacher_from_base: true` each call first runs the same pass with the LoRA delta off; its log-probs
are the rows' teacher log-probs (a KL anchor to the base weights, `loss.teacher_tau`).

The log-prob pass keeps every stage's output boundary in host memory, so the training step over the same
rows skips its own forward (`SUROGATE_DPP_REUSE_FORWARD=0` turns this off). A call holds these boundaries
until its training step ends: about 77 KB per token of its rows on the 35B-A3B at 131k (57 KB of
boundaries over 8 stages, ~20 KB of chunk states). Freed blocks stay in a pinned pool for the next call
(`SUROGATE_PINNED_POOL_GIB`, default 32). A step with more tokens than fit runs as several calls, each with
its own log-prob pass and staged backward. The gradients accumulate on the stages' GPUs and one optimizer
update follows the last call, so the step trains exactly as one call would.

| Env var | Meaning |
| --- | --- |
| `SUROGATE_DPP_CALL_TOKENS` | Tokens per call; a row counts the windows up to its last target. Unset: half of the host's available memory (`MemAvailable`) at the start of the step, at `SUROGATE_DPP_HOST_BYTES_PER_TOKEN` bytes per token (default `120000`). |

**Adapter precision.** Use `lora_dtype: fp32` (the GRPO default) for expert LoRA. [Precision & recipes](precision-and-recipes.md#lora-dtype) explains the trade-off. The adapter's
gradients are kept in `lora_dtype` and summed over every window of every row in the step. With bf16
the running sum is rounded after each window. On a 1.04M-token step whose advantages largely cancel,
as a GRPO group's do, the bf16-summed expert gradient was 41 % off the FP32 one (cosine 0.93); the
shared-expert A matrices fared worst. BF16 masters also drop updates smaller than half a bf16 ulp, so at
GRPO learning rates the A matrices barely move. FP32 adds 0.6-0.7 GB per card at 131k on the 35B-A3B.

`broadcast_dtype: bf16` (the default) writes weight broadcasts as the FP32 masters rounded to BF16
(round to nearest even): the PEFT layout and size of a bf16 adapter (2.53 GB for r16 on the 35B-A3B's
experts), which is what a BF16 serving engine loads. Checkpoints keep the FP32 masters.
`broadcast_dtype: master` broadcasts them as stored.

## Data parallelism across pipelines

Several trainer processes, typically one per host, can each run the same dispatch-PP stage plan on their own
rows of every optimizer step. At each optimizer apply of `dispatch_pp_train_step_multigpu`, the pipelines sum
their LoRA gradients, valid tokens and loss, and every pipeline applies the same update to the same adapters.
It is part of the [native Python API](../reference/python-api.md); the SFT and GRPO trainers do not set it up.
LoRA only.

- **Pairs of GPUs.** Local GPU `g` holds the same stages in every pipeline, so the trainer links GPU `g` of
  all pipelines with one NCCL communicator per local GPU and sums each GPU's gradients there (stage-local
  adapters on every GPU; replicated adapters on GPU 0, after it collects them). Calls with
  `apply_update=False` and log-prob scoring passes exchange nothing.
- **Normalization.** The built-in cross-entropy is normalized by the global valid-token count, as one pipeline
  over all the rows would be, and `dispatch_pp_last_step_loss()` reports the loss of the whole step. Custom
  per-token gradients (`custom_dloss`) are summed over the pipelines, not averaged: seed them with global
  counts.
- **Every apply is checked.** The pipelines first agree on the step: stage plan, step index, loss kind,
  value-head mode and optimizer configuration. A step that differs is refused on every pipeline, and the open
  step is dropped. A commit exchange confirms that every pipeline has its sums before any of them runs the
  optimizer.
- **Setup is checked.** The pipelines must run the same NCCL version, GPU model and SM count, local GPU count,
  LoRA gradient layout and configuration, and stage-local setting. A refusal on one pipeline is a refusal on
  all of them.

### Setting it up

```python
import os
from surogate.train import dispatch_pp_dp as dp

# Before the trainer is built: NCCL fixes its network interface at its first use in the process.
os.environ["NCCL_SOCKET_IFNAME"] = "eth0"   # the interface that reaches the other pipelines
# os.environ["NCCL_IB_DISABLE"] = "1"       # without RDMA

trainer = build_trainer()                   # the same dispatch-PP LoRA trainer in every pipeline
dp.setup(trainer, rank, size, "10.0.0.1", 29600,   # pipeline 0's address as the others reach it
         config_fingerprint=dp.fingerprint(stage_plan="6,5,5,5,5,5,5,4", sequence_len=131072))
trainer.dispatch_pp_dp_check_sync()         # same adapters and optimizer state everywhere

for step_idx, batch in enumerate(batches):
    mine = dp.shard_rows(batch.token_counts, rank, size, groups=batch.group_ids)
    # One row per micro-batch (per_device_train_batch_size: 1); los / his are the stage plan's layer ranges.
    trainer.dispatch_pp_train_step_multigpu(batch.inputs[mine], batch.targets[mine], los, his,
                                            opt_config, step_idx, num_microbatches=len(mine))
```

| Call | What it does |
| --- | --- |
| `dp.setup(trainer, rank, size, host, port, ...)` | Collective. A TCP rendezvous: pipeline 0 listens on `host:port`, generates the NCCL ids and hands them to the others (no shared filesystem). `size` is at least 2. Every pipeline must bring the same pipeline count, local GPU count and configuration fingerprint (yours, plus a digest of the installed build). A mismatch is refused on pipeline 0 and on the pipelines already connected; the others time out. Connections that do not speak the protocol are ignored. Refuses to start without `NCCL_SOCKET_IFNAME`. `rendezvous_timeout_s` defaults to 1800. |
| `dp.fingerprint(**facts)` | A short digest of what every pipeline must agree on (stage plan, sequence length, LoRA config, ...). |
| `dp.shard_rows(token_counts, rank, size, groups=None)` | This pipeline's rows of a step: a deterministic split balanced by tokens. Rows with the same `groups` key (the turns of one trajectory, say) stay on one pipeline. Every pipeline needs at least one row per step, so fewer groups than pipelines is refused. |
| `dp.sample_mean_dloss(targets, global_samples, sample_rows=None)` | Per-token `custom_dloss` seeds for the mean over samples of each sample's token mean, over the global batch. |
| `trainer.dispatch_pp_dp_check_sync(extra_digest=0)` | Collective. Compares a 64-bit digest of every GPU's LoRA state (master adapters, optimizer moments, optimizer step) across the pipelines, plus `extra_digest`, your own digest of state kept outside the trainer (a value head, say); raises if any differs. Run it after every adapter or checkpoint load and at every checkpoint. |
| `trainer.dispatch_pp_dp_allreduce(values)` | Collective. Sums host values over the pipelines, such as the gradients of parameters kept outside the trainer. |
| `trainer.dispatch_pp_dp_last_timing()` | The last apply's exchange: `wait_s` (waiting for the slowest pipeline), `reduce_s` (the gradient sums) and `bytes`. |
| `trainer.dispatch_pp_dp_close()` | Collective teardown. While an `apply_update=False` call has left a step open, it acts as `dispatch_pp_dp_abort()`. |
| `trainer.dispatch_pp_dp_abort()` | Local teardown: the other pipelines' next exchange fails at once instead of waiting for its timeout. |
| `dispatch_pp_dp_active`, `dispatch_pp_dp_rank`, `dispatch_pp_dp_size` | Trainer properties. |

### Failures and timeouts

- **A pipeline that leaves is noticed at once.** The rendezvous connections stay open as a liveness link,
  owned by the trainer. NCCL's abort sends nothing to the peers, and its shared-memory, peer-to-peer and
  InfiniBand paths do not report a peer that left, but a closed socket does. Every wait polls NCCL's errors,
  the link and a timeout. A link that goes silent ends by TCP keepalive. Over shared memory a peer that has
  already left could still complete an exchange with its last posted data, so once a peer's link has closed no
  new exchange starts: the error says another pipeline left before the exchange started.
- **Timeouts.** `SUROGATE_DPP_DP_TIMEOUT_S` (default 3600 s, `0` = none) bounds each wait on the peers.
  `SUROGATE_DPP_DP_BARRIER_TIMEOUT_S` (default 4 × that) bounds the first exchange of an apply, which also
  waits for the slowest pipeline. `setup` takes them as `timeout_s` and `barrier_timeout_s`.
- **Errors.** A failed exchange, or any error out of a dispatch-PP train or scoring call (argument checks
  included), tears data parallelism down on that pipeline and raises. The trainer stays usable, and the other
  pipelines' next exchange fails promptly. The pipelines may no longer hold the same adapters: resume every
  pipeline from the same checkpoint, call `setup` again, then `dispatch_pp_dp_check_sync()`. A step refused by
  every pipeline, or a failed sync check, keeps data parallelism up.
- **Your own errors.** If your code cannot finish a step the other pipelines expect, call
  `trainer.dispatch_pp_dp_abort()` (or exit), so they fail promptly too.

While it is on, `update_with_config`, `train_step_graphed`, the single-GPU `dispatch_pp_train_step` and
one-step-stale updates are refused, and the refusal tears data parallelism down on that pipeline. Set it up
between optimizer steps: `dispatch_pp_dp_init` is refused while an `apply_update=False` call has left a step
open or a one-step-stale update is pending.

## Constraints

- LoRA with a frozen base is the supported training mode. Full fine-tuning runs with `M = 1`
  (cross-microbatch gradient accumulation for FFT is not wired up yet).
- Can't be combined with ZeRO sharding (`zero_level > 1`, `shard_weights`, `shard_gradients`),
  `cpu_training`, or [MoE expert parallelism](moe.md#expert-parallelism-ep) (`ep_size > 1`).
- CUDA graphs are turned off automatically, because per-stage weight streaming can't be captured.
- Recipes: `bf16` or `fp8_hybrid`. The online NVFP4 recipe for stage streaming is deferred: the
  4-bit base hurts convergence on this architecture, and the block-scaled transpose cancels out the byte
  savings. A pre-quantized NVFP4 checkpoint loads as the base under `recipe: bf16`: its experts
  stream as NVFP4 and are dequantized to BF16 on the GPU ([QLoRA](qlora.md)).
- `recompute: true` (the dispatch default) bounds activation memory by replaying each stage's forward
  during the backward pass. `recompute: false` keeps the stage re-forward's activations instead, which saves
  one block forward per backward window (131k: 44.4 -> 37.8 s per step); with a QLoRA or pre-quantized base
  it also needs `qlora_recompute: false`.
- One-step-stale updates (native API only) need replicated LoRA (`SUROGATE_DISPATCH_LORA_LOCAL=0`).
- Chunked sequences need `per_device_train_batch_size: 1` and `lora_dropout: 0`.
- Packed documents (`sample_packing: true`) are kept apart in every layer in unchunked rows; under sequence chunks only
  attention keeps them apart. See [Packed documents](#packed-documents).

## Example

A complete config for Qwen3.6-27B on 4× 32 GB GPUs ships at
[`examples/sft/qwen35/qwen36-text-lora-fp8-pp.yaml`](https://github.com/invergent-ai/surogate/blob/main/examples/sft/qwen35/qwen36-text-lora-fp8-pp.yaml).

```yaml
model: Qwen/Qwen3.6-27B
gpus: 4
per_device_train_batch_size: 1
gradient_accumulation_steps: 8     # M = gpus*GA = 32 microbatches/step

sample_packing: false               # one document per row (packing works too: see Packed documents)
sequence_len: 2048
recipe: fp8_hybrid                  # FP8 weight streaming (half the PCIe bytes)

parallelism: dispatch_pp
offload_master: true               # stream the frozen base from pinned CPU

lora: true
lora_rank: 16
lora_alpha: 32
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

---

## See also

- [Multi-GPU Training](multi-gpu.md): the data-parallel paths, for models whose base fits on one GPU
- [Offloading](offloading.md): how `offload_master` keeps the base in pinned CPU memory
- [Precision and recipes](precision-and-recipes.md): the `bf16` and `fp8_hybrid` recipes used for streaming
- [Config reference](../reference/config.md): every dispatch-PP option
- [Back to docs index](../index.md)
