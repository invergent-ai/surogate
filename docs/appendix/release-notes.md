# Release notes

Here is what changed in each Surogate Engine release, newest first.

The full list of changes in every release is on the [GitHub Releases](https://github.com/invergent-ai/surogate/releases) page.

<!-- releases -->

## December 30, 2026: Faster engine startup

### Serving

- **Models start faster, with the same replies.** At startup the engine ran every decode CUDA Graph once, a full decode round for each batch size, and threw the result away. It now only prepares them, which is all a graph needs before its first round. On a DGX Spark, NemoChonk-Nano with 32 lanes loads in 10.8 s instead of 23.1. Inkling-2-Mini with DFlash 2 and adapters takes 12.7 s instead of 19.2, and Qwen4 with 16 lanes 10.8 s instead of 12.1. The more lanes and the larger the model, the more it saves. The first requests after startup take as long as before ([#467](https://github.com/invergent-ai/surogate/pull/467))

## December 29, 2026: Follow-up turns reuse the conversation on Jinja templates

### Serving

- **A follow-up turn reuses the conversation again** on models whose chat template the engine renders through Jinja, such as Surogate3.7 (a Qwen3.5 fine-tune). Before, every follow-up re-read the whole conversation; only an exact repeat of a prompt was reused. The engine found where the next turn stops matching by comparing text. Qwen3.5's prompt ends with `<think>` and a newline, and the next turn writes two newlines there, which are one token, so the saved point never matched. It now ends after the last added token before that point. On a DGX Spark with 24 agents and 8k-token histories on 32 lanes, 72 of 72 follow-ups resumed instead of none, with a TTFT of 0.41 s instead of about 3.2 s. NemoChonk-Nano, Qwen4 and the templates the engine renders by hand were not affected ([#466](https://github.com/invergent-ai/surogate/pull/466))

## December 23, 2026: NemoChonk decode speed

### NemoChonk-Nano

- **Faster decoding with several users, the same output.** On a DGX Spark with MTP over 55k-token agent contexts, a decode step takes 46.5 ms instead of 49.4 for one user, 83 instead of 92 for four and 128 instead of 143 for eight: about 7, 10 and 12% more tokens per second. Greedy and seeded replies are unchanged. The LM head reads its weights once for rounds of up to 16 tokens, four users' MTP rounds, instead of once per 8. The gated delta product decode kernel reads and writes its state 16 bytes at a time and loads a round's tokens together, so a four-user commit takes 35 µs instead of 90. The sparse attention loads the next 32 keys while it computes the current ones. MTP verification of sampled rows (temperature with no top-k or top-p, the default) runs in parallel over the vocabulary instead of on one block per row, with the same draws ([#465](https://github.com/invergent-ai/surogate/pull/465))
- **`SUROGATE_SERVE_W8_PIPELINED=1`** runs NemoChonk-Nano's W8 projections on the pipelined kernel outside Hopper. It writes the same bits; on a DGX Spark each decode step is 0.7 to 1.2 ms shorter, which the numbers above include. See [Environment](../inference/cli.md#environment)

## December 21, 2026: Per-row reasoning effort in SFT

### Training

- **Conversation rows carry their own reasoning effort.** An optional `reasoning_effort` column (`reasoning_effort_field`) renders each conversation at the effort it was collected at. Before, `surogate sft` rendered every row at the model's default, so a NemoChonk-Nano row collected at `low` or `max` was trained behind a `high` prompt.
  - Rows without a value, and datasets without the column, render as before.
  - When a run combines several datasets and only some have the column, the other rows use the default effort.
  - If your dataset already has a column with this name, its values now apply. Cached tokenizations are rebuilt.
  - See [Datasets](../guides/datasets.md#conversation).

## December 21, 2026: Packed documents under dispatch-PP

### Training

- **Dispatch-PP keeps packed documents apart.** With `sample_packing: true`, every stage now reads the rows' position ids and keeps each packed document to itself, as the one-GPU path does. Attention is masked per document, and the gated delta rule and the causal convolutions restart at every document. Before, a dispatch-PP row was one sequence for every layer, so a packed document attended to, and carried state from, the ones before it.
  - Under `sequence_chunks > 1`, attention keeps the documents apart window by window. Models with gated-delta-rule or causal-convolution layers then refuse supervised packed rows, as the one-GPU path does, unless `allow_packed_chunked_gdn` is set. Mamba2 models refuse packed rows in any case, and so does Qwen4 (its per-layer n-gram embeddings), now before any work starts.
  - The SFT trainer passes the position ids when it packs. The native `dispatch_pp_forward_logprobs_multigpu` and `dispatch_pp_train_step_multigpu` take them as an optional `position_ids` argument.
  - See [Packed documents](../guides/dispatch-pp.md#packed-documents).
- **Packed documents on NemoChonk-Nano.** Its gated delta product runs three recurrence steps per token, and the per-document gated delta rule now maps documents onto those steps. Before, a packed row failed with "packed documents cover ... tokens".

## December 21, 2026: NemoChonk-Nano trains long rows as served

### Training

- **DSA sparse attention in training.** Past 2,048 positions, NemoChonk-Nano's MQA layers attend only to the 2,048 positions their frozen DSA indexer selects. The trainer now does the same, so rows longer than 2,048 tokens train the function the engine serves instead of dense attention.
  - The selection runs the serving engine's indexer kernels: e4m3 queries and keys under power-of-two scales, FP8 tensor-core scores, and the top 2,048 with ties to the lower position.
  - The attention forward and backward run over the selected positions only, with a deterministic backward. They reuse the QSA training kernels with a block of one position.
  - Chunked rows (`sequence_chunks`) carry the indexer keys of their earlier windows. On six RTX 5090s, a step of 6 rows of 5,000 to 30,000 tokens in windows of 1,024 takes the same time and memory as dense attention.
  - `SUROGATE_TRAIN_DSA=0` trains dense attention, and `1` makes every dense fallback an error.
  - On rows of 5,000 and 30,000 tokens, the trainer's log-probs differ from the serving engine's by 0.07 on average past position 2,048, against 0.09 when the trainer attends densely. The earlier advice to keep fine-tunes at 2,048 tokens per row is lifted for unpacked rows of up to 30,000 tokens.
  - See [NemoChonk-Nano: DSA sparse attention as served](../guides/dispatch-pp.md#nemochonk-nano-dsa-sparse-attention-as-served).

## December 21, 2026: Fine-tune NemoChonk-Nano

### Training

- **LoRA fine-tuning of NemoChonk-Nano** (NemoChonk-Nano-95B-A7B-Preview-NVFP4A16) from its release, on six 32 GB GPUs with dispatch pipeline parallelism.
  - Every projection takes an adapter: the GDP and MQA mixers, the dense FFNs, the shared expert, the latent projections, and the 512 NVFP4 routed experts.
  - `scripts/nemochonk_training_view.py` writes the directory the trainer loads.
  - Adapters export under the release's module names, which the engine serves.
  - The trainer's log-probs and LoRA gradients agree with an independent reference.
  - A training step on six RTX 5090s takes about 4 s for 6 rows of 1,024 tokens.
  - See [Fine-tuning NemoChonk-Nano](../guides/nemochonk.md).
- **Mistral chat rendering for training.** Checkpoints that ship no chat template, but spell the Mistral tekken v15 protocol markers as special tokens, now render training conversations with the serving engine's own Mistral renderer. The trained tokens are the served prompt's tokens. That covers system prompts, tools, `[MODEL_SETTINGS]`, `[THINK]` and tool calls.
- **MoE routing with more than 8 experts per token.** The routing kernels sized their per-token arrays for 8 entries, and the combine summed at most 8 experts. A model routing to more experts read past those arrays and dropped its 9th and later experts. Up to 16 now work, and more are refused.
  - The combine now sums in FP32 and rounds once. This changes the numerics of top-8 models such as Qwen MoE models slightly: their combined expert output is now closer to an FP32 sum.
- **Fixes.**
  - The dequant buffer pool shares buffers of equal size across layouts. An expert stack's up and down weights held two buffers with one slot.
  - The RMSNorm backward of a frozen weight no longer fails.
  - A split's zero gradient now runs under dispatch-PP.
  - SFT evaluation under dispatch-PP scores through the stage pipeline instead of running the whole model on every GPU.

## December 21, 2026: NemoChonk-Nano adapters in the engine

### NemoChonk-Nano

- **Serve LoRA adapters on NemoChonk-Nano.** `--enable-lora` now binds every projection the trainer adapts.
  - The GDP mixers' fused in-projection (`attention.wqkv`, `wo_gate`, `w_decay`, `w_beta`) and `attention.wo`.
  - The MQA `wq`, `wk`, `wv`, `wo`.
  - The dense FFNs, the shared expert, the latent projections, and every routed expert.

  This works on one card and over `--devices`, where each stage binds the adapters of its own blocks. A routed expert's up-projection delta is added before its clamped ReLU², as in training. Expert adapters may have their own rank (`rank_pattern`, `--max-expert-lora-rank`, up to 64). With no adapter, or a zero one, the experts compute exactly what they did before.

  Against the trainer, the per-token log-prob change each adapter makes agrees for every target group, and four planted export faults are all caught. A fine-tuned adapter loads and serves with the held-out loss the trainer measured. The expert adapters cost about 266 MiB of GPU memory per adapter slot per unit of expert rank, so set `--max-expert-lora-rank`. See [NemoChonk-Nano in NVFP4](../inference/serving-models.md#nemochonk-nano-in-nvfp4).

## December 20, 2026: Reply sampling flags in `surogate serve`

### Serving

- **`surogate serve` passes the reply-phase sampling flags through.** `--reply-temperature`, `--reply-top-p`, `--reply-top-k` and `--reply-min-p` were refused as unknown options by `surogate serve` and `surogate serve --generate`, although the engine takes them; only the engine binary started directly accepted them. `--decision-adapter` is passed through as well. The flags and the request fields `reply_temperature` and the like are now documented. See [Sampling defaults](../inference/cli.md#sampling-defaults) ([#455](https://github.com/invergent-ai/surogate/pull/455))
- **`--greedy` in `--generate` covers the reply temperature.** With a reply-phase sampler, `surogate serve --generate --greedy` drew the answer at the reply temperature; it is now argmax, as on the server ([#455](https://github.com/invergent-ai/surogate/pull/455))
- **`--decision-adapter` in the server's help.** `surogate-engine --help` now describes the flag, which serves a decision adapter over the base model. See [Decision adapters](../inference/decisions.md#decision-adapters-system-15) ([#455](https://github.com/invergent-ai/surogate/pull/455))

## December 20, 2026: NemoChonk-Nano on several GPUs

### NemoChonk-Nano

- **Serve NemoChonk-Nano over several GPUs.** `--devices` splits its 40 blocks into one pipeline stage per card, balanced by the weight bytes each stage holds. Each stage keeps only its own blocks; the embedding is on the first stage and the LM head on the last. With `--spec mtp`, the last stage also holds the MTP head and a second copy of the embedding, which the MTP head drafts from. On RTX 5090 cards, three or four cards serve 131,072-token contexts to eight sequences with `--spec mtp --draft-tokens 3`. Two cards serve it without MTP, or with MTP at `--max-num-batched-tokens 512`. One user decodes at about 180 tokens/s with MTP and greedy sampling, and four users at about 400 in total. Two, three and four cards give the same greedy tokens, with and without MTP, and a split of the first 14 blocks matches them on one card. Images stay on one card, and host-memory offload flags are refused for this model. See [NemoChonk-Nano in NVFP4](../inference/serving-models.md#nemochonk-nano-in-nvfp4)
- **No MTP head without MTP.** Started without `--spec mtp`, the engine no longer loads the MTP head, about 1.8 GiB, on one card either. A converted draft head is loaded only when MTP drafts with it
- **Kernel settings per device.** The sparse-attention and expert kernels set their shared-memory limit on every card they run on, instead of only on the first

## December 20, 2026: Muse-Glimmer 1.5

### Muse-Glimmer 1.5

- **Serve Muse-Glimmer-1.5-30B-NVFP4** from its safetensors release: `surogate serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 --vision --enable-auto-tool-choice --tool-call-parser muse_glimmer`. The ModelOpt mixed-precision export is served as it ships: the MLP in NVFP4 with its static activation scales; the attention projections, embeddings and head as NVFP4 weights over BF16 activations; and the sandwich norms' `1 + w`. Against vLLM with the release's model code, prompt token ids are identical, and teacher-forced loss agrees within 0.005 nats. On a DGX Spark one user decodes at about 14 tokens/s, four at about 52 in total and eight at about 103. See [Muse-Glimmer 1.5 in NVFP4](../inference/serving-models.md#muse-glimmer-15-in-nvfp4)
- **DFlash-2.** `--spec dflash --draft-tokens 7` drafts with the release's separate assistant, found beside the model or as its `-assistant` repository: about 30 tokens/s for one user (28 to 40 on English and code), and 87 in total for four and 156 for eight. 7 drafted tokens beat 10 and 15 on a DGX Spark
- **Images and video.** The 50-layer tower runs from the release's MXFP8 and NVFP4 weights. Images are loaded as vLLM's server loads them, transparency pasted onto white, and resized as the release's processor does. Videos are sampled at 2 frames per second, up to 600 frames, in pairs. Each pair's 2 x 2 patch blocks are averaged, as the release's processor does, so a pair costs at most 256 tokens
- **The 1.5 chat template**, token for token as vLLM renders it: reasoning efforts `low` to `xhigh`, deferred tools, and escaped special-token text. The template engine gained Jinja's `sameas` test, `unique`'s keywords and the `replace` filter. The model's `commentary` messages, written to the user before or between tool calls, come back in `content`
- **Muse-Glimmer 1.0 images** with transparency are also pasted onto white now, as vLLM does; before, transparent pixels kept their stored colour

## December 20, 2026: Turn detection FP8 by default, delta rule kernel

### Speech

- **Turn detection stores keys and values in FP8 by default.** `--kv-cache-dtype auto` now means `fp8`: e4m3 with a power-of-two scale per token and head, in half the memory of BF16. On an RTX 5090 of its own, `auto` admits 98 calls instead of 53, and the card serves them at a 99th percentile of 43 ms in the churn soak, as it serves 53 with BF16; a step of 53 calls takes 2 % longer with FP8 than with BF16. FP8 changes the top token of about 0.1 % of the chunks, all at logit near-ties, and no event outside the tests' near-tie classes. `--kv-cache-dtype bf16` keeps the reference's storage, with which a call in steps of its own matches the reference bit for bit. See [FP8 keys and values](../inference/turns.md#fp8-keys-and-values) ([#450](https://github.com/invergent-ai/surogate/pull/450))
- **Turn detection runs its Gated DeltaNet layers' delta rule with its own kernel in steps of several calls.** One launch per layer runs every call of a step, token by token in FP32 on each call's state in place in its slot, instead of the reference's chunked form, which pads a chunk's 8 tokens to 64 and, in steps of several calls, ran on a copy of each call's state. In the churn soak on an RTX 5090, the 99th percentile fell from 85 to 43 ms with FP8 at the 98 calls `auto` admits (steps of 19 ms on average instead of 35 ms), and from 52 to 43 ms with BF16 at 53 calls; the server starts in 14 s instead of 22 s. A call in steps of its own keeps the reference's form, bit for bit; `SUROGATE_TURNS_GDN=chunked` selects the chunked form for every step. The tests now also run long calls that switch between steps of their own and shared steps, held to the same gates. See [Capacity](../inference/turns.md#capacity) ([#449](https://github.com/invergent-ai/surogate/pull/449))

## December 19, 2026: Turn detection context memory

### Speech

- **The turn-detection churn soak starts with the ages it draws.** `surogate-turns-bench --soak` let each call stream in real time as soon as it had reached its starting age, while the others were still taking theirs, so the ages bunched and the calls held more K/V blocks than evenly spread ages do: up to the whole pool with FP8 at 98 calls on an RTX 5090, where two runs closed 25 and 18 calls for memory. Each call now waits at its age until every call has its own, pinging the server, and then streams from a random point of a chunk. Measured so, with the attention kernel, BF16 at 53 calls has a 99th percentile of 52 ms, FP8 at 53 calls 52 ms, and FP8 at the 98 calls `auto` admits 85 ms, with no call closed. See [Churn soak](../inference/turns.md#churn-soak) ([#448](https://github.com/invergent-ai/surogate/pull/448))
- **Turn detection attends with its own kernel in steps of several calls.** One set of launches per attention layer runs every continuing call of a step, reading the BF16 or FP8 blocks of keys and values in place, instead of copying each call's cache out of its blocks first. In the churn soak on an RTX 5090, the 99th percentile fell from 64 to 54 ms with BF16 at 53 calls, and from 126 to 55 ms with FP8 at 64 calls; FP8 at 98 calls had 97 ms, and 25 calls closed for memory in a soak whose call ages had bunched. A call in steps of its own keeps the reference's attention, bit for bit; `SUROGATE_TURNS_ATTENTION=gemm` selects the matrix products used before. Building the turn-detection server now needs the CUDA toolkit of PyTorch's CUDA major version. The tests now gate the body of the aggregator scores' drift, per comparison (99.9th percentile at most 0.035, 99th at most 0.02), and report its largest value, which any change in the last bits of a shared step draws anew (0.0788 with the kernel); the near-tie margin stays 0.0638. See [Capacity](../inference/turns.md#capacity) ([#447](https://github.com/invergent-ai/surogate/pull/447))
- **New turn-detection calls start promptly under load.** Since December 18 ([#438](https://github.com/invergent-ai/surogate/pull/438)), the step threads queued one job per due chunk. A step runs every waiting call's chunk but used up only one job, so under sustained load the jobs piled up, and a new call's start waited behind them for its `ready` message: up to 250 s with 48 calls on an RTX 5090. Each step thread now has at most one step job queued, and steps take the waiting chunks by the same rule as before. With the fix, 48 calls in the churn soak on an RTX 5090 had a 99th percentile of 57 and 59 ms in two runs, against 91 to 124 ms in five runs before it, and the 53 calls that `auto` admits with BF16 storage had 64 ms. See [Calls a card serves](../inference/turns.md#calls-a-card-serves) ([#445](https://github.com/invergent-ai/surogate/pull/445))
- **Turn detection keeps each call's context in blocks taken on demand.** A call holds 49.5 MiB of state from startup and takes its attention keys and values in blocks of 64 chunks as its context grows. A reset gives back every block but the first, and the end of the call gives back all of them. `--max-num-seqs auto` admits as many calls as the blocks that fit hold at contexts spread evenly up to the hard reset, with a margin of 4 standard deviations: 53 calls on an RTX 5090 of its own, where 37 fitted before. A call that needs a block when none is free is closed with WebSocket code 4429, counted in `surogate_turns_context_full_total`, and the other calls go on. `--kv-blocks N` sets the pool. See [Context memory](../inference/turns.md#context-memory) ([#444](https://github.com/invergent-ai/surogate/pull/444))
- **FP8 keys and values for turn detection.** `--kv-cache-dtype fp8` stores them as e4m3 with a power-of-two scale per token and head, in half the memory: 98 calls fit on an RTX 5090. BF16 stays the default (`auto`). On the golden calls, each in steps of its own, and four 1,990-chunk calls, FP8 changed about 0.1 % of the chunks' top tokens, all at near-ties, and moved one end of turn by three chunks in the same silence, as BF16 in shared steps could, since its scores drift further. See [FP8 keys and values](../inference/turns.md#fp8-keys-and-values) ([#444](https://github.com/invergent-ai/surogate/pull/444))
- **Turn detection tests allow a turn end to move in the same silence.** The decode chain ends a turn with the model's own end of turn or, after 6 chunks without speech, with its timer. When the model's end score is near its threshold in that silence, calls in shared steps or with FP8 storage can end the turn with the other of the two, up to 1.6 s earlier or later (0.64 s while an eager end of turn waits for confirmation). The tests now allow this when the reference has no speech in between. The threshold near-tie margin is now 0.0638, the largest score drift measured then, up from 0.0541. See [Parity with the reference](../inference/turns.md#parity-with-the-reference) ([#446](https://github.com/invergent-ai/surogate/pull/446))
- **`surogate-turns-bench --soak MINUTES`** runs a churn soak: calls at ages spread evenly up to `--cap-chunks`, closed at the cap and replaced, with latency percentiles, 4429 closures per call-hour and the GPU's busy share. It also checks the load: whether the calls streamed the whole time, the audio the server received, and how long a new call waited for its `ready` message. See [Measure a server](../inference/turns.md#measure-a-server) ([#444](https://github.com/invergent-ai/surogate/pull/444))

## December 18, 2026: NemoChonk-Nano

### NemoChonk-Nano

- **Serve NemoChonk-Nano-95B-A7B-Preview-NVFP4A16**, a Mistral 5 Nano model: gated delta product and sparse MQA attention over three residual streams, 512 NVFP4 experts and an MTP head. Convert its Mistral checkpoint with `python -m surogate.serve.convert.nemochonk` and serve it with `--spec mtp --draft-tokens 3`; the greedy output is the same as without MTP. On a DGX Spark it decodes at about 50 to 57 tokens/s for one user and 107 in total for four. See [NemoChonk-Nano in NVFP4](../inference/serving-models.md#nemochonk-nano-in-nvfp4)
- **Long prompts.** The DSA indexer keeps 2,048 keys per query over FP8 indexer keys, as the release does. A DGX Spark prefills about 2,300 tokens/s at 11k tokens and answers a 130k-token prompt after about 90 s, still finding a fact placed anywhere in it
- **Images.** Convert with the vision encoder (the default) and serve with `--vision`. Images are resized and laid out as mistral_common does for vLLM, so the prompt's token ids are the same as vLLM's
- **Prompts as mistral_common renders them**: the system prompt, `reasoning_effort` (`low`, `high`, `max`), tools and earlier reasoning. The reasoning comes back as `reasoning_content` and tool calls through the `mistral` parser

## December 18, 2026: Turn detection for voice agents

### Speech

- **Turn detection steps replay CUDA graphs.** At startup each step thread captures CUDA graphs of a step's fixed-shape parts, the audio encoder and the language model's layers between its attention layers, for every step size, and replays them with each call's attention run between them. A step of one call takes 18 ms instead of 30 ms on an RTX 5090. 32 calls of 20 seconds have a 99th percentile of 39 ms instead of 63 ms, and over whole 11-minute calls, 45 ms instead of 64 ms. On a card shared with busy speech synthesis, its 27 calls have 58 ms instead of 74 ms. (The figures without graphs were measured again beside these, so they differ slightly from the entries below.) The results are the same, bit for bit. The steps' other work shares the graphs' memory, so `--max-num-seqs auto` starts as many slots as before on an RTX 5090, alone or beside the speech servers; under a tight `--gpu-memory-limit-mib` they can cost a slot. Startup takes about 11 seconds longer. `--cuda-graphs off` runs without them. Each call also starts from a copy of the model's preroll state, computed once at startup. See [CUDA graphs](../inference/turns.md#cuda-graphs). ([#442](https://github.com/invergent-ai/surogate/pull/442))
- **Turn detection keeps up over long calls.** In a step of several calls, each call's attention over its cache now runs as two matrix products with an FP32 softmax, about a tenth of the cost of the reference's attention kernel at 8,000 cached tokens. Over whole 11-minute calls, one RTX 5090 serves 32 calls at a 99th percentile of 63 ms, down from 118 ms. On a card shared with busy speech synthesis, its 27 calls have a 99th percentile of 77 ms. A call alone in its steps still matches the reference bit for bit. On the golden calls, calls that share steps differed from it only at near-ties: a logit near-tie can change a chunk's tokens, and a threshold near-tie can move its event by one chunk. See [Parity with the reference](../inference/turns.md#parity-with-the-reference). ([#440](https://github.com/invergent-ai/surogate/pull/440))
- **Turn detection runs calls together.** The due chunks of all calls now run as one batch through the encoder and the language model, up to `--max-batch` calls a step (default 32), on one step thread by default (`--step-threads` was 4). One RTX 5090 serves 32 calls at a 99th percentile of 60 ms on 20-second calls and 118 ms over whole 11-minute calls, against about 20 calls before, and `--max-num-seqs auto` starts 37 slots there. A call alone in its steps still matches the reference bit for bit; calls that share steps decide like it except at near-ties. New metrics count the steps and their calls, and `surogate-turns-bench` measures a running server. See [Capacity](../inference/turns.md#capacity). ([#438](https://github.com/invergent-ai/surogate/pull/438))
- **Turn detection fits a GPU budget.** `surogate serve --turns` takes `--gpu-memory-limit-mib N`, with the LLM server's meaning: weights, call slots, working memory and the CUDA context stay within N MiB, with 1024 MiB of it free. `--max-num-seqs auto` starts as many calls as fit, and a number that doesn't fit is refused with the most that would. The startup line gives the memory held. A new Placement section covers a card of its own, one shared with the speech servers (about 16 calls with synthesis busy on an RTX 5090), and one shared with an LLM, with the memory arithmetic. See [Placement](../inference/turns.md#placement). ([#437](https://github.com/invergent-ai/surogate/pull/437))
- **Turn detection over a WebSocket.** `surogate serve --turns fishaudio/realtime1-mini-atd` serves Fish Audio's Realtime1-Mini-ATD on a CUDA GPU. A voice agent streams the caller's audio to `/v1/audio/turns`, says when its own reply is playing, and receives the caller's `taken`, `backchannel`, `eager`, `resumed` and `end` events, with the model's probabilities per chunk on request. The engine reimplements the model in C++ and matches its PyTorch reference bit for bit on the same PyTorch release. One RTX 5090 keeps up with about 20 calls. The checkpoint has its own license, the Fish Audio Community License v1.1. Built with Fish Audio. See [Turn detection](../inference/turns.md). ([#433](https://github.com/invergent-ai/surogate/pull/433), [#434](https://github.com/invergent-ai/surogate/pull/434))

## December 10, 2026: Surogate Engine 1.5.19

QSA training, a PPO critic, dispatch-PP data parallelism across pipelines, and faster long prompts on Qwen4-35B-A3B.

### Qwen4-35B-A3B

- **Training attends as served.** Past 2,051 positions, the trainer's full-attention layers follow the model's frozen QSA indexer, so long rows train the sparse attention the serving engine runs instead of dense attention. This covers one unpacked row per micro-batch; other layouts warn and train dense. `SUROGATE_TRAIN_QSA=0` trains dense. See [Qwen4-35B-A3B: sparse attention as served](../guides/dispatch-pp.md#qwen4-35b-a3b-sparse-attention-as-served). ([#400](https://github.com/invergent-ai/surogate/pull/400))
- **A DFlash 2 drafter.** Convert with `--dflash-model` and serve with `--spec dflash`. See [Qwen4-35B-A3B in NVFP4](../inference/serving-models.md#qwen4-35b-a3b-in-nvfp4). ([#398](https://github.com/invergent-ai/surogate/pull/398))
- **Decode on smaller GPUs such as the DGX Spark (GB10)**: faster FP4 K/V cache appends, hyper-connection projections in one pass over the rows, and, on GPUs with fewer than 96 SMs, a batch-consistent kernel for W8 projections of hidden size 2048 at 5-16 columns, which speeds up batched decode, MTP included. ([#398](https://github.com/invergent-ai/surogate/pull/398))
- **Long prompts prefill faster over the FP4 and BF16 K/V caches.** The sparse prompt attention of the QSA models read the whole history and masked it; it now reads only the blocks the indexer selected, as the FP8 cache already did. On a DGX Spark with an FP4 cache and a 262,144 context limit, the first token of a 114k-token prompt comes after 40 s instead of 64 s. `SUROGATE_SERVE_PROMPT_ATTENTION_GATHER=0` restores the earlier path. ([#425](https://github.com/invergent-ai/surogate/pull/425))
- **A context limit above 262,144 no longer slows every prompt.** Prefill CUDA graphs size the QSA block selection by `--max-model-len`, not by the prompt, so models with the QSA indexer now prefill without them above that limit. At a 1M limit on a DGX Spark, a 114k-token prompt takes 38 s instead of 57 s. `SUROGATE_SERVE_PREFILL_GRAPH=0` or `1` overrides the choice. See [Environment](../inference/cli.md#environment). ([#426](https://github.com/invergent-ai/surogate/pull/426))
- **`None` and `null` tool arguments are null** where the parameter's schema admits null (`"nullable": true`, or a `null` type, union branch, enum member or const), as vLLM's Qwen4 parser reads them. See [Qwen4-35B-A3B in NVFP4](../inference/serving-models.md#qwen4-35b-a3b-in-nvfp4). ([#402](https://github.com/invergent-ai/surogate/pull/402))

### LoRA

- **`train_router` trains the router.** Its router LoRA never reached the forward pass and started at zero, so it had no effect. It now enters the forward and starts like every other adapter; the router weight itself stays frozen. Adapters saved with `train_router` by earlier versions hold a zero router adapter. See [Verifying router training](../guides/moe.md#verifying-router-training). ([#403](https://github.com/invergent-ai/surogate/pull/403))
- **The shared expert's `gate_proj` is adapted.** With `gate_proj` targeted, a SwiGLU shared expert (such as Qwen3.5-MoE's and Qwen4's) now trains and exports its `gate_proj` pair too; before, only `up_proj` and `down_proj` had adapters. Older adapters import with a fresh pair (B = 0), and older checkpoints resume with a fresh optimizer. See [MoE](../guides/moe.md#adapters-saved-before-the-shared-expert-gate_proj-adapter). ([#411](https://github.com/invergent-ai/surogate/pull/411))
- **Routed experts at their own rank.** `lora_expert_rank` sets the routed experts' adapter rank apart from `lora_rank`; the export records it as PEFT `rank_pattern`, and `surogate merge` and the merge at load (`adapter_path`) scale each pair by alpha over its own rank. See [Routed experts at their own rank](../guides/moe.md#routed-experts-at-their-own-rank). ([#411](https://github.com/invergent-ai/surogate/pull/411))
- **A resume continues the optimizer's step.** LoRA checkpoints record `optimizer_step`, so Adam's bias correction matches the restored moments whatever step the loop passes. A load that cannot restore the moments restarts the optimizer at step 1 instead of taking several-times-too-large first updates. See [LoRA checkpoints and the optimizer step](../guides/optimizers.md#lora-checkpoints-and-the-optimizer-step). ([#411](https://github.com/invergent-ai/surogate/pull/411))
- **Merging at load finds the shared expert under either name** (`shared_expert` or `shared_experts`). ([#411](https://github.com/invergent-ai/surogate/pull/411))

### RL

- **PPO critic pieces for the native trainer.** Value-head mode (`set_value_head`), `reset_lora_optimizer()` for two adapters in one process, PPO policy and value losses and turn-based GAE (`surogate.grpo.ppo`), and progress rewards from CTRF test reports (`surogate.grpo.ctrf_reward`). See [PPO actor-critic](../guides/rl-training.md#ppo-actor-critic-native-api). ([#412](https://github.com/invergent-ai/surogate/pull/412))
- **PPO losses return the trainer's per-token gradient as `.dloss`.** Pass `TokenLoss.dloss` to the trainer: `-grad` for the actor, whose per-token gradient is taken with respect to each token's loss `-log p`, and `grad` (`dL/dv`) for the critic. `.grad` keeps the plain derivative. The `step_with_custom_loss` docstring now gives the right sign. See [Losses and advantages](../guides/rl-training.md#losses-and-advantages). ([#418](https://github.com/invergent-ai/surogate/pull/418))

### Dispatch-PP

- **Data parallelism across pipelines.** Several dispatch-PP pipelines, typically one per host, sum their LoRA gradients at every optimizer apply and apply the same update, with checked setup and steps, a liveness link and timeouts. See [Data parallelism across pipelines](../guides/dispatch-pp.md#data-parallelism-across-pipelines). ([#414](https://github.com/invergent-ai/surogate/pull/414))
- **Stage-local grad norms are summed in a fixed order**, on the host, so the clip does not depend on the NCCL topology. ([#414](https://github.com/invergent-ai/surogate/pull/414))
- **LoRA checkpoints of replicated adapters on several GPUs no longer crash.** With `SUROGATE_DISPATCH_LORA_LOCAL=0` only GPU 0 holds optimizer state, and the save crashed in a write every GPU had to join. GPU 0 now writes the shared file alone; a split other than all GPUs or GPU 0 alone is refused. See [Stage-local LoRA](../guides/dispatch-pp.md#stage-local-lora). ([#422](https://github.com/invergent-ai/surogate/pull/422))
- **No exchange starts after another pipeline left.** Over shared memory, a pipeline that has already left could still complete an exchange with its last data; data parallelism across pipelines now refuses to start one once that pipeline's link has closed, and reports that it left. See [Failures and timeouts](../guides/dispatch-pp.md#failures-and-timeouts). ([#422](https://github.com/invergent-ai/surogate/pull/422))
- **Stall dumps.** When the trainer's workers make no progress for 45 s, or one stays in a phase longer than `SUROGATE_DPP_STALL_DUMP_S` (default 300 s), the trainer prints each worker's phase and native backtrace to stderr. See [A multi-GPU step that stalls](../guides/debugging.md#a-multi-gpu-step-that-stalls). ([#423](https://github.com/invergent-ai/surogate/pull/423))

### Training fixes

- **The convolution tail gradient is carried in FP32 between chunks.** Under chunked-sequence training (`sequence_chunks`, dispatch-PP windows), the gradient a GDN layer's short convolution hands back to the previous window was kept in the activation dtype (BF16) and added with stochastic rounding. It is now kept in FP32 and added with one round-to-nearest; columns without a carry are unchanged. ([#417](https://github.com/invergent-ai/surogate/pull/417))
- **The bias of a causal convolution is trained.** The backward of the short convolution did not get the layer's bias. With SiLU after the convolution (Nemotron-H's Mamba2 blocks, which have a bias by default), the slope was taken at the output without the bias, so the gradients of the input, the weight and the bias were off. In rows that hold one document the bias had no gradient at all, for LFM2 with `conv_bias: true` too. Gated-DeltaNet layers have no such bias and are unchanged. ([#427](https://github.com/invergent-ai/surogate/pull/427))
- **Sequence chunks are refused on models with Mamba2 layers.** The state of Nemotron-H's selective scan was not carried from one chunk to the next, so with `sequence_chunks > 1` every chunk started from an empty state, and the loss and the gradients were wrong without a word. The trainer now stops at its start with an error. See [Chunked-sequence training](../reference/config.md#chunked-sequence-training-long-sequences). ([#428](https://github.com/invergent-ai/surogate/pull/428))
- **Nemotron-H trains one document per row.** The state of its Mamba2 selective scan ran from one packed document into the next, so with `sample_packing`, which is on by default, every document but the first of a row was trained from the state of the one before. On models with Mamba2 layers packing is now off unless the configuration sets it, and refused where it does; the same holds for GRPO rows of several samples (`single_sample_bins`). The trainer also refuses such a row when it gets one. Without packing, documents longer than `sequence_len` are cut off at that length, so check it for long texts. The Nemotron examples no longer pack. Tokenizing again into the same `output_dir` now removes the shards of the earlier configuration, and multi-node workers tokenize again when the configuration or the number of nodes changed. A Nemotron-H run that started with packing does not resume at its place in the data: start it anew. See [`sample_packing`](../reference/config.md#dataset-settings). ([#429](https://github.com/invergent-ai/surogate/pull/429))
- **Nemotron-H's `use_conv_bias: false` is followed.** The setting was not read from `config.json`: the model was built with a convolution bias that such a checkpoint does not have, and its weights did not load. ([#428](https://github.com/invergent-ai/surogate/pull/428))
- **Router losses keep their weight under `sequence_chunks`.** Each chunk carried the full router aux / z-loss weight, so a step with N chunks had N times the unchunked weight; each chunk now carries 1/N. See [Chunked-sequence training](../reference/config.md#chunked-sequence-training-long-sequences). ([#403](https://github.com/invergent-ai/surogate/pull/403))
- **Exports keep `layer_types`.** `export_model` and full-weight checkpoints of hybrid linear-attention models (Qwen3.5/3.6) wrote every layer back as `full_attention`; they now keep the names `config.json` had. ([#403](https://github.com/invergent-ai/surogate/pull/403))
- **Chunked SFT steps replay each chunk's own routing rows.** With routing replay set and `sequence_chunks > 1`, `step` and `validate` replayed the first chunk's rows for every chunk. `train_step_graphed` and the dispatch-PP multi-GPU forward and train step now refuse replay. ([#407](https://github.com/invergent-ai/surogate/pull/407))
- **Packed documents under sequence chunks are refused on GDN / conv models.** The delta-rule state and conv tail ran from one packed document into the next; `allow_packed_chunked_gdn: true` trains such rows anyway (Qwen4 refuses packed documents in any case). See [Chunked-sequence training](../reference/config.md#chunked-sequence-training-long-sequences). ([#408](https://github.com/invergent-ai/surogate/pull/408))

### Serving

- **`--system-prompt-append PATH`** adds an operator text, such as the model's identity, to the system prompt of every chat request, on every chat route, token for token as if the client had added it. See [System prompt append](../inference/cli.md#system-prompt-append). ([#406](https://github.com/invergent-ai/surogate/pull/406))
- **`--reasoning-effort`** sets the effort of a thinking request that names none. See [Thinking](../inference/cli.md#thinking). ([#409](https://github.com/invergent-ai/surogate/pull/409))
- **`--thinking-guard-transition TEXT`** sets the sentence the thinking guard writes before it closes a thought, for example one that tells an agent to go on with its next step instead of a final answer. See [Thinking guard](../inference/cli.md#thinking-guard). ([#401](https://github.com/invergent-ai/surogate/pull/401))
- **A cancelled generation is answered with an error.** A request cut off by a server shutdown gets `503` (or an error event on a stream) instead of a `200` with its text cut short, so clients can retry it. See [Endpoints](../inference/api.md#endpoints). ([#399](https://github.com/invergent-ai/surogate/pull/399))
- **`/tokenize` no longer fails on partial UTF-8 tokens.** `token_strs` replaces bytes that are not valid UTF-8 on their own with U+FFFD, and the new `token_bytes` lists each token's exact bytes. See [Raw completions and tokenization](../inference/api.md#raw-completions-and-tokenization). ([#399](https://github.com/invergent-ai/surogate/pull/399))
- **MTP rounds skip the draft-mask step when no request is constrained** (a JSON schema, a required, named or strict tool call, or a thinking budget), which saves a host round trip per round. ([#405](https://github.com/invergent-ai/surogate/pull/405))
- **Opt-in debug dumps** for measurements: the head's input (`SUROGATE_SERVE_HIDDEN_DUMP`), the QSA indexer (`SUROGATE_SERVE_QSA_DUMP`) and DSpark drafts (`SUROGATE_SERVE_DSPARK_DRAFT_DUMP`). See [Environment](../inference/cli.md#environment). ([#404](https://github.com/invergent-ai/surogate/pull/404))

### Docs

- **Learn pages from zero**: [fine-tuning](../learn/fine-tuning.md), [preference training](../learn/preference-training.md), [reinforcement learning](../learn/reinforcement-learning.md) and [GPUs](../learn/gpus.md), a [Models](../getting-started/models.md) page, and fuller [config](../reference/config.md) and [CLI](../reference/cli.md) references. ([#410](https://github.com/invergent-ai/surogate/pull/410))

## December 6, 2026: Surogate Engine 1.5.18

### Training on images

- **GRPO on image prompts.** A GRPO environment can send an image with the prompt, and Qwen3.5 trains on it with the image's own positions. Single-turn only for now. See [Images in prompts](../guides/rl-training.md#images-in-prompts).
- **Image fine-tuning (SFT) works again on Qwen3.5.** `train_vision` crashed at step 0 with `std::bad_alloc`. The engine copied one position plane into all three MRoPE planes, so every image token looked like the start of a new document. Each plane is now copied on its own. Image tokens get their row and column positions, and on several GPUs each GPU reads its own rows. Text-only training is unchanged.
- An adapter exported to a separate rollout server no longer crashes the first time.

### Kits

- **A sixth GRPO kit, [research](../examples/kits/research.md)**: a 2B model learns to answer questions by searching a document collection, from 26.0% to 63.6% answer F1 in 40 steps on one GPU.

### Serving

- **Qwen4-35B-A3B**: serving and routed-expert LoRA training from its NVFP4 release, a packed FP4 K/V cache (`--kv-cache-dtype fp4`), image input, and `reasoning_tokens` in the chat usage.

## December 4, 2026: Surogate Engine 1.5.17

### GRPO

- **The kits run on a released engine.** 1.5.17 has both fixes the [GRPO kits](../examples/kits/index.md) needed after 1.5.16: evaluation with `chat_template_kwargs` in `extra_body` no longer crashes, and the engine no longer dies with `prefill lane set overflow` when more than 64 prompts are staged with 128 lanes.
- **Evals are no longer refused.** A whole-set eval (`num_examples: -1`) used to send every prompt at once, past the rollout server's queue, and most came back 429. `eval.max_concurrent` (default 128) caps eval requests in flight, and the server's queue is sized for them. See the eval options in [RL training](../guides/rl-training.md).
- **The mcp kit's reward can't be gamed by a list of names.** A name must appear as whole words with no other candidate answer next to it. Rescored, the published result holds.

### Serving

- **Community Qwen3.5-MoE GGUFs that keep their MTP layer** now load and serve.
- **Inkling-2**: image input, a DFlash 2 drafter beside DSpark, decision adapters on `/v1/decisions`, and lossless decode-speed options, all opt-in.
- **Per-request reasoning budgets** are enforced across a whole request, and reusable inference prefixes are scoped to a gateway-authenticated tenant.

## December 3, 2026: MCP agent kit

- **A fifth GRPO kit, [mcp](../examples/kits/mcp.md)**: Qwen3.5-2B learns to answer questions by calling the tools of an MCP server (a read-only SQLite music store), from 48.4% to 81.5% on 184 held-out questions in 30 steps on one L40S. Point the environment at your own stdio MCP server to train against it.
- Its reward counts a right answer in any form, with guards against hedging, so the base model is measured fairly. It uses a lower, decaying learning rate than the other kits: with a constant 1e-4 the agent collapsed after step 20, making more and more tool calls until it ran out of turns before answering.

## December 2, 2026: GRPO kits

### Four one-GPU recipes, with measured before and after

Each [GRPO kit](../examples/kits/index.md) teaches a small model one job with GRPO on a single GPU. It first scores the untouched model on a held-out set, so the run itself measures the before and after.

- **Four kits**: [countdown](../examples/kits/countdown.md) (arithmetic reasoning), [phone](../examples/kits/phone.md) (phone requests to function calls), [guard](../examples/kits/guard.md) (checking a message against a written policy) and [extract](../examples/kits/extract.md) (filling a JSON schema from a document).
- **Make your own.** Each kit is a task, a reward and three configs; [Make your own kit](../examples/kits/index.md#make-your-own-kit) shows how to start from one.
- The kits need two fixes merged after 1.5.16; see the note under [Run a kit](../examples/kits/index.md#run-a-kit).

## November 23, 2026: Surogate Engine 1.5.16

### Serving

- **Every engine option on `surogate serve`.** The serve command now accepts the engine options added since 1.5.10, and `--max-expert-lora-rank`.
- **Adapter banks only where you need them.** `SUROGATE_SERVE_LORA_MODULES` limits adapter banks to the modules your adapters cover, so the rest keep their fast base kernels. See [LoRA adapters](../inference/cli.md#lora-adapters).
- **Faster images.** The vision tower runs faster, and `--vision-fp8` runs its projections and, for large images, its attention in FP8.

[Release notes](https://github.com/invergent-ai/surogate/releases/tag/v1.5.16)

## November 5, 2026: Surogate Engine 1.5.14

### A serving engine for RL rollouts

- **Swap an adapter in place.** Load a new version of an adapter under the same name while its requests keep running (`--lora-swap in-place`, or `"in_place"` on the load call). See [Replacing an adapter in place](../inference/api.md#replacing-an-adapter-in-place).
- **Know which version sampled each token.** Each choice can report the adapter version behind every token. See [Which version sampled each token](../inference/api.md#which-version-sampled-each-token).
- **Choose the NVFP4 expert kernels.** `--moe-route auto|w4a16|marlin` picks how the routed experts of an NVFP4 mixture run, adapters included. See [NVFP4 expert route](../inference/cli.md#nvfp4-expert-route).
- **Structured output waits for reasoning.** JSON response formats now let a reasoning model finish thinking before the JSON starts.

### Training

- **GSPO.** A new loss variant with one importance ratio per sequence. See [GSPO](../guides/rl-training.md#gspo-one-ratio-per-sequence).
- **GRPO at 131k tokens on 32 GB cards** with dispatch pipeline parallelism, an NVFP4 base and stage-local LoRA. See [Long sequences](../guides/dispatch-pp.md#long-sequences-chunked-up-to-131k).

## October 28, 2026: Surogate Engine 1.5.13

### Thinking that ends in an answer

- **Thinking guard** (1.5.13). `--thinking-loop-guard` closes a thought that goes round in circles, and `--thinking-answer-reserve N` closes one that would use up the output budget, so the request answers instead of ending empty. See [Thinking guard](../inference/cli.md#thinking-guard).
- **Thinking retention** (1.5.11). With `--thinking-retention loop|all` the server keeps a model's reasoning and puts it back into later turns when a client resends the conversation without it. See [Thinking](../inference/cli.md#thinking).

### Conversations resume from host memory

**Host prefix cache** (1.5.12). `--prefix-cache-host-gb N` keeps conversations evicted from the KV cache in host RAM, so a long agent conversation resumes with a copy instead of a fresh prefill. See [Host prefix cache](../inference/cli.md#host-prefix-cache).

### Distillation and adapters

- **Rule self-distillation and a teacher per environment** (1.5.11). Give the teacher text only it sees (`teacher_model.rule`), and set a different teacher for each environment. See [Rule self-distillation](../guides/rl-training.md#rule-self-distillation).
- **LoRA serving without a draft head** (1.5.11). `--enable-lora` now starts on models served without MTP, with automatic KV sizing.

[Release notes](https://github.com/invergent-ai/surogate/releases)

## October 21, 2026: Surogate Engine 1.5.10

### Drop-in for vLLM clients

- **Prompts and tool calls as vLLM renders and reads them.** Tool schemas, `strict` and reasoning are rendered as vLLM does, and `--tool-call-parser qwen3_coder|qwen3_xml` reads tool calls exactly as vLLM 0.31's parser. See [Thinking](../inference/cli.md#thinking).
- **vLLM's context limits.** A prompt plus `max_tokens` longer than the context is refused with vLLM's HTTP 400, and `/v1/models` lists each model's served context (`max_model_len`, `context_length`). See [Endpoints](../inference/api.md#endpoints).

### Scheduling and caching

- **KV cache on demand.** `--kv-admission ondemand` (the default) starts a request as soon as its prompt fits and commits the rest as it generates. See [Scheduling](../inference/cli.md#scheduling).
- **Shared prompt prefixes with MTP.** A new agent conversation that shares a long preamble with earlier ones reuses its cache under speculative decoding.
- **KV-aware routing** across `--data-parallel` replicas.

### Training and models

- **CISPO**, a new GRPO loss variant (`variant: cispo`). See the [loss configuration](../guides/rl-training.md#loss-objective).
- **Mixed-precision NVFP4 checkpoints** from ModelOpt (W4A16 experts and head, FP8 attention) for Qwen3.5 mixtures.

[Release notes](https://github.com/invergent-ai/surogate/releases/tag/v1.5.10)

## October 12, 2026: Surogate Engine 1.5.9

### New hardware

- **DGX Spark (GB10).** The trainer and the serving engine run on the DGX Spark, with an aarch64 wheel. See [Installation](../getting-started/installation.md#dgx-spark-gb10) and [Compatibility](compatibility.md).
- **Hopper (H100, H200).** The serving engine now runs on Hopper, with FP8 mixtures, FlashAttention-3 and the shared-prefix cache. See [Hardware](../inference/index.md#hardware).

### Serving

- **One engine per GPU.** `--data-parallel` runs a whole copy of the model on each listed GPU behind one model id. See [Pipeline or data-parallel](../inference/cli.md#pipeline-or-data-parallel).
- **Base requests stay fast with adapters on.** Under `--enable-lora`, requests that select no adapter run the base kernels.
- **Gemma 4 tool calls** and DFlash speculative decoding for every target. See [Gemma 4 tool calls](../inference/serving-models.md#gemma-4-tool-calls).

### Training

Fixes for multi-GPU steps with CUDA graphs and ZeRO-2/3, `cpu_training` full fine-tunes and LoRA, and Qwen3.5 mixture routing.

## September 28, 2026: Surogate Engine 1.5.7

Covers 1.5.1 to 1.5.7.

### Decisions API

- **Ask a model to choose.** `POST /v1/decisions` scores a fixed set of options with one shared prefill and returns calibrated probabilities. See [Decisions API](../inference/decisions.md).
- **Thinking for unsure questions**, **option-order averaging** and a **calibration temperature** (`--decision-temperature`). See [Thinking](../inference/decisions.md#thinking), [Option-order averaging](../inference/decisions.md#option-order-averaging) and [Calibration temperature](../inference/decisions.md#calibration-temperature).

### Speech

- **Realtime speech recognition over a WebSocket.** See [Stream over a WebSocket](../inference/speech.md#stream-over-a-websocket).
- **Text-to-speech that streams**, on GPU with `--device N`, and several requests at once. See [Romanian text-to-speech](../inference/tts.md).
- **Usage you can bill**: transcriptions report the audio length and TTS reports the characters, and both servers expose `/metrics`.

### Serving

- **Gemma 4 mixture in NVFP4**, with DFlash speculative decoding. See [Gemma 4 mixture in NVFP4](../inference/serving-models.md#gemma-4-mixture-in-nvfp4).
- **Share a GPU safely.** `--gpu-memory-limit-mib N` caps what a server holds on each GPU, and `--api-key-file` keeps the API key off the command line. See [Sharing a GPU](../inference/cli.md#sharing-a-gpu) and [Endpoint and access](../inference/cli.md#endpoint-and-access).
- **Cached prompt tokens** are reported in Chat Completions and Anthropic usage. See [Usage and cached tokens](../inference/api.md#usage-and-cached-tokens).
- **OpenRouter provider catalog** and [public admission limits](../inference/cli.md#public-admission-limits). See [OpenRouter provider catalog](../inference/api.md#openrouter-provider-catalog).

### Training

- **Row packing** that trains the same as padded rows, so every example stays whole. See `row_packing` in the [configuration reference](../reference/config.md).
- **LoRA on Gated DeltaNet** (linear-attention) projections, and ZeRO-3 runs that export the full model.

## September 21, 2026: Surogate Engine 1.5.0

### Romanian speech

- **Speech recognition**, streaming and non-streaming, on GPU and CPU. See [Romanian speech recognition](../inference/speech.md).
- **Text-to-speech**, native, with optimized CPU kernels. See [Romanian text-to-speech](../inference/tts.md).

### Training

- **Single-GPU GRPO.** `surogate grpo-colocate` shares the model's weights between training and rollouts on one GPU, with agentic tool rollouts. See [Single-GPU GRPO](../guides/rl-colocate.md).
- **MiniCPM5 and Spark-X2.5**, for training and serving. See [Fine-tuning MiniCPM5 and Spark-X2.5](../guides/minicpm5-spark.md).
- **Candidate-only supervised loss**, for classification over a known set of answers. See [Candidate-only supervised loss](../reference/candidate-loss.md).

### Serving

- **New models**: Granite 4.2, Muse-Glimmer (text, images and video), and Harrier and EmbeddingGemma embeddings. See [Granite 4.2](../inference/serving-models.md#granite-42) and [Embedding model, CPU and GPU](../inference/serving-models.md#embedding-model-cpu-and-gpu).
- **Finished conversations stay cached**, so the next turn reuses them.
- **Parallel constrained decoding** for classification in chat. See [Parallel constrained decoding](../inference/api.md#parallel-constrained-decoding).

### Install

CUDA 13 is now the minimum. See [Compatibility](compatibility.md#cuda).

## August 22, 2026: Surogate Engine 1.4.8

Covers 1.4.1 to 1.4.8.

- **Restart-safe GRPO.** Rollouts already delivered survive a restart, and a resumed run picks up where it stopped. See [Resuming a run](../guides/rl-training.md#resuming-a-run).
- **One NVFP4 recipe with weight streaming**, and FP8 on Hopper. See [FP4 (NVFP4)](../guides/precision-and-recipes.md#fp4-nvfp4).
- **Faster CPU-streamed training.** GRPO steps on streamed hybrid models are about twice as fast, with partial weight residency for PCIe-bound steps.
- **GPUDirect Storage** in the released wheels, with a fallback to buffered reads. See [Debugging](../guides/debugging.md).

## July 25, 2026: Surogate Engine 1.4.0

Covers 1.3.0 and 1.4.0.

- **Dispatch pipeline parallelism for GRPO**, with turn-aware rollout budgeting. See [Dispatch Pipeline Parallelism](../guides/dispatch-pp.md#grpo-steps).
- **Long sequences in chunks.** Train sequences far longer than activation memory allows, with exact gradients (`sequence_chunks`). See the [configuration reference](../reference/config.md).
- **Preference datasets** (`{prompt, chosen, rejected}`) for offline DPO. See [Datasets](../guides/datasets.md).

<!-- /releases -->

Next: [Installation](../getting-started/installation.md) covers installing the current wheel, and [Compatibility](compatibility.md) lists the CUDA and driver versions it needs.
