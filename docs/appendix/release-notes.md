# Release notes

Here is what changed in each Surogate Engine release, newest first.

The full list of changes in every release is on the [GitHub Releases](https://github.com/invergent-ai/surogate/releases) page.

<!-- releases -->

## December 9, 2026: LoRA, a PPO critic and dispatch-PP across pipelines

Among the changes merged on `main` after 1.5.18, which ship in the next release:

### LoRA

- **The shared expert's `gate_proj` is adapted.** With `gate_proj` targeted, a SwiGLU shared expert (such as Qwen3.5-MoE's and Qwen4's) now trains and exports its `gate_proj` pair too; before, only `up_proj` and `down_proj` had adapters. Older adapters import with a fresh pair (B = 0), and older checkpoints resume with a fresh optimizer. See [MoE](../guides/moe.md#adapters-saved-before-the-shared-expert-gate_proj-adapter). ([#411](https://github.com/invergent-ai/surogate/pull/411))
- **Routed experts at their own rank.** `lora_expert_rank` sets the routed experts' adapter rank apart from `lora_rank`; the export records it as PEFT `rank_pattern`, and `surogate merge` and the merge at load (`adapter_path`) scale each pair by alpha over its own rank. See [Routed experts at their own rank](../guides/moe.md#routed-experts-at-their-own-rank). ([#411](https://github.com/invergent-ai/surogate/pull/411))
- **A resume continues the optimizer's step.** LoRA checkpoints record `optimizer_step`, so Adam's bias correction matches the restored moments whatever step the loop passes. A load that cannot restore the moments restarts the optimizer at step 1 instead of taking several-times-too-large first updates. See [LoRA checkpoints and the optimizer step](../guides/optimizers.md#lora-checkpoints-and-the-optimizer-step). ([#411](https://github.com/invergent-ai/surogate/pull/411))
- **Merging at load finds the shared expert under either name** (`shared_expert` or `shared_experts`). ([#411](https://github.com/invergent-ai/surogate/pull/411))

### RL

- **PPO critic pieces for the native trainer.** Value-head mode (`set_value_head`), `reset_lora_optimizer()` for two adapters in one process, PPO policy and value losses and turn-based GAE (`surogate.grpo.ppo`), and progress rewards from CTRF test reports (`surogate.grpo.ctrf_reward`). See [PPO actor-critic](../guides/rl-training.md#ppo-actor-critic-native-api). ([#412](https://github.com/invergent-ai/surogate/pull/412))

### Dispatch-PP

- **Data parallelism across pipelines.** Several dispatch-PP pipelines, typically one per host, sum their LoRA gradients at every optimizer apply and apply the same update, with checked setup and steps, a liveness link and timeouts. See [Data parallelism across pipelines](../guides/dispatch-pp.md#data-parallelism-across-pipelines). ([#414](https://github.com/invergent-ai/surogate/pull/414))
- **Stage-local grad norms are summed in a fixed order**, on the host, so the clip does not depend on the NCCL topology. ([#414](https://github.com/invergent-ai/surogate/pull/414))

### Fixes

- **Chunked SFT steps replay each chunk's own routing rows.** With routing replay set and `sequence_chunks > 1`, `step` and `validate` replayed the first chunk's rows for every chunk. `train_step_graphed` and the dispatch-PP multi-GPU forward and train step now refuse replay. ([#407](https://github.com/invergent-ai/surogate/pull/407))
- **Packed documents under sequence chunks are refused on GDN / conv models.** The delta-rule state and conv tail ran from one packed document into the next; `allow_packed_chunked_gdn: true` trains such rows anyway (Qwen4 refuses packed documents in any case). See [Chunked-sequence training](../reference/config.md#chunked-sequence-training-long-sequences). ([#408](https://github.com/invergent-ai/surogate/pull/408))

### Serving

- **`--reasoning-effort`** sets the effort of a thinking request that names none. See [Thinking](../inference/cli.md#thinking). ([#409](https://github.com/invergent-ai/surogate/pull/409))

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
