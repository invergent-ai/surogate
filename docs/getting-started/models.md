# Models

Every training run starts from a base model: someone else's pretrained weights that you adapt. This page helps you pick one, lists every model family Surogate trains and serves, and shows the models we trained with Surogate ourselves, so you can try the result before you train your own.

<!-- facts -->
- **13** model families ready to train, from 350M to 405B parameters
- **17** families the serving engine runs
- **6** small models we trained with RL, each with its score before and after
- **3** Romanian speech models, for recognition and text to speech

> [!TIP]
> **Not sure where to start?** Take a small Qwen3 or Qwen3.5 model (0.6B to 2B) and LoRA. Most quickstarts and every kit on these docs use one, so there's always a working config to copy. Move to a bigger base once the small one shows your idea works.

## How to pick a base model

<!-- cards -->
- **Size: as small as works.** Smaller trains faster, costs less, and serves cheaper. Try 1–4B first; go bigger only when the small one plateaus. [GPUs, from zero](../learn/gpus.md#the-table-to-keep) shows what fits where.
- **Dense or mixture-of-experts.** An MoE model (names like 30B-A3B) holds many parameters but uses few per token: fast to run, but all its weights still need memory. Start dense unless you need the extra capacity.
- **Instruct or base.** Instruct models already follow a chat format, which is what most fine-tunes and RL runs want. Base models are for pretraining-style work and full control of the format.
- **Text or vision.** To train on images, pick a vision family (Qwen3-VL, Qwen3.5) and check that your task needs them.

The license and the languages a model was trained on matter as much as its size. Both are on the model's Hugging Face page.

## Models you can train

Surogate reads the architecture from the checkpoint's `config.json` and builds the matching model definition. The size comes from the checkpoint, so any size of a supported family works; the sizes below are the ones people use most.

| Family | Sizes | Example configs |
|---|---|---|
| **Qwen3** | 0.6B, 1.7B, 4B, 8B, 14B, 32B | [BF16, FP8, FP4 and QLoRA](../../examples/sft/qwen3) |
| **Qwen3 MoE** | 30B-A3B, 235B-A22B | [MoE](../../examples/sft/qwen3moe) |
| **Qwen3-VL** | 2B, 4B, 8B, 32B | [Vision and text](../../examples/sft/qwen3vl) |
| **Qwen3.5 / Qwen3.6** | 3.5: 0.8B, 2B, 4B, 9B, 27B; 3.6: 27B | [Text, vision, pipeline](../../examples/sft/qwen35) |
| **Qwen3.5 / Qwen3.6 MoE** | 35B-A3B; 3.5 also 122B-A10B, 397B-A17B | [MoE](../../examples/sft/qwen35moe) |
| **Llama 3.1 / 3.2** | 3.1: 8B, 70B, 405B; 3.2: 1B, 3B | [Llama](../../examples/sft/llama) |
| **Gemma 4** | E2B, 12B, 26B-A4B (text) | [LoRA](../../examples/sft/gemma4) |
| **Nemotron 3 / Cascade 2** | Nano 30B-A3B, Super 120B-A12B, Cascade 2 30B-A3B | [Nemotron](../../examples/sft/nemotron3) |
| **NemoChonk-Nano** | 95B-A7B Preview (NVFP4 experts) | [LoRA on six 32 GB GPUs](../../examples/sft/nemochonk), [guide](../guides/nemochonk.md) |
| **GPT-OSS** | 20B, 120B | [GPT-OSS](../../examples/sft/gpt-oss) |
| **MiniCPM5** | 1B, 2B | [BF16 LoRA](../../examples/sft/minicpm5) |
| **Spark-X2.5** | 1.7B, 4B | [BF16 LoRA](../../examples/sft/spark) |
| **Laguna** | Laguna-S-2.1 | [FP8 LoRA](../../examples/sft/laguna) |
| **LFM2 / LFM2.5** | 350M, 700M, 1.2B, 2.6B | [BF16 and FP8 LoRA](../../examples/sft/lfm2) |

Gemma 3, LFM2-MoE and LFM2-VL also have model definitions, with less validation behind them: check a short run before a long one. Mixture-of-experts models have their own guide, [Mixture-of-experts models](../guides/moe.md).

## Models you can serve

`surogate serve` runs the same families and more, from Hugging Face safetensors, NVFP4 or FP8 exports, or GGUF files. It also serves Qwen3.8, Qwen3.8 Flash-Next, Qwen4-35B-A3B, GLM-5.3-Flash and EmbeddingGemma 300M (embeddings, on GPU or CPU). [Serving](../inference/index.md#model-families) lists each family's formats and features.

A LoRA run produces an adapter, not a whole model. Merge it into its base with [`surogate merge`](../reference/cli.md#merge) before you serve it.

## Models we trained with Surogate

Each RL kit on these docs ends with a published model. Each is a LoRA adapter for a small Qwen3.5 model, trained on one GPU in an hour or less, and scored on a held-out set it never saw.

<!-- cards -->
- [qwen3.5-0.8b-countdown-grpo](https://huggingface.co/cetusian/qwen3.5-0.8b-countdown-grpo): reaches a target number with + − × ÷. From 1.0% to 69.5% solved, in the [countdown kit](../examples/kits/countdown.md).
- [qwen3.5-0.8b-mobile-actions-grpo](https://huggingface.co/cetusian/qwen3.5-0.8b-mobile-actions-grpo): turns a phone request into function calls. From 74.2% to 85.3% exact, in the [phone kit](../examples/kits/phone.md).
- [qwen3.5-0.8b-policy-guard-grpo](https://huggingface.co/cetusian/qwen3.5-0.8b-policy-guard-grpo): says whether a message breaks a safety policy. From 54.4% to 78.1% right, in the [guard kit](../examples/kits/guard.md).
- [qwen3.5-0.8b-doc-extract-grpo](https://huggingface.co/cetusian/qwen3.5-0.8b-doc-extract-grpo): fills a JSON schema from a document. From 67.6% to 87.8% of fields, in the [extract kit](../examples/kits/extract.md).
- [qwen3.5-2b-mcp-sqlite-grpo](https://huggingface.co/cetusian/qwen3.5-2b-mcp-sqlite-grpo): answers questions by calling an MCP server's tools. From 48.4% to 81.5% right, in the [mcp kit](../examples/kits/mcp.md).
- [sonorca-2b](https://huggingface.co/cetusian/sonorca-2b): answers multi-hop questions by searching documents. From 26.0 to 63.6 answer F1, in the [research kit](../examples/kits/research.md).

Each kit page shows how to load its adapter, and how to train it again yourself.

### Romanian speech

Three models for Romanian, served by the same engine, on GPU or CPU:

| Model | Does |
|---|---|
| [surogate-ro-110m-tdt-ctc](https://huggingface.co/surogate/surogate-ro-110m-tdt-ctc) | Transcribes complete audio files |
| [surogate-ro-110m-streaming](https://huggingface.co/surogate/surogate-ro-110m-streaming) | Transcribes files or live audio, with partial and final results |
| [surogate-ro-tts](https://huggingface.co/surogate/surogate-ro-tts) | Turns text into speech, with three voices |

[Romanian speech recognition](../inference/speech.md) and [Romanian text to speech](../inference/tts.md) show how to serve them.

## Words on this page

| Word | Means |
|---|---|
| Base model | The pretrained weights a training run starts from. Also: a model trained on raw text only, before instruction tuning. |
| Instruct model | A model already fine-tuned to follow instructions in a chat format. |
| Dense | Every parameter is used for every token. |
| Mixture-of-experts (MoE) | Many expert layers, of which each token uses a few. "30B-A3B" means 30B in total, 3B active per token. |
| Adapter | The small set of LoRA weights a run trains, kept apart from the base. |
| Checkpoint | A saved copy of a model's weights and config. |
| GGUF | A single-file model format from llama.cpp, often quantized. |

## Go deeper

<!-- cards -->
- [Choose a training method](training-modes.md): what to do with the model you picked.
- [GPUs, from zero](../learn/gpus.md): what fits on which card.
- [RL kits](../examples/kits/index.md): six models you can train in an hour.
- [Recipes](../examples/recipes/index.md): every example config, by model and feature.
