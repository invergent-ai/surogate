# Surogate Engine

Surogate Engine trains and serves language models on your own NVIDIA GPUs. It is written in C++ and CUDA, so one tool takes you from a first fine-tune on a single card to a model answering many people at once, in BF16, FP8, NVFP4 or GGUF.

You describe a run in one YAML file and start it with one command, such as `surogate sft config.yaml`. The same engine then serves the result behind an OpenAI-compatible API.

## Start here

| You want to | Start with |
|---|---|
| Install it and check your GPU | [Installation](getting-started/installation.md), then [Compatibility](appendix/compatibility.md) |
| Pick the right kind of training | [Training modes](getting-started/training-modes.md): SFT, pretraining, DPO, GRPO and distillation side by side |
| Teach a model new behaviour from examples | [Quickstart: SFT](getting-started/quickstart-sft.md) |
| Teach a model to prefer better answers | [Quickstart: DPO](getting-started/quickstart-dpo.md) |
| Train a model against a reward, with reinforcement learning | [Quickstart: GRPO](getting-started/quickstart-grpo.md), then the [GRPO kits](examples/kits/index.md) |
| Train a model from scratch | [Quickstart: pretraining](getting-started/quickstart-pretraining.md) |
| Serve a model you trained | [Serving models](inference/serving-models.md) |

## Learn by doing

The [GRPO kits](examples/kits/index.md) are the fastest way to see what the engine does. Each kit teaches a small model (0.8B, or 2B for the two agents) one job on one GPU in about an hour or less, and scores the model before and after on questions it never trained on:

- [Countdown](examples/kits/countdown.md): reach a target number with arithmetic, reasoning step by step.
- [Phone actions](examples/kits/phone.md): turn a request into the right function calls.
- [Policy guard](examples/kits/guard.md): decide whether a message breaks a written policy.
- [Document extraction](examples/kits/extract.md): fill the JSON a schema asks for from a document.
- [MCP agent](examples/kits/mcp.md): answer questions by calling the tools of an MCP server.
- [Pocket researcher](examples/kits/research.md): answer questions by searching a private document collection.

For other models and methods, the [examples library](examples/index.md) has ready configs for Qwen3 with LoRA and QLoRA, a Qwen3 MoE model, pretraining and GRPO, and the recipes cover DPO, distillation, serving and more.

## Find your way

| When you need to | Read |
|---|---|
| Write a config and prepare data | [Configuration](guides/configuration.md), [Datasets](guides/datasets.md) |
| Train with less memory | [LoRA and QLoRA](guides/qlora.md), [Precision](guides/precision-and-recipes.md), [Fit in memory](guides/memory.md), [Offloading](guides/offloading.md) |
| Go faster or bigger | [Speed](guides/performance.md), [Multiple GPUs](guides/multi-gpu.md), [Multiple machines](guides/multi-node.md), [Pipeline parallelism](guides/dispatch-pp.md) |
| Train special models | [Mixture-of-experts](guides/moe.md), [Long context](guides/long-context.md), [MiniCPM5 and Spark-X2.5](guides/minicpm5-spark.md), [Distillation](guides/distillation.md) |
| Do reinforcement learning | [GRPO training](guides/rl-training.md), [Environments and rewards](guides/rl-environments.md), [GRPO on one GPU](guides/rl-colocate.md) |
| Watch a run and fix it | [Metrics](guides/metrics.md), [Debugging](guides/debugging.md) |
| Serve and call a model | [Inference](inference/index.md), [Command line](inference/cli.md), [OpenAI-compatible API](inference/api.md) |
| Look up a setting | [Config options](reference/config.md), [CLI](reference/cli.md), [Python API](reference/python-api.md) |
| Understand how it works inside | [How it works](about/how-it-works.md), [the model DSL](about/dsl.md), [automatic differentiation](about/automatic-differentiation.md), [adaptive training](about/adaptive-training.md) |
| Check a number or a word | [Benchmarks](reference/benchmarks.md), [Glossary](appendix/glossary.md), [FAQ](appendix/faq.md), [Release notes](appendix/release-notes.md) |

## All pages

The full list, in reading order.

### Getting started

- [Installation](getting-started/installation.md)
- [Training Modes](getting-started/training-modes.md)
- [Quickstart: Supervised Fine-Tuning (SFT)](getting-started/quickstart-sft.md)
- [Quickstart: Pretraining (PT)](getting-started/quickstart-pretraining.md)
- [Quickstart: RL Training (GRPO)](getting-started/quickstart-grpo.md)
- [Quickstart: Preference Fine-Tuning (DPO)](getting-started/quickstart-dpo.md)

### User guides

- [Configuration](guides/configuration.md)
- [Datasets](guides/datasets.md)
- [Precision & Recipes](guides/precision-and-recipes.md)
- [Quantized LoRA (QLoRA)](guides/qlora.md)
- [Optimizers](guides/optimizers.md)
- [Memory](guides/memory.md)
- [Offloading](guides/offloading.md)
- [Performance](guides/performance.md)
- [Multi-GPU Training](guides/multi-gpu.md)
- [Multi-Node Training](guides/multi-node.md)
- [Dispatch Pipeline Parallelism](guides/dispatch-pp.md)
- [Long Context Training](guides/long-context.md)
- [Mixture-of-Experts (MoE) Models](guides/moe.md)
- [Fine-tuning MiniCPM5 and Spark-X2.5](guides/minicpm5-spark.md)
- [Knowledge Distillation](guides/distillation.md)
- [RL Training (GRPO)](guides/rl-training.md)
- [RL Environments](guides/rl-environments.md)
- [Single-GPU GRPO](guides/rl-colocate.md)
- [Training Metrics & Monitoring](guides/metrics.md)
- [Debugging Training Issues](guides/debugging.md)

### Inference and serving

- [Overview](inference/index.md)
- [Serving Models](inference/serving-models.md)
- [Inference CLI](inference/cli.md)
- [OpenAI-compatible API](inference/api.md)

### Examples

- [Examples Library](examples/index.md)
- [Qwen 3 Pre-training (PT)](examples/pt/qwen3.md)
- [Qwen 3 LoRA Fine-Tuning (SFT)](examples/sft/qwen3-lora.md)
- [Qwen 3 QLoRA Fine-Tuning](examples/sft/qwen3-qlora.md)
- [Qwen 3 MoE Fine-Tuning](examples/sft/qwen3moe-lora.md)
- [GRPO: Teach a Model to Reverse the Prompt](examples/grpo/grpo.md)
- [GRPO Kits: One Model, One Job, One GPU](examples/kits/index.md)
  - [Document Extraction](examples/kits/extract.md)
  - [Phone Actions](examples/kits/phone.md)
  - [Policy Guard](examples/kits/guard.md)
  - [Countdown](examples/kits/countdown.md)
  - [Pocket Researcher](examples/kits/research.md)

### Technical reference

- [Configuration Reference](reference/config.md)
- [CLI Reference](reference/cli.md)
- [Python API](reference/python-api.md)
- [Benchmarks](reference/benchmarks.md)

### About

- [How Surogate Works](about/how-it-works.md)
- [Python DSL](about/dsl.md)
- [Automatic Differentiation](about/automatic-differentiation.md)
- [Adaptive Training](about/adaptive-training.md)

### Appendix

- [Compatibility](appendix/compatibility.md)
- [FAQ](appendix/faq.md)
- [Glossary](appendix/glossary.md)
- [Release Notes](appendix/release-notes.md)
