# Table of Contents

## Getting Started

- [Installation](getting-started/installation.md)
- [Training Modes](getting-started/training-modes.md)
- [Quickstart: Supervised Fine-Tuning (SFT)](getting-started/quickstart-sft.md)
- [Quickstart: Pretraining (PT)](getting-started/quickstart-pretraining.md)
- [Quickstart: RL Training (GRPO)](getting-started/quickstart-grpo.md)
- [Quickstart: Preference Fine-Tuning (DPO)](getting-started/quickstart-dpo.md)

## User Guides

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

## Inference & Serving

- [Overview](inference/index.md)
- [Serving Models](inference/serving-models.md)
- [Inference CLI](inference/cli.md)
- [OpenAI-compatible API](inference/api.md)

## Examples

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
  - [Countdown (aha)](examples/kits/aha.md)

## Technical Reference

- [Configuration Reference](reference/config.md)
- [CLI Reference](reference/cli.md)
- [Python API](reference/python-api.md)
- [Benchmarks](reference/benchmarks.md)

## About

- [How Surogate Works](about/how-it-works.md)
- [Python DSL](about/dsl.md)
- [Automatic Differentiation](about/automatic-differentiation.md)
- [Adaptive Training](about/adaptive-training.md)

## Appendix

- [Compatibility](appendix/compatibility.md)
- [FAQ](appendix/faq.md)
- [Glossary](appendix/glossary.md)
- [Release Notes](appendix/release-notes.md)
