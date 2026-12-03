# Qwen3 MoE QLoRA

```bash
surogate sft examples/sft/qwen3moe/qwen3moe-lora-qbnb.yaml
```

The [maintained config](../../../examples/sft/qwen3moe/qwen3moe-lora-qbnb.yaml) fits
Qwen3-30B-A3B on one GPU with NF4 base quantization, BF16 adapters, expert offload and
selective expert dequantization (see [QLoRA Settings](../../reference/config.md#qlora-settings)). The [MoE and multi-GPU examples](../../../examples/training/README.md#multiple-gpus-and-large-models)
also cover expert parallelism, balancing, router losses and chunked sequences.

Next: the [MoE guide](../../guides/moe.md) explains how expert models train and how to spread experts across GPUs.
