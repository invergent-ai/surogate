# Qwen3 LoRA

```bash
surogate sft examples/sft/qwen3/qwen3-lora-bf16.yaml
```

The [maintained config](../../../examples/sft/qwen3/qwen3-lora-bf16.yaml) trains a
rank-16 LoRA adapter with BF16 compute on Romanian math instructions.
[Configuration](../../guides/configuration.md) walks through this file key by key.
The [training examples](../../../examples/training/README.md) cover full fine-tuning,
adapter continuation, checkpoint resume, multi-GPU execution and monitoring.

Next: [Qwen3 QLoRA](qwen3-qlora.md) trains the same model with a quantized base to save memory.
