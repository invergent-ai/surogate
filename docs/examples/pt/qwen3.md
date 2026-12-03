# Qwen3 pretraining

[The maintained pretraining examples](../../../examples/pt/README.md) show two ways to
train on raw text: from random initialization with NorMuon, and continued pretraining of
an existing model with AdamW 8-bit (see [Optimizers](../../guides/optimizers.md)).

```bash
surogate pt examples/pt/qwen3.yaml
surogate sft examples/pt/qwen3-continue.yaml
```

[`pt`](../../reference/cli.md#pt) always initializes from scratch. Continued pretraining
uses `sft` with `lora: false` and `loss_scale: all`. Both examples train on the tiny
Shakespeare corpus to show the workflow, with explicit validation and checkpointing.

Next: [Quickstart: pretraining](../../getting-started/quickstart-pretraining.md) walks through a first run step by step.
