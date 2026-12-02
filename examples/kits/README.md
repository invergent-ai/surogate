# GRPO kits

One small model, one job, one GPU. Each directory holds the `train`, `infer` and `orch`
configs for one kit; its environment is in `environments/`. Results, examples and
how to run them: [docs/examples/kits](../../docs/examples/kits/index.md).

```bash
CUDA_VISIBLE_DEVICES=0 surogate grpo-colocate \
  --train examples/kits/extract/train.yaml \
  --infer examples/kits/extract/infer.yaml \
  --orch  examples/kits/extract/orch.yaml
```
