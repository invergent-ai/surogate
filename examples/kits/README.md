# GRPO kits

Each kit trains one small model for one job on one GPU. The mcp kit trains a tool-calling agent against an MCP server; it needs [uv](https://docs.astral.sh/uv/) on the path to start the server. The research kit trains a 2B agent to answer questions by searching a private document collection. Each directory holds the `train`, `infer` and `orch`
configs for one kit, and the kit's environment is in `environments/`. For results, examples and
how to run them, see [docs/examples/kits](../../docs/examples/kits/index.md).

```bash
CUDA_VISIBLE_DEVICES=0 surogate grpo-colocate \
  --train examples/kits/extract/train.yaml \
  --infer examples/kits/extract/infer.yaml \
  --orch  examples/kits/extract/orch.yaml
```

Next: [Single-GPU GRPO](../../docs/guides/rl-colocate.md) explains the runner these kits use, and
[RL environments](../../docs/guides/rl-environments.md) shows how to write a kit of your own.
