# GRPO kits: one small model, one job, one GPU

A kit is a task, a reward and three configs. Each one teaches Qwen3.5-0.8B a single job
with GRPO on **one GPU** (`surogate grpo-colocate`), and scores the untouched model
first on a held-out set it never trains on, so the before/after comes out of the run
itself.

| Kit | What the model learns | Held-out score, before → after | Steps | Time on one L40S | Trained adapter |
|---|---|---|---|---|---|
| [aha](aha.md) | Countdown: reach a target number with + − × ÷, reasoning in plain text | **1.0% → 69.5%** (200 puzzles) | 80 | 67 min | [qwen3.5-0.8b-countdown-grpo](https://huggingface.co/cetusian/qwen3.5-0.8b-countdown-grpo) |
| [phone](phone.md) | Turn a phone request into the right function calls (Google's Mobile Actions) | **74.2% → 85.3%** exact match (961 requests) | 20 | 60 min | [qwen3.5-0.8b-mobile-actions-grpo](https://huggingface.co/cetusian/qwen3.5-0.8b-mobile-actions-grpo) |
| [guard](guard.md) | Say whether a message breaks a written safety policy (Aegis 2.0) | **54.4% → 78.1%** right verdict (1,928 prompts) | 20 | 25 min | [qwen3.5-0.8b-policy-guard-grpo](https://huggingface.co/cetusian/qwen3.5-0.8b-policy-guard-grpo) |
| [extract](extract.md) | Read a document and fill the JSON its schema asks for (30 types, 16 languages) | **67.6% → 87.8%** fields right (500 documents) | 60 | 27 min | [qwen3.5-0.8b-doc-extract-grpo](https://huggingface.co/cetusian/qwen3.5-0.8b-doc-extract-grpo) |

Scores are greedy, thinking off, with the same prompt and token budget as training.
Each is one run, not an average over seeds.

## Run a kit

From the repository root, with the RL dependencies installed:

```bash
CUDA_VISIBLE_DEVICES=0 surogate grpo-colocate \
  --train examples/kits/extract/train.yaml \
  --infer examples/kits/extract/infer.yaml \
  --orch  examples/kits/extract/orch.yaml
```

The environment loads from `environments/<name>`; there is nothing else to install.
Datasets download from Hugging Face on first use. Read the scores in the
orchestrator log (`Evaluated ... Avg@1=`); the adapter lands in
`outputs/kits/<kit>/`. Use a fresh output directory for each run.

Engine version: the kits need two fixes from December 2026, evaluation with
`chat_template_kwargs` ([#379](https://github.com/invergent-ai/surogate/pull/379)) and 128
rollouts in flight on one GPU ([#381](https://github.com/invergent-ai/surogate/pull/381)).
Use a build that includes both.

Hardware: the published numbers are from one 48 GB L40S. Any single supported GPU
with room for the 0.8B model, its LoRA and 128 rollout slots works; lower
`max_num_seqs` in `infer.yaml` on a smaller card.

## What every kit does the same way

- **Held-out evaluation before step 0 and every 20 steps**, on rows the model never
  trains on (`eval_base_model: true`).
- **LoRA rank 16** on all attention and MLP projections, learning rate 1e-4, BF16.
- **Online difficulty filtering**: prompts where all 8 rollouts score the same teach
  nothing and are resampled. When the base model is already good (phone, extract),
  this makes later steps slower, because most prompts are already solved.
- **A reward you can read**: each environment is one short Python file.

## Lessons from building them

- **More steps is not always better.** phone peaked at step 20 (85.3%) and scored
  83.8% at step 40. guard scored higher at step 40, but the part of its answer that
  earned no reward had degraded, so it ships at step 20. Keep the best checkpoint, and
  read its answers, not only the score.
- **Give reasoning room to finish.** aha collapsed when answers were cut at 1,024
  tokens; at 1,536 it climbed steadily.
- **Check prompt lengths against the context.** A prompt longer than
  `sequence_len` is refused by the server; the guard kit drops those few training
  rows by counting them with the model's tokenizer.

## Make your own kit

Copy the closest kit, write an environment with a `load_environment()` that returns
your train and held-out sets and a reward function (see
[environments/doc-extract](../../../environments/doc-extract/doc_extract.py)), and point
`orch.yaml` at it. Start with 20 steps and read the step-20 evaluation before
spending more.
