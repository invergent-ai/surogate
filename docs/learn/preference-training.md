# Preference training, from zero

Teach a model which of two answers is better. This page explains preference training with DPO from nothing: what the model learns from one pair, why a frozen copy of the model stays in the loop, how to build pairs that teach the right thing, and how to read a run. It ends with you training one on one GPU.

Some lessons are easiest to teach as a contrast. Here is a row from the example dataset:

<!-- columns -->

**Chosen**

```text
The birds are singing.
```

<!-- column -->

**Rejected**

```text
The birds is singing.
```

<!-- /columns -->

The prompt was "Correct the grammar: The birds is singing." The two answers differ by one word, and that one word is the whole lesson: after training, the model should find "are" more likely than "is" here. You write no score, no reward code and no full example of every right answer. You write pairs.

<!-- facts -->
- **8** grammar pairs in the example, enough to show the format
- **20** training steps in the example run
- **0.693** the loss at step 0, every time, if the setup is right
- **1** frozen copy of the model, measuring how far it has moved

> [!TIP]
> **The whole idea in three sentences.** For each pair, the model scores how likely it finds each answer. Training makes the chosen answer more likely and the rejected one less likely, compared with a frozen copy of where the model started. That frozen copy keeps it from drifting far.
>
> New words are explained in [Words on this page](#words-on-this-page). Want to run first? Go to the [DPO quickstart](../getting-started/quickstart-dpo.md).

## What DPO learns from one pair

DPO (Direct Preference Optimization) looks at each answer and asks one question: how much more likely has this answer become since training started?

![DPO on one pair: the chosen answer becomes more likely than under the frozen reference, the rejected one less likely; the gap is the margin, and the loss falls from 0.693 as the margin grows](images/dpo-pair.svg)

"Since training started" is measured against the **reference**: a frozen copy of the model at step 0. For the chosen answer, the rise should be positive; for the rejected one, negative. The gap between the two, scaled by `dpo_beta` (β), is the **margin**, and the loss pushes it up:

```text
margin = β · [ (log πθ − log πref)(chosen) − (log πθ − log πref)(rejected) ]
loss   = −log σ(margin)
```

Read it as: the model is rewarded for moving the two answers **apart**, relative to where it started. It isn't asked to make "are" certain, only to prefer it over "is" by more than the reference did.

### Why a frozen copy?

Without the reference, the cheapest way to separate two answers is to wreck the model: push one answer's probability to zero and everything else with it. Measuring every change against a frozen copy makes the model spend its updates on the difference between the pair, and keeps the rest of what it knew. In Surogate the reference costs no extra copy of the weights: only the LoRA adapter trains, so the reference is the same model run with the adapter switched off, on the same batch.

## Where DPO comes from

Preferences used to be taught in two stages, called RLHF: first train a reward model on ranked pairs, then run reinforcement learning against it. DPO showed in 2023 that one loss, applied straight to the pairs, reaches the same goal. No reward model, no sampling, no RL loop: it trains offline from a file, like fine-tuning. [Is DPO reinforcement learning?](reinforcement-learning.md#is-dpo-reinforcement-learning) sets it next to RL in more detail.

| | Fine-tuning (SFT) | DPO | RL (GRPO) |
|---|---|---|---|
| You bring | Good answers | Pairs: a better and a worse answer | Prompts and reward code |
| It learns | To copy the answers | Which way to lean | Whatever scores well |
| Can teach "not that" | No | Yes | Yes, with a low score |
| Runs | Offline | Offline | Online: it writes its own answers |

## Building pairs that teach the right thing

The model learns **every** difference between chosen and rejected, including the ones you didn't mean. If your chosen answers are all longer, it learns to be longer. So the pairs are the whole craft:

<!-- cards -->
- **Make them minimal.** Change only what you want taught, like the one word above. `span_mask: true` then scores only the tokens that differ.
- **Watch the length.** If chosen and rejected must differ a lot in length, set `length_norm: true`, so the loss doesn't reward the longer answer.
- **Make chosen truly better.** A pair where both answers are fine, or the "chosen" one is worse, teaches noise. Read your pairs.
- **Cover the behaviour, not the sentence.** Eight pairs show the format. To change a habit, write many pairs that share the lesson and differ in everything else.

Pairs live in a `type: preference` dataset: one `prompt` (a string or a chat message list), one `chosen` and one `rejected` per row. [Datasets](../guides/datasets.md#preference) has the details.

## Reading a run

Every step logs three numbers:

```text
step=0 dpo_loss=0.6931 acc=0.000 margin=0.0000 ...
step=1 dpo_loss=0.6871 acc=1.000 margin=0.0121 ...
```

| Number | Means | Healthy |
|---|---|---|
| `dpo_loss` | How far the model is from preferring the chosen answers | Starts at 0.6931 and falls |
| `margin` | The average gap between chosen and rejected | Starts at 0 and grows |
| `acc` | The share of pairs where chosen already wins | Rises toward 1.0 |

### Check yourself

<details>
<summary>Why is the loss exactly 0.6931 at step 0?</summary>

At step 0 the model *is* the reference: LoRA's second matrix starts at zero, so the adapter changes nothing yet. Every rise is 0, the margin is 0, and −log σ(0) = −log 0.5 = ln 2 = 0.6931. If step 0 shows anything else, the reference or the data layout is wrong. It is the best free sanity check in training.

</details>

<details>
<summary>`acc` reaches 1.0 after a few steps. Are you done?</summary>

Not necessarily. `acc` only says the chosen answer now wins on the training pairs, by any amount. It doesn't say the model generalized to new prompts, or that it kept its other skills. Test the merged model on prompts it hasn't seen, and read what it writes.

</details>

<details>
<summary>Why must `per_device_train_batch_size` be even?</summary>

Each pair is two rows, chosen and rejected, and they must sit in the same batch to be compared. A batch of 8 holds 4 pairs.

</details>

## The settings that matter

| Setting | Example | What it does |
|---|---|---|
| `dpo_beta` | `0.1` | The strength of the pull toward the reference. In theory a higher β keeps the model closer to where it started; it also scales each update, so too high a β can overfit the pairs. `0.1` is the usual start. |
| `learning_rate` | `5e-7` | About 400 times smaller than a LoRA fine-tune's `2e-4`. The preference signal is small and precise. |
| `span_mask` | `true` | Score only the tokens where chosen and rejected differ. For minimal pairs. |
| `length_norm` | `false` | Average the log-probabilities over length. For pairs whose lengths differ a lot. |
| `reference_free` | `false` | Drop the reference and optimize the raw gap, with a `target_margin` to reach. Saves a forward pass per step. |
| `lora_dtype`, `gradient_dtype` | `fp32` | Keep the tiny preference gradient from being rounded away. Only the adapter pays for it. |

Every key is in [DPO settings](../reference/config.md#dpo-settings).

## Train your first preference model

The example teaches Qwen3 0.6B to prefer corrected grammar, from the eight pairs above. It is a format demo, far too small to change a model for real, and it runs in moments.

<!-- steps -->

### Install Surogate

Follow [Installation](../getting-started/installation.md). You need one NVIDIA GPU with CUDA 13, and a clone of the [surogate repository](https://github.com/invergent-ai/surogate) for the example.

### Start the run

From the root of your clone:

```bash
surogate dpo examples/dpo/qwen3.yaml
```

### Check step 0

The first line must show `dpo_loss=0.6931` and `margin=0.0000`. Then watch the loss fall and `margin` grow.

### Merge the adapter

Checkpoints land in `outputs/dpo/qwen3/` every 10 steps. Merge one into the base model, then serve or test it:

```bash
surogate merge --base-model Qwen/Qwen3-0.6B \
  --checkpoint-dir outputs/dpo/qwen3/step_00000020 --output merged-dpo
```

<!-- /steps -->

To make it yours, swap in your own `model` and a `pairs.jsonl` with hundreds or thousands of pairs. Start from a model that already does the task reasonably, often one you fine-tuned with [SFT](fine-tuning.md) first: DPO adjusts preferences, it doesn't teach a task from nothing.

## When it isn't working

<details>
<summary>Step 0 doesn't show 0.6931</summary>

The model and the reference already disagree before training. Check that you are starting from the checkpoint you think you are, and that the dataset's columns map to `prompt`, `chosen` and `rejected` (use `prompt_field`, `chosen_field` and `rejected_field` if your names differ).

</details>

<details>
<summary>The margin grows, but the model's answers don't change</summary>

It is learning the pairs, but they may not resemble what the model writes on its own. Build rejected answers from your model's real mistakes, and test on prompts in the shape you will use.

</details>

<details>
<summary>It learned the wrong difference</summary>

Answers got longer, more formal, or started copying a phrase from the chosen side. Make the pairs more minimal, turn on `span_mask` or `length_norm`, and make sure the only consistent difference is the one you mean.

</details>

<details>
<summary>It got worse at everything else</summary>

The model moved too far. Lower the learning rate, train fewer steps, and check how `dpo_beta` behaves on a held-out set before raising it.

</details>

## Words on this page

| Word | Means |
|---|---|
| Pair | One prompt with a chosen and a rejected answer. |
| Chosen / rejected | The better and the worse answer in a pair. |
| Reference | A frozen copy of the starting model that every change is measured against. |
| Margin | How much more the model prefers chosen over rejected than the reference did, times β. |
| β (`dpo_beta`) | The strength of the pull toward the reference. |
| Minimal pair | Two answers that differ only in what you want taught. |
| RLHF | The older two-stage method: a reward model, then RL against it. |
| Offline | Learning from a fixed file, not from answers the model writes during training. |

## Go deeper

<!-- cards -->
- [DPO quickstart](../getting-started/quickstart-dpo.md): a full config, every output, and tips.
- [DPO settings](../reference/config.md#dpo-settings): every `loss` key, including reference-free training.
- [Fine-tuning, from zero](fine-tuning.md): the step that usually comes before DPO.
- [Reinforcement learning, from zero](reinforcement-learning.md): when you can score answers instead of pairing them.
