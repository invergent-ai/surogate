# Fine-tuning, from zero

Teach a model by showing it examples of what you want. This page explains supervised fine-tuning (SFT) from nothing: what a model learns from one example, what your data should look like, LoRA against full fine-tuning, and how to tell a run is working. It ends with you fine-tuning a model on one GPU.

A pretrained model has read a large share of the internet. It knows grammar, facts and some arithmetic. What it doesn't know is **your** task, in **your** format, in **your** voice. Fine-tuning closes that gap by imitation. Give it rows like this one:

```json
{"instruction": "Translate to French.",
 "input": "Good morning",
 "output": "Bonjour"}
```

Show it enough of them and it answers new ones the same way. That's the whole method. The rest of this page is about doing it well.

<!-- facts -->
- **100** steps in the example run, with an eval every 25
- **0.6B** parameters: Qwen3, the example's base model
- **2.3%** of a layer's weights trained, with rank-16 LoRA
- **1** command: `surogate sft` and a YAML file

> [!TIP]
> **The whole idea in three sentences.** The model reads an example answer one token at a time. At each token it guesses what comes next. Training makes the right token a little more likely, every time.
>
> New words are explained in [Words on this page](#words-on-this-page). Want to run first? Go to the [SFT quickstart](../getting-started/quickstart-sft.md).

## What one example teaches

A language model does one thing: given some text, it gives every possible next token a probability. Fine-tuning grades that guess against your data.

![A training example split into tokens: the prompt is read as context and not graded; every answer token is graded on how likely the model found it](images/sft-tokens.svg)

At every token of the answer, the model is asked what comes next, and the **loss** measures how surprised it was by the token that was there. A small update then makes that token a little more likely. Over thousands of tokens, "a little more likely" adds up to "answers like your examples".

### Only the answer is graded

The prompt is there to be read, not learned. Surogate applies the model's chat template, then marks which tokens belong to the assistant, and only those count towards the loss. You never write that mask yourself. If the model was graded on the prompt too, it would spend its training learning to write questions.

## What fine-tuning can and can't teach

Imitation has limits. Fine-tuning is good at **how** the model answers, and weaker at **what** it knows.

<!-- cards -->
- **Teaches well: a format.** JSON with your fields, a fixed report layout, a tool-call syntax, always the same structure.
- **Teaches well: a voice.** Your tone, your length, your language, the way your team writes.
- **Teaches well: a narrow task.** Classify, extract, translate, rewrite: anything you can show with clear examples.
- **Teaches poorly: lots of new facts.** A few hundred examples won't reliably install a body of knowledge. For that, continue pretraining on the raw text (`surogate sft` with `loss_scale: all`), or retrieve the facts at answer time.

Two more limits point at other methods. Fine-tuning can only copy answers someone wrote, so a skill you can **check** but can't easily **demonstrate** is a job for [reinforcement learning](reinforcement-learning.md). And it learns what to do, not what to avoid; to teach "this answer, not that one", use [preference training](../getting-started/quickstart-dpo.md).

## Your data

Data decides the result more than any setting does. The model copies everything in it: the good answers, the typos, the bad habits, the length. Read a hundred rows before you train on a hundred thousand.

Surogate reads four formats, and works out which one you have with `type: auto`:

| Format | One row looks like | Use it for |
|---|---|---|
| `conversation` | `{"messages": [{"role": "user", …}, {"role": "assistant", …}]}` | Chat, multi-turn, tool use |
| `instruction` | `{"instruction": …, "input": …, "output": …}` | Single-turn tasks |
| `text` | `{"text": …}` | Raw text, for pretraining rather than SFT |
| `preference` | `{"prompt": …, "chosen": …, "rejected": …}` | DPO, not SFT |

Files can be JSONL, JSON, Parquet or CSV, a folder, or a Hugging Face dataset; [Datasets](../guides/datasets.md) has every option. By default short examples are packed together into full-length rows (`sample_packing`), and each one is masked so it can't see its neighbours, which saves a lot of wasted padding.

## Full fine-tuning, LoRA or QLoRA

You can update every weight in the model, or freeze them all and train a small add-on. The add-on is **LoRA**, and it is what most runs should start with.

![LoRA leaves a 1,024 by 2,048 weight matrix frozen and trains two thin matrices, 1,024 by 16 and 16 by 2,048, whose product is the change](images/lora.svg)

Instead of changing a big weight matrix directly, LoRA learns the change as the product of two thin matrices. The **rank** (16 above) is how thin they are. The base stays untouched, so the result is a small adapter file you can keep, swap or merge in later.

| | Full fine-tuning | LoRA | QLoRA |
|---|---|---|---|
| What trains | Every weight | Small adapters; the base is frozen | Small adapters; the base is frozen **and quantized** |
| Memory | Most: weights, gradients and optimizer state for all of it | Much less | Least |
| What you get | A whole new model | An adapter of a few MB to tens of MB | An adapter |
| Typical learning rate | `1e-5` | `2e-4` | `2e-4` |
| Turn it on with | `lora: false` | `lora: true` | `lora: true` plus `qlora_fp8` (SM89+), `qlora_fp4` (Blackwell) or `qlora_bnb` (any supported GPU) |

Start with LoRA. Go to full fine-tuning when LoRA has plateaued and you have the memory; go to QLoRA when the model doesn't fit. [Training modes](../getting-started/training-modes.md) and the [QLoRA guide](../guides/qlora.md) go further.

### Check yourself

<details>
<summary>A 1,024 × 2,048 layer, rank-16 LoRA. How many weights does LoRA train there?</summary>

49,152. A is 1,024 × 16 = 16,384 and B is 16 × 2,048 = 32,768. The full matrix has 2,097,152, so LoRA trains 2.3% of it. Double the rank and you double that count.

</details>

<details>
<summary>Why is the learning rate about 20 times smaller for full fine-tuning?</summary>

Because every weight moves, including all the ones that hold what the model already knew. Big steps there overwrite general skills fast (it "forgets"). LoRA's adapters start at zero and only add a change, so they can take bigger steps safely.

</details>

<details>
<summary>The training loss reaches almost 0. Is that good news?</summary>

Usually not. A loss near 0 means the model can recite your training rows. Whether it learned the task shows on rows it has never seen: the eval loss. If that one is rising, it is memorizing. Train fewer steps or epochs, or add data.

</details>

## Reading the loss

Every run reports two losses. The **training loss** is measured on the rows it learns from; the **eval loss** on rows it never trains on. With no `validation_datasets`, Surogate holds back 10% of your data for that (`validation_split_ratio`). The eval loss is the honest one.

![Three loss-curve shapes: healthy, where training and eval loss fall together; overfitting, where eval loss turns up; and not learning, where both stay flat](images/loss-shapes.svg)

Set `eval_steps` so you see a few evals in every run (the example uses 25 of 100 steps), and keep the checkpoint where the eval loss was lowest, not the last one. A loss number alone doesn't say the answers are good, though: read some. [Training metrics](../guides/metrics.md) explains every number the run logs.

## Train your first model

The example config fine-tunes Qwen3 0.6B with rank-16 LoRA on Romanian grade-school math (`OpenLLM-Ro/ro_gsm8k`), for 100 steps.

<!-- steps -->

### Install Surogate

Follow [Installation](../getting-started/installation.md). You need one NVIDIA GPU with CUDA 13, and a clone of the [surogate repository](https://github.com/invergent-ai/surogate) for the example configs.

### Start the run

From the root of your clone:

```bash
surogate sft examples/sft/qwen3/qwen3-lora-bf16.yaml
```

The model and the dataset download from Hugging Face on the first run.

### Watch the two losses

Both should fall. The eval loss is reported every 25 steps. If it stops falling while the training loss keeps going, you have found where to stop.

### Merge and serve

Checkpoints land under the config's `output_dir`. Merge the adapter into the base, then serve the result:

```bash
surogate merge --base-model Qwen/Qwen3-0.6B --checkpoint-dir <checkpoint folder> --output merged
surogate serve merged --port 8080
```

<!-- /steps -->

To make it yours, change two things: `model` to the base you want, and `datasets` to your data. The [Configuration guide](../guides/configuration.md) walks through every key in this file.

## When it isn't learning

<details>
<summary>The loss doesn't fall</summary>

Check that the model is training anything: with LoRA, `lora_target_modules` must name layers that exist in this model. Then check the learning rate; `2e-4` is a normal LoRA start, and a much smaller one can look flat. Finally, look at a few tokenized rows: if the answers are empty or cut off by `sequence_len`, there is nothing to grade.

</details>

<details>
<summary>The loss falls, but answers come out in the wrong shape</summary>

Usually the chat template. The model learned your examples wrapped in one template and is being asked in another. Serve with the same template it was trained with, and ask in the same shape as your data.

</details>

<details>
<summary>The eval loss rises while the training loss falls</summary>

Overfitting: the model is memorizing the rows. Stop earlier (keep the best checkpoint), train fewer epochs, or add more varied data.

</details>

<details>
<summary>It got good at the task but worse at everything else</summary>

That is forgetting. Lower the learning rate, prefer LoRA to full fine-tuning, and mix some general examples in with yours.

</details>

<details>
<summary>It runs out of GPU memory</summary>

Lower `per_device_train_batch_size` and raise `gradient_accumulation_steps` to keep the same batch, shorten `sequence_len`, or switch to QLoRA. [Fit in memory](../guides/memory.md) has the rest.

</details>

## Numbers to start from

From the [SFT quickstart](../getting-started/quickstart-sft.md). A starting point, not a law.

| Setting | LoRA | Full fine-tuning |
|---|---|---|
| Learning rate | `2e-4` (range `1e-4` to `5e-4`) | `1e-5` (range `5e-6` to `2e-5`) |
| Warmup | 3 to 10% of the steps | 3 to 10% of the steps |
| LoRA rank | 16 (8 for simple tasks, 32 for hard ones) | Not used |
| Weight decay | `0.01` | `0.01` |
| Gradient clipping | `1.0` | `1.0` |

Mixture-of-experts models want a gentler start: about `1e-5`, longer warmup and tighter clipping. See [fine-tuning MoE models](../getting-started/quickstart-sft.md#fine-tuning-mixture-of-experts-moe-models).

## Words on this page

| Word | Means |
|---|---|
| Token | A piece of text the model reads and writes: a word, part of a word, or a symbol. |
| Loss | How surprised the model was by the right tokens. Lower is better. |
| Eval loss | The same, measured on rows the model never trains on. |
| Chat template | The markup that wraps each message (who is speaking, where a turn ends). It must match between training and serving. |
| Epoch | One pass over the whole dataset. |
| Sample packing | Putting several short examples into one full-length row, each masked from the others. |
| LoRA adapter | Two thin matrices per layer whose product is the change to that layer. |
| Rank | How thin the LoRA matrices are; more rank, more capacity. |
| QLoRA | LoRA on a base model stored in fewer bits, to save memory. |
| Overfitting | Memorizing the training rows instead of learning the task. |
| Forgetting | Losing general skills while learning a narrow one. |

## Go deeper

<!-- cards -->
- [SFT quickstart](../getting-started/quickstart-sft.md): run an example config and tune the hyperparameters.
- [Datasets](../guides/datasets.md): every format, field mapping and loading option.
- [Training modes](../getting-started/training-modes.md): pretraining, full fine-tuning, LoRA and QLoRA compared.
- [QLoRA](../guides/qlora.md): fine-tune models bigger than your GPU's memory.
- [Reinforcement learning, from zero](reinforcement-learning.md): when examples aren't enough and you need a score.
