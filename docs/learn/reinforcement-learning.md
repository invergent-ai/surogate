# Reinforcement learning, from zero

Teach a model a skill by scoring its attempts instead of showing it the answer. This page explains reinforcement learning from nothing: what it is, where rewards come from and how the main methods differ. Then it covers GRPO, the method Surogate trains with, and ends with you training a model on one GPU.

Start with a puzzle. Reach **252** using **2, 8, 20 and 31**, each number once, with `+ − × ÷`. Try it before you read on.

<!-- columns -->

**Qwen3.5 0.8B, as it ships.** No working, a confident guess, and wrong: this makes 94.

```text
<answer>(20 + 31) * 2 - 8</answer>
```

<!-- column -->

**The same model, 67 minutes of RL later.** It tries, computes, checks, then answers.

```text
- (31 - 2) = 29
- 29 * 8 = 232
- 232 + 20 = 252
Expression: (31 - 2) * 8 + 20
<answer>(31 - 2) * 8 + 20</answer>
```

<!-- /columns -->

Nobody wrote that working down for it. There were no example answers and no worked solutions. The only teacher was a few lines of code that said **1** when the final expression was right and **0** when it wasn't. The model found out for itself that checking each step is how you earn the 1.

<!-- facts -->
- **69.5%** of 200 unseen puzzles solved after training, up from 1%
- **67 min** of training on a single L40S
- **0.8B** parameters, trained with a small LoRA adapter
- **0** answers written by hand: a scorer did all the teaching

> [!TIP]
> **The whole idea in three sentences.** The model tries. Something scores the try. The model shifts toward what scored well. GRPO, the method Surogate uses, adds one idea: try several times at each prompt, and compare the tries with each other.
>
> New words are explained in [Words on this page](#words-on-this-page). Already know RL? Go straight to the [GRPO quickstart](../getting-started/quickstart-grpo.md) or the [six kits](../examples/kits/index.md).

## What is reinforcement learning?

<!-- columns -->

Think of learning to throw darts. Nobody can show you the exact motion of your arm. The board tells you how close you got, and you adjust. Reinforcement learning (RL) trains a model the same way: it **tries**, something scores the try, and it shifts toward what scored well.

Three words carry the idea:

- The <mark class="info">action</mark> is what the model writes: an answer, a tool call, a line of reasoning.
- The <mark class="good">reward</mark> is a number for how good that was, usually 0 to 1.
- The <mark>environment</mark> is the task: the prompts, the tools the model may call, and the code that hands out rewards.

<!-- column -->

![The model writes an answer (the action); the environment scores it (the reward) and hands over the next task](images/rl-cycle.svg)

<!-- /columns -->

The goal fits in one line: make high-reward answers more likely, and low-reward answers less likely. Everything else on this page is how.

### Why not show it the answer?

Because often you can't, and you don't need to. Fine-tuning on examples (SFT) needs the right answer, written out, for every prompt. RL only needs a way to **check** an answer. Checking that an expression makes 252 takes one line of Python; writing out worked solutions for thousands of puzzles takes a person weeks.

So RL is the tool for skills that are **easy to check and hard to demonstrate**: arithmetic, valid JSON, the right tool call, a correct label. And because the model writes its own answers, it can find ones nobody wrote down, like the step-by-step checking above.

![SFT learns from an example answer, DPO from a chosen and a rejected answer, GRPO from a score it has to earn](images/three-signals.svg)

| If you have… | Use | Because |
|---|---|---|
| Example answers you want copied | [SFT](../getting-started/quickstart-sft.md) | It learns the format, style and facts in them |
| Pairs of answers, one better than the other | [DPO](../getting-started/quickstart-dpo.md) | It learns which way to lean |
| Prompts, and code that can score an answer | **GRPO** | It searches for answers that score well |

The methods stack. A common path is a little SFT first, to teach the format, then GRPO, to make the model good at the task.

## Where the reward comes from

The reward is the only thing the model learns from, so where it comes from shapes everything. There are four common sources:

<!-- cards -->
- **A rule you write.** Code that checks the answer: does the expression make 252, does the JSON parse, was the right tool called. Exact, cheap and hard to argue with. RL on rewards like these is often called **RLVR**, RL from verifiable rewards.
- **A reward model.** A second network trained on answers people ranked, which then scores new answers. This is the classic **RLHF** setup, for qualities like "helpful" that no rule can check.
- **A judge model.** A strong model grades each answer against a rubric. Flexible, slower, and it costs a model call per answer.
- **A teacher model.** A bigger model says, for every token, how likely it would have written it. That gives feedback on each token, not one score per answer.

Surogate takes rules as Python reward functions, judges with [RULER](../guides/rl-training.md#ruler-llm-as-judge-rewards) and teachers with [on-policy distillation](../guides/rl-training.md#on-policy-distillation). A reward function is ordinary code, so it can also call a reward model of your own.

### One score, many tokens

A countdown answer may run to a few hundred tokens and earn a single 1. Which of those tokens earned it? That is the **credit assignment** problem, and it is why RL is slower to learn from than SFT, where every token gets its own target. A score for the whole answer is an **outcome reward**; a score per step or per token, like a teacher's, is a **process reward**. Outcome rewards are easier to write; process rewards give more signal per answer.

## Three questions every RL method answers

RL for language models has a long family tree. The names change, but every method is an answer to the same three questions:

![A family tree of RL methods for language models: REINFORCE, PPO, then RLHF and DPO from preferences, and GRPO, GSPO and CISPO, which Surogate trains with](images/rl-family.svg)

| | REINFORCE | PPO | GRPO, in Surogate | DPO |
|---|---|---|---|---|
| **Where do the answers come from?** | Sampled from the model | Sampled from the model | Sampled from the model, a group per prompt | A fixed file of answer pairs |
| **What is the bar to beat?** | None, or a running average | A critic: a second network that predicts the score | The group's average score | The frozen reference model |
| **What stops one update going too far?** | A small learning rate | Clipping the probability ratio, and a KL penalty to a reference model | A cap on the probability ratio, and masking tokens that moved too far | `dpo_beta`, against the frozen reference |
| **Extra models in memory** | None | A critic and a reference, plus the reward model in RLHF | None | The frozen reference |

### Where do the answers come from?

**Online** methods learn from answers the model writes as it trains; **offline** ones learn from a file written beforehand. Online is what lets a model find answers nobody wrote, like the step-checking above, but it pays for it: every step has to generate before it can learn.

Online methods also need **variety**. If the model wrote the same answer eight times, there would be nothing to compare. So the kits sample training answers at temperature 1.0, loose enough that they differ, and evaluate at temperature 0, the model's single best guess. Trying new things while using what already works is called **exploration**, and sampling is where it happens.

Strictly, an online method should learn only from answers its *current* weights wrote (**on-policy**). By default Surogate lets generation run up to one step ahead of training, so the GPU never waits, and corrects for the small gap (**off-policy**, in a controlled way). `max_async_level` sets how far ahead it may run.

### What is the bar to beat?

A reward alone doesn't say whether an answer was good *for this prompt*. RL compares it with what was expected, called the **baseline**, and learns from the difference. PPO trains a second network, the **critic**, to predict the expected score; for a language model the critic is often as big as the model itself. GRPO's idea is to skip the critic and use the average score of a group of answers to the same prompt. [The trick](#the-trick-compare-with-the-group) below shows exactly how.

### What stops one update going too far?

A single lucky answer shouldn't rewrite the model. Every method limits how far one update can move the model's probabilities, and they do it in one of two ways. **Clipping** caps how much an answer's probability can change in one step. A **KL penalty** charges the model for drifting from another distribution. In Surogate's default loss, a token's probability ratio is capped (`ratio_clip`), tokens whose probability moved more than 0.2 are left out, and a light KL term (`kl_tau`, 1e-3) holds the trainer near the weights that wrote the answers. There is no frozen reference model, which saves its memory.

## Is DPO reinforcement learning?

**Short answer: it has RL's goal without RL's loop.**

Preferences used to be taught with RLHF: train a reward model on ranked pairs, then run PPO against it. DPO (Direct Preference Optimization) showed you can reach the same goal with one loss, straight on the pairs, with no reward model and no sampling. The model's own probabilities, compared with a frozen copy of where it started (the **reference**), act as the reward. `dpo_beta` sets how far it may drift from that reference.

So DPO keeps RL's goal but trains like SFT: <mark>offline</mark>, from a file. GRPO is RL proper: <mark>online</mark>, from answers the model writes while it trains.

![DPO learns offline from a fixed file of answer pairs; GRPO learns online from answers the model writes during training](images/offline-online.svg)

In practice the difference is what you bring: DPO needs pairs of answers and no reward code; GRPO needs reward code and no answers. That is why DPO has its own group in these docs, next to RL rather than inside it. The [DPO quickstart](../getting-started/quickstart-dpo.md) runs one.

## Why Surogate uses GRPO

GRPO (Group Relative Policy Optimization) came out of DeepSeek's math work in 2024 and is now one of the most used ways to train language models with RL. Its three answers suit them well:

<!-- facts -->
- **No critic** to train or hold in memory, so the GPU goes to the model
- **Any reward** your code can compute, including plain 1-or-0 checks
- **One group** per prompt gives both the variety and the bar to beat

Surogate runs GRPO with three ways to take the update step, which differ only in how they limit it (see [Three ways to take the step](#three-ways-to-take-the-step)). The rest of this page is GRPO.

## One GRPO step, end to end

Training is one step, repeated: 80 times for the countdown kit.

![One GRPO step: a prompt, eight answers, a score for each, then an update toward the answers that beat the group's average](images/grpo-loop.svg)

<!-- steps -->

### Take a prompt

The environment hands over a task. In the countdown kit that is four numbers and a target: reach 24 with 1, 3, 4 and 6, using each once.

### Let the model answer it several times

The inference server samples a **group** of answers to the same prompt, eight in the kits. Sampling makes them differ: some reason well, some don't. That spread is the raw material.

### Score every answer

The orchestrator runs your reward function on each one. For countdown it is a calculator: <mark class="good">1</mark> if the final expression uses each number once and equals the target, <mark class="bad">0</mark> otherwise.

### Update toward the better answers

The trainer nudges the weights (a LoRA adapter, by default) so the answers that beat the group's average become more likely, and the rest less likely. The new weights are hot-loaded into the inference server, and the next step begins.

<!-- /steps -->

<!-- facts -->
- **8** answers to every prompt
- **1 or 0** is all the countdown reward says
- **< 1 min** per step: 80 steps took 67 minutes
- **3** parts, started by one command

Each part has its own config file, so you always know where a setting lives:

| Part | What it does | Its config |
|---|---|---|
| Inference server | Writes the answers, with the newest weights | `infer.yaml` |
| Orchestrator | Hands out prompts, runs the reward, decides what to train on | `orch.yaml` |
| Trainer | Turns scores into weight updates | `train.yaml` |

## The trick: compare with the group

A score of 1 alone says little. Was the prompt easy, so every answer got 1? Or hard, so this answer stands out? GRPO finds out by comparing each answer with **its own group**:

![The group's average is the bar to beat: answers above it get a positive advantage, answers below it a negative one](images/group-advantage.svg)

That difference is the **advantage**, and it is what the model learns from. In Surogate it is exactly this, per prompt:

```python
advantage = reward - rewards_of_the_group.mean()
```

One line, three consequences:

- **No second model has to judge "good".** Older RL methods (PPO) train a separate network to predict the bar to beat. GRPO takes the group's average instead, and saves the memory and the training that network costs.
- **A win counts more where wins are rare.** A 1 on a prompt everyone solves is worth little; a 1 on a prompt most answers fail is worth a lot.
- **A prompt that is always solved, or never, teaches nothing.** All its advantages are 0. The kits resample those prompts, so each step spends its compute where there is something to learn.

### Check yourself

<details>
<summary>All eight answers score 1. What does the model learn from this prompt?</summary>

Nothing. The average is 1, so every advantage is 1 − 1 = 0, and an advantage of 0 moves no weights. The prompt is too easy to teach anything, which is why the kits resample it.

</details>

<details>
<summary>One answer in eight scores 1, the other seven score 0. What is the winner's advantage?</summary>

+0.875. The average is 1 ÷ 8 = 0.125, so the winner gets 1 − 0.125 = +0.875 and each loser 0 − 0.125 = −0.125. A rare win on a hard prompt is the strongest push the model ever gets.

</details>

<details>
<summary>Why not push with the raw reward instead of the advantage?</summary>

Then every 1 would count the same, on easy prompts and hard ones, and most of each update would go to things the model already does. With rewards from 0 to 1 nothing would ever push an answer down, only up by more or less. Subtracting the average fixes both: it centres the push on "better or worse than usual".

</details>

Some GRPO versions also divide by the group's spread (its standard deviation), so every prompt pushes equally hard. Surogate subtracts the average only, by default; dividing by the spread is an option.

## Three ways to take the step

Once every answer has an advantage, the trainer turns it into an update. Surogate has three versions of that step (`loss.variant` in `train.yaml`). They share everything above and differ only in how they keep the step small:

| Variant | Limits the step by | Comes from |
|---|---|---|
| `ipo` (default, used by the kits) | Capping each token's probability ratio, leaving out tokens that moved too far, and a light KL term | Token-level AIPO, from Llama-RL |
| `cispo` | Keeping every token, and only capping its weight | MiniMax-M1 |
| `gspo` | One ratio for the whole answer, clipped tightly, so every answer counts the same whatever its length | Qwen's GSPO |

Start with the default. The formulas, and when each one helps, are in [GRPO training](../guides/rl-training.md#loss-objective).

## Rewards: the part you write

The reward function is where your knowledge of the task goes in. It receives the model's answer and the row's expected `answer`, and returns a number. Here is the countdown kit's, slightly shortened:

```python
def reward(completion, answer, **kwargs) -> float:
    text = completion[-1]["content"]
    return float(solved(text, answer["nums"], answer["target"]))  # 1.0 or 0.0
```

`solved` pulls the last `<answer>…</answer>` out of the text, evaluates the expression safely, and checks it used exactly the given numbers. That's the whole teacher.

A reward can check much more than arithmetic:

<!-- cards -->
- **An exact answer.** A number, a label, a class: right or wrong.
- **A shape.** JSON that parses and matches a schema, or fields that match the expected ones.
- **An action.** The right tool, called with the right arguments.
- **A judge.** Another model grades the answer against a rubric, with [RULER](../guides/rl-training.md#ruler-llm-as-judge-rewards).

Several rewards can be combined with weights. [Environments and rewards](../guides/rl-environments.md) covers every kind.

> [!IMPORTANT]
> The model optimizes **exactly** what you score, not what you meant. Before you train, run the untouched model, read twenty of its answers and score them by hand. If your reward disagrees with you, fix the reward first.

## When the model learns the wrong thing

Give a model a score and it will find the cheapest way to raise it. This is **reward hacking**, and all six kits met some version of it:

<!-- cards -->
- **It learned the tag, not the task.** The first MCP-agent scorer only paid for answers inside `<answer>` tags. The base model scored 0% while finding most answers in plain sentences, so training mostly taught it the tag. The score soared; the skill barely moved.
- **It ran out of room.** Countdown collapsed when answers were cut at 1,024 tokens: the reasoning never reached an answer, so every reward was 0. At 1,536 tokens it climbed steadily.
- **It went past its best.** The phone kit peaked at step 20 (85.3%) and slipped to 83.8% by step 40. More steps are not always better.

> [!WARNING]
> A rising reward is a claim. The held-out score is the evidence. Watch the held-out score, read the answers, and keep the best checkpoint, not the last.

## Train your first RL model

The countdown kit is the puzzle from the top of this page. It teaches Qwen3.5 0.8B to reach a target with arithmetic, in about 67 minutes on one L40S.

<!-- steps -->

### Install Surogate

Follow [Installation](../getting-started/installation.md). You need one NVIDIA GPU with CUDA 13, and a clone of the [surogate repository](https://github.com/invergent-ai/surogate) for the kit configs.

### Start the run

From the root of your clone:

```bash
CUDA_VISIBLE_DEVICES=0 surogate grpo-colocate \
  --train examples/kits/countdown/train.yaml \
  --infer examples/kits/countdown/infer.yaml \
  --orch  examples/kits/countdown/orch.yaml
```

The puzzles are generated as it runs, so there is no dataset to download, only the model.

### Watch the held-out score

Before step 0, and every 20 steps after, the orchestrator scores the model on 200 puzzles it never trains on. Look for `Evaluated ... Avg@1=` in its log. The first one is your "before".

### Keep the best checkpoint

The adapter lands in `outputs/kits/countdown/`. Take the checkpoint with the best held-out score, read a few of its answers, and serve it with [`surogate serve`](../inference/serving-models.md).

<!-- /steps -->

This is what that held-out score did on our run. The jump comes early; the dip at step 40 is real, and it recovered:

![Countdown, solved on 200 held-out puzzles: 1% before training, 69.5% after 80 GRPO steps, with a dip at step 40](images/countdown-curve.svg)

The same recipe, with a different task and reward, trained all six kits. Each score is on a held-out set the model never trained on, each run on one L40S in about an hour or less:

<!-- bars -->
| Kit | Teaches | Before | After |
|---|---|---:|---:|
| [countdown](../examples/kits/countdown.md) | reasoning | 1.0 | 69.5 |
| [phone](../examples/kits/phone.md) | tool calls | 74.2 | 85.3 |
| [guard](../examples/kits/guard.md) | classification | 54.4 | 78.1 |
| [extract](../examples/kits/extract.md) | text to JSON | 67.6 | 87.8 |
| [mcp](../examples/kits/mcp.md) | agent, MCP tools (2B) | 48.4 | 81.5 |
| [research](../examples/kits/research.md) | search, F1 (2B) | 26.0 | 63.6 |

## When it isn't learning

Most failed runs show one of five signs. Find yours:

<details>
<summary>The reward stays at 0</summary>

No answer in the group ever earns anything, so every advantage is 0 and nothing moves. Read a few answers. Are they cut off before the answer? Raise `max_tokens`. Is the format wrong (a missing tag, say)? Fix the prompt, or teach the format first with a short [SFT](../getting-started/quickstart-sft.md) run. Is the task too hard for the model? Start with easier prompts.

</details>

<details>
<summary>The reward is near 1 from the start</summary>

The model already solves most prompts, so most groups are all 1s and teach nothing. Online difficulty filtering resamples those prompts, but each step gets slower. Use harder prompts, or a smaller model, if you want room to improve.

</details>

<details>
<summary>The reward rises, but the held-out score doesn't</summary>

The model has found a cheaper way to score than doing the task: see [When the model learns the wrong thing](#when-the-model-learns-the-wrong-thing). Read its answers, find what the reward is paying for, and tighten the reward.

</details>

<details>
<summary>The score dropped in the middle of the run</summary>

It happens. Countdown fell from 61.5% at step 20 to 54% at step 40, then climbed to 69.5%. Keep going, and keep the best checkpoint rather than the last. If it keeps falling, lower the learning rate.

</details>

<details>
<summary>It runs out of GPU memory</summary>

Lower `max_tokens` or the number of prompts per step, or train a quantized base with [QLoRA](../guides/rl-training.md#qlora-for-rl-training). With more than one GPU, [split serving and training](../guides/rl-training.md#split-gpu-mode) across them. [Fit in memory](../guides/memory.md) has the rest.

</details>

## One GPU or two

Serving and training both want the GPU. Either they take turns on one, or each gets its own:

![Two ways to lay GRPO on GPUs: one GPU that takes turns, or separate GPUs for serving and training](images/gpu-layouts.svg)

| | `surogate grpo-colocate` | `surogate grpo` |
|---|---|---|
| GPUs | One | Two or more |
| How | Serving and training take turns, sharing one copy of the base weights | Serving and training run side by side; weights move through the filesystem |
| Use it for | Small models, first runs, the kits | Bigger models, and when neither side should wait |
| Read more | [GRPO on one GPU](../guides/rl-colocate.md) | [GRPO training](../guides/rl-training.md#split-gpu-mode) |

## Numbers to start from

These are what the six kits use. They are a starting point, not a law.

| Setting | Value | Why |
|---|---|---|
| Answers per prompt (`rollouts_per_example`) | 8 | Enough spread to have a group average to beat |
| LoRA rank | 16, on attention and MLP projections | Small and fast to hot-load each step |
| Learning rate | 1e-4, constant | Lower it (5e-5 with cosine decay) for long multi-turn agents |
| Answer budget (`max_tokens`) | Room to finish reasoning: 1,536 for countdown | Answers cut short score 0 and teach nothing |
| Held-out eval | Before step 0, then every 20 steps | So you see the "before" and can keep the best step |

## Words on this page

| Word | Means |
|---|---|
| Policy | The model being trained. Its "policy" is how it picks what to write next. |
| Rollout | One answer the model writes to a prompt, tool calls included. |
| Group | All the rollouts for one prompt: eight in the kits. |
| Reward | The number your function gives one rollout. |
| Advantage | A rollout's reward minus its group's average. The signal the model learns from. |
| Environment | The prompts, the tools and the reward code, packaged together. |
| Held-out set | Prompts the model never trains on, kept aside to measure it honestly. |
| LoRA adapter | A small set of extra weights trained instead of the whole model. |
| Reward hacking | Raising the reward without getting better at the task. |
| Reference model | In DPO, a frozen copy of the starting model that the trained one is measured against. |
| Baseline | The score an answer has to beat to count as good. GRPO uses its group's average. |
| Critic | In PPO, a second network trained to predict the baseline. GRPO doesn't need one. |
| On-policy / off-policy | Learning from answers the current weights wrote, or from ones slightly older weights wrote. |
| KL penalty | A cost for drifting from another distribution, which keeps updates small. |
| RLHF / RLVR | RL with rewards from human preferences, or from checks that can be verified by code. |

## Go deeper

<!-- cards -->
- [GRPO quickstart](../getting-started/quickstart-grpo.md): the three config files, explained line by line.
- [Environments and rewards](../guides/rl-environments.md): datasets, rubrics, tools, MCP and multi-turn tasks.
- [GRPO on one GPU](../guides/rl-colocate.md): how serving and training share one card.
- [GRPO training](../guides/rl-training.md): the loss, async training, GSPO, QeRL, on-policy distillation and every setting.
- [The six kits](../examples/kits/index.md): each one's task, reward and results, and how to make your own.
