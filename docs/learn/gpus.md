# GPUs, from zero

Training is mostly two things: multiplying big matrices, and moving numbers in and out of memory fast enough to keep doing it. This page explains what a GPU does in a training run, where the memory goes, why fewer bits mean faster training, and how to pick a GPU and settings that fit your model. No hardware background needed.

The question most people arrive with is "will my model fit?" Here is the short answer, for an 8-billion-parameter model on a 24 GB card:

<!-- columns -->

**Full fine-tuning**

```text
weights     16 GB
gradients   16 GB
optimizer   18 GB
→ 50 GB: doesn't fit
```

<!-- column -->

**LoRA, or QLoRA**

```text
weights     16 GB, frozen
adapter     under 1 GB
→ ~17 GB: fits
(QLoRA FP8: ~9 GB)
```

<!-- /columns -->

Same model, same GPU. The difference is what you ask the card to hold. By the end of this page you'll be able to work that out for any model.

<!-- facts -->
- **SM89** the oldest GPU generation Surogate runs on: Ada (RTX 40x0, L4, L40S)
- **6.25** bytes per weight for full fine-tuning, before activations
- **2** bytes per weight for LoRA, 1 for QLoRA FP8
- **53,900** tokens per second training Qwen3 0.6B on one H100

> [!TIP]
> **The whole idea in three sentences.** A GPU holds your model in its memory (VRAM) and runs thousands of multiplications at once on its tensor cores. Whether a run fits depends on how many bytes each weight costs, which your training method decides. How fast it runs depends mostly on how many bits each number uses.
>
> New words are explained in [Words on this page](#words-on-this-page). Want only the list of supported GPUs? See [Which GPUs Surogate runs on](#which-gpus-surogate-runs-on).

## What a GPU does in training

A CPU has a few large cores that work through tasks one after another. A GPU has thousands of simpler ones that do the same operation on many numbers at once. A training step is almost entirely that kind of work: every layer of the model is a matrix multiply, forward and then backward.

![A host CPU with system RAM connects over PCIe to a GPU; the GPU chip holds many streaming multiprocessors, each with tensor cores, surrounded by VRAM that feeds it at up to several terabytes per second](images/gpu-anatomy.svg)

Three parts of the card matter for training:

<!-- cards -->
- **SMs and tensor cores.** The chip is split into streaming multiprocessors (SMs). Each holds tensor cores, units built only to multiply small matrices, which is where the training math happens.
- **VRAM.** The GPU's own memory: 24 GB on an RTX 4090, 80 GB on an H100. Everything the step touches has to be here, or be brought here.
- **Memory bandwidth.** How fast VRAM feeds the SMs, from 0.3 TB/s on an L4 to 4.8 TB/s on an H200. Often this, not the math, sets the speed.
- **The link to the host.** PCIe connects the GPU to the CPU and system RAM. It is tens of times slower than VRAM, so anything kept on the CPU side costs time to fetch.

### Why bandwidth matters as much as math

Tensor cores are so fast that they often wait for data. A small model does little math per byte it reads, so it runs out of bandwidth before it runs out of tensor cores. That is why, in the benchmarks below, the faster number format helps an 8B model more than a 0.6B one.

## Where the memory goes

Every weight in the model costs memory several times over during training: once for the weight itself, once for its gradient, and again for the optimizer's running averages. Activations, the intermediate results of the forward pass kept for the backward pass, come on top.

![Memory for training an 8 billion parameter model before activations: full fine-tuning about 50 GB, LoRA about 16.6 GB, QLoRA FP8 about 8.6 GB and QLoRA NF4 about 5 GB, compared with 24, 32, 48 and 80 GB GPUs](images/gpu-memory.svg)

| | Weights | Gradients | Optimizer state | Per weight |
|---|---|---|---|---|
| Full fine-tuning | 2 bytes (BF16) | 2 bytes | 2.25 bytes (AdamW 8-bit) | **6.25 bytes** |
| LoRA | 2 bytes, frozen | Adapter only | Adapter only | **~2 bytes** |
| QLoRA FP8 | 1 byte, frozen | Adapter only | Adapter only | **~1 byte** |
| QLoRA NF4 | ~0.56 bytes, frozen | Adapter only | Adapter only | **~0.56 bytes** |

LoRA's trick is that frozen weights need no gradient and no optimizer state. The adapter it trains is small, usually well under 1 GB. [Fine-tuning, from zero](fine-tuning.md#full-fine-tuning-lora-or-qlora) explains how LoRA works.

### Activations

Activations grow with `per_device_train_batch_size × sequence_len`, not with the model alone. Surogate recomputes most of them in the backward pass by default (`recompute: true`), trading a little speed for a lot of memory. When a run doesn't fit, cutting the batch and raising `gradient_accumulation_steps` keeps the same effective batch with less activation memory.

### The table to keep

Multiply the bytes per weight by the parameter count. Weights, gradients and optimizer state only; leave headroom for activations.

| Model | Full fine-tuning | LoRA | QLoRA FP8 | QLoRA NF4 |
|---|---|---|---|---|
| 0.6B | 3.8 GB | 1.2 GB | 0.6 GB | 0.3 GB |
| 1.7B | 10.6 GB | 3.4 GB | 1.7 GB | 1 GB |
| 4B | 25 GB | 8 GB | 4 GB | 2.2 GB |
| 8B | 50 GB | 16 GB | 8 GB | 4.5 GB |
| 14B | 88 GB | 28 GB | 14 GB | 7.8 GB |
| 32B | 200 GB | 64 GB | 32 GB | 18 GB |

To see the real numbers for your run, set `debug_memory_breakdown: true` ([Debugging](../guides/debugging.md#training-memory-breakdown)).

### Check yourself

<details>
<summary>Can you LoRA-train an 8B model on a 24 GB RTX 4090?</summary>

Yes. The frozen BF16 weights take 16 GB, the adapter well under 1 GB, which leaves about 7 GB for activations: enough at a small batch with `recompute` on. With QLoRA FP8 the weights drop to 8 GB and you have room for a bigger batch or longer sequences.

</details>

<details>
<summary>Full fine-tuning an 8B model on four 24 GB GPUs. Does it fit?</summary>

Probably not, even split four ways. By default Surogate shards the optimizer state across GPUs (ZeRO-1), so each holds a quarter of it: 18 / 4 = 4.5 GB. But each still holds all the weights (16 GB) and all the gradients (16 GB): 36.5 GB per GPU. Sharding gradients and weights too (`zero_level: 3`) brings each GPU's share to about 50 / 4 = 12.5 GB. [Multiple GPUs](../guides/multi-gpu.md) has the details.

</details>

<details>
<summary>The model is bigger than every GPU you have. Is training it impossible?</summary>

No. `cpu_training: true` keeps the weights and optimizer state in system RAM and streams them to the GPU one layer at a time, so the GPU holds about two layers at once. It is slower, because everything crosses PCIe, but it runs. [Fit in memory](../guides/memory.md) lists every option in the order to try them.

</details>

## Number formats: why fewer bits are faster

A weight is a number, and a number can be stored in more or fewer bits. Fewer bits mean less memory, less bandwidth, and on newer GPUs, tensor cores that do more multiplies per second.

![Bit layouts: BF16 has 1 sign, 8 exponent and 7 mantissa bits; FP8 E4M3 has 1, 4 and 3; FP8 E5M2 has 1, 5 and 2; FP4 E2M1 has 1, 2 and 1; NF4 is a 4-bit index into 16 fixed values](images/number-formats.svg)

The exponent bits decide how big or small a number can get, and the mantissa bits how precisely it is stored. FP8 comes in two flavours because the forward pass needs precision (E4M3) and the gradients need range (E5M2). FP8 and FP4 keep a **scale** per block of numbers, so each block can sit in the range of its own values.

In Surogate you choose with the `recipe` key:

| Recipe | Matrix multiplies in | Runs on | Trade-off |
|---|---|---|---|
| `bf16` (default) | BF16 | Every supported GPU | The accuracy baseline |
| `fp8_hybrid` | FP8: E4M3 forward, E5M2 backward | Every supported GPU (SM89+) | Faster, a little less exact |
| `nvfp4` | FP4 | Blackwell | Fastest, the biggest accuracy trade-off |

QLoRA formats are a separate choice: they decide how the *frozen* weights are stored, not how the math runs. NF4 (`qlora_bnb`) is storage only: the weights are expanded back to BF16 for every multiply, which is why it works on every GPU. [Precision](../guides/precision-and-recipes.md) and [QLoRA](../guides/qlora.md) go deeper.

### What it buys you

Measured tokens per second, from [Benchmarks](../reference/benchmarks.md). The RTX 5090 numbers were taken with an earlier build.

| GPU | Model | BF16 | FP8 | FP4 |
|---|---|---|---|---|
| RTX 5090 | Qwen3 0.6B | 30,100 | 35,900 | 36,400 |
| RTX 5090 | Qwen3 8B | 3,800 | 5,400 | 6,900 |
| H100 | Qwen3 0.6B | 53,900 | 51,200 | No FP4 on Hopper |
| H100 | Qwen3 8B | 10,200 | 11,600 | No FP4 on Hopper |

The pattern is the one from [Why bandwidth matters](#why-bandwidth-matters-as-much-as-math). On the 8B model, FP4 is 1.8 times faster than BF16. On the 0.6B model, the faster format barely matters, and on an H100 FP8 is even a little slower: there is too little math per step for the tensor cores to be the bottleneck.

## Which GPUs Surogate runs on

Surogate needs compute capability **SM89 or newer**: Ada, Hopper or Blackwell. Ampere (A100, RTX 30x0) and older are not supported.

| GPU | Architecture | Memory | Published wheel |
|---|---|---|---|
| RTX 4090 | Ada, SM89 | 24 GB | Yes |
| L4 | Ada, SM89 | 24 GB | Yes |
| L40S | Ada, SM89 | 48 GB | Yes |
| H100 | Hopper, SM90 | 80 GB | Yes |
| H200 | Hopper, SM90 | 141 GB | Yes |
| RTX 5090 | Blackwell, SM120 | 32 GB | Yes |
| RTX PRO 6000 | Blackwell, SM120 | 96 GB | Yes |
| DGX Spark (GB10) | Blackwell, SM121 | 128 GB, shared with the CPU | Yes (Arm) |
| B200, B300 | Blackwell, SM100/SM103 | 180 GB and more | No: source build only, not benchmarked |

Not sure what you have? `nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv` prints it. [Compatibility](../appendix/compatibility.md) covers CUDA and drivers.

### Picking one

<!-- cards -->
- **Learning and small models.** An RTX 4090 or L4 (24 GB) runs LoRA on models up to about 8B. Every RL kit on these docs ran on one 48 GB L40S.
- **Bigger models, one card.** An RTX PRO 6000 (96 GB) or an H100 (80 GB) runs LoRA up to about 32B, and full fine-tuning of small models.
- **Speed.** Hopper and Blackwell datacenter cards have the most bandwidth. RTX Blackwell adds FP4, the fastest recipe.
- **A big model, little budget.** QLoRA NF4 or `cpu_training` trade speed for memory, and run on any supported card.

## When it doesn't fit, or is slow

<details>
<summary>CUDA out of memory at the first step</summary>

The model plus optimizer doesn't fit. Check the table above: switch full fine-tuning to LoRA, or LoRA to QLoRA. If the model itself is bigger than the card, use `cpu_training`.

</details>

<details>
<summary>Out of memory after some steps, or on long rows</summary>

Activations. Lower `per_device_train_batch_size` and raise `gradient_accumulation_steps` by the same factor, shorten `sequence_len`, or turn on `lmhead_chunks` for models with a big vocabulary. [Fit in memory](../guides/memory.md) has the rest, in order.

</details>

<details>
<summary>Training is slower than expected</summary>

Try `recipe: fp8_hybrid` (and `nvfp4` on Blackwell), raise the batch size if memory allows, and look at [Speed](../guides/performance.md). On a small model, a bigger batch helps more than a faster format.

</details>

<details>
<summary>The install script stops on my GPU</summary>

Your GPU is older than SM89 (an A100 or RTX 3090, for example). Surogate doesn't support it. A cloud GPU from the table above is the way to go.

</details>

## Words on this page

| Word | Means |
|---|---|
| GPU | A processor with thousands of simple cores that run the same operation on many numbers at once. |
| VRAM | The GPU's own memory. Everything a training step uses must fit here. |
| HBM / GDDR | The two kinds of VRAM: HBM (datacenter cards) is faster, GDDR (RTX and L-series cards) is cheaper. |
| Memory bandwidth | How many bytes per second VRAM delivers to the chip. |
| SM | Streaming multiprocessor: one of the dozens of blocks a GPU chip is divided into. |
| Tensor core | A unit inside each SM built only to multiply small matrices. |
| Compute capability | NVIDIA's version number for a GPU generation: SM89 is Ada, SM90 Hopper, SM100–121 Blackwell. |
| PCIe | The link between the GPU and the rest of the computer. Much slower than VRAM. |
| NVLink | A fast direct link between datacenter GPUs. |
| CUDA | NVIDIA's platform for running code on its GPUs. Surogate needs CUDA 13. |
| Activations | Intermediate results of the forward pass, kept for the backward pass. |
| Recompute | Recalculating activations in the backward pass instead of storing them. |
| BF16, FP8, FP4 | Number formats of 16, 8 and 4 bits. |
| NF4 | A 4-bit storage format for frozen weights, used by QLoRA. |
| ZeRO | Splitting optimizer state, gradients or weights across GPUs, so each holds a part. |
| OOM | "Out of memory": the run asked for more VRAM than the GPU has. |

## Go deeper

<!-- cards -->
- [Fit in memory](../guides/memory.md): every memory setting, in the order to try them.
- [Precision](../guides/precision-and-recipes.md): the recipes and the numbers inside them.
- [Multiple GPUs](../guides/multi-gpu.md): data parallelism and ZeRO.
- [Benchmarks](../reference/benchmarks.md): measured speed on each GPU.
