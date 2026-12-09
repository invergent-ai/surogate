# Debugging training issues

## Training memory breakdown

To see where your GPU memory goes, set `debug_memory_breakdown` to `true` (see [Debugging Options](../reference/config.md#debugging-options)). Surogate then prints memory use per component (model parameters, optimizer states, gradients, activations and more) and suggests optimizations:

```shell
================================================================================
                              MEMORY BREAKDOWN
================================================================================

[Allocator Segments]
--------------------------------------------------------------------------------
Segment                                   Device      Managed       Pinned
--------------------------------------------------------------------------------
FP8_Embeddings                             296.8          0.0          0.0
FP8_DequantBuf                              15.0          0.0          0.0
FP8_Weights                                420.2          0.0          0.0
Modular_LoRA_RunState                        6.1          0.0          0.0
Modular_LoRA_Grads                          77.0          0.0          0.0
Modular_LoRA_Weights                        57.8          0.0          0.0
Free                                      4665.1          0.0          0.0
Reserved                                   382.4          0.0          0.0
Other                                     1885.2          0.0          0.0
--------------------------------------------------------------------------------

Memory by Category:
--------------------------------------------------------------------------------
Category                              Size (MiB)   Top Tensors
--------------------------------------------------------------------------------
Other                                     1405.1   mlp_up_w(336M), attn_qkv_w(224M), gate_up_fp8(168M)
Model Weights                              608.5   embeddings(297M), embedding(297M), fp8_mlp_up_weight(6M)
Activations (per-layer)                    250.2   att(112M), ln2(56M), ln1(56M)
LoRA Adapters                              140.8   lora_slice(6M)
Gradients                                   50.0   d_mlp_up_w(12M), d_qkv_w(8M), d_mlp_down_w(6M)
Workspace/Temp                              32.0   cublas_ws(32M)
QLoRA Dequant Buffers                       15.0   dequant_gate_up(6M), dequant_qkv(4M), dequant_down(3M)
QLoRA Quantized Weights                      0.1
--------------------------------------------------------------------------------
TOTAL DEVICE MEMORY                       2501.7

QLoRA-Specific Memory:
  Quantized base weights:          717.0 MiB
  Memory savings ratio:            0.4x vs FP16

Stack Allocations (high-water mark):
--------------------------------------------------------------------------------
  output_simulate                                74.2 MiB
--------------------------------------------------------------------------------
  STACK TOTAL                                    74.2 MiB

Top 20 Largest Tensors:
--------------------------------------------------------------------------------
  mlp_up_w                                      336.0 MiB
  embeddings                                    296.8 MiB
  embedding                                     296.8 MiB
  attn_qkv_w                                    224.0 MiB
  gate_up_fp8                                   168.0 MiB
  mlp_down_w                                    168.0 MiB
  attn_out_w                                    112.0 MiB
  qkv_fp8                                       112.0 MiB
  att                                           112.0 MiB
  down_fp8                                       84.0 MiB
  stack                                          74.2 MiB
  ln2                                            56.1 MiB
  ln1                                            56.1 MiB
  out_fp8                                        56.0 MiB
  cublas_ws                                      32.0 MiB
  d_mlp_up_w                                     12.0 MiB
  d_qkv_w                                         8.0 MiB
  qkv_shared                                      8.0 MiB
  d_mlp_down_w                                    6.0 MiB
  lora_slice                                      6.0 MiB

Model Configuration:
  Hidden size (C):                1024
  Intermediate size (D):          3072
  Num layers (L):                   28
  Batch size (B):                    1
  Sequence length (T):            1024

Theoretical Activation Memory (BF16, no sharing):
  Per layer:                      36.0 MiB
  All 28 layers:                1008.0 MiB

CUDA Memory Analysis:
--------------------------------------------------------------------------------
  CUDA total used (nvidia-smi):   3140.4 MiB
  Tracked by TensorAllocator:     2501.7 MiB
  Untracked CUDA overhead:         638.7 MiB (20.3%)

  Untracked memory breakdown (estimated):
    - CUDA context:             ~200-400 MiB
    - cuDNN handles/workspace:  ~200-500 MiB
    - cuBLAS handles:           ~50-100 MiB
    - Memory fragmentation:     variable
--------------------------------------------------------------------------------

Optimization Suggestions:
  (No major optimization opportunities detected)

================================================================================
```

### Training timing breakdown

Set `debug_time_breakdown` to get a timing breakdown of each component during training. Use it to find the bottleneck in a slow run; [Performance](performance.md) covers what to tune next.

### Debug tokenization issues

If you suspect your dataset is labeled or masked incorrectly (for example, the wrong tokens are ignored), run the [tokenizer step](../reference/cli.md#tokenize) with `--debug`:

```bash
surogate tokenize config.yaml --debug
```

It prints each token next to its label, so you can confirm that the right spans are ignored.

### A multi-GPU step that stalls

The trainer runs one worker thread per GPU. When the waiting main thread sees no progress for 45 s, it prints
`MultiGPUPyTrainer: no progress on GPU <g> for 45s; poking workers (lost-wakeup recovery)` (or `no worker progress
for 45s`) and pokes the workers with `SIGUSR2`, which wakes a worker that missed a wakeup. With the first such poke,
and then at most once per `SUROGATE_DPP_STALL_DUMP_S`, it also writes a stall dump to stderr: which phase each
worker is in, then each worker's native backtrace.

```
[stall-dump] no progress for 45s; worker phases:
[stall-dump]   worker 0 tid 12345: backward-unit stage 3 unit 7 window 3 for 51.2 s
...
[stall-dump] backtrace of thread 12345:
/path/to/libsurogate-common.so(+0x1a2b3c)[0x7f...]
```

- **Phases.** The dispatch-PP log-prob, forward and backward work items report `logprob-unit`, `forward-unit`,
  `backward-unit`, `backward-reforward`, `chunk-snapshot-save`, `chunk-snapshot-restore` and `idle`, with the
  stage, unit and window they are on. Other work items still get a backtrace.
- **Long phases.** A dump also fires when one worker stays in a non-idle phase longer than
  `SUROGATE_DPP_STALL_DUMP_S` seconds (default 300; 0, a negative value or a non-number means the default), even while the other
  workers make progress. That variable is also the shortest interval between two dumps.
- **Symbols.** The frame lines are `<object>(+0x<offset>)[0x<pc>]` (`<main>` for the executable, `?[0x<pc>]` for
  an address in no known object). Recover the function and line offline with
  `addr2line -f -C -e <object> <offset>`.
- **No frames.** `SUROGATE_STALL_BACKTRACES=0`, read when the trainer is built, keeps the poke for the lost-wakeup
  recovery but writes no frames.

The dump reads only the workers' state; what the trainer computes does not change.

### Checkpoint loading on network or FUSE storage

When GPUDirect Storage (cuFile) is available, weights are read through it. It needs the
`nvidia-fs` kernel module and a filesystem that supports it. Network- and FUSE-backed
storage (Modal volumes, WSL, and most container storage drivers) has neither, so the
loader detects this at startup, falls back to buffered reads and prints one of:

```
cuFile: nvidia-fs kernel module not loaded; using buffered reads
cuFile: GPUDirect Storage unavailable (...); falling back to buffered reads
cuFile: handle registration failed (...) for <file>; falling back to buffered reads ...
```

The nvidia-fs check runs before any libcufile call on purpose. Without the module,
libcufile reports no error: it logs `running in compatible mode` to `cufile.log` and,
on container filesystems, then spins inside driver-open instead of returning, which
hangs the load with no message at all.

The message is informational. The run continues and loads correctly, only without the
DMA-straight-to-GPU fast path. To force buffered reads anyway (useful to rule cuFile out
when you diagnose a load failure), set:

```bash
SUROGATE_DISABLE_CUFILE=1 surogate sft config.yaml
```

---

## See also

- [Memory](memory.md): fixes for the out-of-memory problems the breakdown reveals
- [Config reference](../reference/config.md): all debugging and diagnostics options
- [Back to docs index](../index.md)
