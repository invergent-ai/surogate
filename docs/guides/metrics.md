# Training Metrics & Monitoring

Surogate logs training metrics to a JSON file, to stdout, and to external backends such as Weights & Biases (wandb) or Aim (see [Logging & reporting](../reference/config.md#logging--reporting)). This page lists what each metric means and where to find it.

## Metrics overview

| Category    | Metrics                                       | Description                     |
| ----------- | --------------------------------------------- | ------------------------------- |
| Training    | loss, norm, lr, epoch, tps                    | Core training progress          |
| Evaluation  | loss, tps                                     | Validation performance          |
| GPU         | power, temperature, utilization, memory, PCIe | Hardware monitoring             |
| MoE         | aux_loss, z_loss, utilization, imbalance      | Router health (MoE models only) |
| Distillation | kd_loss                                      | Teacher-student KL ([KD training](distillation.md) only) |
| Performance | SOL, FLOPs                                    | Speed-of-Light estimates        |
| Memory      | allocations by segment                        | Memory usage breakdown          |

## Training metrics

Logged on every training step by `log_step()`:

| Metric              | Type  | Description                                                  |
| ------------------- | ----- | ------------------------------------------------------------ |
| `loss`              | float | Cross-entropy loss for the current step                      |
| `norm`              | float | Gradient norm (L2) after clipping                            |
| `lr`                | float | Current learning rate                                        |
| `epoch`             | float | Fractional epoch progress (e.g., 1.25 = 25% through epoch 2) |
| `step_tokens`       | int   | Number of tokens processed this step                         |
| `duration_ms`       | int   | Step duration in milliseconds                                |
| `tokens_per_second` | float | Throughput (computed: `step_tokens / duration_ms * 1000`)    |

### Console output

Dense models:
```
:: step     100 [ 12.5%] \ loss 2.3456 | norm  0.1234 | 125.3k tps |   156 ms | sol 78.2 | eta 02h15m
```

MoE models also show aux_loss and load_imbalance on the line:
```
:: step     100 [ 12.5%] \ loss 2.3456 | norm  0.1234 | 125.3k tps |   156 ms | aux 0.0234 | imbal 1.45 | sol 78.2 | eta 02h15m
```

Knowledge distillation also shows kd_loss on the line:
```
:: step     100 [ 12.5%] \ loss 2.3456 | norm  0.1234 | 125.3k tps |   156 ms | kd 0.5678 | sol 78.2 | eta 02h15m
```

Legend:
- `\ / `: loss trend (decreasing/increasing)
- `!` before norm: gradient spike detected (>5x the moving average)
- `aux`: MoE auxiliary load-balancing loss (MoE models only)
- `imbal`: MoE load imbalance ratio (MoE models only)
- `kd`: distillation KL term (KD training only, see below)
- `sol`: speed-of-light percentage (actual vs theoretical peak)
- `eta`: estimated time remaining

### JSON log format

Dense models:
```json
{
  "log": "step",
  "time": "2026-01-15T10:30:00.123456",
  "step": 100,
  "epoch": 1.25,
  "step_tokens": 16384,
  "duration_ms": 156,
  "norm": 0.1234,
  "loss": 2.3456,
  "lr": 0.0002
}
```

MoE models add the MoE metrics to the same line:
```json
{
  "log": "step",
  "time": "2026-01-15T10:30:00.123456",
  "step": 100,
  "epoch": 1.25,
  "step_tokens": 16384,
  "duration_ms": 156,
  "norm": 0.1234,
  "loss": 2.3456,
  "lr": 0.0002,
  "moe_aux_loss": 0.023400,
  "moe_z_loss": 0.001200,
  "moe_load_imbalance": 1.4500
}
```

Knowledge distillation adds `kd_loss` to the step line:
```json
{
  "log": "step",
  "step": 100,
  "loss": 2.3456,
  "lr": 0.0002,
  "kd_loss": 0.5678
}
```

`kd_loss` is the mean τ²-scaled KL divergence `τ² · KL(teacher_topk ‖ student)` per valid token. It is accumulated over the micro-steps of the optimizer step and reported for rank 0 only. `loss` stays the plain (unweighted) cross-entropy, and the objective being optimized is `ce_weight · loss + kd_weight · kd_loss`. See the [Knowledge Distillation guide](distillation.md). For MoE models the step line carries the MoE metrics instead.

## Evaluation metrics

Logged during validation by `log_eval()`:

| Metric              | Type  | Description                                                        |
| ------------------- | ----- | ------------------------------------------------------------------ |
| `loss`              | float | Evaluation loss                                                    |
| `eval_tokens`       | int   | Number of tokens evaluated                                         |
| `duration_ms`       | int   | Evaluation duration                                                |
| `tokens_per_second` | float | Evaluation throughput                                              |
| `gap`               | float | Difference between eval loss and average train loss (console only) |

### Console output

```
>> eval                      loss 2.1234 | gap +0.0123 | 145.2k tps |   234 ms
```

### JSON log format

```json
{
  "log": "eval",
  "time": "2026-01-15T10:35:00.123456",
  "step": 500,
  "epoch": 1.5,
  "eval_tokens": 32768,
  "duration_ms": 234,
  "loss": 2.1234
}
```

## MoE metrics

For Mixture-of-Experts models (such as Qwen3-MoE), extra metrics track router health. The [MoE guide](moe.md#monitoring-moe-training) explains how to turn them on and read them.

| Metric               | Type  | Range | Description                                                  |
| -------------------- | ----- | ----- | ------------------------------------------------------------ |
| `aux_loss`           | float | ≥0    | Load balancing auxiliary loss (sum across layers)            |
| `z_loss`             | float | ≥0    | Router z-loss for logit regularization (sum across layers)   |
| `expert_utilization` | float | 0-1   | Fraction of experts receiving tokens (average across layers) |
| `load_imbalance`     | float | ≥1    | Ratio of max to mean token counts per expert (1.0 = perfect) |

### Interpreting MoE metrics

| Metric               | Healthy Range | Warning Signs                         |
| -------------------- | ------------- | ------------------------------------- |
| `aux_loss`           | 0.001-0.1     | >1.0 indicates severe load imbalance  |
| `z_loss`             | 0.0001-0.01   | >0.1 may indicate routing collapse    |
| `expert_utilization` | 0.8-1.0       | <0.5 means many experts are unused    |
| `load_imbalance`     | 1.0-2.0       | >3.0 indicates poor load distribution |

### JSON log format

```json
{
  "log": "moe",
  "time": "2026-01-15T10:30:00.123456",
  "step": 100,
  "aux_loss": 0.0234,
  "z_loss": 0.0012,
  "expert_utilization": 0.9375,
  "load_imbalance": 1.45
}
```

### Tracking in external backends

Weights & Biases:
- `train/aux_loss`
- `train/z_loss`
- `train/expert_utilization`
- `train/load_imbalance`

Aim:
- The same metric names, tracked with `run.track()`

## GPU metrics

Hardware telemetry logged by `log_gpu_state()` (the interval is `log_gpu_util`, see [Logging & reporting](../reference/config.md#logging--reporting)):

| Metric          | Unit    | Description                      |
| --------------- | ------- | -------------------------------- |
| `clock`         | MHz     | Current GPU clock speed          |
| `max_clock`     | MHz     | Maximum GPU clock speed          |
| `power`         | mW      | Current power draw               |
| `power_limit`   | mW      | Configured power limit           |
| `temperature`   | °C      | GPU temperature                  |
| `temp_slowdown` | °C      | Temperature throttling threshold |
| `gpu_util`      | %       | GPU compute utilization          |
| `mem_util`      | %       | GPU memory utilization           |
| `dram_free`     | bytes   | Free GPU memory                  |
| `pcie_rx`       | bytes/s | PCIe receive bandwidth           |
| `pcie_tx`       | bytes/s | PCIe transmit bandwidth          |
| `fan`           | %       | Fan speed (0 if passive cooling) |
| `throttle`      | string  | Throttling reason (if any)       |

### JSON log format

```json
{
  "log": "gpu",
  "time": "2026-01-15T10:30:00.123456",
  "step": 100,
  "id": 0,
  "clock": 1800,
  "max_clock": 2100,
  "fan": 65,
  "power": 350000,
  "power_limit": 400000,
  "temperature": 72,
  "temp_slowdown": 83,
  "gpu_util": 98,
  "mem_util": 85,
  "throttle": "",
  "dram_free": 8589934592,
  "pcie_rx": 1073741824,
  "pcie_tx": 536870912
}
```

### Tracking in external backends

Weights & Biases:
- `gpu/clock`, `gpu/power`, `gpu/temperature`, etc.
- `dram_free` converted to MiB
- `pcie_rx`/`pcie_tx` converted to MiB/s

Aim:
- `gpu/{gpu_id}/{metric_name}` (e.g., `gpu/0/power`)

## Speed-of-Light (SOL) metrics

Theoretical peak performance estimates, logged by `log_sol_estimate()`:

| Metric      | Type    | Description                                     |
| ----------- | ------- | ----------------------------------------------- |
| `blocks`    | FLOPs   | Floating-point operations in transformer blocks |
| `lm_head`   | FLOPs   | Floating-point operations in LM head            |
| `attention` | FLOPs   | Floating-point operations in attention          |
| `tps`       | int     | Theoretical peak tokens/second                  |
| `tf32_peak` | TFLOP/s | GPU peak TF32 throughput                        |
| `bf16_peak` | TFLOP/s | GPU peak BF16 throughput                        |
| `fp16_peak` | TFLOP/s | GPU peak FP16 throughput                        |
| `fp8_peak`  | TFLOP/s | GPU peak FP8 throughput                         |

### Console output

```
[Speed of Light]
  Peak BF16:    989.5 TFLOP/s
  Blocks:       123.4 GFLOP   in bf16
  LM-Head:       45.6 GFLOP   in bf16
  Attention:     78.9 GFLOP   in bf16
  SOL:          156000 tok/s
```

### Per-Step SOL percentage

Each training step shows the SOL percentage in the console:
```
:: step     100 [ 12.5%] \ loss 2.3456 | norm  0.1234 | 125.3k tps |   156 ms | sol 78.2
```

It is `(theoretical_time / actual_time) * 100`. Higher is better, and 80%+ is excellent. If it stays low, the [Performance guide](performance.md) covers what to tune.

## Memory metrics

Memory allocations, logged by `log_allocator()`. For a more detailed breakdown, see `debug_memory_breakdown` under [Debugging options](../reference/config.md#debugging-options).

| Field      | Type   | Description            |
| ---------- | ------ | ---------------------- |
| `name`     | string | Allocator segment name |
| `device`   | bytes  | GPU device memory      |
| `managed`  | bytes  | CUDA managed memory    |
| `pinned`   | bytes  | Pinned host memory     |
| `pageable` | bytes  | Pageable host memory   |

### Common segment names

| Segment       | Description                          |
| ------------- | ------------------------------------ |
| `weights`     | Model weights                        |
| `gradients`   | Gradient buffers                     |
| `optimizer`   | Optimizer state (momentum, variance) |
| `activations` | Forward pass activations             |
| `lora`        | LoRA adapter weights                 |
| `qlora`       | QLoRA quantized weights and scales   |

### JSON log format

```json
{
  "log": "allocator",
  "time": "2026-01-15T10:30:00.123456",
  "step": 0,
  "stats": [
    {"name": "weights", "device": 4294967296, "managed": 0, "pinned": 0, "pageable": 0},
    {"name": "gradients", "device": 1073741824, "managed": 0, "pinned": 0, "pageable": 0},
    {"name": "optimizer", "device": 2147483648, "managed": 0, "pinned": 8589934592, "pageable": 0}
  ]
}
```

### Tracking in external backends

Weights & Biases:
- A pie chart of GPU allocations by segment

Aim:
- `allocator/{segment_name}_mib` for each segment

## Dataset metrics

Dataset information logged at startup by `log_dataset()`:

| Field         | Type   | Description               |
| ------------- | ------ | ------------------------- |
| `split`       | string | "train" or "eval"         |
| `files`       | int    | Number of data files      |
| `tokens`      | int    | Total tokens in split     |
| `file_index`  | int    | Current file index        |
| `chunk_index` | int    | Current chunk index       |
| `seed`        | int    | Random seed for shuffling |

## GPU model information

Hardware information logged at startup by `log_gpu_model()`:

| Field           | Type   | Description                                    |
| --------------- | ------ | ---------------------------------------------- |
| `name`          | string | GPU model name (e.g., "NVIDIA H100 80GB HBM3") |
| `sm_count`      | int    | Number of streaming multiprocessors            |
| `major`/`minor` | int    | CUDA compute capability                        |
| `memory`        | bytes  | Total GPU memory                               |
| `free`          | bytes  | Free GPU memory at startup                     |
| `l2_size`       | bytes  | L2 cache size                                  |
| `uuid`          | string | GPU UUID                                       |
| `ecc`           | bool   | ECC memory enabled                             |
| `cuda_driver`   | int    | CUDA driver version                            |
| `cuda_runtime`  | int    | CUDA runtime version                           |

## Configuration

### Enabling metric backends

```yaml
# config.yaml
report_to: wandb              # Single backend
report_to: [wandb, aim]       # Multiple backends

# Weights & Biases options
wandb_project: my-project
wandb_name: my-run

# Aim options
aim_experiment: my-experiment
aim_repo: /path/to/aim/repo
aim_name: my-run
```

### Log file location

```yaml
log_file: ./output/training.json  # Default: {output_dir}/training.json
```

### Verbosity levels

These levels control how much the console shows:

| Level | Description                                             |
| ----- | ------------------------------------------------------- |
| -1    | Minimal (eval only)                                     |
| 0     | Normal (default)                                        |
| 1     | Verbose (includes GPU telemetry, per-file dataset info) |

## Programmatic access

### Python API

```python
from surogate import _surogate

# Create logger
logger = _surogate.TrainingRunLogger(
    "/path/to/log.json",
    callback=my_callback,  # Optional: receives JSON lines
    verbosity=_surogate.LogVerbosity.DEFAULT
)

# Log metrics
logger.log_step(step, epoch, tokens, duration_ms, norm, loss, lr)
logger.log_eval(step, epoch, tokens, duration_ms, loss)
logger.log_moe_stats(step, aux_loss, z_loss, utilization, imbalance)

# Get MoE stats from trainer
moe_stats = trainer.get_moe_stats()
# Returns: {'aux_loss': float, 'z_loss': float,
#           'expert_utilization': float, 'load_imbalance': float, 'valid': bool}
```

### Reading log files

The log file is a JSON array, so you can load it directly:

```python
import json

with open("training.json") as f:
    logs = json.load(f)

# Filter by log type
train_steps = [l for l in logs if l.get("log") == "step"]
eval_steps = [l for l in logs if l.get("log") == "eval"]
moe_logs = [l for l in logs if l.get("log") == "moe"]
```

## Best practices

1. Watch the loss trend. The `\ /` indicators help you spot divergence early.
2. Watch gradient norms. The `!` indicator flags possible instability.
3. Track the SOL percentage. If it stays below 60%, something is probably a bottleneck.
4. For MoE models, keep `expert_utilization` > 0.7 and `load_imbalance` < 2.5.
5. Use an external backend for long runs. wandb and Aim plot the metrics better than the console.

Next: the [MoE guide](moe.md#monitoring-moe-training) shows how to read the router metrics and spot collapse, and [Debugging](debugging.md) helps when a metric looks wrong.
