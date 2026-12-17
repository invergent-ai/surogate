# Shared storage

Surogate reads and writes its files with ordinary POSIX file I/O. Any storage that the operating system mounts as a filesystem works: a local disk, a network filesystem, or a volume from a storage array that the host has formatted and mounted. GPUDirect Storage makes weight loading faster where the hardware has it, and nothing needs it. This page says what Surogate keeps on disk, which storage suits each part, and what happens when GPUDirect Storage is not there.

## What Surogate keeps on disk

| What | Where it lives | Read or written |
|---|---|---|
| **Model weights** (safetensors files, a Hugging Face model or a local path) | The Hugging Face cache, or the path in `model` | Read at start |
| **Datasets** | The path or the Hugging Face repo in `datasets` | Read |
| **Tokenized data of a multi-node run** | `distributed.worker_output_dir` (default `/tmp/surogate-{run_name}` on each node) | Written once, then reused by later runs with the same data settings |
| **Checkpoints** and the exported model | `output_dir` | Written during the run, read on resume |
| **The serving cache** of prepared models | `~/.cache/surogate/serve`, or the directory in `SUROGATE_SERVE_CACHE` | Written once for each model, read at each server start |
| **GRPO traffic** between the inference server, the orchestrator and the trainer | The shared `output_dir` of the three processes | Written and read all through the run |

## Which storage

| Storage | Use it for | Notes |
|---|---|---|
| **Local NVMe** | The serving cache, the tokenized data of one node, and checkpoints you write often | The fastest to read at start, and no network in the way. Prefer it for any cache. |
| **A network filesystem**, such as NFS v4.1 or v4.2 | Weights and datasets that every GPU host reads, and a `worker_output_dir` that runs on several hosts share | One copy serves all the hosts. Weights load with buffered reads, unless the host and the filesystem support GPUDirect Storage, as below. |
| **A volume from NVMe-oF or iSCSI** | The same as a local disk, once the host has formatted and mounted it | Surogate sees a filesystem and nothing else. A volume mounted on one host at a time is not shared storage: give each host its own, or put a network filesystem on top. |

For a run on several hosts, mount the same storage at the same path on every host, so that a path in the config means the same files everywhere. [Multi-node training](multi-node.md) lists what the nodes must share. For GRPO on separate hosts, the three processes must see the same `output_dir`; on one host a local directory is enough ([GRPO training](rl-training.md)).

The serving cache is a copy that Surogate can rebuild from the model. Keep it on local NVMe, so that a server start reads it from a local disk. Keep the original model files where they are for as long as you use a cache made from them ([Serving models](../inference/serving-models.md)).

## GPUDirect Storage

GPUDirect Storage (GDS, `cuFile`) copies weights from the storage to GPU memory without passing them through the host's memory. Surogate uses it for weight loading when the host can do it, and goes on without it when not. It needs all of these:

- the `nvidia-fs` kernel module loaded on the host;
- a filesystem and a storage path that support GDS;
- a file that the filesystem lets Surogate open for direct reads.

When any of them is missing, Surogate reads the weights with buffered reads: normal POSIX reads through the host's memory. The files load correctly and only the direct path to the GPU is lost. Surogate prints one line to say so, such as:

```
cuFile: nvidia-fs kernel module not loaded; using buffered reads
```

This line is information and not an error. Most network and FUSE-backed storage ends here, and so do containers on storage drivers that do not pass direct reads through. [Debugging](debugging.md#checkpoint-loading-on-network-or-fuse-storage) lists the other messages.

To read with buffered reads on a host that has GDS, for example to rule `cuFile` out while you look for a load failure, set `SUROGATE_DISABLE_CUFILE=1`:

```bash
SUROGATE_DISABLE_CUFILE=1 surogate sft config.yaml
```

## Containers

A container sees only the paths you mount into it. Mount the storage at the same paths the config names, and put the config's `output_dir`, the dataset paths and the serving cache on mounts, or the container's own disk fills and its files go when it stops:

```bash
docker run --gpus all --rm \
  -v /mnt/models:/mnt/models \
  -v /mnt/runs:/mnt/runs \
  ghcr.io/invergent-ai/surogate:latest-cu130 sft /mnt/runs/train.yaml
```

For `surogate serve`, also mount a directory of local NVMe and set `SUROGATE_SERVE_CACHE` to it with `-e`, so that the prepared models stay when the container goes.

Most container storage drivers cannot pass GDS through, so a model loaded from the container's own filesystem uses buffered reads. See [Compatibility](../appendix/compatibility.md#operating-system-and-glibc) for the host the container needs.

## See also

- [Multi-node training](multi-node.md): what the nodes of a run share
- [Debugging](debugging.md#checkpoint-loading-on-network-or-fuse-storage): the `cuFile` messages
- [Serving models](../inference/serving-models.md): the serving cache
- [Compatibility](../appendix/compatibility.md): the operating systems Surogate runs on
