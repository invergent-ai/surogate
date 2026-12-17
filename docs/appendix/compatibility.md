# Compatibility

Before you install, check that your system meets these requirements. This page covers the Python, CUDA and platform versions Surogate works with, and why.

## Python

The install script creates a Python 3.12 virtual environment, and the published wheels target CPython 3.12.

## CUDA

You need CUDA 13 and an NVIDIA driver from the 580 series or newer. There is one wheel,
`cu130`, and it handles both training and serving.

There is no CUDA 12 build. The serving engine's W8 and NVFP4 GEMM kernels declare between 49
and 97 KB of static shared memory per block. The 12.8 and 12.9 toolkits cap a block at 48 KB
and refuse to assemble them for the RTX line, while 13.0 and 13.1 accept them. Serving is part
of the product, so CUDA 13.0 is the minimum for the whole package, including training.

A plain `pip install <wheel-url>` is enough. The wheel requires `torch==2.11.0`, which
PyPI serves as a CUDA 13 build, plus the CUDA runtime libraries Surogate's own binaries link against
(`nvidia-cuda-runtime`, `nvidia-cublas`, `nvidia-cufile`).

If the installer cannot detect CUDA, installation fails.

## GPU

Surogate needs an NVIDIA GPU of compute capability SM89 or newer. Ampere (A100, RTX 30x0) and older are not supported, and a source build stops on them.

| Architecture | Compute capability | Examples | Published wheel |
|---|---|---|---|
| Ada | SM89 | RTX 4090, L4, L40, L40S | Yes (x86_64) |
| Hopper | SM90 | H100, H200 | Yes (x86_64) |
| Blackwell, RTX | SM120 | RTX 5090, RTX PRO 6000 | Yes (x86_64) |
| Blackwell, GB10 | SM121 | DGX Spark and its OEM versions | Yes (aarch64) |
| Blackwell, datacenter | SM100, SM103 | B200, B300 | No: source build only, not benchmarked |

FP8 recipes run on every architecture above. FP4 (`nvfp4`, `qlora_fp4`) needs Blackwell. [GPUs, from zero](../learn/gpus.md) explains what each of these means for training.

## OS / platform

Wheels are built for Linux x86_64, and for Linux aarch64 on the DGX Spark (GB10, SM121). The
aarch64 wheel contains GB10 code only, so other Arm hosts with discrete GPUs need a source build.

### Operating system and glibc

The wheels and the container image are built on Ubuntu 24.04, and the compiled libraries in them
need symbols of glibc 2.38. The wheel's platform tag is `manylinux_2_39`, so `pip` installs it only
on a host whose glibc is 2.39 or newer. Ubuntu 24.04 LTS ships glibc 2.39. Check yours with
`ldd --version`.

| Host | How to run Surogate |
|---|---|
| **Ubuntu 24.04 LTS** | Natively: the [install script](../getting-started/installation.md) or the wheel. This is the system the wheels are built on. |
| **Another Linux with glibc 2.39 or newer** | The wheel's platform tag accepts it. It also needs the system's glib and X11 client libraries (`libglib2.0-0t64 libx11-6 libxext6 libxrender1` on Ubuntu and Debian), which a minimal server image may lack; the install script checks for them. Ubuntu 24.04 is the system the wheels are built on, and the one this page recommends. |
| **RHEL 9.x** (glibc 2.34), **Ubuntu 22.04** (glibc 2.35), or any host with an older glibc | In the container image, which is built on `ubuntu:noble` (Ubuntu 24.04) and carries its own glibc. The host needs only the NVIDIA driver (580 series or newer) and the NVIDIA Container Toolkit. |

On a host that is too old, the wheel does not install (`pip` finds no compatible wheel), and a
binary copied from a newer host stops at load with an error that names the missing `GLIBC_2.38`
version. Do not upgrade the host's glibc by hand: run the container instead.

The container image is `ghcr.io/invergent-ai/surogate`, tagged `latest-cu130` and by release version.
It reaches the GPUs through the NVIDIA Container Toolkit, so install the toolkit on the host and start
the container with `--gpus all`:

```bash
docker run --gpus all --rm \
  -v "$PWD:/workspace" -w /workspace \
  ghcr.io/invergent-ai/surogate:latest-cu130 sft train.yaml
```

The paths you mount are the paths the config names inside the container. For where to keep models,
datasets and caches, see [Shared storage](../guides/storage.md).

Next: [Installation](../getting-started/installation.md) walks through installing the wheel or building from source.

---

## Back

- [Back to docs index](../index.md)
