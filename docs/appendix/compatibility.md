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

## OS / platform

Wheels are built for Linux x86_64, and for Linux aarch64 on the DGX Spark (GB10, SM121). The
aarch64 wheel contains GB10 code only, so other Arm hosts with discrete GPUs need a source build.

Next: [Installation](../getting-started/installation.md) walks through installing the wheel or building from source.

---

## Back

- [Back to docs index](../index.mdx)
