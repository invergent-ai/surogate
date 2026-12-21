"""NemoChonk-Nano primitives: the read and the write of the wide residual, and the clamped ReLU².

The residual holds ``streams`` parallel streams of width D per token: x [B, T, streams*D], stream s at columns
[s*D, (s+1)*D). The runtime ops (csrc runtime/ops/nemochonk_ops.cpp, kernels/nemochonk_ops.cu) follow the serving
engine's arithmetic value for value. The logits are frozen base parameters: no gradient flows to them.
"""

from __future__ import annotations

from ..decorators import primitive
from ..tensor_type import Tensor


@primitive(impl="kernels.nemochonk_wide_read")
def nemochonk_wide_read(
    x: Tensor["*", "SD"],
    read_logit: Tensor["S"],
    *,
    streams: int = 3,
) -> Tensor["*", "D"]:
    """y = bf16(sum_s x_s * sigmoid(read_logit_s)), FP32 products and sums rounded one by one, in stream order.

    The engine fuses an RMSNorm after the read; in the graph the rmsnorm op follows this one.
    """
    ...


@primitive(impl="kernels.nemochonk_wide_write")
def nemochonk_wide_write(
    x: Tensor["*", "SD"],
    u: Tensor["*", "D"],
    write_logit: Tensor["S"],
    retention_logit: Tensor["S"],
    *,
    streams: int = 3,
    max_forget: float = 0.1,
) -> Tensor["*", "SD"]:
    """x'_s = bf16(x_s * ret_s + u * wr_s), wr_s = 2 sigmoid(write_logit_s),
    ret_s = 1 - max_forget * sigmoid(-retention_logit_s)."""
    ...


@primitive(impl="kernels.nemochonk_clamped_relu2")
def nemochonk_clamped_relu2(x: Tensor["*"], *, clamp: float = 16.0) -> Tensor["*"]:
    """y = bf16(r * r), r = max(bf16(clamp * tanh(x / clamp)), 0)."""
    ...
