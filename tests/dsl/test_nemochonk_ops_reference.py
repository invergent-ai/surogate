"""NemoChonk-Nano trainer ops (csrc runtime/ops/nemochonk_ops.cpp, kernels/nemochonk_ops.cu): FP32 references of the
forward and the backward, in the serving engine's arithmetic (serve/targets/nemochonk/impl/kernels.cu).

bf() = BF16 -> FP32. Every product and sum below is one IEEE FP32 operation rounded to nearest (one torch FP32 CPU
tensor op each, so nothing is fused); the BF16 roundings are round to nearest even.

  wide_read      y = bf16(sum_s bf(x_s) f_s) in stream order, f_s = sigmoid(bf(read_logit_s))
                 dx_s = bf16(bf(dy) f_s)
  wide_write     x'_s = bf16(bf(x_s) ret_s + bf(u) wr_s), wr_s = 2 sigmoid(bf(write_logit_s)),
                 ret_s = 1 - max_forget sigmoid(-bf(retention_logit_s))
                 dx_s = bf16(bf(dx'_s) ret_s), du = bf16(sum_s bf(dx'_s) wr_s) (FP32, stream order)
  clamped_relu2  y = bf16(r r), r = max(bf16(c tanh(bf(x) / c)), 0)
                 dx = bf16(bf(dy) 2 max(c tanh(x / c), 0) (1 - tanh(x / c)^2))  (from the unrounded c tanh)

sigmoid(v) = 1 / (1 + exp(-v)), the engine's expression. ret_s: the engine writes `1.0F - max_forget * sigmoid(...)`
without an _rn intrinsic in a file built with nvcc's default -fmad=true, which lets it become one fused multiply-add,
rounded once. The trainer kernel keeps the same expression and flags; the reference rounds 1 - max_forget * sigmoid
once.
The logits are frozen base parameters: no op returns a gradient for them.

CPU tests: the references against float64 autograd (values and gradients), and their rounding points against scalar
float32 loops. GPU tests (skipped without CUDA or without the extension's `_nemochonk_*` entry points, binding.cpp):
the trainer kernels against the references -- bit for bit where the per-stream factors are exact (logits 0 and
+-100 give sigmoid 1/2, 1 or 0), within one or two BF16 units where values go through expf / tanhf, whose CUDA and
CPU results may differ in the last FP32 bits. The compiled-op dispatch (CompiledExecutor) has no isolated harness
in tests/; these tests exercise the kernels it calls.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

F32, F64, BF16 = torch.float32, torch.float64, torch.bfloat16
MAX_FORGET = 0.1
CLAMP = 16.0


# ---------------------------------------------------------------------------------------------------------------------
# References (CPU, FP32)
# ---------------------------------------------------------------------------------------------------------------------


def _sigmoid(v: torch.Tensor) -> torch.Tensor:
    """1 / (1 + exp(-v)) in FP32, one rounding per operation."""
    one = torch.ones_like(v, dtype=F32)
    return one / (one + torch.exp(-v.to(F32)))


def _one_minus_product(a: float, b: torch.Tensor) -> torch.Tensor:
    """fp32(1 - a * b) as the fused multiply-add of the engine's build. a and b are FP32 values, so their product is
    exact in float64; 1 - product is then rounded to float64 and to FP32, which equals one rounding except at
    double-rounding ties (about 2^-29 of the values)."""
    a64 = torch.tensor(np.float32(a), dtype=F64)
    return (1.0 - a64 * b.to(F64)).to(F32)


def read_factors(read_logit: torch.Tensor) -> torch.Tensor:
    """f [S] FP32."""
    return _sigmoid(read_logit.to(F32))


def write_factors(write_logit: torch.Tensor, retention_logit: torch.Tensor, max_forget: float = MAX_FORGET):
    """(wr, ret) [S] FP32."""
    wr = 2.0 * _sigmoid(write_logit.to(F32))  # times two: exact
    ret = _one_minus_product(max_forget, _sigmoid(-retention_logit.to(F32)))
    return wr, ret


def _streams_view(x: torch.Tensor, streams: int) -> torch.Tensor:
    """[..., S*D] -> [..., S, D] FP32."""
    *lead, width = x.shape
    assert width % streams == 0
    return x.to(F32).reshape(*lead, streams, width // streams)


def wide_read_ref(x: torch.Tensor, read_logit: torch.Tensor, streams: int = 3) -> torch.Tensor:
    xs = _streams_view(x, streams)
    f = read_factors(read_logit)
    acc = xs[..., 0, :] * f[0]
    for s in range(1, streams):
        acc = acc + xs[..., s, :] * f[s]
    return acc.to(BF16)


def wide_read_backward_ref(dy: torch.Tensor, read_logit: torch.Tensor, streams: int = 3) -> torch.Tensor:
    f = read_factors(read_logit)
    g = dy.to(F32)
    dx = torch.stack([g * f[s] for s in range(streams)], dim=-2)  # [..., S, D]
    return dx.to(BF16).reshape(*dy.shape[:-1], streams * dy.shape[-1])


def wide_write_ref(
    x: torch.Tensor,
    u: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    streams: int = 3,
    max_forget: float = MAX_FORGET,
) -> torch.Tensor:
    xs = _streams_view(x, streams)
    uf = u.to(F32)
    wr, ret = write_factors(write_logit, retention_logit, max_forget)
    out = torch.stack([xs[..., s, :] * ret[s] + uf * wr[s] for s in range(streams)], dim=-2)
    return out.to(BF16).reshape(x.shape)


def wide_write_backward_ref(
    dout: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    streams: int = 3,
    max_forget: float = MAX_FORGET,
):
    """(dx, du)."""
    gs = _streams_view(dout, streams)
    wr, ret = write_factors(write_logit, retention_logit, max_forget)
    dx = torch.stack([gs[..., s, :] * ret[s] for s in range(streams)], dim=-2).to(BF16).reshape(dout.shape)
    acc = gs[..., 0, :] * wr[0]
    for s in range(1, streams):
        acc = acc + gs[..., s, :] * wr[s]
    return dx, acc.to(BF16)


def clamped_relu2_ref(x: torch.Tensor, clamp: float = CLAMP) -> torch.Tensor:
    c = torch.tensor(clamp, dtype=F32)
    t = (c * torch.tanh(x.to(F32) / c)).to(BF16).to(F32)
    r = torch.clamp_min(t, 0.0)
    return (r * r).to(BF16)


def clamped_relu2_backward_ref(dy: torch.Tensor, x: torch.Tensor, clamp: float = CLAMP) -> torch.Tensor:
    c = torch.tensor(clamp, dtype=F32)
    th = torch.tanh(x.to(F32) / c)
    r = torch.clamp_min(c * th, 0.0)
    slope = 1.0 - th * th
    return (((dy.to(F32) * 2.0) * r) * slope).to(BF16)


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------


def _inputs(rows: int, D: int, streams: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, streams * D, generator=g).to(BF16)
    u = torch.randn(rows, D, generator=g).to(BF16)
    read = (torch.randn(streams, generator=g) * 2).to(BF16)
    write = (torch.randn(streams, generator=g) * 2).to(BF16)
    retention = (torch.randn(streams, generator=g) * 2).to(BF16)
    return x, u, read, write, retention


# ---------------------------------------------------------------------------------------------------------------------
# CPU: references against float64 autograd
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("streams", [1, 3, 4])
def test_wide_read_reference_matches_float64(streams):
    x, _, read, _, _ = _inputs(rows=12, D=40, streams=streams, seed=1)
    dy = torch.randn(12, 40, generator=torch.Generator().manual_seed(2)).to(BF16)
    x64 = x.to(F64).requires_grad_(True)
    f64 = torch.sigmoid(read.to(F64))
    y64 = (x64.reshape(12, streams, 40) * f64[:, None]).sum(1)
    (y64 * dy.to(F64)).sum().backward()

    y = wide_read_ref(x, read, streams)
    torch.testing.assert_close(y.to(F64), y64.detach(), rtol=2**-8, atol=1e-5)
    dx = wide_read_backward_ref(dy, read, streams)
    torch.testing.assert_close(dx.to(F64), x64.grad, rtol=2**-8, atol=1e-6)


@pytest.mark.parametrize("streams", [1, 3, 4])
def test_wide_write_reference_matches_float64(streams):
    x, u, _, write, retention = _inputs(rows=12, D=40, streams=streams, seed=3)
    dout = torch.randn(12, streams * 40, generator=torch.Generator().manual_seed(4)).to(BF16)
    x64 = x.to(F64).requires_grad_(True)
    u64 = u.to(F64).requires_grad_(True)
    wr64 = 2.0 * torch.sigmoid(write.to(F64))
    ret64 = 1.0 - float(np.float32(MAX_FORGET)) * torch.sigmoid(-retention.to(F64))
    out64 = x64.reshape(12, streams, 40) * ret64[:, None] + u64[:, None, :] * wr64[:, None]
    (out64.reshape(12, -1) * dout.to(F64)).sum().backward()

    out = wide_write_ref(x, u, write, retention, streams)
    torch.testing.assert_close(out.to(F64), out64.detach().reshape(12, -1), rtol=2**-8, atol=1e-5)
    dx, du = wide_write_backward_ref(dout, write, retention, streams)
    torch.testing.assert_close(dx.to(F64), x64.grad, rtol=2**-8, atol=1e-6)
    torch.testing.assert_close(du.to(F64), u64.grad, rtol=2**-8, atol=1e-5)


def test_clamped_relu2_reference_matches_float64():
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(4096, generator=g) * 12).to(BF16)
    dy = torch.randn(4096, generator=g).to(BF16)
    x64 = x.to(F64).requires_grad_(True)
    y64 = torch.relu(CLAMP * torch.tanh(x64 / CLAMP)) ** 2
    (y64 * dy.to(F64)).sum().backward()

    y = clamped_relu2_ref(x)
    # Two BF16 roundings (the clamped value, then the square): relative error just over 2^-7 at worst.
    torch.testing.assert_close(y.to(F64), y64.detach(), rtol=2**-6, atol=1e-6)
    dx = clamped_relu2_backward_ref(dy, x)
    torch.testing.assert_close(dx.to(F64), x64.grad, rtol=2**-8, atol=1e-6)


def test_clamped_relu2_saturates_at_clamp_squared_and_zero_below():
    x = torch.tensor([-1000.0, -3.0, -0.0, 0.0, 160.0, 1000.0], dtype=BF16)
    y = clamped_relu2_ref(x).to(F32)
    assert y.tolist() == [0.0, 0.0, 0.0, 0.0, CLAMP * CLAMP, CLAMP * CLAMP]
    dx = clamped_relu2_backward_ref(torch.ones_like(x), x).to(F32)
    assert dx[:4].tolist() == [0.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------------------------------------------------
# CPU: rounding points against scalar float32 loops
# ---------------------------------------------------------------------------------------------------------------------


def _bf16_round(v: np.float32) -> np.float32:
    """Round a finite FP32 value to BF16 (nearest even), by bits: independent of torch's conversion."""
    b = int(np.array([v], dtype=np.float32).view(np.uint32)[0])
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return np.array([b], dtype=np.uint32).view(np.float32)[0]


def _f32(t: torch.Tensor) -> np.ndarray:
    return t.to(F32).numpy()


def test_wide_ops_round_where_the_engine_rounds():
    streams, D, rows = 3, 7, 5
    x, u, read, write, retention = _inputs(rows=rows, D=D, streams=streams, seed=7)
    dout = torch.randn(rows, streams * D, generator=torch.Generator().manual_seed(8)).to(BF16)
    f = _f32(read_factors(read))
    wr, ret = (_f32(t) for t in write_factors(write, retention))
    xn, un, gn = _f32(x), _f32(u), _f32(dout)

    y = np.empty((rows, D), np.float32)
    out = np.empty((rows, streams * D), np.float32)
    dx = np.empty((rows, streams * D), np.float32)
    du = np.empty((rows, D), np.float32)
    for t in range(rows):
        for d in range(D):
            acc = np.float32(xn[t, d] * f[0])
            for s in range(1, streams):
                acc = np.float32(acc + np.float32(xn[t, s * D + d] * f[s]))
            y[t, d] = _bf16_round(acc)
            gacc = np.float32(0.0)
            for s in range(streams):
                i = s * D + d
                out[t, i] = _bf16_round(np.float32(np.float32(xn[t, i] * ret[s]) + np.float32(un[t, d] * wr[s])))
                p = np.float32(gn[t, i] * wr[s])
                gacc = p if s == 0 else np.float32(gacc + p)
                dx[t, i] = _bf16_round(np.float32(gn[t, i] * ret[s]))
            du[t, d] = _bf16_round(gacc)

    assert np.array_equal(_f32(wide_read_ref(x, read, streams)), y)
    assert np.array_equal(_f32(wide_write_ref(x, u, write, retention, streams)), out)
    rdx, rdu = wide_write_backward_ref(dout, write, retention, streams)
    assert np.array_equal(_f32(rdx), dx)
    assert np.array_equal(_f32(rdu), du)


def test_graph_builder_emits_the_ops():
    from surogate.dsl.graph_builder import GraphBuilder

    g = GraphBuilder()
    y = g.nemochonk_wide_read("x", "read_logit", streams=3, out_name="y")
    w = g.nemochonk_wide_write("x", "u", "write_logit", "retention_logit", max_forget=0.1, out_name="x2")
    a = g.nemochonk_clamped_relu2("h", clamp=16.0)
    read, write, act = g.nodes
    assert (read.op, read.inputs, read.outputs, read.attrs) == (
        "nemochonk_wide_read", ["x", "read_logit"], ["y"], {"streams": 3})
    assert (write.op, write.inputs, write.outputs) == (
        "nemochonk_wide_write", ["x", "u", "write_logit", "retention_logit"], ["x2"])
    assert write.attrs == {"streams": 3, "max_forget": 0.1}
    assert act.op == "nemochonk_clamped_relu2" and act.attrs == {"clamp": 16.0} and act.outputs == [a.name]
    assert y.name == "y" and w.name == "x2"
    with pytest.raises(ValueError):
        g.nemochonk_wide_read("x", "read_logit", streams=5)
    with pytest.raises(ValueError):
        g.nemochonk_clamped_relu2("h", clamp=0.0)


# ---------------------------------------------------------------------------------------------------------------------
# GPU: the trainer kernels against the references
# ---------------------------------------------------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ext():
    try:
        from surogate import _surogate
    except ImportError:
        pytest.skip("the surogate extension is not built")
    if not hasattr(_surogate, "_nemochonk_wide_read"):
        pytest.skip("the extension has no NemoChonk op entry points")
    return _surogate


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def _assert_close_bf16(actual: torch.Tensor, expected: torch.Tensor, scale: torch.Tensor, units: float,
                       max_fraction: float = 0.01):
    """|actual - expected| <= units BF16 units of expected + 2e-5 * scale, element by element; at most max_fraction
    of the values differ at all."""
    a, e = actual.cpu().to(F64), expected.cpu().to(F64)
    bound = units * 2.0**-7 * e.abs() + 2e-5 * scale.cpu().to(F64)
    bad = (a - e).abs() > bound
    assert not bad.any(), f"{int(bad.sum())} values beyond {units} BF16 units; worst {float((a - e).abs().max())}"
    differ = float((a != e).double().mean())
    assert differ <= max_fraction, f"{differ:.4%} of the values differ"


def _exact_logits(streams: int):
    """Logits whose factors are exact on any device: sigmoid(0) = 1/2, sigmoid(100) = 1 (exp(-100) vanishes against
    1), sigmoid(-100) = 0 (exp(100) overflows); the products with max_forget are exact, so ret is rounded once either
    way. 100 is a BF16 value."""
    read = torch.tensor([0.0, 100.0, 0.0, 100.0][:streams], dtype=BF16)
    write = torch.tensor([100.0, 0.0, 100.0, 0.0][:streams], dtype=BF16)
    retention = torch.tensor([0.0, 100.0, -100.0, 0.0][:streams], dtype=BF16)
    return read, write, retention


@pytest.mark.gpu
@requires_cuda
@pytest.mark.parametrize("streams,D", [(3, 3072), (3, 200), (2, 64), (4, 96)])
@pytest.mark.parametrize("exact", [True, False])
def test_wide_kernels_match_the_references(streams, D, exact):
    ext = _ext()
    rows = 2 * 37
    x, u, read, write, retention = _inputs(rows=rows, D=D, streams=streams, seed=streams * 1000 + D)
    if exact:
        read, write, retention = _exact_logits(streams)
    g = torch.Generator().manual_seed(D + 11)
    dy = torch.randn(rows, D, generator=g).to(BF16)
    dout = torch.randn(rows, streams * D, generator=g).to(BF16)
    dev = {n: t.cuda().contiguous() for n, t in dict(x=x, u=u, read=read, write=write, retention=retention, dy=dy,
                                                         dout=dout).items()}

    y = torch.empty(rows, D, dtype=BF16, device="cuda")
    ext._nemochonk_wide_read(y.data_ptr(), dev["x"].data_ptr(), dev["read"].data_ptr(), rows, D, streams, _stream())
    dxr = torch.empty(rows, streams * D, dtype=BF16, device="cuda")
    ext._nemochonk_wide_read_backward(dxr.data_ptr(), dev["dy"].data_ptr(), dev["read"].data_ptr(), rows, D, streams,
                                      _stream())
    out = torch.empty(rows, streams * D, dtype=BF16, device="cuda")
    ext._nemochonk_wide_write(out.data_ptr(), dev["x"].data_ptr(), dev["u"].data_ptr(), dev["write"].data_ptr(),
                              dev["retention"].data_ptr(), MAX_FORGET, rows, D, streams, _stream())
    dxw = torch.empty(rows, streams * D, dtype=BF16, device="cuda")
    du = torch.empty(rows, D, dtype=BF16, device="cuda")
    ext._nemochonk_wide_write_backward(dxw.data_ptr(), du.data_ptr(), dev["dout"].data_ptr(), dev["write"].data_ptr(),
                                       dev["retention"].data_ptr(), MAX_FORGET, rows, D, streams, _stream())
    # Only d_u wanted (d_x null): the same d_u.
    du_only = torch.empty(rows, D, dtype=BF16, device="cuda")
    ext._nemochonk_wide_write_backward(0, du_only.data_ptr(), dev["dout"].data_ptr(), dev["write"].data_ptr(),
                                       dev["retention"].data_ptr(), MAX_FORGET, rows, D, streams, _stream())
    torch.cuda.synchronize()

    ry = wide_read_ref(x, read, streams)
    rdxr = wide_read_backward_ref(dy, read, streams)
    rout = wide_write_ref(x, u, write, retention, streams)
    rdxw, rdu = wide_write_backward_ref(dout, write, retention, streams)
    assert torch.equal(du_only, du)
    if exact:
        for got, ref in [(y, ry), (dxr, rdxr), (out, rout), (dxw, rdxw), (du, rdu)]:
            assert torch.equal(got.cpu(), ref), "the kernel's arithmetic differs from the reference"
    else:
        # The factors go through CUDA's expf and the CPU's exp: a last-bit difference of a factor flips a BF16
        # rounding now and then. The absolute part covers the FP32 sums' cancellation.
        _assert_close_bf16(y, ry, _streams_view(x, streams).abs().sum(-2), units=1)
        _assert_close_bf16(dxr, rdxr, dy.to(F32).abs().repeat(1, streams), units=1)
        _assert_close_bf16(out, rout, x.to(F32).abs() + 2 * u.to(F32).abs().repeat(1, streams), units=1)
        _assert_close_bf16(dxw, rdxw, dout.to(F32).abs(), units=1)
        _assert_close_bf16(du, rdu, 2 * _streams_view(dout, streams).abs().sum(-2), units=1)


@pytest.mark.gpu
@requires_cuda
def test_wide_write_in_place():
    ext = _ext()
    streams, D, rows = 3, 3072, 9
    x, u, _, write, retention = _inputs(rows=rows, D=D, streams=streams, seed=21)
    xd, ud, wd, rd = (t.cuda().contiguous() for t in (x, u, write, retention))
    out = torch.empty_like(xd)
    ext._nemochonk_wide_write(out.data_ptr(), xd.data_ptr(), ud.data_ptr(), wd.data_ptr(), rd.data_ptr(), MAX_FORGET,
                              rows, D, streams, _stream())
    ext._nemochonk_wide_write(xd.data_ptr(), xd.data_ptr(), ud.data_ptr(), wd.data_ptr(), rd.data_ptr(), MAX_FORGET,
                              rows, D, streams, _stream())
    torch.cuda.synchronize()
    assert torch.equal(xd, out)


@pytest.mark.gpu
@requires_cuda
@pytest.mark.parametrize("n", [1, 255, 257, 3072 * 37 + 5])
def test_clamped_relu2_kernels_match_the_references(n):
    ext = _ext()
    g = torch.Generator().manual_seed(n)
    x = (torch.randn(n, generator=g) * 24).to(BF16)
    dy = torch.randn(n, generator=g).to(BF16)
    xd, dyd = x.cuda(), dy.cuda()
    y = torch.empty_like(xd)
    dx = torch.empty_like(xd)
    ext._nemochonk_clamped_relu2(y.data_ptr(), xd.data_ptr(), n, CLAMP, _stream())
    ext._nemochonk_clamped_relu2_backward(dx.data_ptr(), xd.data_ptr(), dyd.data_ptr(), n, CLAMP, _stream())
    torch.cuda.synchronize()

    ry = clamped_relu2_ref(x)
    rdx = clamped_relu2_backward_ref(dy, x)
    # Exact where tanh does not matter: x <= 0 (zero) and saturated x (x / clamp > 9.5: tanh is 1 in FP32).
    xf = x.to(F32)
    exact = (xf <= 0) | (xf / CLAMP > 9.5)
    assert torch.equal(y.cpu()[exact], ry[exact])
    assert torch.equal(dx.cpu()[xf <= 0], rdx[xf <= 0])
    # Elsewhere a last-bit difference of tanhf may flip the clamped value's BF16 rounding: two BF16 units on the square.
    _assert_close_bf16(y, ry, torch.zeros(n), units=2)
    # 1 - tanh^2 cancels near saturation: a few FP32 units of tanh (~6e-8 each) times 2 * clamp * |dy| there; more
    # values differ in the last BF16 bit than in the forward.
    _assert_close_bf16(dx, rdx, dy.to(F32).abs() * 2.0, units=1, max_fraction=0.05)
