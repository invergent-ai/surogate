"""NemoChonk-Nano DSA sparse attention in training (csrc runtime/ops/nemochonk_dsa.cpp, kernels/nemochonk_dsa.cu; the
attention: runtime/ops/qwen4_qsa.cpp and surogate/kernels/triton/qwen4_qsa.py at a block of 1 position).

* the indexer's inputs: the query LayerNorm, the head weights and the e4m3 keys (codes and power-of-two scales)
  against a float64 reference;
* the selection: the 2,048 highest scores with ties to the lower position, everything below 2,048 positions -- exact
  on integer-valued inputs (many ties at the cut), and on random inputs equal to a reference that recomputes the
  scores from the same quantized values except for near-ties;
* the selection of a long window, computed in row tiles of the score scratch, equals the selection of its rows
  computed a few at a time;
* sparse MQA forward / backward (16 query heads, one KV head of 256) against dense attention under the same position
  mask, over several windows of one row (K / V cache, FP32 dK / dV accumulators) and over one window read from its
  own QKV; the backward is bitwise reproducible;
* the exact key set: zero queries weigh every visible key alike, so lse = log(number of keys) and out / dV are plain
  means and sums -- one dropped, extra or swapped position moves them far past rounding.
"""

import functools
import math

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

H, HKV, D = 16, 1, 256  # NemoChonk-Nano MQA
IH, ID, TOPK, BLOCK = 4, 128, 2048, 1  # its DSA indexer
WIDTH = TOPK + 1
CELL = 256  # bytes of one position's key: 128 e4m3 codes, the FP32 scale at byte 128
EPS = 1e-6
WSCALE = torch.tensor(0.08838834764831845, dtype=torch.float32) * 0.5  # 128^-0.5 * 4^-0.5 as the kernel's FP32 literal


def ext():
    from surogate import _surogate

    return _surogate


def stream():
    return torch.cuda.current_stream().cuda_stream


@functools.lru_cache
def kernels():
    from surogate.kernels.jit_compile import _compile_qwen4_qsa

    k = ext()._QsaKernels()
    k.load(_compile_qwen4_qsa(dict(num_query_heads=H, num_kv_heads=HKV, head_size=D), block=BLOCK))
    return k


# ---- the indexer ----------------------------------------------------------------------------------------------------


def ue8m0(amax: torch.Tensor) -> torch.Tensor:
    """amax / 448 (FP32) rounded up to a power of two, as indexer.py / the engine."""
    s = (amax.float() / 448.0).contiguous()
    bits = s.view(torch.int32)
    return ((bits + 0x007FFFFF) & 0x7F800000).view(torch.float32)


def e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.float().to(torch.float8_e4m3fn).float()


def decode_cells(plane: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes as float [n, 128], scales [n]) of the first n cells of a key plane (uint8 [>= n * 256])."""
    cells = plane[: n * CELL].view(n, CELL)
    codes = cells[:, :ID].contiguous().view(torch.float8_e4m3fn).float()
    scales = cells[:, ID:ID + 4].contiguous().view(torch.float32).squeeze(1)
    return codes, scales


def quantized_queries(q: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """q [rows, 4, 128] BF16, w [rows, 4] BF16 -> e4m3 values [rows, 4, 128] and the folded FP32 head weights."""
    qf = q.float()
    scale = ue8m0(qf.abs().amax(-1))
    inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    q8 = e4m3(qf * inv[..., None])
    wq = (w.float() * scale) * WSCALE
    return q8, wq


def reference_scores(q8, wq, codes, scales) -> torch.Tensor:
    """[rows, keys] FP32 scores as the kernel forms them: exact per-head dots, relu x folded weight, heads added
    (h0 + h1) + (h2 + h3), times the key scale."""
    acc = torch.einsum("rhd,kd->rhk", q8.double(), codes.double()).float()  # exact: e4m3 products, short sums
    v = acc.clamp_min(0) * wq[..., None]
    return ((v[:, 0] + v[:, 1]) + (v[:, 2] + v[:, 3])) * scales[None, :]


def reference_selection(scores: torch.Tensor, p0: int) -> torch.Tensor:
    rows = scores.shape[0]
    out = torch.full((rows, WIDTH), -1, dtype=torch.int32)
    for r in range(rows):
        n = p0 + r + 1
        if n <= TOPK:
            chosen = torch.arange(n)
        else:
            order = torch.argsort(-scores[r, :n].double(), stable=True)[:TOPK]  # equal scores: lower position first
            chosen = order.sort().values
        out[r, : len(chosen)] = chosen.int()
    return out


def run_select(q, w, plane, rows, p0, kv_len):
    lists = torch.empty((rows, WIDTH), dtype=torch.int32, device="cuda")
    ext()._nemochonk_dsa_select(lists.data_ptr(), WIDTH, q.data_ptr(), w.data_ptr(), plane.data_ptr(), rows, p0,
                                kv_len, stream())
    torch.cuda.synchronize()
    return lists.cpu()


def test_query_input_and_head_weights():
    g = torch.Generator().manual_seed(3)
    T, C = 64, 3072
    x = (torch.randn((T, C), generator=g) * 2).to(torch.bfloat16)
    w = (1 + 0.1 * torch.randn(C, generator=g)).to(torch.bfloat16)
    b = (0.1 * torch.randn(C, generator=g)).to(torch.bfloat16)
    W = (0.05 * torch.randn((IH, C), generator=g)).to(torch.bfloat16)
    xd, wd, bd, Wd = (t.cuda().contiguous() for t in (x, w, b, W))
    out = torch.empty((T, C), dtype=torch.bfloat16, device="cuda")
    hw = torch.empty((T, IH), dtype=torch.bfloat16, device="cuda")
    ext()._nemochonk_dsa_layernorm(out.data_ptr(), xd.data_ptr(), wd.data_ptr(), bd.data_ptr(), C, T, EPS, stream())
    ext()._nemochonk_dsa_head_weights(hw.data_ptr(), xd.data_ptr(), Wd.data_ptr(), C, T, stream())
    torch.cuda.synchronize()
    xx = x.double()
    ref = (xx - xx.mean(-1, keepdim=True)) / torch.sqrt(xx.var(-1, unbiased=False, keepdim=True) + EPS)
    ref = ref * w.double() + b.double()
    ulp = torch.exp2(torch.floor(torch.log2(ref.abs().clamp_min(1e-30))) - 7)
    assert ((out.cpu().double() - ref).abs() <= ulp + 1e-6).all()
    href = xx @ W.double().t()
    hulp = torch.exp2(torch.floor(torch.log2(href.abs().clamp_min(1e-30))) - 7)
    assert ((hw.cpu().double() - href).abs() <= hulp + 1e-4).all()


def test_keys_are_layernormed_e4m3_under_power_of_two_scales():
    g = torch.Generator().manual_seed(5)
    T = 512
    raw = (torch.randn((T, ID), generator=g) * 3).to(torch.bfloat16)
    norm = (1 + 0.2 * torch.randn(ID, generator=g)).to(torch.bfloat16)
    bias = (0.1 * torch.randn(ID, generator=g)).to(torch.bfloat16)
    plane = torch.zeros(T * CELL, dtype=torch.uint8, device="cuda")
    rd, nd, bd = raw.cuda().contiguous(), norm.cuda().contiguous(), bias.cuda().contiguous()
    ext()._nemochonk_dsa_append_keys(plane.data_ptr(), rd.data_ptr(), nd.data_ptr(), bd.data_ptr(), EPS, T, stream())
    torch.cuda.synchronize()
    codes, scales = decode_cells(plane.cpu(), T)
    x = raw.double()
    y = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + EPS)
    y = (y * norm.double() + bias.double()).float().to(torch.bfloat16).float()  # the BF16 key before quantization
    s_ref = ue8m0(y.abs().amax(-1))
    same = scales == s_ref
    assert same.float().mean().item() > 0.99, "scales: amax / 448 rounded up to a power of two"
    assert torch.equal(torch.log2(scales), torch.log2(scales).round()), "the scales are powers of two"
    dq = codes * scales[:, None]
    # e4m3 keeps 3 mantissa bits: within half a step (1/16 relative) or the subnormal step, plus a BF16 unit
    tol = torch.maximum(y.abs() / 16, scales[:, None] * 2.0 ** -10) + y.abs() * 2.0 ** -8 + 1e-7
    assert ((dq - y).abs() <= tol).all()
    # where the scale agrees, the codes are the reference's but for rare BF16 ties of the key (FP32 statistics)
    differ = (codes[same] != e4m3(y[same] / s_ref[same, None])).float().mean().item()
    assert differ < 1e-3, differ


def _cells(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """A key plane (uint8, on the GPU) from e4m3 values [n, 128] and FP32 scales [n]."""
    n = codes.shape[0]
    cells = torch.zeros((n, CELL), dtype=torch.uint8)
    cells[:, :ID] = codes.to(torch.float8_e4m3fn).view(torch.uint8)
    cells[:, ID:ID + 4] = scales.float().reshape(n, 1).view(torch.uint8)
    return cells.flatten().cuda()


@pytest.mark.parametrize("p0, rows", [(1984, 128), (2047, 16), (4096, 96)])
def test_selection_matches_the_served_rule(p0, rows):
    """Integer-valued keys and one integer-valued query head (the others zero, so their scale and weight are 0): each
    score is one rounded product of an exact integer dot, monotone in the dot -- exact, with many ties at the cut."""
    g = torch.Generator().manual_seed(p0 + rows)
    kv_len = p0 + rows
    q = torch.zeros((rows, IH, ID))
    q[:, 0] = torch.randint(-1, 2, (rows, ID), generator=g).float()
    q[:, 0][torch.rand((rows, ID), generator=g) < 0.9] = 0
    q[:, 0, 0] = 1  # the head's amax is 1
    keys = torch.randint(-1, 2, (kv_len, ID), generator=g).float()
    keys[torch.rand(keys.shape, generator=g) < 0.9] = 0
    w = torch.ones((rows, IH))
    q_dev, w_dev = q.to(torch.bfloat16).cuda().contiguous(), w.to(torch.bfloat16).cuda().contiguous()
    plane = _cells(keys, torch.ones(kv_len))
    got = run_select(q_dev, w_dev, plane, rows, p0, kv_len)
    q8, wq = quantized_queries(q.to(torch.bfloat16), w.to(torch.bfloat16))
    scores = reference_scores(q8, wq, keys, torch.ones(kv_len))
    assert torch.equal(got, reference_selection(scores, p0))


def test_selection_on_random_inputs_differs_only_at_near_ties():
    g = torch.Generator().manual_seed(23)
    rows, p0 = 96, 6000
    kv_len = p0 + rows
    raw = (torch.randn((kv_len, ID), generator=g) * 2).to(torch.bfloat16)
    norm = (1 + 0.2 * torch.randn(ID, generator=g)).to(torch.bfloat16)
    bias = (0.1 * torch.randn(ID, generator=g)).to(torch.bfloat16)
    plane = torch.zeros(kv_len * CELL, dtype=torch.uint8, device="cuda")
    rd, nd, bd = raw.cuda().contiguous(), norm.cuda().contiguous(), bias.cuda().contiguous()
    ext()._nemochonk_dsa_append_keys(plane.data_ptr(), rd.data_ptr(), nd.data_ptr(), bd.data_ptr(), EPS, kv_len,
                                     stream())
    q = torch.randn((rows, IH, ID), generator=g).to(torch.bfloat16)
    w = torch.randn((rows, IH), generator=g).to(torch.bfloat16)
    got = run_select(q.cuda().contiguous(), w.cuda().contiguous(), plane, rows, p0, kv_len)
    codes, scales = decode_cells(plane.cpu(), kv_len)
    q8, wq = quantized_queries(q, w)
    scores = reference_scores(q8, wq, codes, scales)
    want = reference_selection(scores, p0)
    for r in range(rows):
        a, b = set(got[r, :TOPK].tolist()), set(want[r, :TOPK].tolist())
        assert got[r, TOPK].item() == -1 and torch.equal(got[r, :TOPK], got[r, :TOPK].sort().values)
        n = p0 + r + 1
        cut = torch.sort(scores[r, :n].double(), descending=True).values[TOPK - 1].item()
        for s in a ^ b:
            assert abs(scores[r, s].item() - cut) <= 1e-5 * abs(cut) + 1e-12, (r, s, scores[r, s].item(), cut)


def test_selection_in_row_tiles_equals_rows_a_few_at_a_time():
    """512 rows over 131,072 positions need 256 MiB of scores: the select runs 64 rows at a time (32 MiB)."""
    g = torch.Generator().manual_seed(17)
    kv_len, rows = 131_072, 512
    p0 = kv_len - rows
    codes = e4m3(torch.randn((kv_len, ID), generator=g) * 64)
    plane = _cells(codes, torch.full((kv_len,), 2.0 ** -6))
    q = torch.randn((rows, IH, ID), generator=g).to(torch.bfloat16).cuda().contiguous()
    w = torch.randn((rows, IH), generator=g).to(torch.bfloat16).cuda().contiguous()

    tiled = run_select(q, w, plane, rows, p0, kv_len)
    pieces = torch.cat([run_select(q[i:], w[i:], plane, 32, p0 + i, kv_len) for i in range(0, rows, 32)])
    assert torch.equal(tiled, pieces)
    assert (tiled[:, :TOPK] >= 0).all() and (tiled[:, TOPK] == -1).all()


# ---- the sparse attention -------------------------------------------------------------------------------------------


def random_selection(p0: int, T: int, g: torch.Generator) -> torch.Tensor:
    out = torch.full((T, WIDTH), -1, dtype=torch.int32)
    for r in range(T):
        n = p0 + r + 1
        if n <= TOPK:
            chosen = torch.arange(n)
        else:
            # Runs of recent positions, as an indexer picks, plus scattered ones.
            weights = torch.rand(n, generator=g) + (torch.arange(n) > n - 256).float()
            chosen = torch.topk(weights, TOPK).indices.sort().values
        out[r, : len(chosen)] = chosen.int()
    return out


def visible_keys(selection, p0, T, kv_len) -> torch.Tensor:
    allowed = torch.zeros((T, kv_len), dtype=torch.bool)
    for r in range(T):
        keys = selection[r][selection[r] >= 0].long()
        allowed[r, keys[keys <= p0 + r]] = True
    return allowed


def dense_reference(q, k, v, selection, p0, scale):
    T, kv_len = q.shape[0], k.shape[0]
    allowed = visible_keys(selection, p0, T, kv_len).to(q.device)
    kk = k.repeat_interleave(H // HKV, dim=1)
    vv = v.repeat_interleave(H // HKV, dim=1)
    s = torch.einsum("thd,khd->htk", q, kk) * scale
    s = s.masked_fill(~allowed[None], float("-inf"))
    lse = torch.logsumexp(s, -1)
    out = torch.einsum("htk,khd->thd", torch.softmax(s, -1), vv)
    return out, lse


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def test_sparse_attention_over_windows_of_one_row():
    g = torch.Generator().manual_seed(11)
    T, windows = 512, 6  # positions 0 .. 3,071: the first 2,048 select everything
    L = T * windows
    scale = 1.0 / math.sqrt(D)
    q = torch.randn((L, H, D), generator=g).to(torch.bfloat16)
    k = torch.randn((L, HKV, D), generator=g).to(torch.bfloat16)
    v = torch.randn((L, HKV, D), generator=g).to(torch.bfloat16)
    d_out = (torch.randn((L, H, D), generator=g) * 0.1).to(torch.bfloat16)
    selection = torch.cat([random_selection(w * T, T, g) for w in range(windows)])

    k_cache, v_cache = k.cuda().contiguous(), v.cuda().contiguous()
    qkv = [torch.cat([q[w * T:(w + 1) * T], k[w * T:(w + 1) * T], v[w * T:(w + 1) * T]], 1).cuda().contiguous()
           for w in range(windows)]
    sel = [selection[w * T:(w + 1) * T].cuda().contiguous() for w in range(windows)]
    outs = [torch.empty((T, H, D), dtype=torch.bfloat16, device="cuda") for _ in range(windows)]
    lses = [torch.empty((H, T), dtype=torch.float32, device="cuda") for _ in range(windows)]
    kern = kernels()
    for w in range(windows):
        kern.forward(qkv[w].data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), HKV * D, sel[w].data_ptr(), T, w * T,
                     (w + 1) * T, H, HKV, D, TOPK, BLOCK, scale, outs[w].data_ptr(), lses[w].data_ptr(), stream())

    def backward():
        dk = torch.zeros((L, HKV, D), dtype=torch.float32, device="cuda")
        dv = torch.zeros((L, HKV, D), dtype=torch.float32, device="cuda")
        dqkv = [torch.empty_like(t) for t in qkv]
        dos = [d_out[w * T:(w + 1) * T].cuda().contiguous() for w in range(windows)]
        for w in reversed(range(windows)):
            kern.backward(qkv[w].data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), HKV * D, sel[w].data_ptr(), T,
                          w * T, (w + 1) * T, H, HKV, D, TOPK, BLOCK, scale, outs[w].data_ptr(), dos[w].data_ptr(),
                          lses[w].data_ptr(), dqkv[w].data_ptr(), dk.data_ptr(), dv.data_ptr(), stream())
        torch.cuda.synchronize()
        return torch.cat(dqkv)

    dqkv = backward()
    assert torch.equal(dqkv, backward()), "the backward must be bitwise reproducible"

    qr, kr, vr = (t.double().cuda().requires_grad_() for t in (q, k, v))
    out_ref, lse_ref = dense_reference(qr, kr, vr, selection, 0, scale)
    (out_ref * d_out.double().cuda()).sum().backward()
    out = torch.cat(outs)
    lse = torch.cat(lses, 1)
    assert _rel(out, out_ref) < 1e-2
    assert (lse - lse_ref).abs().max().item() < 2e-3
    assert _rel(dqkv[:, :H], qr.grad) < 2e-2
    assert _rel(dqkv[:, H:H + HKV], kr.grad) < 2e-2
    assert _rel(dqkv[:, H + HKV:], vr.grad) < 2e-2


def _one_window(qkv, selection, d_out, T, scale):
    qkv_d, sel_d, do_d = qkv.cuda().contiguous(), selection.cuda().contiguous(), d_out.cuda().contiguous()
    out = torch.empty((T, H, D), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((H, T), dtype=torch.float32, device="cuda")
    row = (H + 2 * HKV) * D
    k_ptr = qkv_d.data_ptr() + H * D * 2
    v_ptr = qkv_d.data_ptr() + (H + HKV) * D * 2
    kern = kernels()
    kern.forward(qkv_d.data_ptr(), k_ptr, v_ptr, row, sel_d.data_ptr(), T, 0, T, H, HKV, D, TOPK, BLOCK, scale,
                 out.data_ptr(), lse.data_ptr(), stream())
    dk = torch.zeros((T, HKV, D), dtype=torch.float32, device="cuda")
    dv = torch.zeros((T, HKV, D), dtype=torch.float32, device="cuda")
    dqkv = torch.empty_like(qkv_d)
    kern.backward(qkv_d.data_ptr(), k_ptr, v_ptr, row, sel_d.data_ptr(), T, 0, T, H, HKV, D, TOPK, BLOCK, scale,
                  out.data_ptr(), do_d.data_ptr(), lse.data_ptr(), dqkv.data_ptr(), dk.data_ptr(), dv.data_ptr(),
                  stream())
    torch.cuda.synchronize()
    return out, lse, dqkv


def test_sparse_attention_reads_one_window_from_qkv():
    g = torch.Generator().manual_seed(13)
    T = 2600
    scale = 1.0 / math.sqrt(D)
    qkv = torch.randn((T, H + 2 * HKV, D), generator=g).to(torch.bfloat16)
    d_out = (torch.randn((T, H, D), generator=g) * 0.1).to(torch.bfloat16)
    selection = random_selection(0, T, g)
    out, lse, dqkv = _one_window(qkv, selection, d_out, T, scale)
    qr, kr, vr = (t.double().cuda().requires_grad_() for t in (qkv[:, :H], qkv[:, H:H + HKV], qkv[:, H + HKV:]))
    out_ref, lse_ref = dense_reference(qr, kr, vr, selection, 0, scale)
    (out_ref * d_out.double().cuda()).sum().backward()
    assert _rel(out, out_ref) < 1e-2
    assert (lse - lse_ref).abs().max().item() < 2e-3
    assert _rel(dqkv[:, :H], qr.grad) < 2e-2
    assert _rel(dqkv[:, H:H + HKV], kr.grad) < 2e-2
    assert _rel(dqkv[:, H + HKV:], vr.grad) < 2e-2


def test_sparse_attention_attends_exactly_the_selected_keys():
    """Zero queries: every key a row sees weighs 1 / n, so lse = log n and out = the mean of the values it sees. With
    dO of row r one-hot at dimension r mod D, an element of dV sums a few positive terms 1 / n_r; one missing or extra
    (row, key) pair moves lse, out or dV far outside rounding."""
    g = torch.Generator().manual_seed(19)
    T = 2600
    scale = 1.0 / math.sqrt(D)
    qkv = torch.randn((T, H + 2 * HKV, D), generator=g).to(torch.bfloat16)
    qkv[:, :H] = 0
    qkv[:, H:H + HKV] = 0
    d_out = torch.zeros((T, H, D), dtype=torch.bfloat16)
    d_out[torch.arange(T), :, torch.arange(T) % D] = 1
    selection = random_selection(0, T, g)
    out, lse, dqkv = _one_window(qkv, selection, d_out, T, scale)
    qr, kr, vr = (t.double().cuda().requires_grad_() for t in (qkv[:, :H], qkv[:, H:H + HKV], qkv[:, H + HKV:]))
    out_ref, lse_ref = dense_reference(qr, kr, vr, selection, 0, scale)
    (out_ref * d_out.double().cuda()).sum().backward()
    assert (lse.double() - lse_ref).abs().max().item() < 2e-5
    assert lse_ref[:, TOPK:].exp().round().min().item() == TOPK  # rows past the budget see exactly 2,048 keys
    assert ((out.double() - out_ref).abs() <= out_ref.abs() / 128 + 2e-5).all()
    dv_out = dqkv[:, H + HKV:].double()
    assert ((dv_out - vr.grad).abs() <= vr.grad / 64 + 1e-7).all()
    assert (vr.grad[TOPK:] > 0).float().mean().item() > 0.25  # late keys are seen by sparse rows
