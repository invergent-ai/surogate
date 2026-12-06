"""Qwen4 QSA sparse attention in training (csrc runtime/ops/qwen4_qsa.cpp, kernels/qwen4_qsa.cu,
surogate/kernels/triton/qwen4_qsa.py).

* the selection: top budget blocks by score with ties to the lower block, the open tail block, the identity while the
  complete blocks fit the budget (exact, on integer-valued inputs whose scores have no rounding);
* the indexer's block keys and queries against a float64 reference (to two BF16 units in the last place);
* the selection of a long window, computed in row tiles of the score scratch, equals the selection of its rows
  computed a few at a time (one tile each);
* sparse attention forward / backward against dense attention under the same block mask, over several windows of
  one row (K / V cache, FP32 dK / dV accumulators emitted window by window) and over one window read from the QKV
  buffer itself; the backward is bitwise reproducible;
* the exact key set: with zero queries every visible key weighs the same, so lse = log(number of keys a row sees)
  and out / dV are plain means and sums -- one dropped, extra or swapped block moves them far past rounding.
"""

import functools
import math

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

H, HKV, D = 16, 2, 256  # Qwen4-35B-A3B full attention
IH, ID, TOPK, BLOCK = 4, 128, 2048, 4  # its indexer
BUDGET = TOPK // BLOCK
WIDTH = BUDGET + 1
ROTARY, THETA, EPS = 64, 1.0e7, 1e-6


def ext():
    from surogate import _surogate

    return _surogate


def stream():
    return torch.cuda.current_stream().cuda_stream


@functools.lru_cache
def kernels():
    from surogate.kernels.jit_compile import _compile_qwen4_qsa

    k = ext()._QsaKernels()
    k.load(_compile_qwen4_qsa(dict(num_query_heads=H, num_kv_heads=HKV, head_size=D)))
    return k


def reference_selection(scores: torch.Tensor, p0: int, rows: int) -> torch.Tensor:
    """scores [rows, blocks] (exact); the served selection of section QSA, padded with -1."""
    out = torch.full((rows, WIDTH), -1, dtype=torch.int32)
    for r in range(rows):
        p = p0 + r
        scored, touched = (p + 1) // BLOCK, (p + BLOCK) // BLOCK
        if scored <= BUDGET:
            chosen = list(range(touched))
        else:
            # Stable sort of the negated scores: equal scores keep block order (lower block first).
            order = torch.argsort(-scores[r, :scored], stable=True)[:BUDGET]
            chosen = sorted(order.tolist()) + list(range(scored, touched))
        out[r, : len(chosen)] = torch.tensor(chosen, dtype=torch.int32)
    return out


@pytest.mark.parametrize("p0, rows", [(1984, 128), (2044, 16), (4096, 64)])
def test_selection_matches_the_served_rule(p0, rows):
    """Integer-valued queries and keys give exact scores (and many ties at the cut)."""
    g = torch.Generator().manual_seed(p0 + rows)
    kv_len = p0 + rows
    blocks = kv_len // BLOCK
    q = torch.randint(-1, 2, (rows, IH, ID), generator=g).float()
    q[torch.rand(q.shape, generator=g) < 0.85] = 0
    keys = torch.randint(-1, 2, (blocks, ID), generator=g).float()
    keys[torch.rand(keys.shape, generator=g) < 0.85] = 0
    scores = torch.einsum("rhd,bd->rhb", q.double(), keys.double()).clamp_min(0).sum(1)
    q_dev = q.to("cuda", torch.bfloat16).contiguous()
    keys_dev = keys.to("cuda", torch.bfloat16).contiguous()
    selected = torch.empty((rows, WIDTH), dtype=torch.int32, device="cuda")
    ext()._qwen4_qsa_select(q_dev.data_ptr(), False, 0, EPS, 0, 1, 0, ROTARY, THETA, 0, 0, keys_dev.data_ptr(),
                            rows, p0, kv_len, IH, TOPK, BLOCK, selected.data_ptr(), stream())
    torch.cuda.synchronize()
    assert torch.equal(selected.cpu(), reference_selection(scores, p0, rows))


def test_selection_in_row_tiles_equals_rows_a_few_at_a_time():
    """512 rows over 131,072 positions need 64 MiB of scores: the select runs in tiles of 128 rows (16 MiB); 64 rows
    at a time fit one tile."""
    g = torch.Generator().manual_seed(17)
    kv_len, rows = 131_072, 512
    p0 = kv_len - rows
    q = torch.randn((rows, IH, ID), generator=g).to("cuda", torch.bfloat16).contiguous()
    keys = torch.randn((kv_len // BLOCK, ID), generator=g).to("cuda", torch.bfloat16).contiguous()

    def select(first: int, count: int) -> torch.Tensor:
        out = torch.empty((count, WIDTH), dtype=torch.int32, device="cuda")
        ext()._qwen4_qsa_select(q[first - p0:].data_ptr(), False, 0, EPS, 0, 1, 0, ROTARY, THETA, 0, 0,
                                keys.data_ptr(), count, first, kv_len, IH, TOPK, BLOCK, out.data_ptr(), stream())
        return out

    tiled = select(p0, rows)
    pieces = torch.cat([select(p0 + i, 64) for i in range(0, rows, 64)])
    torch.cuda.synchronize()
    assert torch.equal(tiled, pieces)
    # Every row past the budget: 512 blocks, then its open block (none when its own block is complete).
    pos = torch.arange(p0, kv_len, device="cuda")
    tail = torch.where((pos + 1) % BLOCK == 0, -1, pos // BLOCK).int()
    assert (tiled[:, :BUDGET] >= 0).all() and torch.equal(tiled[:, BUDGET], tail)


def _bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    return torch.exp2(torch.floor(torch.log2(x.abs().clamp_min(1e-30))) - 7)


def _pair_scale(x: torch.Tensor) -> torch.Tensor:
    """|x| outside the rotated dims; the rotated pair's norm inside (a rotation can cancel a value, not its pair)."""
    half = ROTARY // 2
    scale = x.abs().clone()
    pair = torch.sqrt(x[..., :half] ** 2 + x[..., half:ROTARY] ** 2)
    scale[..., :half] = pair
    scale[..., half:ROTARY] = pair
    return scale


def _rope_reference(x: torch.Tensor, positions: torch.Tensor, float_angles: bool) -> torch.Tensor:
    """Split-half rope of the first ROTARY dims (float64); float_angles: the engine's float powf / product."""
    half = ROTARY // 2
    pairs = torch.arange(half, dtype=torch.float64)
    if float_angles:
        freq = torch.pow(torch.tensor(THETA, dtype=torch.float32), (-2.0 * pairs / ROTARY).float())
        angle = (positions.float()[:, None] * freq[None, :]).double()
    else:
        angle = positions.double()[:, None] * torch.pow(torch.tensor(THETA, dtype=torch.float64), -2.0 * pairs / ROTARY)
    cos, sin = torch.cos(angle), torch.sin(angle)
    while cos.dim() < x.dim():
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    out = x.clone()
    first, second = x[..., :half], x[..., half:ROTARY]
    out[..., :half] = first * cos - second * sin
    out[..., half:ROTARY] = second * cos + first * sin
    return out


def test_indexer_block_keys_and_queries():
    g = torch.Generator().manual_seed(7)
    T, offset = 256, 1_000  # float angles (the block keys' powf) stay within rounding of the reference here
    raw = (torch.randn((T, ID), generator=g) * 2).to(torch.bfloat16)
    q_raw = (torch.randn((T, IH, ID), generator=g) * 2).to(torch.bfloat16)
    k_gain = 1 + 0.1 * torch.randn(ID, generator=g)
    q_gain = 1 + 0.1 * torch.randn(ID, generator=g)
    positions = torch.arange(T, dtype=torch.int32) + offset

    dev = lambda t: t.to("cuda").contiguous()  # noqa: E731
    raw_d, q_raw_d, kg_d, qg_d, pos_d = dev(raw), dev(q_raw), dev(k_gain), dev(q_gain), dev(positions)
    keys = torch.empty((T // BLOCK, ID), dtype=torch.bfloat16, device="cuda")
    queries = torch.empty((T, IH, ID), dtype=torch.bfloat16, device="cuda")
    ext()._qwen4_qsa_fold(keys.data_ptr(), raw_d.data_ptr(), T, kg_d.data_ptr(), EPS, pos_d.data_ptr(), 1, T, ROTARY,
                          THETA, 0, 0, stream())
    ext()._qwen4_qsa_queries(queries.data_ptr(), q_raw_d.data_ptr(), T, IH, qg_d.data_ptr(), EPS, pos_d.data_ptr(), 1,
                             T, ROTARY, THETA, 0, 0, stream())
    torch.cuda.synchronize()

    mean = raw.double().view(T // BLOCK, BLOCK, ID).mean(1)
    normed = mean * torch.rsqrt(mean.pow(2).mean(-1, keepdim=True) + EPS) * k_gain.double()
    key_ref = _rope_reference(normed, positions[::BLOCK], float_angles=True)
    assert ((keys.cpu().double() - key_ref).abs() <= 2 * _bf16_ulp(_pair_scale(key_ref)) + 1e-6).all()

    qn = q_raw.double() * torch.rsqrt(q_raw.double().pow(2).mean(-1, keepdim=True) + EPS) * q_gain.double()
    qn = qn.to(torch.bfloat16).double()  # the engine writes the normalised queries in BF16 before the rope
    q_ref = _rope_reference(qn, positions, float_angles=False)
    assert ((queries.cpu().double() - q_ref).abs() <= 2 * _bf16_ulp(_pair_scale(q_ref)) + 1e-6).all()


def random_selection(p0: int, T: int, g: torch.Generator) -> torch.Tensor:
    out = torch.full((T, WIDTH), -1, dtype=torch.int32)
    for r in range(T):
        p = p0 + r
        scored, touched = (p + 1) // BLOCK, (p + BLOCK) // BLOCK
        if scored <= BUDGET:
            chosen = list(range(touched))
        else:
            # Runs of neighbouring blocks, as a real indexer picks, plus scattered ones.
            weights = torch.rand(scored, generator=g) + (torch.arange(scored) > scored - 64).float()
            chosen = sorted(torch.topk(weights, BUDGET).indices.tolist()) + list(range(scored, touched))
        out[r, : len(chosen)] = torch.tensor(chosen, dtype=torch.int32)
    return out


def visible_keys(selection, p0, T, kv_len) -> torch.Tensor:
    """[T, kv_len] bool: the keys of each row's selected blocks up to its own position."""
    allowed = torch.zeros((T, kv_len), dtype=torch.bool)
    for r in range(T):
        blocks = selection[r][selection[r] >= 0].long()
        keys = (blocks[:, None] * BLOCK + torch.arange(BLOCK)).flatten()
        keys = keys[keys <= p0 + r]
        allowed[r, keys] = True
    return allowed


def dense_reference(q, k, v, selection, p0, scale):
    """q [T, H, D], k / v [kv_len, HKV, D] (float64, requiring grad); selection [T, WIDTH] -> out [T, H, D], lse [H, T]."""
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
    """Several windows of one row with a K / V cache: forward per window, backward last window first."""
    g = torch.Generator().manual_seed(11)
    # Positions 0 .. 3,071: the rows of the first windows have identity selections (the executor runs those windows
    # with dense flash attention; here they run the sparse kernels too), the rest select 512 blocks.
    T, windows = 512, 6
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


def test_sparse_attention_reads_one_window_from_qkv():
    """No K / V cache: keys and values read from the window's own QKV rows (kv_stride = a QKV row)."""
    g = torch.Generator().manual_seed(13)
    T = 2560
    scale = 1.0 / math.sqrt(D)
    qkv = (torch.randn((T, H + 2 * HKV, D), generator=g)).to(torch.bfloat16)
    d_out = (torch.randn((T, H, D), generator=g) * 0.1).to(torch.bfloat16)
    selection = random_selection(0, T, g)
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
    qr, kr, vr = (t.double().cuda().requires_grad_() for t in (qkv[:, :H], qkv[:, H:H + HKV], qkv[:, H + HKV:]))
    out_ref, lse_ref = dense_reference(qr, kr, vr, selection, 0, scale)
    (out_ref * d_out.double().cuda()).sum().backward()
    assert _rel(out, out_ref) < 1e-2
    assert (lse - lse_ref).abs().max().item() < 2e-3
    assert _rel(dqkv[:, :H], qr.grad) < 2e-2
    assert _rel(dqkv[:, H:H + HKV], kr.grad) < 2e-2
    assert _rel(dqkv[:, H + HKV:], vr.grad) < 2e-2


def test_sparse_attention_attends_exactly_the_selected_keys():
    """Zero queries: every key a row sees weighs 1 / n, so lse = log n and out = the mean of the values it sees; a
    dropped block moves lse by about 4 / n (2e-3 here), a swapped one moves out by |dV| / n. With dO of row r one-hot
    at dimension r mod D, an element of dV sums at most 10 positive terms 1 / n_r (one per row that sees the key, per
    query head); with key j one-hot at dimension (j / 4) mod D, an element of dQ sums the terms of the few blocks of
    one residue class. One missing or extra (row, key) pair moves either far outside rounding."""
    g = torch.Generator().manual_seed(19)
    T = 2560
    scale = 1.0 / math.sqrt(D)
    qkv = torch.randn((T, H + 2 * HKV, D), generator=g).to(torch.bfloat16)
    qkv[:, :H] = 0
    qkv[:, H:H + HKV] = 0
    qkv[torch.arange(T), H:H + HKV, (torch.arange(T) // BLOCK) % D] = 1
    d_out = torch.zeros((T, H, D), dtype=torch.bfloat16)
    d_out[torch.arange(T), :, torch.arange(T) % D] = 1
    selection = random_selection(0, T, g)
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
    qr, kr, vr = (t.double().cuda().requires_grad_() for t in (qkv[:, :H], qkv[:, H:H + HKV], qkv[:, H + HKV:]))
    out_ref, lse_ref = dense_reference(qr, kr, vr, selection, 0, scale)
    (out_ref * d_out.double().cuda()).sum().backward()
    sparse_rows = torch.arange(T, device="cuda") >= TOPK + BLOCK - 1
    assert (lse.double() - lse_ref).abs().max().item() < 2e-5
    assert lse_ref[:, sparse_rows].exp().round().min().item() >= TOPK  # the sparse rows see whole budgets
    assert ((out.double() - out_ref).abs() <= out_ref.abs() / 128 + 2e-5).all()
    dv_out = dqkv[:, H + HKV:].double()
    assert ((dv_out - vr.grad).abs() <= vr.grad / 64 + 1e-7).all()
    assert (vr.grad[TOPK:] > 0).float().mean().item() > 0.25  # late keys are seen by sparse rows
    # dQ = scale * sum_j P (dP - delta) k_j: its rounding is bounded by the sum of |terms| (BF16 dS and output) plus
    # delta's own rounding (read from the BF16 output, at most |delta| / 256), taken twice.
    allowed = visible_keys(selection, 0, T, T).cuda().double()
    p = allowed / allowed.sum(1, keepdim=True)
    kk, vv = (t.detach().repeat_interleave(H // HKV, dim=1) for t in (kr, vr))
    dp = torch.einsum("thd,khd->htk", d_out.double().cuda(), vv)
    delta = (p[None] * dp).sum(-1, keepdim=True)
    dq_terms = scale * torch.einsum("htk,khd->thd", p[None] * (dp - delta).abs(), kk.abs())
    dq_delta = scale * torch.einsum("htk,khd->thd", p[None] * delta.abs().expand_as(dp), kk.abs())
    dq_out = dqkv[:, :H].double()
    assert ((dq_out - qr.grad).abs() <= dq_terms / 64 + dq_delta / 128 + 1e-7).all()
    assert (qr.grad.abs() > 1e-5).float().mean().item() > 0.25  # dQ is not trivially zero
