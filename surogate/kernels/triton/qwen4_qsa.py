"""Sparse attention for training over the keys a frozen indexer selected, forward and backward: Qwen4's QSA (blocks
of 4 positions) and NemoChonk-Nano's DSA (single positions, BLOCK = 1).

Layout (one row per micro-batch, B = 1):
  QKV   [T, H + 2 HKV, D] BF16   the window's queries (and, without a K/V cache, its keys and values)
  K, V  [*, HKV, D] rows KS elements apart; key j = absolute position j
  Mask  [T, WS] INT32            bit b of row r: block b (keys BLOCK b .. BLOCK b + BLOCK - 1) is visible to row r
  Out   [T, H, D] BF16, LSE / Delta [H, T] FP32 (natural log)
Row r sits at absolute position P0 + r and sees key j iff j <= P0 + r and its block's bit is set.

Forward and dQ iterate, per tile of R rows x the G = H / HKV query heads of one KV head, the union of the blocks the
tile's rows selected (Lists / Counts). dK / dV iterate, per tile of BKT keys, the rows that selected any of its
blocks (RowLists / Offsets / Counts, ascending) and add the result once into FP32 accumulators: no atomics, so the
gradient is bitwise reproducible.
"""

from pathlib import Path

import triton
import triton.language as tl

from surogate.kernels.compiler import compile_triton_kernel

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


@triton.jit
def _visible(Mask, row, rvalid, pos, key, kvalid, WS, BLOCK: tl.constexpr):
    blk = key // BLOCK
    word = tl.load(Mask + row.to(tl.int64)[:, None] * WS + (blk // 32)[None, :], mask=rvalid[:, None] & kvalid[None, :], other=0)
    bit = ((word >> (blk % 32)[None, :]) & 1) != 0
    return rvalid[:, None] & kvalid[None, :] & (key[None, :] <= pos[:, None]) & bit


@triton.jit
def qsa_fwd(
    QKV,
    K,
    V,
    Mask,
    Lists,
    Counts,
    Out,
    LSE,
    T,
    P0,
    KS,
    WS,
    LSTRIDE,
    scale,
    H: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile, g = tl.program_id(0), tl.program_id(1)
    G: tl.constexpr = H // HKV
    M: tl.constexpr = R * G
    QS: tl.constexpr = (H + 2 * HKV) * D
    i, d, kk = tl.arange(0, M), tl.arange(0, D), tl.arange(0, BK)
    row = tile * R + i // G
    head = g * G + i % G
    rvalid = row < T
    pos = P0 + row
    q = tl.load(QKV + (row.to(tl.int64) * QS + head * D)[:, None] + d[None, :], mask=rvalid[:, None], other=0.0)
    n = tl.load(Counts + tile) * BLOCK
    qk_scale = scale * 1.4426950408889634
    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, D], tl.float32)
    for start in range(0, n, BK):
        slot = start + kk
        kvalid = slot < n
        key = tl.load(Lists + tile * LSTRIDE + slot // BLOCK, mask=kvalid, other=0) * BLOCK + slot % BLOCK
        kv_off = (key.to(tl.int64) * KS + g * D)[:, None] + d[None, :]
        k = tl.load(K + kv_off, mask=kvalid[:, None], other=0.0)
        v = tl.load(V + kv_off, mask=kvalid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(_visible(Mask, row, rvalid, pos, key, kvalid, WS, BLOCK), s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    out = acc / l_safe[:, None]
    tl.store(Out + (row.to(tl.int64) * (H * D) + head * D)[:, None] + d[None, :], out.to(tl.bfloat16), mask=rvalid[:, None])
    lse = tl.where(l_i > 0, (m_i + tl.log2(l_safe)) * 0.6931471805599453, float("-inf"))
    tl.store(LSE + head * T + row, lse, mask=rvalid)


@triton.jit
def qsa_delta(Out, DOut, Delta, T, H: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0)
    h, d = tl.arange(0, H), tl.arange(0, D)
    off = row.to(tl.int64) * (H * D) + h[:, None] * D + d[None, :]
    o = tl.load(Out + off).to(tl.float32)
    do = tl.load(DOut + off).to(tl.float32)
    tl.store(Delta + h * T + row, tl.sum(o * do, 1))


@triton.jit
def qsa_dq(
    QKV,
    K,
    V,
    Mask,
    Lists,
    Counts,
    DOut,
    LSE,
    Delta,
    DQKV,
    T,
    P0,
    KS,
    WS,
    LSTRIDE,
    scale,
    H: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile, g = tl.program_id(0), tl.program_id(1)
    G: tl.constexpr = H // HKV
    M: tl.constexpr = R * G
    QS: tl.constexpr = (H + 2 * HKV) * D
    i, d, kk = tl.arange(0, M), tl.arange(0, D), tl.arange(0, BK)
    row = tile * R + i // G
    head = g * G + i % G
    rvalid = row < T
    pos = P0 + row
    q_off = (row.to(tl.int64) * QS + head * D)[:, None] + d[None, :]
    q = tl.load(QKV + q_off, mask=rvalid[:, None], other=0.0)
    do = tl.load(DOut + (row.to(tl.int64) * (H * D) + head * D)[:, None] + d[None, :], mask=rvalid[:, None], other=0.0)
    lse = tl.load(LSE + head * T + row, mask=rvalid, other=0.0) * 1.4426950408889634
    delta = tl.load(Delta + head * T + row, mask=rvalid, other=0.0)
    n = tl.load(Counts + tile) * BLOCK
    qk_scale = scale * 1.4426950408889634
    dq = tl.zeros([M, D], tl.float32)
    for start in range(0, n, BK):
        slot = start + kk
        kvalid = slot < n
        key = tl.load(Lists + tile * LSTRIDE + slot // BLOCK, mask=kvalid, other=0) * BLOCK + slot % BLOCK
        kv_off = (key.to(tl.int64) * KS + g * D)[:, None] + d[None, :]
        k = tl.load(K + kv_off, mask=kvalid[:, None], other=0.0)
        v = tl.load(V + kv_off, mask=kvalid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.where(_visible(Mask, row, rvalid, pos, key, kvalid, WS, BLOCK), tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(DQKV + q_off, (dq * scale).to(tl.bfloat16), mask=rvalid[:, None])


@triton.jit
def qsa_dkdv(
    QKV,
    K,
    V,
    Mask,
    RowLists,
    Offsets,
    Counts,
    DOut,
    LSE,
    Delta,
    DK,
    DV,
    T,
    P0,
    KVLEN,
    KS,
    WS,
    scale,
    H: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    RB: tl.constexpr,
    BKT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    kt, g = tl.program_id(0), tl.program_id(1)
    G: tl.constexpr = H // HKV
    M: tl.constexpr = RB * G
    QS: tl.constexpr = (H + 2 * HKV) * D
    i, d, kk = tl.arange(0, M), tl.arange(0, D), tl.arange(0, BKT)
    count = tl.load(Counts + kt)
    if count > 0:
        key = kt * BKT + kk
        kvalid = key < KVLEN
        kv_off = (key.to(tl.int64) * KS + g * D)[:, None] + d[None, :]
        k = tl.load(K + kv_off, mask=kvalid[:, None], other=0.0)
        v = tl.load(V + kv_off, mask=kvalid[:, None], other=0.0)
        first = tl.load(Offsets + kt)
        head = g * G + i % G
        qk_scale = scale * 1.4426950408889634
        dk = tl.zeros([BKT, D], tl.float32)
        dv = tl.zeros([BKT, D], tl.float32)
        for start in range(0, count, RB):
            index = start + i // G
            rvalid = index < count
            row = tl.load(RowLists + first + index, mask=rvalid, other=0)
            pos = P0 + row
            q = tl.load(QKV + (row.to(tl.int64) * QS + head * D)[:, None] + d[None, :], mask=rvalid[:, None], other=0.0)
            do = tl.load(DOut + (row.to(tl.int64) * (H * D) + head * D)[:, None] + d[None, :], mask=rvalid[:, None], other=0.0)
            lse = tl.load(LSE + head * T + row, mask=rvalid, other=0.0) * 1.4426950408889634
            delta = tl.load(Delta + head * T + row, mask=rvalid, other=0.0)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            p = tl.where(_visible(Mask, row, rvalid, pos, key, kvalid, WS, BLOCK), tl.exp2(s - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)
        acc_off = (key.to(tl.int64) * (HKV * D) + g * D)[:, None] + d[None, :]
        dk_old = tl.load(DK + acc_off, mask=kvalid[:, None], other=0.0)
        dv_old = tl.load(DV + acc_off, mask=kvalid[:, None], other=0.0)
        tl.store(DK + acc_off, dk_old + dk * scale, mask=kvalid[:, None])
        tl.store(DV + acc_off, dv_old + dv, mask=kvalid[:, None])


#: Query rows per program (R / RB rows x the G = H / HKV query heads of one KV head): at least 16, the smallest tl.dot
#: tile; keys per forward / dQ step and per dK / dV tile. The C++ side reads them back from the manifests (constants
#: R, BK, BKT, RB, BLOCK).
MIN_TILE_ROWS = 16
KEY_STEP = 32
KEY_TILE = 16


def tile_rows(H: int, HKV: int, block: int = 4) -> int:
    """Rows per forward / dQ / dK-dV program. QSA (blocks of 4) keeps the 2 rows it was built with, for every head
    geometry; DSA (block 1) takes as few rows as fill 16 query heads: 1 for NemoChonk's 16 per KV head."""
    if not HKV or H % HKV:
        return 0
    return max(2 if block == 4 else 1, MIN_TILE_ROWS // (H // HKV))


def compile_qwen4_qsa(H: int, HKV: int, D: int, output_dir: str | Path, sm: int, block: int = 4) -> dict[str, str]:
    """The sparse attention kernels for H query / HKV key-value heads of D over a selection of `block` positions per
    entry (QSA 4, DSA 1)."""
    pow2 = lambda n: n > 0 and n & (n - 1) == 0  # noqa: E731
    rows_per_tile = tile_rows(H, HKV, block)
    m = (H // HKV) * rows_per_tile if HKV else 0
    if min(H, HKV, D) <= 0 or H % HKV or not pow2(D) or not pow2(H) or not pow2(m) or m < 16:
        raise ValueError(f"Invalid QSA attention geometry H={H} HKV={HKV} D={D} (tiles of {m} query rows)")
    if block not in (1, 4) or KEY_TILE % block:
        raise ValueError(f"Invalid sparse attention block {block} (1 or 4 positions per selected entry)")
    manifests = {}

    def add(name, fn, constants, fp32=(), integers=(), warps=4, stages=2):
        constants = {key: constants[key] for i, key in enumerate(fn.arg_names) if i in fn.constexprs}
        signature = {
            key: (
                "i32"
                if key in ("T", "P0", "KS", "WS", "LSTRIDE", "KVLEN")
                else "fp32"
                if key == "scale"
                else "*i32"
                if key in integers
                else "*fp32"
                if key in fp32
                else "*bf16"
            )
            for key in fn.arg_names
            if key not in constants
        }
        manifests[name] = compile_triton_kernel(
            fn, signature, constants, output_dir, name, sm=sm, num_warps=warps, num_stages=stages
        )

    geometry = dict(H=H, HKV=HKV, D=D, BLOCK=block)
    rows = ("Mask", "Lists", "Counts")
    add("qsa_fwd", qsa_fwd, geometry | dict(R=rows_per_tile, BK=KEY_STEP), fp32=("LSE",), integers=rows)
    add("qsa_delta", qsa_delta, dict(H=H, D=D), fp32=("Delta",))
    add("qsa_dq", qsa_dq, geometry | dict(R=rows_per_tile, BK=KEY_STEP), fp32=("LSE", "Delta"), integers=rows)
    add(
        "qsa_dkdv",
        qsa_dkdv,
        geometry | dict(RB=rows_per_tile, BKT=KEY_TILE),
        fp32=("LSE", "Delta", "DK", "DV"),
        integers=("Mask", "RowLists", "Offsets", "Counts"),
    )
    return manifests
