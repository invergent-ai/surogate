"""MoE routing kernels at top_k above 8 (kernels/moe/moe_topk.cu, kernels/moe/moe_dispatch_permute.cu).

NemoChonk-Nano routes each token to 10 of 512 experts. The top-k kernels used to size their per-token register arrays
for 8 entries and the combine kernels summed at most 8 experts, so a model with top_k 10 read past those arrays and
dropped its 9th and 10th experts without an error. These tests run the kernels through the extension's test entry
points (binding.cpp, `_moe_*`) against torch references:

  top-k forward   selection by score + correction bias, weights from the unbiased scores, optionally normalised
  top-k backward  d p_k = (d w_k S - sum_j d w_j p_j) / S^2 at the selected experts (normalised weights)
  combine         out = bf16(sum_k w_k bf(expert_out[pos_k])), one FP32 sum per element, rounded once

Skipped without CUDA or without the entry points.
"""

from __future__ import annotations

import pytest
import torch

F32, BF16 = torch.float32, torch.bfloat16
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ext():
    try:
        from surogate import _surogate
    except ImportError:
        pytest.skip("surogate extension not built")
    if not hasattr(_surogate, "_moe_topk_forward_f32"):
        pytest.skip("extension without the _moe_* test entry points")
    return _surogate


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def _scores(tokens: int, experts: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Distinct sigmoid scores (no ties, so the selection is unique) and a small correction bias."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(tokens, experts, generator=g) * 2.0
    bias = torch.randn(experts, generator=g) * 0.05
    return torch.sigmoid(logits).to(F32), bias.to(F32)


def _topk_reference(scores, bias, k, normalize):
    _, ids = torch.topk(scores + bias, k, dim=-1)
    w = torch.gather(scores, 1, ids)
    if normalize:
        w = w / w.sum(-1, keepdim=True)
    return ids, w


@requires_cuda
@pytest.mark.parametrize("top_k", [4, 8, 9, 10, 13, 16])
@pytest.mark.parametrize("normalize", [True, False])
def test_topk_forward_matches_reference(top_k: int, normalize: bool) -> None:
    ext = _ext()
    tokens, experts = 257, 512
    scores, bias = _scores(tokens, experts, seed=top_k)
    ids_ref, w_ref = _topk_reference(scores, bias, top_k, normalize)
    s, b = scores.cuda(), bias.cuda()
    ids = torch.full((tokens, top_k), -7, dtype=torch.int32, device="cuda")
    w = torch.full((tokens, top_k), float("nan"), dtype=F32, device="cuda")
    ext._moe_topk_forward_f32(ids.data_ptr(), w.data_ptr(), s.data_ptr(), b.data_ptr(), tokens, experts, top_k,
                              normalize, _stream())
    torch.cuda.synchronize()
    ids, w = ids.cpu().long(), w.cpu()
    # Same experts in the same (descending biased score) order, and the same weights.
    assert torch.equal(ids, ids_ref)
    torch.testing.assert_close(w, w_ref, rtol=2e-6, atol=1e-7)


@requires_cuda
def test_topk_forward_refuses_top_k_above_limit() -> None:
    ext = _ext()
    tokens, experts = 4, 64
    s = torch.rand(tokens, experts, device="cuda")
    ids = torch.zeros(tokens, 17, dtype=torch.int32, device="cuda")
    w = torch.zeros(tokens, 17, dtype=F32, device="cuda")
    with pytest.raises(RuntimeError, match="top_k 17"):
        ext._moe_topk_forward_f32(ids.data_ptr(), w.data_ptr(), s.data_ptr(), 0, tokens, experts, 17, True,
                                  _stream())


@requires_cuda
@pytest.mark.parametrize("top_k", [8, 9, 10, 16])
def test_topk_backward_matches_autograd(top_k: int) -> None:
    ext = _ext()
    tokens, experts = 129, 512
    scores, bias = _scores(tokens, experts, seed=100 + top_k)
    ids, _ = _topk_reference(scores, bias, top_k, True)
    g = torch.Generator().manual_seed(7)
    dw = torch.randn(tokens, top_k, generator=g).to(F32)
    p = scores.clone().requires_grad_(True)
    sel = torch.gather(p, 1, ids)
    (sel / sel.sum(-1, keepdim=True)).backward(dw)
    d_ref = p.grad
    d = torch.zeros(tokens, experts, dtype=F32, device="cuda")
    # Device copies held in names: a temporary's memory would be freed (and reused) before the kernel runs.
    dw_d, p_d, ids_d = dw.cuda(), scores.cuda(), ids.to(torch.int32).cuda()
    ext._moe_topk_backward_f32(d.data_ptr(), dw_d.data_ptr(), p_d.data_ptr(), ids_d.data_ptr(), tokens, experts,
                               top_k, True, _stream())
    torch.cuda.synchronize()
    torch.testing.assert_close(d.cpu(), d_ref, rtol=1e-5, atol=1e-6)


@requires_cuda
@pytest.mark.parametrize("top_k", [8, 10, 16])
def test_combine_sums_every_expert_in_fp32(top_k: int) -> None:
    ext = _ext()
    tokens, hidden = 65, 768
    total = tokens * top_k
    g = torch.Generator().manual_seed(top_k)
    expert_out = torch.randn(total, hidden, generator=g).to(BF16)
    weights = torch.rand(tokens, top_k, generator=g).to(F32)
    scatter = torch.randperm(total, generator=g).to(torch.int32)  # assignment t * top_k + k -> row of expert_out
    rows = expert_out.to(F32)[scatter.long()].view(tokens, top_k, hidden)
    ref = (rows * weights.unsqueeze(-1)).sum(1).to(BF16)
    out = torch.zeros(tokens, hidden, dtype=BF16, device="cuda")
    eo_d, w_d, sc_d = expert_out.cuda(), weights.cuda(), scatter.cuda()
    ext._moe_unpermute_and_combine_bf16(out.data_ptr(), eo_d.data_ptr(), w_d.data_ptr(), sc_d.data_ptr(), tokens,
                                        total, hidden, top_k, _stream())
    torch.cuda.synchronize()
    out = out.cpu().to(F32)
    # One rounding of an FP32 sum: equal to the reference except where the two FP32 sums (different association)
    # straddle a BF16 rounding boundary, i.e. within one BF16 unit.
    assert (out - ref.to(F32)).abs().le(ref.to(F32).abs() * 2.0**-7 + 1e-6).all()
    # Dropping the last expert (the old 8-entry limit at top_k > 8) is far outside that.
    if top_k > 8:
        partial = (rows[:, :8] * weights[:, :8].unsqueeze(-1)).sum(1).to(BF16).to(F32)
        assert (out - partial).abs().max() > 0.1


@requires_cuda
@pytest.mark.parametrize("top_k", [8, 10])
def test_combine_rounds_once(top_k: int) -> None:
    """1 + (top_k - 1) * 2^-9: each 2^-9 is below half a BF16 unit at 1.0, so a sum rounded to BF16 after every expert
    stays at 1.0, while one FP32 sum rounded once lands on the BF16 value nearest 1 + (top_k - 1) * 2^-9."""
    ext = _ext()
    tokens, hidden = 3, 64
    total = tokens * top_k
    rows = torch.full((total, hidden), 2.0**-9)
    rows[0::top_k] = 1.0  # each token's first expert
    expert_out = rows.to(BF16)
    weights = torch.ones(tokens, top_k, dtype=F32)
    scatter = torch.arange(total, dtype=torch.int32)
    out = torch.zeros(tokens, hidden, dtype=BF16, device="cuda")
    eo_d, w_d, sc_d = expert_out.cuda(), weights.cuda(), scatter.cuda()
    ext._moe_unpermute_and_combine_bf16(out.data_ptr(), eo_d.data_ptr(), w_d.data_ptr(), sc_d.data_ptr(), tokens,
                                        total, hidden, top_k, _stream())
    torch.cuda.synchronize()
    want = torch.tensor(1.0 + (top_k - 1) * 2.0**-9).to(BF16).item()
    assert want != 1.0
    assert torch.all(out.cpu().to(F32) == want), out[0, :4]
