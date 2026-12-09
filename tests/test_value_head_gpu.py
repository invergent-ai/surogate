"""Value-head mode (PPO critic, `set_value_head`) on the tiny random Qwen3.5-MoE of the router-LoRA tests:
v[t] = x_final[t] . w replaces the LM head (x_final = the final norm's output, w float32 [hidden]).
  1. scoring returns v, against an fp32 HF reference with the same adapter, as closely as HF's own bf16 run;
  2. a custom-loss step with dL/dv = g gives the gradients of L = sum_t g_t v_t: every LoRA tensor's (all targets,
     router included) and the head's dL/dw (take_value_head_grad), as closely as HF's own bf16 run;
  3. turning the mode off gives back the LM head's log-probs bit for bit, and a step without per-token gradients
     is refused while the mode is on."""
from __future__ import annotations

import json

import numpy as np
import pytest

from tests import test_qwen3_5_moe_router_lora as R
from tests.test_qwen3_5_moe_router_lora import _rope_table_size, fixture_dir  # noqa: F401 (fixtures)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.mark.gpu
def test_value_head_values_and_gradients_match_reference(fixture_dir, tmp_path):
    from safetensors.torch import save_file

    torch = R.torch
    x, y = R._tokens()
    valid = y[0] != -100
    hidden = R.TEXT["hidden_size"]
    rng = np.random.default_rng(20261209)
    w = (rng.standard_normal(hidden) * 0.05).astype(np.float32)
    g = np.zeros((1, R.SEQ), np.float32)
    g[0, valid] = (rng.standard_normal(int(valid.sum())) / valid.sum()).astype(np.float32)

    tr = R._trainer(fixture_dir)
    adapter = R._all_random(R._init_adapter(tr, fixture_dir, tmp_path))
    save_file(adapter, str(tmp_path / "live.safetensors"))
    tr.import_adapter(str(tmp_path / "live.safetensors"))
    lp_before = np.array(tr.compute_logprobs(x, y, use_lora=True)[0])
    tr.set_value_head(w)
    v_ours = np.array(tr.compute_logprobs(x, y, use_lora=True)[0], np.float64)[valid]
    tr.step_with_custom_loss(x, y, g)
    ours = {k: torch.from_dlpack(v).double().cpu() for k, v in tr.get_lora_gradients(0).items()}
    dw_ours = np.array(tr.take_value_head_grad(hidden), np.float64)
    assert not np.any(tr.take_value_head_grad(hidden)), "take_value_head_grad must zero the accumulator"
    tr.set_value_head(None)
    lp_after = np.array(tr.compute_logprobs(x, y, use_lora=True)[0])
    from surogate import _surogate as sg

    tr.update_with_config(sg.OptimizerConfig(optimizer="adamw", learning_rate=0.0), 1)  # closes the micro-step
    tr.set_value_head(w)
    # refused on the host, before any GPU work (a worker exception would end the trainer)
    with pytest.raises(ValueError, match="dL/dv"):
        tr.step(x, y)
    with pytest.raises(ValueError, match="hidden size"):
        tr.set_value_head(w[:-1])
    with pytest.raises(ValueError, match="finite"):
        tr.set_value_head(np.full_like(w, np.nan))
    # the refusals left the trainer usable: the value-head scoring and, after set_value_head(None), the LM head
    v_again = np.array(tr.compute_logprobs(x, y, use_lora=True)[0], np.float64)[valid]
    tr.set_value_head(None)
    with pytest.raises(Exception, match="value-head mode is off"):
        tr.take_value_head_grad(hidden)
    lp_again = np.array(tr.compute_logprobs(x, y, use_lora=True)[0])
    del tr
    torch.cuda.empty_cache()
    assert np.array_equal(lp_before, lp_after), "the LM head did not come back after the value-head mode"
    assert np.array_equal(v_ours, v_again) and np.array_equal(lp_before, lp_again), "trainer changed by the refusal"

    def reference(dtype):
        wt = torch.tensor(w, dtype=torch.float32, device="cuda", requires_grad=True)
        gt = torch.tensor(g[0], dtype=torch.float32, device="cuda")
        out = {}

        def loss_fn(h):
            v = h[0].float() @ wt
            out["v"] = v.detach().double().cpu().numpy()
            return (v * gt).sum()

        grads = R._reference(fixture_dir, adapter, x, y, dtype, loss_fn=loss_fn)
        return grads, out["v"][valid], wt.grad.double().cpu().numpy()

    ref, v_ref, dw_ref = reference(torch.float32)
    hf, v_hf, dw_hf = reference(torch.bfloat16)  # HF's own bf16 noise floor
    assert set(ours) == set(ref), sorted(set(ours) ^ set(ref))[:4]
    report = {"values": (_rel(v_ours, v_ref), _rel(v_hf, v_ref)), "head_dw": (_rel(dw_ours, dw_ref), _rel(dw_hf, dw_ref))}
    groups = {}
    for name in sorted(ours):
        groups.setdefault(R._group(name), []).append(name)
    for grp, names in groups.items():
        v = torch.cat([ours[n].flatten() for n in names]).numpy()
        r = torch.cat([ref[n].flatten() for n in names]).numpy()
        b = torch.cat([hf[n].flatten() for n in names]).numpy()
        report[grp] = (_rel(v, r), _rel(b, r))
    print(json.dumps({"relL2 (trainer, hf_bf16) vs fp32": report}, indent=1))
    assert np.abs(v_ref).mean() > 0.05, np.abs(v_ref).mean()  # the head reads a nonzero signal
    for key, (ours_rel, floor) in report.items():
        assert ours_rel <= 1.5 * floor + 0.02, (key, ours_rel, floor, report)
