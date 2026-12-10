"""GRPO's fp32-gradient default applies to adapter runs only.

The default exists to keep a small adapter's gradients precise while the master
weights stay BF16. With ``lora: false`` the same line allocates fp32 gradients
for every weight against that BF16 master, which the backward rejects with
``matmul_backward: weight-grad output tensor shape/dtype mismatch``.

These read the mutated config dict rather than a finished object: the gate runs
on the incoming mapping before ``super().__init__``, so it is observable without
a model checkout on disk. Construction is expected to fail afterwards for
unrelated reasons (no model), which is why it is swallowed.
"""

import json
from types import SimpleNamespace

import pytest

from surogate.dpo.config import DPOTrainConfig
from surogate.grpo.config import GRPOTrainConfig
from surogate.utils.dict import DictDefault


def _gradient_dtype_for(**cfg) -> str | None:
    d = DictDefault({"model": "local-test-model", "output_dir": "/tmp/o", **cfg})
    try:
        GRPOTrainConfig(d)
    except Exception:
        pass  # model loading, not the gate under test
    return d.get("gradient_dtype")


@pytest.mark.parametrize("lora", [True, None])
def test_an_adapter_run_still_gets_fp32_gradients(lora):
    """``None`` means the key was absent; the engine defaults ``lora`` to true."""
    cfg = {} if lora is None else {"lora": lora}
    assert _gradient_dtype_for(**cfg) == "fp32"


def test_a_full_finetune_inherits_the_model_dtype():
    assert _gradient_dtype_for(lora=False) is None


def test_an_explicit_choice_is_never_overridden():
    assert _gradient_dtype_for(lora=True, gradient_dtype="bf16") == "bf16"
    assert _gradient_dtype_for(lora=False, gradient_dtype="fp32") == "fp32"


@pytest.mark.parametrize("ops, given, single", [
    (["mamba_ssm_scan"], {}, True), (["mamba_ssm_scan"], {"single_sample_bins": True}, True),
    (["mamba_conv1d", "chunk_gated_delta_rule"], {}, False),
])
def test_samples_share_no_row_where_the_model_would_carry_its_state_from_one_to_the_next(monkeypatch, ops, given, single):
    assert _config(monkeypatch, ops, **given).single_sample_bins is single


def test_rows_are_shared_where_they_are_one_sequence_by_choice(monkeypatch):
    assert _config(monkeypatch, ["mamba_ssm_scan"], doc_masking=False).single_sample_bins is False


def test_asking_for_shared_rows_is_refused_there(monkeypatch):
    with pytest.raises(ValueError, match="single_sample_bins: this model's Mamba2 layers .* Set single_sample_bins: true"):
        _config(monkeypatch, ["mamba_ssm_scan"], single_sample_bins=False)
    assert _config(monkeypatch, ["flash_attention"], single_sample_bins=False).single_sample_bins is False


@pytest.mark.parametrize("trainer", [GRPOTrainConfig, DPOTrainConfig])
def test_row_packing_is_refused_outside_supervised_fine_tuning(trainer):
    with pytest.raises(ValueError, match="row_packing is an option of supervised fine-tuning"):
        trainer(DictDefault({"model": "local-test-model", "row_packing": True}))


def _config(monkeypatch, ops, **given):
    """A configuration of a model whose graph has *ops*, without a model on disk."""
    graph = json.dumps({"modules": [{"forward": [{"op": op} for op in ops]}]})
    monkeypatch.setattr(GRPOTrainConfig, "model_graph", lambda self: graph)
    monkeypatch.setattr(GRPOTrainConfig, "__post_init__", lambda self: setattr(self, "runtime_config", SimpleNamespace()))
    return GRPOTrainConfig(DictDefault({"model": "local-test-model", "output_dir": "/tmp/o", **given}))
