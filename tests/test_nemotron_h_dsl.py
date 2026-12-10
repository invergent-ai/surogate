from __future__ import annotations

import json
from pathlib import Path

import pytest

import surogate.dsl.models  # noqa: F401 - registers nn-style models
from surogate.dsl.py_compiler import compile_model_for_hf

CONFIG = Path(__file__).parent / "fixtures" / "onboarding_configs" / "nemotron_h.json"


@pytest.mark.parametrize("given, has_bias", [({"use_conv_bias": True}, True), ({"use_conv_bias": False}, False), ({}, True)])
def test_the_mamba_convolution_has_a_bias_where_the_config_says_so(given, has_bias):
    config = {k: v for k, v in json.loads(CONFIG.read_text()).items() if k != "use_conv_bias"}
    config |= {"num_hidden_layers": 3, "hybrid_override_pattern": "ME*", **given}
    result = json.loads(compile_model_for_hf("NemotronHForCausalLM", config))
    assert result["success"], result.get("errors")
    forward = result["modules"][0]["forward"]
    assert ("blocks[0].conv_bias" in forward["params"]) == has_bias
    (conv,) = [op for op in forward["operations"] if "mamba_conv1d" in (op.get("kernel_type"), op["name"])]
    assert ("blocks[0].conv_bias" in conv["inputs"]) == has_bias
