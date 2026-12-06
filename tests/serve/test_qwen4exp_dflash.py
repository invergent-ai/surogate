"""qwen4exp --dflash-model: the drafter checks the converter makes before any tensor is read."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from surogate.serve.convert.qwen4exp import dflash

TARGET = SimpleNamespace(hidden=2048, vocab=248320, layers=40)


def radixark_config(**changes):
    """RadixArk/Qwen4-35B-A3B-Dflash2's config.json (cb9d9b21), the fields the converter reads."""
    config = {
        "architectures": ["DFlash2DraftModel"], "hidden_size": 2048, "vocab_size": 248320,
        "num_hidden_layers": 5, "intermediate_size": 6144, "num_attention_heads": 16,
        "num_key_value_heads": 2, "head_dim": 128, "hidden_act": "silu", "attention_bias": False,
        "rms_norm_eps": 1e-6, "sliding_window": 2048, "max_position_embeddings": 1048576,
        "num_target_layers": None, "is_causal": True, "use_gemma_norm": False,
        "layer_types": ["sliding_attention"] * 5,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248077,
                          "attention_mode": "gqa", "conv_kernel_size": 2, "conv_group_size": 16,
                          "selector_rank": 256, "selector_top_k": 16, "output_multiplier": 1.0,
                          "final_logit_softcapping": None, "attention_sink_bias": False,
                          "attention_value_scale": None},
    }
    config.update(changes)
    return config


def geometry(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    return dflash.geometry(tmp_path, TARGET)


def test_radixark_drafter_resolves(tmp_path):
    d = geometry(tmp_path, radixark_config())
    assert d.target_feature_layers == (19, 23, 27, 31, 35)
    assert (d.query_heads, d.kv_heads, d.local_layers, d.block_size) == (16, 2, 5, 8)
    assert d.feature_rows == 5 * 2048 and d.conv_kernel == 2 and d.selector_rank == 256


@pytest.mark.parametrize("change", [
    {"is_causal": False},
    {"use_gemma_norm": True},
])
def test_unserved_drafters_are_refused(tmp_path, change):
    with pytest.raises(ValueError):
        geometry(tmp_path, radixark_config(**change))


def test_softcapped_logits_are_refused(tmp_path):
    config = radixark_config()
    config["dflash_config"] = {**config["dflash_config"], "final_logit_softcapping": 30.0}
    with pytest.raises(ValueError):
        geometry(tmp_path, config)


def test_last_layer_tap_is_refused(tmp_path):
    config = radixark_config()
    config["dflash_config"] = {**config["dflash_config"], "target_layer_ids": [19, 39]}
    with pytest.raises(ValueError, match="layer after it"):
        geometry(tmp_path, config)
