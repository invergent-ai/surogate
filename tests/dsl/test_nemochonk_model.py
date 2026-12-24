"""CPU-only checks of the NemoChonk-Nano declaration (surogate/dsl/models/nemochonk.py) and its training view
(scripts/nemochonk_training_view.py).

No GPU, no C++ extension, no torch and no release files: the release geometry below is its params.json, and the
tensor shapes are the spec's (rl/nemo-2026-12-20/train/SPEC-DSL.md). The block schedule is compared with the serving
converter's ``blocks_of``, read from its source (the converter module itself imports torch). With the release on
disk (NEMOCHONK_DIR names its directory) its shard headers are checked against the view as well.

Run: pytest tests/dsl/test_nemochonk_model.py -v --no-header
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import struct
import sys
import types
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from surogate.dsl.graph_builder import GraphBuilder
from surogate.dsl.models.nemochonk import NEMOCHONK_NANO_PATTERN, nemochonk_block_schedule
from surogate.dsl.py_compiler import _expand_hybrid_hf_mappings, compile_model_for_hf

REPO = Path(__file__).resolve().parents[2]
RELEASE = Path(os.environ.get("NEMOCHONK_DIR") or "/nonexistent/nemochonk-release")
needs_release = pytest.mark.skipif(not (RELEASE / "params.json").is_file(), reason="NemoChonk release not on disk")
needs_ops = pytest.mark.skipif(
    not all(
        hasattr(GraphBuilder, op)
        for op in ("nemochonk_wide_read", "nemochonk_wide_write", "nemochonk_clamped_relu2")
    ),
    reason="the NemoChonk graph ops are not in this checkout",
)

#: The release's params.json, the parts the declaration and the view read.
RELEASE_PARAMS: dict = {
    "dim": 3072,
    "vocab_size": 262144,
    "n_heads": 16,
    "n_kv_heads": 1,
    "head_dim": 256,
    "hidden_dim": 12288,
    "norm_eps": 1e-05,
    "max_position_embeddings": 1048576,
    "tied_embeddings": False,
    "nope": "nope",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "hybrid_layer_pattern": NEMOCHONK_NANO_PATTERN,
    "gdp": {
        "n_qk_heads": 24,
        "n_v_heads": 24,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "decay": {"activation": "softplus", "lower_bound": None},
        "num_householder": 3,
    },
    "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "num_expert_groups": 1,
        "routed_scale": 3.16,
        "expert_hidden_dim": 4096,
        "num_shared_experts": 1,
        "expert_latent_dim": 768,
        "expert_latent_rms_norm": True,
        "shortcut_moe_pos1": True,
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": True,
        "router_bias_space": "score",
    },
    "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-06},
    "residual": {
        "residual_discount": None,
        "wide_residual": {"num_residuals": 3, "wide_embedding": False, "retention": {"max_forget": 0.1}},
    },
    "quantization": {"routed_experts_qformat": "nvfp4"},
}

#: Release tensors as the spec lists them (dtype, shape); layer 0 = GDP + dense FFN (at 1), layer 5 = MQA + MoE.
SPEC_TENSORS: dict[str, tuple[str, tuple[int, ...]]] = {
    "tok_embeddings.weight": ("BF16", (262144, 3072)),
    "output.weight": ("BF16", (262144, 3072)),
    "norm.weight": ("BF16", (3072,)),
    "wide_residual_readout.read_logit": ("BF16", (3,)),
    "layers.0.attention_connection.reader.read_logit": ("BF16", (3,)),
    "layers.0.attention_connection.writer.write_logit": ("BF16", (3,)),
    "layers.0.attention_connection.writer.discount.retention_logit": ("BF16", (3,)),
    "layers.0.attention_norm.weight": ("BF16", (3072,)),
    "layers.0.attention.wq.weight": ("BF16", (3072, 3072)),
    "layers.0.attention.wk.weight": ("BF16", (9216, 3072)),
    "layers.0.attention.wv.weight": ("BF16", (4608, 3072)),
    "layers.0.attention.wo_gate.weight": ("BF16", (1536, 3072)),
    "layers.0.attention.w_decay.weight": ("BF16", (24, 3072)),
    "layers.0.attention.w_beta.weight": ("BF16", (72, 3072)),
    "layers.0.attention.wo.weight": ("BF16", (3072, 1536)),
    "layers.0.attention.q_conv1d.weight": ("BF16", (3072, 4)),
    "layers.0.attention.k_conv1d.weight": ("BF16", (9216, 4)),
    "layers.0.attention.v_conv1d.weight": ("BF16", (4608, 4)),
    "layers.0.attention.decay.A_log": ("BF16", (24,)),
    "layers.0.attention.decay.dt_bias": ("BF16", (24,)),
    "layers.0.attention.o_norm.weight": ("BF16", (1536,)),
    "layers.1.ffn_connection.reader.read_logit": ("BF16", (3,)),
    "layers.1.ffn_norm.weight": ("BF16", (3072,)),
    "layers.1.ffn.ffn.w1.weight": ("BF16", (12288, 3072)),
    "layers.1.ffn.ffn.w2.weight": ("BF16", (3072, 12288)),
    "layers.5.attention.wq.weight": ("BF16", (4096, 3072)),
    "layers.5.attention.wk.weight": ("BF16", (256, 3072)),
    "layers.5.attention.wv.weight": ("BF16", (256, 3072)),
    "layers.5.attention.wo.weight": ("BF16", (3072, 4096)),
    # the DSA indexer (read from the release's shard headers)
    "layers.5.attention.indexer.wq_b.weight": ("BF16", (512, 3072)),
    "layers.5.attention.indexer.wk.weight": ("BF16", (128, 3072)),
    "layers.5.attention.indexer.weights_proj.weight": ("BF16", (4, 3072)),
    "layers.5.attention.indexer.q_input_norm.weight": ("BF16", (3072,)),
    "layers.5.attention.indexer.q_input_norm.bias": ("BF16", (3072,)),
    "layers.5.attention.indexer.k_norm.weight": ("BF16", (128,)),
    "layers.5.attention.indexer.k_norm.bias": ("BF16", (128,)),
    "layers.5.shortcut_moe_reader.read_logit": ("BF16", (3,)),
    "layers.5.shortcut_moe_pre_norm.weight": ("BF16", (3072,)),
    "layers.5.gate.weight": ("BF16", (512, 3072)),
    "layers.5.router_biases": ("F32", (512,)),
    "layers.5.routed_expert_down_proj.weight": ("BF16", (768, 3072)),
    "layers.5.routed_expert_norm.weight": ("BF16", (768,)),
    "layers.5.routed_expert_up_proj.weight": ("BF16", (3072, 768)),
    "layers.5.shared_experts.w1.weight": ("BF16", (4096, 3072)),
    "layers.5.shared_experts.w2.weight": ("BF16", (3072, 4096)),
    "layers.5.experts.0.w1.weight": ("U8", (4096, 384)),
    "layers.5.experts.0.w1.weight_scale": ("F8_E4M3", (4096, 48)),
    "layers.5.experts.0.w1.weight_scale_2": ("F32", (1,)),
    "layers.5.experts.511.w2.weight": ("U8", (768, 2048)),
    "layers.5.experts.511.w2.weight_scale": ("F8_E4M3", (768, 256)),
    "layers.5.experts.511.w2.weight_scale_2": ("F32", (1,)),
}

#: LoRA targets per parameter field (owner rule 12-09: experts, dense / shared MLP, attention q / k / v / o, GDP
#: projections). The latent projections take the free MLP slots (see blocks/nemochonk.py).
LORA_TARGETS = {
    "lin_in_proj_qkv_weight": ["lin_qkv"],
    "lin_in_proj_z_weight": ["lin_z"],
    "lin_in_proj_a_weight": ["lin_a"],
    "lin_in_proj_b_weight": ["lin_b"],
    "lin_out_weight": ["lin_out"],
    "qkv_weight": ["q", "k", "v"],
    "out_weight": ["o"],
    "mlp_up_weight": ["up"],
    "mlp_down_weight": ["down"],
    "shared_expert_up": ["shared_up"],
    "shared_expert_down": ["shared_down"],
    "experts_up": ["expert_up"],
    "experts_down": ["expert_down"],
}


def _view():
    spec = importlib.util.spec_from_file_location("nemochonk_training_view", REPO / "scripts/nemochonk_training_view.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _converter_blocks_of():
    """The serving converter's ``blocks_of`` (and its Block), from source: convert.py itself imports torch."""
    tree = ast.parse((REPO / "surogate/serve/convert/nemochonk/convert.py").read_text())
    keep = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in ("Block", "blocks_of")]
    assert [n.name for n in keep] == ["Block", "blocks_of"]
    module = types.ModuleType("nemochonk_convert_blocks")
    module.dataclass = dataclass
    sys.modules[module.__name__] = module  # dataclass looks the class's module up
    try:
        exec(compile(ast.Module(body=keep, type_ignores=[]), "convert.py", "exec"), module.__dict__)  # noqa: S102
    finally:
        del sys.modules[module.__name__]
    return module.blocks_of


def _compile(config: dict) -> dict:
    return json.loads(compile_model_for_hf("NemoChonkForCausalLM", config, raise_on_error=True))["modules"][0]


def _field(name: str) -> str:
    return name.split(".", 1)[1] if name.startswith("blocks[") else name


def _not_converted(name: str, ignore: list[str]) -> bool:
    """The pre-quantized loader's literal match (dsl_qlora_pipeline.cpp is_module_not_converted)."""
    return any(name == p or name.startswith(p + ".") for p in ignore)


# ---- the block schedule -------------------------------------------------------------------------------------------


def test_schedule_is_the_converters():
    blocks_of = _converter_blocks_of()
    ours = nemochonk_block_schedule(NEMOCHONK_NANO_PATTERN)
    theirs = blocks_of(NEMOCHONK_NANO_PATTERN)
    assert [(b.index, b.mixer_layer, b.mixer, b.ffn, b.ffn_layer) for b in ours] == [
        (b.index, b.mixer_layer, b.mixer, b.ffn or "none", -1 if b.ffn_layer is None else b.ffn_layer) for b in theirs
    ]
    for pattern in ("M", "M-", "*E", "M*EM-M", "M-M*EME"):
        assert [(b.mixer_layer, b.mixer) for b in nemochonk_block_schedule(pattern)] == [
            (b.mixer_layer, b.mixer) for b in blocks_of(pattern)
        ]
    for bad in ("-M", "MEE", "M-E", "MX"):
        with pytest.raises(ValueError):
            blocks_of(bad)
        with pytest.raises(ValueError):
            nemochonk_block_schedule(bad)


def test_release_schedule():
    plans = nemochonk_block_schedule(NEMOCHONK_NANO_PATTERN)
    assert len(NEMOCHONK_NANO_PATTERN) == 72 and len(plans) == 40
    assert Counter(p.block_type for p in plans) == {"gdp_moe": 20, "gdp": 8, "mqa_moe": 8, "gdp_dense": 4}
    assert (plans[0].mixer_layer, plans[0].ffn, plans[0].ffn_layer) == (0, "dense", 1)
    assert (plans[3].mixer, plans[3].mixer_layer, plans[3].ffn, plans[3].ffn_layer) == ("mqa", 5, "moe", 5)
    assert (plans[39].mixer_layer, plans[39].ffn_layer) == (70, 71)


# ---- the training view --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 3, 4, 12, 40])
def test_truncated_view_keeps_first_blocks(n):
    view = _view()
    plans = nemochonk_block_schedule(NEMOCHONK_NANO_PATTERN)[:n]
    config = view.view_config(RELEASE_PARAMS, n)
    assert config["num_hidden_layers"] == n
    assert config["block_mixers"] == [p.mixer for p in plans]
    assert config["block_ffns"] == [p.ffn for p in plans]
    assert config["block_mixer_layers"] == [p.mixer_layer for p in plans]
    assert config["block_ffn_layers"] == [p.ffn_layer for p in plans]
    moe_layers = {f"layers.{p.ffn_layer}.experts" for p in plans if p.ffn == "moe"}
    if moe_layers:
        quant = config["quantization_config"]
        assert (quant["quant_method"], quant["quant_algo"]) == ("modelopt", "MIXED_PRECISION")
        assert set(quant["quantized_layers"]) == moe_layers
        assert all(v == {"quant_algo": "NVFP4", "group_size": 16} for v in quant["quantized_layers"].values())
    else:
        assert "quantization_config" not in config
    expected = view.expected_tensors(RELEASE_PARAMS, n)
    last = max(max(p.mixer_layer, p.ffn_layer) for p in plans)
    assert max(int(k.split(".")[1]) for k in expected if k.startswith("layers.")) == last


@needs_ops
def test_truncated_view_compiles_to_its_blocks():
    module = _compile(_view().view_config(RELEASE_PARAMS, 4))
    assert module["config"]["n_layers"] == 4
    assert module["config"]["hybrid_pattern"] == "MMMa"
    layers = {int(name[7:name.index("]")]) for name in module["forward"]["params"] if name.startswith("blocks[")}
    assert layers == {0, 1, 2, 3}
    assert module["hf_mapping"]["blocks[3].router_weight"] == "layers.5.gate.weight"


def test_view_config_geometry():
    config = _view().view_config(RELEASE_PARAMS)
    assert config["model_type"] == "nemochonk" and config["architectures"] == ["NemoChonkForCausalLM"]
    expect = {
        "vocab_size": 262144, "hidden_size": 3072, "num_hidden_layers": 40, "num_streams": 3, "max_forget": 0.1,
        "rms_norm_eps": 1e-5, "num_attention_heads": 16, "num_key_value_heads": 1, "head_dim": 256,
        "intermediate_size": 12288, "gdp_num_heads": 24, "gdp_key_head_dim": 128, "gdp_value_head_dim": 64,
        "gdp_num_householder": 3, "conv_kernel": 4, "linear_num_value_heads": 24, "linear_num_key_heads": 24,
        "linear_key_head_dim": 128, "linear_value_head_dim": 64, "num_experts": 512, "num_experts_per_tok": 10,
        "moe_intermediate_size": 4096, "moe_latent_size": 768, "shared_expert_intermediate_size": 4096,
        "routed_scaling_factor": 3.16, "relu2_clamp": 16.0, "max_position_embeddings": 1048576,
        "tie_word_embeddings": False,
    }
    assert {k: config[k] for k in expect} == expect
    with pytest.raises(ValueError):
        _view().view_config(RELEASE_PARAMS, 41)
    with pytest.raises(ValueError):
        _view().view_config(RELEASE_PARAMS, 0)


def test_expected_tensors_are_the_spec():
    expected = _view().expected_tensors(RELEASE_PARAMS)
    for name, want in SPEC_TENSORS.items():
        assert expected.get(name) == want, name
    assert _view().architecture_problems(RELEASE_PARAMS) == []
    assert "nope" in _view().architecture_problems({**RELEASE_PARAMS, "nope": None})


# ---- the declaration ----------------------------------------------------------------------------------------------


@needs_ops
def test_full_config_maps_every_param_to_a_release_tensor():
    view = _view()
    module = _compile(view.view_config(RELEASE_PARAMS))
    params, mapping = module["forward"]["params"], module["hf_mapping"]
    expected = view.expected_tensors(RELEASE_PARAMS)
    E = RELEASE_PARAMS["moe"]["num_experts"]
    read: set[str] = set()
    for name, info in params.items():
        shape, dtype = tuple(info["shape"]), info.get("dtype", "bf16")
        spec = mapping[name]
        if isinstance(spec, str):
            src_dtype, src_shape = expected[spec]
            assert src_shape == shape, name
            assert src_dtype in (("F32", "BF16") if dtype == "fp32" else ("BF16",)), name
            read.add(spec)
        elif spec["type"] == "fuse":
            parts = [expected[s] for s in spec["sources"]]
            assert (sum(s[0] for _, s in parts), *parts[0][1][1:]) == shape, name
            assert all(d == "BF16" for d, _ in parts), name
            read.update(spec["sources"])
        else:
            assert spec["type"] == "stack_experts" and "{expert}" in spec["pattern"], name
            for e in range(E):
                weight = spec["pattern"].replace("{expert}", str(e))
                d, (rows, packed) = expected[weight]
                assert d == "U8" and shape == (E, rows, 2 * packed), name
                assert expected[weight + "_scale"][1] == (rows, 2 * packed // 16)
                read.update({weight, weight + "_scale", weight + "_scale_2"})
    # Both ways: every tensor the view expects is read by some parameter.
    assert set(expected) == read
    # The declared fp32 parameters: the GDP decay terms (stored BF16, loaded by exact cast) and the router bias.
    fp32 = {_field(n) for n, info in params.items() if info.get("dtype") == "fp32"}
    assert fp32 == {"lin_A_log", "lin_dt_bias", "e_score_correction_bias"}


@needs_ops
def test_lora_targets_and_frozen_params():
    module = _compile(_view().view_config(RELEASE_PARAMS))
    for name, info in module["forward"]["params"].items():
        field = _field(name)
        targets = [t["name"] for t in info.get("lora_targets", [])]
        assert targets == LORA_TARGETS.get(field, []), name
        frozen = field.endswith(("_logit", "norm_weight")) or field.startswith("indexer_") or field in (
            "final_norm", "router_weight", "e_score_correction_bias")
        assert bool(info.get("frozen")) == frozen, name
    qkv = module["forward"]["params"]["blocks[3].qkv_weight"]["lora_targets"]
    assert [(t["name"], t.get("offset", 0), t["size"]) for t in qkv] == [
        ("q", 0, 4096), ("k", 4096, 256), ("v", 4352, 256)]
    gdp = module["forward"]["params"]["blocks[0].lin_in_proj_qkv_weight"]["lora_targets"]
    assert [(t["name"], t["size"]) for t in gdp] == [("lin_qkv", 16896)]


@needs_ops
def test_ignore_list_covers_every_non_expert_tensor():
    view = _view()
    config = view.view_config(RELEASE_PARAMS)
    module = _compile(config)
    quant = config["quantization_config"]
    for name, spec in module["hf_mapping"].items():
        sources = [spec] if isinstance(spec, str) else spec.get("sources") or [spec.get("pattern")]
        for source in sources:
            if "{expert}" in source:
                assert not _not_converted(source, quant["ignore"]), source
                assert source.split(".experts.")[0] + ".experts" in quant["quantized_layers"], source
            else:
                assert _not_converted(source, quant["ignore"]), source


@needs_ops
def test_forward_follows_the_engine_block():
    """The op order of an MoE block: both block-start reads, the mixer, its write, the FFN read, shared + routed,
    the FFN write."""
    module = _compile(_view().view_config(RELEASE_PARAMS, 4))
    ops = [(op.get("kernel_type") or op["name"], op["inputs"], op["outputs"]) for op in module["forward"]["operations"]
           if any(x.startswith("blocks[3].") for x in op["inputs"] + op["outputs"])]
    reads = [o[0] for k, i, o in ops if k == "nemochonk_wide_read"]
    writes = [o[0] for k, i, o in ops if k == "nemochonk_wide_write"]
    assert reads == ["blocks[3].attn_read", "blocks[3].shortcut_read", "blocks[3].ffn_read"]
    assert writes == ["blocks[3].attn_res", "blocks[3].ffn_res"]
    kinds = [k for k, _, _ in ops]
    assert kinds.index("flash_attention") < kinds.index("nemochonk_wide_write")
    assert kinds.count("nemochonk_clamped_relu2") == 2  # shared expert + routed experts
    topk = next(op for op in module["forward"]["operations"] if op["outputs"][0] == "blocks[3].routing_weights")
    assert topk["attrs"]["top_k"] == 10 and topk["attrs"]["normalize"] and topk["attrs"]["scaling_factor"] == 3.16
    assert topk["inputs"][1] == "blocks[3].e_score_correction_bias"
    gdr = next(op for op in module["forward"]["operations"] if op["name"] == "chunk_gated_delta_rule")
    assert gdr["attrs"]["use_qk_l2norm_in_kernel"] is True


@needs_ops
def test_mqa_attends_to_the_dsa_selection(monkeypatch):
    """The MQA blocks run the frozen indexer (nemochonk_dsa_select) and hand its selection to flash_attention's sparse
    route (int_params [top_k, 1]); SUROGATE_TRAIN_DSA=0 builds the dense graph."""
    monkeypatch.delenv("SUROGATE_TRAIN_DSA", raising=False)
    config = _view().view_config(RELEASE_PARAMS, 4)
    assert (config["dsa_top_k"], config["dsa_n_heads"], config["dsa_head_dim"], config["dsa_norm_eps"]) == (
        2048, 4, 128, 1e-6)
    module = _compile(config)
    ops = module["forward"]["operations"]
    select = [op for op in ops if (op.get("kernel_type") or op["name"]) == "nemochonk_dsa_select"]
    assert len(select) == 1
    assert select[0]["inputs"] == [
        "blocks[3].x_flat", "blocks[3].indexer_wq_weight", "blocks[3].indexer_wk_weight",
        "blocks[3].indexer_weights_weight", "blocks[3].indexer_q_norm_weight", "blocks[3].indexer_q_norm_bias",
        "blocks[3].indexer_k_norm_weight", "blocks[3].indexer_k_norm_bias"]
    assert select[0]["outputs"] == ["blocks[3].dsa_selection"]
    assert select[0]["attrs"]["int_params"] == [4, 128, 2048] and select[0]["attrs"]["eps"] == 1e-6
    attn = next(op for op in ops if op["name"] == "flash_attention")
    assert attn["inputs"][1] == "blocks[3].dsa_selection" and attn["attrs"]["int_params"] == [2048, 1]
    mapping = module["hf_mapping"]
    assert mapping["blocks[3].indexer_wq_weight"] == "layers.5.attention.indexer.wq_b.weight"
    assert mapping["blocks[3].indexer_k_norm_bias"] == "layers.5.attention.indexer.k_norm.bias"

    monkeypatch.setenv("SUROGATE_TRAIN_DSA", "0")
    with pytest.warns(UserWarning, match="DENSE"):
        dense = _compile(config)
    ops = dense["forward"]["operations"]
    assert not any((op.get("kernel_type") or op["name"]) == "nemochonk_dsa_select" for op in ops)
    attn = next(op for op in ops if op["name"] == "flash_attention")
    assert len(attn["inputs"]) == 1 and "int_params" not in attn["attrs"]
    assert not any("indexer" in name for name in dense["forward"]["params"])

    monkeypatch.setenv("SUROGATE_TRAIN_DSA", "2")
    with pytest.raises(Exception, match="SUROGATE_TRAIN_DSA"):
        _compile(config)
    monkeypatch.setenv("SUROGATE_TRAIN_DSA", "1")
    with pytest.raises(Exception, match="no training kernels"):
        _compile({**config, "num_attention_heads": 12})


def test_layer_placeholders_refuse_a_missing_sublayer():
    ir = SimpleNamespace(
        forward_graph=SimpleNamespace(params={"blocks[0].a": None, "blocks[1].a": None, "blocks[1].b": None}),
        hf_weight_mapping={"a": "m.{mixer_layer}.a", "b": "m.{ffn_layer}.b", "embedding": "emb"},
    )
    _expand_hybrid_hf_mappings(
        ir, ["x", "y"], {"a": "m.{mixer_layer}.a", "b": "m.{ffn_layer}.b"},
        layer_placeholders={"mixer_layer": [0, 2], "ffn_layer": [-1, 3]},
    )
    assert ir.hf_weight_mapping == {
        "embedding": "emb", "blocks[0].a": "m.0.a", "blocks[1].a": "m.2.a", "blocks[1].b": "m.3.b"}
    ir.forward_graph.params["blocks[0].b"] = None
    with pytest.raises(Exception, match="ffn_layer"):
        _expand_hybrid_hf_mappings(
            ir, ["x", "y"], {"b": "m.{ffn_layer}.b"}, layer_placeholders={"ffn_layer": [-1, 3]})


# ---- the view builder on a small synthetic release ----------------------------------------------------------------

MINI_PARAMS: dict = {
    **RELEASE_PARAMS,
    "dim": 16,
    "vocab_size": 32,
    "n_heads": 2,
    "n_kv_heads": 1,
    "head_dim": 8,
    "hidden_dim": 24,
    "hybrid_layer_pattern": "M-M*EME",
    "gdp": {**RELEASE_PARAMS["gdp"], "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 4, "v_head_dim": 4},
    "moe": {**RELEASE_PARAMS["moe"], "num_experts": 4, "num_experts_per_tok": 2, "expert_hidden_dim": 32,
            "expert_latent_dim": 16},
}


def _write_header_only(path: Path, tensors: dict[str, tuple[str, tuple[int, ...]]]) -> None:
    header = {name: {"dtype": d, "shape": list(s), "data_offsets": [0, 0]} for name, (d, s) in tensors.items()}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _mini_release(root: Path, tensors: dict) -> Path:
    release = root / "release"
    release.mkdir()
    (release / "params.json").write_text(json.dumps(MINI_PARAMS))
    names = sorted(tensors)
    shards = {"consolidated-00001-of-00002.safetensors": names[::2], "consolidated-00002-of-00002.safetensors": names[1::2]}
    for shard, part in shards.items():
        _write_header_only(release / shard, {n: tensors[n] for n in part})
    weight_map = {n: shard for shard, part in shards.items() for n in part}
    (release / "consolidated.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return release


def test_view_builder_writes_the_view(tmp_path):
    view = _view()
    tensors = view.expected_tensors(MINI_PARAMS)
    release = _mini_release(tmp_path, tensors)
    out = tmp_path / "view"
    config = view.build_view(release, out, 3, tokenizer=False, log=lambda *_: None)
    assert config["block_mixers"] == ["gdp", "gdp", "mqa"]
    assert config["block_ffns"] == ["dense", "none", "moe"]
    assert config["block_mixer_layers"] == [0, 2, 3]
    assert config["block_ffn_layers"] == [1, -1, 3]
    assert set(config["quantization_config"]["quantized_layers"]) == {"layers.3.experts"}
    assert json.loads((out / "config.json").read_text()) == config
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == json.loads((release / "consolidated.safetensors.index.json").read_text())["weight_map"]
    for shard in set(index["weight_map"].values()):
        assert (out / shard).is_symlink() and (out / shard).resolve() == (release / shard).resolve()
    # Idempotent over its own links.
    view.build_view(release, out, 3, tokenizer=False, log=lambda *_: None)


@needs_ops
def test_mini_view_compiles(tmp_path):
    view = _view()
    config = view.view_config(MINI_PARAMS)
    module = _compile(config)
    assert module["config"]["hybrid_pattern"] == "MMak"
    expected = view.expected_tensors(MINI_PARAMS)
    for name, spec in module["hf_mapping"].items():
        sources = [spec] if isinstance(spec, str) else spec.get("sources") or [spec["pattern"].replace("{expert}", "0")]
        assert all(s in expected for s in sources), name


def test_view_builder_refuses_a_mismatched_release(tmp_path):
    view = _view()
    tensors = view.expected_tensors(MINI_PARAMS)
    tensors["layers.0.attention.wk.weight"] = ("BF16", (7, 16))
    del tensors["layers.3.router_biases"]
    release = _mini_release(tmp_path, tensors)
    with pytest.raises(ValueError, match="2 tensors"):
        view.build_view(release, tmp_path / "view", tokenizer=False, log=lambda *_: None)
    assert not (tmp_path / "view").exists()


@needs_release
def test_release_matches_the_view():
    view = _view()
    params = json.loads((RELEASE / "params.json").read_text())
    assert params["hybrid_layer_pattern"] == NEMOCHONK_NANO_PATTERN
    assert view.architecture_problems(params) == []
    assert view.check_tensors(RELEASE, view.release_index(RELEASE), view.expected_tensors(params)) == []
