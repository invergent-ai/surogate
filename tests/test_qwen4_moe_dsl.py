"""CPU-only checks for Qwen4 (`qwen4_moe`, Qwen4-35B-A3B) in the DSL trainer.

No GPU, no C++ extension. A mini config checks that the `qwen4_moe` names compile to the qwen4_exp
graph. With the NVFP4 release on disk (QWEN4_MOE_DIR names its directory) the real config.json is
compiled and every weight the graph maps is looked up in the shard index, the per-expert ModelOpt tensors
are mapped onto stacked experts, the quantization config is read as a pre-quantized NVFP4 base whose
ignore list covers every non-expert weight, and the release's own Python is refused.

Run: pytest tests/test_qwen4_moe_dsl.py -v --no-header
"""

from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path

import pytest

from surogate.dsl.py_compiler import compile_model_for_hf

# Optional: the NVFP4 release (QWEN4_MOE_DIR) and a copy of it without the shipped Python (QWEN4_MOE_TRAIN_DIR).
RELEASE = Path(os.environ.get("QWEN4_MOE_DIR") or "/nonexistent/qwen4-release")
TRAIN_VIEW = Path(os.environ.get("QWEN4_MOE_TRAIN_DIR") or "/nonexistent/qwen4-train-view")
needs_release = pytest.mark.skipif(not (RELEASE / "config.json").is_file(), reason="Qwen4 release not on disk")


def _mini_text_config() -> dict:
    return {
        "model_type": "qwen4_moe_text",
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "full_attention_interval": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 512,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,  # ratio 2, like the real 32 / 16
        "hc_count": 4,
        "hc_lowrank": 8,
        "output_gate_type": "sigmoid",
        "ple_layer_ids": [2],
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 128,
        "split_ngram_parts": 4,
        "eos_token_id": 7,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 8,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "mtp_num_hidden_layers": 1,
    }


def _qsa_text_config() -> dict:
    """The mini model with the geometry the QSA training kernels cover (8 query heads per KV head, 128-wide
    indexer heads); the plain mini model trains dense attention (test_qsa_needs_kernel_geometry)."""
    return {**_mini_text_config(), "num_attention_heads": 16, "indexer_head_dim": 128}


def _compile(arch: str, config: dict) -> dict:
    raw = compile_model_for_hf(arch, config)
    result = json.loads(raw) if isinstance(raw, str) else raw
    assert result.get("success"), f"DSL compilation failed: {result.get('errors')}"
    return result


def _module(ir: dict) -> dict:
    return (ir.get("modules") or [{}])[0]


def _sources(spec) -> list[str]:
    if isinstance(spec, str):
        return [spec]
    if isinstance(spec, dict):
        return [spec[k] for k in ("source", "pattern", "up_pattern") if spec.get(k)]
    return []


def _glob_ignored(name: str, patterns: list[str]) -> bool:
    """The C++ loader's is_module_not_converted (dsl_qlora_pipeline.cpp), for `*` globs and literals."""
    for p in patterns:
        if "*" in p:
            if fnmatch.fnmatchcase(name, p) or fnmatch.fnmatchcase(name, p + ".*"):
                return True
        elif name == p or name.startswith(p + "."):
            return True
    return False


class TestQwen4MoeMini:
    def test_conditional_names_compile_to_the_qwen4_exp_graph(self):
        cfg = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": _mini_text_config(),
        }
        ir = _compile("Qwen4MoeForConditionalGeneration", cfg)
        mod = _module(ir)
        config, mapping = mod.get("config") or {}, mod.get("hf_mapping") or {}
        # The PLE layer (one-based ple_layer_ids [2] -> layer 1) is a GDN block of its own type.
        assert config.get("n_mamba_blocks") == 2 and config.get("n_ple_mamba_blocks") == 1
        assert config.get("n_attn_blocks") == 1 and config.get("ple_layer") == 1
        assert bool(config.get("gdn_gate_sigmoid"))
        assert mapping.get("hc_attn_norm") == "model.language_model.layers.{layer}.attn_hyper_connection.hc_norm.weight"
        assert mapping.get("embedding") == "model.language_model.embed_tokens.weight"
        assert "final_norm" not in mapping

    def test_kv_fp4_round_trip_feeds_attention(self):
        """Qwen4 attention reads K / V after the FP4 round trip; Flash-Next (qwen4_exp) does not."""
        cfg = {"architectures": ["Qwen4MoeForCausalLM"], **_mini_text_config()}
        ir = _compile("Qwen4MoeForCausalLM", cfg)
        ops = _module(ir)["forward"]["operations"]
        rt = [op for op in ops if op.get("kernel_type") == "kv_fp4_round_trip"]
        assert len(rt) == 1 and rt[0]["inputs"] == ["blocks[3].qkv_rope"]
        attn = [op for op in ops if op.get("kernel_type") == "flash_attention"]
        assert len(attn) == 1 and attn[0]["inputs"][:1] == rt[0]["outputs"]
        flash = {"architectures": ["Qwen4ExpForCausalLM"], **_mini_text_config(), "model_type": "qwen4_exp_text"}
        flash_ops = _module(_compile("Qwen4ExpForCausalLM", flash))["forward"]["operations"]
        assert not [op for op in flash_ops if op.get("kernel_type") == "kv_fp4_round_trip"]

    def test_ple_layer_prologue(self):
        """layer 1's block starts with qwen4_ple on the residual layer 0 left; its weights map to layers.1.ple."""
        cfg = {"architectures": ["Qwen4MoeForCausalLM"], **_mini_text_config()}
        mod = _module(_compile("Qwen4MoeForCausalLM", cfg))
        ops = mod["forward"]["operations"]
        ple = [op for op in ops if op.get("kernel_type") == "qwen4_ple"]
        assert len(ple) == 1
        op = ple[0]
        assert op["inputs"][0].startswith("layer0.") and op["outputs"] == ["blocks[1].ple_out", "blocks[1].ple_rows"]
        # streams, ngram, heads_per_ngram, embed_dim, conv_kernel, table_parts, eos_token, ple_layer
        assert op["attrs"]["int_params"] == [4, 3, 8, 128, 4, 4, 7, 1]
        mapping = mod.get("hf_mapping") or {}
        assert mapping["blocks[1].ple_conv_weight"] == "model.layers.1.ple.conv1d.weight"
        # dispatch-PP boundary: the wide residual each block leaves, by the names the graph uses.
        assert mod["config"].get("stage_boundary_fields") == "layer{L}.res_out,blocks[{L}].mlp_down"
        names = json.dumps(ops)
        assert '"layer0.res_out"' in names and '"blocks[0].mlp_down"' in names
        consumers = [o for o in ops if "blocks[1].ple_out" in o.get("inputs", [])]
        assert consumers, "the PLE output must feed layer 1"
        flash = {"architectures": ["Qwen4ExpForCausalLM"], **_mini_text_config(), "model_type": "qwen4_exp_text"}
        flash_ops = _module(_compile("Qwen4ExpForCausalLM", flash))["forward"]["operations"]
        assert not [o for o in flash_ops if o.get("kernel_type") == "qwen4_ple"]

    def test_qsa_selection_feeds_attention(self, monkeypatch):
        """The frozen QSA indexer selects the blocks full attention reads past the budget (Qwen4 only)."""
        monkeypatch.delenv("SUROGATE_TRAIN_QSA", raising=False)
        cfg = {"architectures": ["Qwen4MoeForCausalLM"], **_qsa_text_config()}
        mod = _module(_compile("Qwen4MoeForCausalLM", cfg))
        ops = mod["forward"]["operations"]
        select = [op for op in ops if op.get("kernel_type") == "qsa_select"]
        assert len(select) == 1
        op = select[0]
        assert op["inputs"] == [
            "blocks[3].x_flat",
            "blocks[3].self_attn_indexer_qk_weight",
            "blocks[3].self_attn_indexer_q_norm_weight",
            "blocks[3].self_attn_indexer_k_norm_weight",
            "position_ids",
        ]
        # heads, head_dim, top_k, block, rotary_dim, rope_theta, mrope sections
        assert op["attrs"]["int_params"] == [4, 128, 2048, 4, 4, 10000000, 1, 1, 0]
        attn = [o for o in ops if o.get("kernel_type") == "flash_attention"]
        assert len(attn) == 1 and attn[0]["inputs"][1:] == op["outputs"]
        assert attn[0]["attrs"]["int_params"] == [2048, 4]
        mapping = mod.get("hf_mapping") or {}
        assert mapping["blocks[3].self_attn_indexer_qk_weight"] == "model.layers.3.self_attn.indexer.index_qk_proj.weight"
        assert mapping["blocks[3].self_attn_indexer_k_norm_weight"] == "model.layers.3.self_attn.indexer.k_layernorm.weight"
        flash = {"architectures": ["Qwen4ExpForCausalLM"], **_mini_text_config(), "model_type": "qwen4_exp_text"}
        flash_ops = _module(_compile("Qwen4ExpForCausalLM", flash))["forward"]["operations"]
        assert not [o for o in flash_ops if o.get("kernel_type") == "qsa_select"]

    def test_qsa_off_is_the_dense_graph(self, monkeypatch):
        """SUROGATE_TRAIN_QSA=0: the graph differs from the QSA graph only by the selection op, its parameters and
        the attention's selection input -- the dense attention graph every short-row run trained with."""
        cfg = {"architectures": ["Qwen4MoeForCausalLM"], **_qsa_text_config()}
        monkeypatch.delenv("SUROGATE_TRAIN_QSA", raising=False)
        on = _module(_compile("Qwen4MoeForCausalLM", cfg))
        monkeypatch.setenv("SUROGATE_TRAIN_QSA", "0")
        off = _module(_compile("Qwen4MoeForCausalLM", cfg))

        def strip(op: dict) -> dict:
            op = {k: v for k, v in op.items() if k != "id"}
            if op.get("kernel_type") == "flash_attention":
                op["inputs"] = op["inputs"][:1]
                op["attrs"] = {k: v for k, v in op["attrs"].items() if k != "int_params"}
            return op

        dense = [strip(o) for o in off["forward"]["operations"]]
        sparse = [strip(o) for o in on["forward"]["operations"] if o.get("kernel_type") != "qsa_select"]
        assert dense == sparse
        assert not [o for o in off["forward"]["operations"] if "int_params" in o.get("attrs", {})
                    and o.get("kernel_type") == "flash_attention"]
        # The per-layer mapping lists only the parameters the graph declares.
        assert not [k for k in (off.get("hf_mapping") or {}) if k.startswith("blocks[") and "indexer" in k]
        assert [k for k in (on.get("hf_mapping") or {}) if k.startswith("blocks[") and "indexer" in k]

    def test_qsa_needs_kernel_geometry(self, monkeypatch):
        """A geometry the QSA training kernels do not cover trains dense attention, with a warning; under
        SUROGATE_TRAIN_QSA=1 it is an error; other values of the switch are refused."""
        cfg = {"architectures": ["Qwen4MoeForCausalLM"], **_mini_text_config()}  # 2 query heads per KV head
        monkeypatch.delenv("SUROGATE_TRAIN_QSA", raising=False)
        with pytest.warns(UserWarning, match="trains dense"):
            ops = _module(_compile("Qwen4MoeForCausalLM", cfg))["forward"]["operations"]
        assert not [o for o in ops if o.get("kernel_type") == "qsa_select"]
        monkeypatch.setenv("SUROGATE_TRAIN_QSA", "1")
        with pytest.raises(Exception, match="no training kernels"):
            raw = compile_model_for_hf("Qwen4MoeForCausalLM", cfg)
            result = json.loads(raw) if isinstance(raw, str) else raw
            assert result.get("success"), str(result.get("errors"))
        monkeypatch.setenv("SUROGATE_TRAIN_QSA", "1")
        ops = _module(_compile("Qwen4MoeForCausalLM", {"architectures": ["Qwen4MoeForCausalLM"],
                                                       **_qsa_text_config()}))["forward"]["operations"]
        assert [o for o in ops if o.get("kernel_type") == "qsa_select"]
        monkeypatch.setenv("SUROGATE_TRAIN_QSA", "on")
        with pytest.raises(Exception, match="must be 0, 1 or unset"):
            raw = compile_model_for_hf("Qwen4MoeForCausalLM", cfg)
            result = json.loads(raw) if isinstance(raw, str) else raw
            assert result.get("success"), str(result.get("errors"))

    def test_causal_names(self):
        cfg = {"architectures": ["Qwen4MoeForCausalLM"], **_mini_text_config()}
        mapping = _module(_compile("Qwen4MoeForCausalLM", cfg)).get("hf_mapping") or {}
        assert mapping.get("embedding") == "model.embed_tokens.weight"


@pytest.fixture(scope="module")
def release():
    from surogate.dsl.ir_builder import _checkpoint_tensor_names, build_dsl_ir_for_model

    ir = json.loads(build_dsl_ir_for_model(str(RELEASE)))
    names = _checkpoint_tensor_names(str(RELEASE))
    config = json.loads((RELEASE / "config.json").read_text())
    return ir, names, config


@needs_release
class TestQwen4MoeRelease:
    def test_geometry(self, release):
        ir, _, _ = release
        cfg = _module(ir).get("config") or {}
        assert (cfg.get("d_model"), cfg.get("n_layers")) == (2048, 40)
        assert (cfg.get("num_experts"), cfg.get("num_experts_per_tok")) == (256, 8)
        assert (cfg.get("n_mamba_blocks"), cfg.get("n_ple_mamba_blocks"), cfg.get("n_attn_blocks")) == (29, 1, 10)
        assert cfg.get("ple_layer") == 1
        assert (cfg.get("hc_count"), cfg.get("hc_lowrank")) == (4, 256)
        assert cfg.get("linear_num_value_heads") == 32 and cfg.get("rotary_dim") == 64

    def test_every_mapped_weight_is_in_the_checkpoint(self, release):
        ir, names, config = release
        mod = _module(ir)
        n_layers = (mod.get("config") or {}).get("n_layers")
        layer_types = config["text_config"]["layer_types"]
        missing = []
        for key, spec in (mod.get("hf_mapping") or {}).items():
            for source in _sources(spec):
                if source.endswith(".bias") or source.startswith("{prefix}"):
                    continue  # attention_bias is false; the output mix declares no inject weight
                layers = range(n_layers) if "{layer}" in source else [None]
                hits = sum(
                    1
                    for layer in layers
                    if (n := source.replace("{layer}", str(layer)).replace("{expert}", "0")) in names
                    or f"{n}_packed" in names
                )
                if hits == 0:
                    missing.append(f"{key}: {source}")
        assert not missing, missing
        # Attention weights exist on the 10 full-attention layers, GDN weights on the other 30.
        full = [i for i, t in enumerate(layer_types) if t == "full_attention"]
        assert full == list(range(3, 40, 4))

    def test_per_expert_tensors_map_to_stacked_experts(self, release):
        ir, names, _ = release
        mapping = _module(ir).get("hf_mapping") or {}
        stacked = {k: v for k, v in mapping.items() if isinstance(v, dict) and v.get("type") == "stack_experts"}
        assert stacked, "the release's per-expert tensors must be mapped as stack_experts"
        gate_up = [v for k, v in stacked.items() if k.endswith("experts_gate_up")]
        down = [v for k, v in stacked.items() if k.endswith("experts_down")]
        assert gate_up and down and all(v.get("fuse_gate_up") for v in gate_up)
        for layer in (0, 39):
            for e in (0, 255):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    base = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}"
                    for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                        assert f"{base}.{suffix}" in names

    def test_quantization_reads_as_prequantized_nvfp4(self, release):
        pytest.importorskip("transformers")
        from surogate.core.model.hf_config import HfConfigFactory

        ir, _, config = release
        info = HfConfigFactory.get_quant_info(config)
        assert info and info["quant_method"] == "prequant_nvfp4" and info["quant_bits"] == 4
        ignore = info["modules_to_not_convert"]
        assert ignore == config["quantization_config"]["ignore"]
        # Every non-expert weight the graph loads is on the ignore list (loaded as stored, BF16); no expert is.
        _, names, _ = release
        mapping = _module(ir).get("hf_mapping") or {}
        wrong = []
        for key, spec in mapping.items():
            for source in _sources(spec):
                if source.endswith(".bias") or source.startswith("{prefix}"):
                    continue
                for layer in range(40) if "{layer}" in source else [None]:
                    name = source.replace("{layer}", str(layer)).replace("{expert}", "0")
                    if name not in names or "norm" in name.rsplit(".", 2)[-2]:
                        continue  # attention names on GDN layers and the reverse; 1-D gammas are never quantized
                    if _glob_ignored(name, ignore) == (".mlp.experts." in name):
                        wrong.append(name)
        assert not wrong, wrong[:10]


def test_other_mixed_precision_algorithms_are_refused():
    """Made-up quantization configs (no release needed)."""
    pytest.importorskip("transformers")
    from surogate.core.model.hf_config import HfConfigFactory

    q = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"a.mlp.experts": {"quant_algo": "NVFP4"}, "a.self_attn": {"quant_algo": "W8A8"}},
        "ignore": [],
    }
    assert (HfConfigFactory.get_quant_info({"quantization_config": q}) or {}).get("quant_method") != (
        "prequant_nvfp4"
    )
    q["quantized_layers"] = {"a.mlp.experts": {"quant_algo": "NVFP4"}, "a.ple.ngram_embedding": {"quant_algo": "FP8"}}
    assert HfConfigFactory.get_quant_info({"quantization_config": q})["quant_method"] == "prequant_nvfp4"


class TestRemoteCodeGuardSynthetic:
    """The guard on made-up checkpoint directories (no release needed). Nothing in them is ever imported."""

    @staticmethod
    def _shipped_tokenizer(model_dir: Path, model_type: str) -> None:
        (model_dir / "config.json").write_text(json.dumps({"model_type": model_type}))
        (model_dir / "tokenizer_config.json").write_text(
            json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_x.XTokenizer", None]}})
        )
        (model_dir / "tokenization_x.py").write_text("raise SystemExit('checkpoint code must not run')\n")

    def test_qwen4_shipped_module_is_refused(self, tmp_path, monkeypatch):
        from surogate.core.model.registry import check_no_remote_code, remote_code_entries

        self._shipped_tokenizer(tmp_path, "qwen4_moe")
        monkeypatch.delenv("SUROGATE_ALLOW_REMOTE_CODE", raising=False)
        assert remote_code_entries(str(tmp_path)) == ["tokenizer_config.json: tokenization_x.XTokenizer"]
        with pytest.raises(RuntimeError, match="ships Python"):
            check_no_remote_code(str(tmp_path))
        monkeypatch.setenv("SUROGATE_ALLOW_REMOTE_CODE", "1")
        check_no_remote_code(str(tmp_path))

    def test_other_model_types_keep_their_loading_unless_strict(self, tmp_path, monkeypatch):
        from surogate.core.model.registry import check_no_remote_code

        self._shipped_tokenizer(tmp_path, "nemotron_h")
        monkeypatch.delenv("SUROGATE_ALLOW_REMOTE_CODE", raising=False)
        check_no_remote_code(str(tmp_path))
        monkeypatch.setenv("SUROGATE_ALLOW_REMOTE_CODE", "0")
        with pytest.raises(RuntimeError, match="ships Python"):
            check_no_remote_code(str(tmp_path))

    def test_code_of_another_repo_is_refused(self, tmp_path, monkeypatch):
        from surogate.core.model.registry import check_no_remote_code, remote_code_entries

        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "qwen4_moe", "auto_map": {"AutoConfig": "org/repo--configuration_x.XConfig"}})
        )
        monkeypatch.delenv("SUROGATE_ALLOW_REMOTE_CODE", raising=False)
        assert remote_code_entries(str(tmp_path)) == ["config.json: org/repo--configuration_x.XConfig"]
        with pytest.raises(RuntimeError, match="ships Python"):
            check_no_remote_code(str(tmp_path))

    def test_hub_ids(self, monkeypatch):
        """A name that is not a local directory: refused for a Qwen4 config and under the strict policy, left to
        transformers otherwise. The Hub download is replaced; nothing goes to the network."""
        import surogate.core.model.registry as registry

        types = {"org/qwen4-like": "qwen4_moe", "org/other": "llama"}
        monkeypatch.setattr(registry, "_hub_model_type", lambda repo: types.get(repo))
        monkeypatch.delenv("SUROGATE_ALLOW_REMOTE_CODE", raising=False)
        with pytest.raises(RuntimeError, match="not a local directory"):
            registry.check_no_remote_code("org/qwen4-like")
        registry.check_no_remote_code("org/other")
        registry.check_no_remote_code("org/unknown")
        monkeypatch.setenv("SUROGATE_ALLOW_REMOTE_CODE", "0")
        with pytest.raises(RuntimeError, match="not a local directory"):
            registry.check_no_remote_code("org/other")
        monkeypatch.setenv("SUROGATE_ALLOW_REMOTE_CODE", "1")
        registry.check_no_remote_code("org/qwen4-like")

    def test_directory_without_code_passes(self, tmp_path, monkeypatch):
        from surogate.core.model.registry import check_no_remote_code, remote_code_entries

        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
        # An auto_map entry whose module is not in the directory is not shipped code.
        (tmp_path / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": ["missing.T", None]}}))
        monkeypatch.setenv("SUROGATE_ALLOW_REMOTE_CODE", "0")
        assert remote_code_entries(str(tmp_path)) == []
        check_no_remote_code(str(tmp_path))


@needs_release
class TestRemoteCodeGuard:
    def test_release_dir_is_refused(self, monkeypatch):
        from surogate.core.model.registry import check_no_remote_code, remote_code_entries

        monkeypatch.delenv("SUROGATE_ALLOW_REMOTE_CODE", raising=False)
        entries = remote_code_entries(str(RELEASE))
        assert any("tokenization_qwen4" in e for e in entries)
        with pytest.raises(RuntimeError, match="ships Python"):
            check_no_remote_code(str(RELEASE))
        monkeypatch.setenv("SUROGATE_ALLOW_REMOTE_CODE", "1")
        check_no_remote_code(str(RELEASE))

    @pytest.mark.skipif(not (TRAIN_VIEW / "config.json").is_file(), reason="trainer view not on disk")
    def test_trainer_view_is_clean(self, monkeypatch):
        from surogate.core.model.registry import check_no_remote_code, remote_code_entries

        monkeypatch.delenv("SUROGATE_ALLOW_REMOTE_CODE", raising=False)
        assert remote_code_entries(str(TRAIN_VIEW)) == []
        check_no_remote_code(str(TRAIN_VIEW))
        assert not list(TRAIN_VIEW.glob("*.py"))
