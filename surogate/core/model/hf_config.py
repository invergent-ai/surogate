import json
import os
from typing import Any

import torch
from transformers import PretrainedConfig

from surogate.utils.utils import deep_getattr


def _modelopt_mixed_nvfp4(quantization_config: dict[str, Any]) -> bool:
    """Whether a ModelOpt MIXED_PRECISION config quantizes its linears as NVFP4 only.

    `quantized_layers` maps each quantized module to its algorithm. Every entry must be NVFP4, except
    embedding tables (a Qwen4 release stores its PLE n-gram table as FP8: not a linear, and loaded by the model's
    own n-gram layer, never by the qlora loader). Any other algorithm makes the answer False, so such a checkpoint
    is refused rather than misread.
    """
    layers = quantization_config.get("quantized_layers")
    if not isinstance(layers, dict) or not layers:
        return False
    nvfp4 = 0
    for name, entry in layers.items():
        algo = entry.get("quant_algo") if isinstance(entry, dict) else None
        if algo == "NVFP4":
            nvfp4 += 1
        elif "embedding" not in str(name):
            return False
    return nvfp4 > 0


class HfConfigFactory:
    llm_keys = ["language_config", "llm_config", "text_config"]
    vision_keys = ["vit_config", "vision_config", "audio_config"]

    @staticmethod
    def get_torch_dtype(config: PretrainedConfig | dict[str, Any], quant_info: dict[str, Any]) -> torch.dtype | None:
        # transformers 5 writes the weights' dtype as `dtype` (e.g. Qwen4's text_config); older configs `torch_dtype`.
        for key in ["torch_dtype", "dtype", "params_dtype"]:
            torch_dtype = HfConfigFactory.get_config_attr(config, key)
            if torch_dtype is not None:
                break
        torch_dtype = HfConfigFactory.to_torch_dtype(torch_dtype)
        if torch_dtype is None:
            torch_dtype = quant_info.get("torch_dtype")
        return torch_dtype

    @staticmethod
    def is_moe_model(config) -> bool:
        if "Moe" in config.__class__.__name__:
            return True
        for key in ["num_experts", "num_experts_per_tok", "moe_intermediate_size"]:
            if HfConfigFactory.get_config_attr(config, key):
                return True
        return False

    @staticmethod
    def is_multimodal(config) -> bool:
        if isinstance(config, dict):
            keys = config.keys()
        elif isinstance(config, PretrainedConfig):
            keys = dir(config)
        else:
            keys = []
        keys = set(keys)
        for key in HfConfigFactory.llm_keys + HfConfigFactory.vision_keys + ["thinker_config"]:
            if key in keys:
                return True
        return False

    @staticmethod
    def get_max_model_len(config: PretrainedConfig | dict[str, Any]) -> int | None:
        """Get the max length supported by the model"""
        INF = int(1e9)
        max_model_len = INF

        possible_keys = [
            "seq_length",  # qwen, chatglm
            "max_position_embeddings",  # qwen1.5, llama2
            "n_positions",  # polylm, phi-2
            "model_max_length",  # baichuan2
            # others
            "seq_len",
            "max_seq_len",
            "max_sequence_length",
            "max_seq_length",
        ]
        for key in possible_keys:
            max_len_key = HfConfigFactory.get_config_attr(config, key)
            if max_len_key is not None:
                max_model_len = min(max_model_len, max_len_key)
        if max_model_len == INF:
            max_model_len = None
        return max_model_len

    @staticmethod
    def set_max_model_len(config: PretrainedConfig | dict[str, Any], value: int):
        """Set the max length supported by the model"""

        possible_keys = [
            "seq_length",  # qwen, chatglm
            "max_position_embeddings",  # qwen1.5, llama2
            "n_positions",  # polylm, phi-2
            "model_max_length",  # baichuan2
            # others
            "seq_len",
            "max_seq_len",
            "max_sequence_length",
            "max_seq_length",
        ]
        for key in possible_keys:
            max_len_value = HfConfigFactory.get_config_attr(config, key)
            if max_len_value is not None:
                HfConfigFactory.set_config_attr(config, key, value)

    @staticmethod
    def get_quant_info(config: PretrainedConfig | dict[str, Any]) -> dict[str, Any] | None:
        """Get quant_method, quant_bits, dtype. not support hqq/eetq now, support awq/gptq/bnb/aqlm"""
        if isinstance(config, dict):
            quantization_config = config.get("quantization_config")
        else:
            quantization_config = getattr(config, "quantization_config", None)
        if quantization_config is None:
            return
        quantization_config = dict(quantization_config)
        quant_method = quantization_config.get("quant_method")
        res = {}
        if quant_method in {"gptq", "awq", "aqlm"}:
            res["quant_method"] = quant_method
            res["torch_dtype"] = torch.float16
            quant_bits = quantization_config.get("bits")
            if quant_bits is not None:
                res["quant_bits"] = quant_bits
        elif quant_method == "bitsandbytes":
            load_in_4bit = quantization_config.get("_load_in_4bit") or quantization_config.get("load_in_4bit")
            load_in_8bit = quantization_config.get("_load_in_8bit") or quantization_config.get("load_in_8bit")
            bnb_4bit_compute_dtype = quantization_config.get("bnb_4bit_compute_dtype")
            if load_in_4bit:
                # BnB 4-bit NF4 pre-quantized: packed NF4 + per-block absmax in safetensors
                res["quant_method"] = "prequant_bnb_nf4"
                res["quant_bits"] = 4
                res["bnb_double_quant"] = quantization_config.get("bnb_4bit_use_double_quant", False)
                res["bnb_quant_type"] = quantization_config.get("bnb_4bit_quant_type", "nf4")
                # BnB uses llm_int8_skip_modules for modules to keep in full precision
                skip_modules = quantization_config.get("llm_int8_skip_modules", [])
                if skip_modules:
                    res["modules_to_not_convert"] = skip_modules
            elif load_in_8bit:
                res["quant_method"] = "bnb"
                res["quant_bits"] = 8
            else:
                res["quant_method"] = "bnb"
            res["torch_dtype"] = HfConfigFactory.to_torch_dtype(bnb_4bit_compute_dtype)
        elif quant_method == "hqq":
            res["quant_method"] = quant_method
            res["quant_bits"] = quantization_config["quant_config"]["weight_quant_params"]["nbits"]
        elif quant_method == "fp8":
            # Fine-grained FP8 (e.g., DeepSeek-V3/R1): per-block (128x128) FP8 E4M3
            res["quant_method"] = "prequant_fp8"
            res["quant_bits"] = 8
            res["weight_block_size"] = quantization_config.get("weight_block_size", [128, 128])
            res["modules_to_not_convert"] = quantization_config.get(
                "modules_to_not_convert", quantization_config.get("ignore", [])
            )
        elif quant_method == "modelopt":
            quant_algo = quantization_config.get("quant_algo", "")
            if quant_algo == "MIXED_PRECISION" and _modelopt_mixed_nvfp4(quantization_config):
                # ModelOpt MIXED_PRECISION whose quantized linears are all NVFP4 (e.g. a release with NVFP4 routed
                # experts and BF16 everything else). Non-linear FP8 entries -- the PLE n-gram table of a Qwen4
                # release -- are not weights the qlora loader reads; the model that owns them does.
                res["quant_method"] = "prequant_nvfp4"
                res["quant_bits"] = 4
                res["modules_to_not_convert"] = quantization_config.get(
                    "ignore", quantization_config.get("modules_to_not_convert", [])
                )
            elif quant_algo == "NVFP4":
                # NVIDIA ModelOpt NVFP4: packed FP4 + FP8 block scales + FP32 global
                res["quant_method"] = "prequant_nvfp4"
                res["quant_bits"] = 4
                res["modules_to_not_convert"] = quantization_config.get(
                    "ignore", quantization_config.get("modules_to_not_convert", [])
                )
            else:
                res["quant_method"] = quant_method
        elif quant_method == "mxfp4":
            # Microscaling FP4: packed FP4 E2M1 + E8M0 shared exponents per 32 elements
            res["quant_method"] = "prequant_mxfp4"
            res["quant_bits"] = 4
            res["modules_to_not_convert"] = quantization_config.get(
                "modules_to_not_convert", quantization_config.get("ignore", [])
            )
        elif quant_method == "compressed-tensors":
            # llm-compressor exports. The config declares per-module schemes
            # (config_groups with targets, plus ignore, both allowing "re:"
            # regexes), so there is no single bit width or skip list to report
            # here: the summary is the first group's weight arguments, and the
            # per-module answer is quant_schemes.resolve_checkpoint(model_dir).
            # `ignore` is deliberately NOT copied into modules_to_not_convert --
            # that list is matched as globs downstream, which would misread the
            # regex entries.
            res["quant_method"] = "compressed-tensors"
            res["format"] = quantization_config.get("format")
            groups = quantization_config.get("config_groups") or {}
            first = next(iter(groups.values()), None) if isinstance(groups, dict) else None
            weights = (first or {}).get("weights") if isinstance(first, dict) else None
            if isinstance(weights, dict):
                if weights.get("num_bits") is not None:
                    res["quant_bits"] = weights["num_bits"]
                res["weight_strategy"] = weights.get("strategy")
                res["weight_group_size"] = weights.get("group_size")
            # An NVFP4 group (e.g. the routed experts of our NVFP4 export, beside per-channel FP8 dense layers) loads
            # as a pre-quantized NVFP4 base. The prequant loader takes every other module as the checkpoint stores
            # it: per-channel FP8 stays FP8 (codes + row scales), BF16 loads full precision.
            if isinstance(groups, dict) and any(
                isinstance(g, dict) and g.get("format") == "nvfp4-pack-quantized" for g in groups.values()
            ):
                res["quant_method"] = "prequant_nvfp4"
                res["nvfp4_format"] = "compressed-tensors"
                res["quant_bits"] = 4
        elif quant_method is not None:
            res["quant_method"] = quant_method
        return res or None

    @staticmethod
    def get_quant_info_from_hf_quant_config(model_dir: str) -> dict[str, Any] | None:
        """Fallback: read quantization info from hf_quant_config.json (ModelOpt convention).

        Some ModelOpt-quantized models (e.g., Nemotron NVFP4) store quantization
        metadata in a separate hf_quant_config.json instead of config.json.
        """
        # Try local path first
        path = os.path.join(model_dir, "hf_quant_config.json")
        if not os.path.isfile(path):
            # Try resolving from HuggingFace Hub cache
            try:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(model_dir, filename="hf_quant_config.json")
            except Exception:
                return None

        try:
            with open(path) as f:
                data = json.load(f)
        except Exception:
            return None

        quant = data.get("quantization", {})
        quant_algo = quant.get("quant_algo", "")
        if quant_algo == "NVFP4":
            return {
                "quant_method": "prequant_nvfp4",
                "quant_bits": 4,
                "modules_to_not_convert": quant.get("exclude_modules", []),
            }
        elif quant_algo == "FP8":
            return {
                "quant_method": "prequant_fp8",
                "quant_bits": 8,
                "modules_to_not_convert": quant.get("exclude_modules", []),
            }
        return None

    @staticmethod
    def to_torch_dtype(torch_dtype: str | torch.dtype | None) -> torch.dtype | None:
        if torch_dtype is None:
            return None
        if isinstance(torch_dtype, str):
            torch_dtype = getattr(torch, torch_dtype)
        return torch_dtype

    @staticmethod
    def get_config_attr(
        config: PretrainedConfig | dict[str, Any], attr_name: str, include_vit: bool = False
    ) -> Any | None:
        """Get the value of the attribute named attr_name."""
        attrs = HfConfigFactory._get_config_attrs(config, attr_name, include_vit)
        if len(attrs) == 0:
            return None
        else:
            return attrs[0][1]

    @staticmethod
    def set_config_attr(
        config: PretrainedConfig | dict[str, Any],
        attr_name: str,
        value: Any,
        include_vit: bool = False,
        ensure_set: bool = True,
    ) -> int:
        """Set all the attr_name attributes to value."""
        attrs = HfConfigFactory._get_config_attrs(config, attr_name, include_vit)
        if ensure_set and len(attrs) == 0:
            attrs.append((config, None))
        for config, _ in attrs:
            if isinstance(config, dict):
                config[attr_name] = value
            else:
                setattr(config, attr_name, value)
        return len(attrs)

    @staticmethod
    def set_model_config_attr(model, attr_name: str, value: Any) -> None:
        for module in model.modules():
            if getattr(module, "config", None) and getattr(module.config, attr_name, value) != value:
                setattr(module.config, attr_name, value)

    @staticmethod
    def _get_config_attrs(
        config: PretrainedConfig | dict[str, Any],
        attr_name: str,
        include_vit: bool = False,
        parent_key: str | None = None,
    ) -> list[tuple[PretrainedConfig, Any]]:
        res = []
        if isinstance(config, dict):
            keys = config.keys()
        elif isinstance(config, PretrainedConfig):
            keys = dir(config)
        else:
            return []
        config_keys = [None, "language_config", "llm_config", "text_config"]
        if include_vit:
            config_keys += ["vit_config", "vision_config", "audio_config"]
        if attr_name in keys and parent_key in config_keys:
            res.append((config, deep_getattr(config, attr_name)))

        for k in keys:
            if k.endswith("_config"):
                if isinstance(config, dict):
                    v = config[k]
                else:
                    v = getattr(config, k)
                res += HfConfigFactory._get_config_attrs(v, attr_name, include_vit, k)
        return res
