"""Model registry — loads model config and tokenizer from HuggingFace.

All model metadata (is_multimodal, is_moe, dtype, etc.) is derived directly
from config.json via HfConfigFactory.  No MODEL_MAPPING or chat-template
registration is needed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from surogate.utils.logger import get_logger

logger = get_logger()


#: JSON files whose ``auto_map`` makes transformers import Python shipped with the checkpoint.
_AUTO_MAP_FILES = (
    "config.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def remote_code_entries(model_dir: str) -> list[str]:
    """The checkpoint-shipped Python a transformers load of ``model_dir`` would import.

    One entry per ``auto_map`` value of the model directory's JSON configs whose module file lies in the directory
    (``tokenization_qwen4.Qwen4Tokenizer`` -> ``tokenization_qwen4.py``), and one per value that names code in
    another Hub repository (``org/repo--module.Class``: transformers downloads and imports it). Empty for a
    directory without such code.
    """
    import json

    if not os.path.isdir(model_dir):
        return []
    found = []
    for name in _AUTO_MAP_FILES:
        path = os.path.join(model_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            with open(path) as f:
                auto_map = (json.load(f) or {}).get("auto_map") or {}
        except (OSError, ValueError):
            continue
        values = []
        for value in auto_map.values():
            values.extend(value if isinstance(value, (list, tuple)) else [value])
        for value in values:
            if not isinstance(value, str):
                continue
            if "--" in value:
                found.append(f"{name}: {value}")
                continue
            module = value.rsplit(".", 1)[0]
            if os.path.isfile(os.path.join(model_dir, module.replace(".", os.sep) + ".py")):
                found.append(f"{name}: {value}")
    return found


#: Model types whose checkpoints ship Python the trainer never needs (Qwen4: its tokenizer and processor; the
#: release also carries the tokenizer as tokenizer.json). Refused by default; see check_no_remote_code. These
#: types also have no transformers class to rely on: _load_config reads their config.json as a plain config.
#: NemoChonk-Nano (``nemochonk``) is trained from a view of its Mistral-format release
#: (scripts/nemochonk_training_view.py) whose model_type no transformers version knows.
_REFUSE_REMOTE_CODE_MODEL_TYPES = frozenset({"qwen4", "qwen4_moe", "qwen4_moe_text", "nemochonk"})


def _config_model_type(model_dir: str) -> str | None:
    import json

    try:
        with open(os.path.join(model_dir, "config.json")) as f:
            value = (json.load(f) or {}).get("model_type")
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, str) else None


def _hub_model_type(repo_id: str) -> str | None:
    """model_type of a Hub repository's config.json (fetched alone, or read from the local cache); None if it
    cannot be read."""
    import json

    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id, "config.json")
        with open(path) as f:
            value = (json.load(f) or {}).get("model_type")
    except Exception:  # noqa: BLE001 -- not a repository id, offline, gated: the type is unknown
        return None
    return value if isinstance(value, str) else None


def check_no_remote_code(model_dir: str) -> None:
    """Refuse a model directory whose configs would make transformers run Python shipped with it.

    Our loads pass ``trust_remote_code=True``; with a checkpoint that maps its tokenizer, processor or config to
    its own ``*.py`` (or to another Hub repository's code) that means executing third-party code on the training
    host. Train from a directory without those files and ``auto_map`` entries (for example a copy of the
    checkpoint's configs with the shards linked).

    ``SUROGATE_ALLOW_REMOTE_CODE``: ``1`` never refuses (code you have reviewed); ``0`` refuses every such
    directory; unset refuses it for the model types in ``_REFUSE_REMOTE_CODE_MODEL_TYPES`` and leaves other
    checkpoints to transformers' remote-code loading, as before.
    """
    policy = os.environ.get("SUROGATE_ALLOW_REMOTE_CODE")
    if policy == "1":
        return
    if not os.path.isdir(model_dir):
        # A Hub repository id: transformers would fetch the repository's code and run it. Nothing here can see
        # which Python the repository ships, so refuse it under the strict policy, and for the model types above
        # whenever their config.json (only that file is fetched; nothing is imported) names one of them.
        if policy == "0" or _hub_model_type(model_dir) in _REFUSE_REMOTE_CODE_MODEL_TYPES:
            raise RuntimeError(
                f"{model_dir} is not a local directory, so the Python its repository ships cannot be checked. "
                "Download it, load it from a directory without the auto_map entries and *.py files, "
                "or set SUROGATE_ALLOW_REMOTE_CODE=1 after reviewing that code."
            )
        return
    if policy != "0" and _config_model_type(model_dir) not in _REFUSE_REMOTE_CODE_MODEL_TYPES:
        return
    entries = remote_code_entries(model_dir)
    if entries:
        raise RuntimeError(
            f"{model_dir} ships Python that transformers would import ({'; '.join(entries)}). "
            "Load it from a directory without the auto_map entries and *.py files, "
            "or set SUROGATE_ALLOW_REMOTE_CODE=1 after reviewing that code."
        )


@dataclass
class ModelInfo:
    """Metadata about a model, derived from config.json."""

    model_dir: str
    torch_dtype: Any  # torch.dtype
    max_model_len: int
    quant_method: str | None
    quant_bits: int | None

    rope_scaling: dict[str, Any] | None = None
    is_moe_model: bool = False
    is_multimodal: bool = False
    config: Any | None = None  # PretrainedConfig or dict
    quant_info: dict[str, Any] | None = None

    def __post_init__(self):
        self.model_name = ModelInfo.get_model_name(self.model_dir)

    @staticmethod
    def get_model_name(model_id_or_path: str) -> str | None:
        assert isinstance(model_id_or_path, str), f"model_id_or_path: {model_id_or_path}"
        model_id_or_path = model_id_or_path.rstrip("/")
        match_ = re.search("/models--.+?--(.+?)/snapshots/", model_id_or_path)
        if match_ is not None:
            return match_.group(1)
        model_name = model_id_or_path.rsplit("/", 1)[-1]
        model_name = model_name.replace("___", ".")
        return model_name

    @staticmethod
    def create(model_dir: str, quantization_config=None) -> ModelInfo:
        from transformers import AutoConfig, PretrainedConfig

        from surogate.core.model.hf_config import HfConfigFactory

        check_no_remote_code(model_dir)
        try:
            config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        except Exception:
            config = PretrainedConfig.get_config_dict(model_dir)[0]

        if quantization_config is not None:
            HfConfigFactory.set_config_attr(config, "quantization_config", quantization_config)

        quant_info = HfConfigFactory.get_quant_info(config) or {}
        if not quant_info:
            quant_info = HfConfigFactory.get_quant_info_from_hf_quant_config(model_dir) or {}
        torch_dtype = HfConfigFactory.get_torch_dtype(config, quant_info)
        max_model_len = HfConfigFactory.get_max_model_len(config)
        rope_scaling = HfConfigFactory.get_config_attr(config, "rope_scaling")
        is_moe_model = HfConfigFactory.is_moe_model(config)
        is_multimodal = HfConfigFactory.is_multimodal(config)

        return ModelInfo(
            model_dir,
            torch_dtype,
            max_model_len,
            quant_info.get("quant_method"),
            quant_info.get("quant_bits"),
            rope_scaling=rope_scaling,
            is_moe_model=is_moe_model,
            is_multimodal=is_multimodal,
            quant_info=quant_info or None,
        )


def _load_tokenizer(model_dir: str):
    """Load tokenizer (or processor for multimodal) from model_dir."""
    from transformers import AutoTokenizer

    check_no_remote_code(model_dir)
    if os.path.exists(os.path.join(model_dir, "preprocessor_config.json")):
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def _load_config(model_dir: str):
    """Load HF config from model_dir."""
    from transformers import AutoConfig, PretrainedConfig

    check_no_remote_code(model_dir)
    try:
        return AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    except (KeyError, ValueError) as exc:
        # A model_type this transformers does not know yet (e.g. `qwen4_moe` before its modeling code lands).
        # The trainer builds the model from config.json through the DSL, so a plain config object carries all
        # it needs; ModelInfo.create already falls back the same way. Only for those model types: any other
        # model keeps the AutoConfig error.
        if _config_model_type(model_dir) not in _REFUSE_REMOTE_CODE_MODEL_TYPES:
            raise
        logger.warning(f"AutoConfig cannot read {model_dir} ({exc}); using its config.json as a plain config")
        return PretrainedConfig.from_dict(PretrainedConfig.get_config_dict(model_dir)[0])


def _postprocess_config(model_info: ModelInfo, config, rope_scaling=None, max_model_len=None):
    """Apply dtype / rope / max_model_len overrides to the loaded config."""
    from surogate.core.model.hf_config import HfConfigFactory

    HfConfigFactory.set_config_attr(config, "torch_dtype", model_info.torch_dtype, include_vit=True)
    if rope_scaling:
        rope_parameters = HfConfigFactory.get_config_attr(config, "rope_parameters") or {}
        for key in ["rope_theta", "partial_rotary_factor"]:
            if rope_scaling.get(key) is None and rope_parameters.get(key) is not None:
                rope_scaling[key] = rope_parameters[key]
        HfConfigFactory.set_config_attr(config, "rope_scaling", rope_scaling)
    if max_model_len:
        HfConfigFactory.set_max_model_len(config, max_model_len)
    model_info.config = config
    return config


def _postprocess_tokenizer(tokenizer):
    """Ensure pad_token_id and eos_token_id are set. Unwrap processor to raw tokenizer."""
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer

    pad_token = tokenizer.pad_token_id
    if pad_token is None:
        pad_token = tokenizer.eos_token_id
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token_id = pad_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = pad_token
    assert tokenizer.eos_token_id is not None
    assert tokenizer.pad_token_id is not None
    return tokenizer


def safe_snapshot_download(
    model_id_or_path: str,
    revision: str | None = None,
    download_model: bool = True,
    hub_token: str | None = None,
    ignore_patterns: list[str] | None = None,
    check_local: bool = False,
    **kwargs,
) -> str:
    if check_local:
        model_suffix = model_id_or_path.rsplit("/", 1)[-1]
        if os.path.exists(model_suffix):
            model_dir = os.path.abspath(os.path.expanduser(model_suffix))
            logger.info(f"Loading the model from local path: {model_dir}")
            return model_dir

    if ignore_patterns is None:
        ignore_patterns = [
            "*.zip",
            "*.gguf",
            "*.pth",
            "*.pt",
            "consolidated*",
            "onnx/*",
            "*.safetensors.md",
            "*.msgpack",
            "*.onnx",
            "*.ot",
            "*.h5",
        ]

    if not download_model:
        ignore_patterns += ["*.bin", "*.safetensors"]

    from surogate.core.hub.huggingface import HuggingFaceHub

    hub = HuggingFaceHub()

    if model_id_or_path.startswith("~"):
        model_id_or_path = os.path.abspath(os.path.expanduser(model_id_or_path))

    model_path_to_check = "/".join(model_id_or_path.split(":", 1))
    if os.path.exists(model_id_or_path):
        model_dir = model_id_or_path
        sub_folder = None
    elif os.path.exists(model_path_to_check):
        model_dir = model_path_to_check
        sub_folder = None
    else:
        if model_id_or_path.startswith("/"):
            raise ValueError(f"path: '{model_id_or_path}' not found")
        model_id_or_path = model_id_or_path.split(":", 1)
        if len(model_id_or_path) == 1:
            model_id_or_path = [model_id_or_path[0], None]
        model_id_or_path, sub_folder = model_id_or_path
        if sub_folder is not None:
            kwargs["allow_patterns"] = [f"{sub_folder.rstrip('/')}/*"]
        model_dir = hub.download_model(model_id_or_path, revision, ignore_patterns, key=hub_token, **kwargs)
        logger.debug(f"Loading model from local path: {model_dir}")

    model_dir = os.path.abspath(os.path.expanduser(model_dir))
    if sub_folder:
        model_dir = os.path.join(model_dir, sub_folder)
    assert os.path.isdir(model_dir), f"model_dir: {model_dir}"
    return model_dir


def get_model_info_and_tokenizer(
    model_id_or_path: str,
    torch_dtype=None,
    *,
    load_model: bool = False,
    hub_token: str | None = None,
    download_model: bool | None = None,
    template_type: str | None = None,
    quantization_config=None,
    rope_scaling: dict[str, Any] | None = None,
    max_model_len: int | None = None,
    **kwargs,
) -> tuple[ModelInfo, Any]:
    """Load model info and tokenizer.

    Returns (model_info, tokenizer).
    """
    if download_model is None:
        download_model = load_model

    model_dir = safe_snapshot_download(
        model_id_or_path, check_local=True, hub_token=hub_token, download_model=download_model
    )

    model_info = ModelInfo.create(model_dir, quantization_config=quantization_config)

    if torch_dtype is None:
        from surogate.core.model.utils import get_default_torch_dtype

        torch_dtype = get_default_torch_dtype(model_info.torch_dtype)
        logger.debug(f"Setting torch_dtype: {torch_dtype}")
    model_info.torch_dtype = torch_dtype

    # Load config and apply overrides
    config = _load_config(model_dir)
    _postprocess_config(model_info, config, rope_scaling=rope_scaling, max_model_len=max_model_len)

    # Load tokenizer (unwraps processor → tokenizer if needed)
    tokenizer = _load_tokenizer(model_dir)
    tokenizer = _postprocess_tokenizer(tokenizer)

    return model_info, tokenizer
