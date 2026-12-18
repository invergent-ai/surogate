"""Prepare a Realtime1-Mini-ATD checkpoint (Fish Audio) for the native turn-detection server.

Preparation reads only the checkpoint's JSON files and hashes its weights: the model's own
Python files are never imported or run. The prepared directory holds `turns.json` and links to
the files the server reads (config, mel calibration, weights, tokenizer, license).
"""

import hashlib
import json
import os
import re
from pathlib import Path

from filelock import FileLock

_VERSION = 2
_ARCHITECTURE = "FishAtdForConditionalGeneration"
# The files the server reads, and the license files that travel with the weights.
_PATTERNS = (
    "config.json",
    "mel_calibration.json",
    "model.safetensors.index.json",
    "*.safetensors",
    "tokenizer.json",
    "SHA256SUMS",
    "LICENSE",
    "NOTICE",
)
_TURN_TOKENS = (
    "<|background_user_silent|>",
    "<|background_user_speak|>",
    "<|background_third_party|>",
    "<|user_turn_taken|>",
    "<|user_backchannel|>",
    "<|user_turn_end_eager|>",
    "<|user_turn_resumed|>",
    "<|user_turn_end|>",
)
_TEXT = {
    "hidden_size": 2560,
    "num_hidden_layers": 32,
    "intermediate_size": 9216,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "full_attention_interval": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "vocab_size": 252288,
    "attn_output_gate": True,
    "use_qk_norm": True,
    "rotary_interleaved": False,
    "tie_word_embeddings": True,
}
_ENCODER = {
    "d_model": 1280,
    "encoder_layers": 32,
    "encoder_attention_heads": 20,
    "encoder_ffn_dim": 5120,
    "downsample_hidden_size": 480,
    "num_mel_bins": 128,
    "output_dim": 2560,
    "pe_mode": "rope",
    "attention_segment_mode": "sample",
    "chunk_frames": 300,
    "chunk_encoder_frames": [35, 39],
}
_TURNS = {
    "chunk_duration_sec": 0.32,
    "tokens_per_chunk": 8,
    "audio_slots_per_chunk": 4,
    "feedback": "none",
    "turn_token_names": list(_TURN_TOKENS),
}


def _validate(config: dict, tokenizer: dict | None) -> None:
    """Refuse a checkpoint other than Realtime1-Mini-ATD: geometry and special-token ids."""
    if config.get("architectures") != [_ARCHITECTURE] or config.get("model_type") != "fish_atd":
        raise ValueError(f"not a Realtime1-Mini-ATD checkpoint: architectures {config.get('architectures')!r}")
    for section, expected in (("text_config", _TEXT), ("audio_encoder_config", _ENCODER), ("turn_detection", _TURNS)):
        values = config.get(section)
        if not isinstance(values, dict):
            raise ValueError(f"config.json lacks {section}")
        for key, value in expected.items():
            if values.get(key) != value:
                raise ValueError(f"unsupported turn-detection checkpoint: {section}.{key} = {values.get(key)!r}")
    rope = config["text_config"].get("rope_parameters") or {}
    if rope.get("partial_rotary_factor") != 0.25 or rope.get("rope_theta") != 1e7:
        raise ValueError("unsupported turn-detection checkpoint: text_config.rope_parameters")
    turns = config["turn_detection"]
    states = turns.get("state_token_ids") or {}
    named = dict(zip(_TURN_TOKENS, turns.get("turn_token_ids") or []))
    if len(named) != len(_TURN_TOKENS):
        raise ValueError("turn_detection.turn_token_ids must hold 8 ids")
    named.update({
        "<|asst_playing|>": states.get("playing"),
        "<|asst_idle|>": states.get("idle"),
        "<|turn_slot|>": turns.get("turn_slot_token_id"),
    })
    ids = {
        "audio_start_token_id": turns.get("audio_start_token_id"),
        "audio_end_token_id": turns.get("audio_end_token_id"),
        "audio_pad_token_id": turns.get("audio_pad_token_id"),
    }
    vocab = _TEXT["vocab_size"]
    for name, value in [*named.items(), *ids.items()]:
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < vocab:
            raise ValueError(f"turn_detection: {name} is not a token id: {value!r}")
    if tokenizer is not None:
        added = {token.get("content"): token.get("id") for token in tokenizer.get("added_tokens", [])}
        for name, value in named.items():
            if added.get(name) != value:
                raise ValueError(f"tokenizer.json gives {name} the id {added.get(name)!r}, config.json {value}")
        for token, key in (("<|audio_start|>", "audio_start_token_id"), ("<|audio_end|>", "audio_end_token_id"),
                           ("<|audio_pad|>", "audio_pad_token_id")):
            if token in added and added[token] != ids[key]:
                raise ValueError(f"tokenizer.json gives {token} the id {added[token]!r}, config.json {ids[key]}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _weights(root: Path) -> list[str]:
    index = root / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    elif (root / "model.safetensors").is_file():
        shards = ["model.safetensors"]
    else:
        raise ValueError(f"{root} holds no safetensors weights")
    for shard in shards:
        if "/" in shard or shard.startswith(".") or not shard.endswith(".safetensors") or not (root / shard).is_file():
            raise ValueError(f"missing or invalid weight shard: {shard}")
    return shards


def _read_sums(path: Path) -> dict[str, str]:
    """SHA256SUMS in the GNU format (`hash  name`, `hash *name`) or the BSD one (`SHA256 (name) = hash`)."""
    sums = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("SHA256 (") and ") = " in line:
            name, digest = line[len("SHA256 ("):].rsplit(") = ", 1)
        else:
            digest, _, name = line.partition(" ")
            name = name.strip().lstrip("*")
        name = name.removeprefix("./")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", digest) or not name:
            raise ValueError(f"SHA256SUMS: cannot read the line {line!r}")
        sums[name] = digest.lower()
    return sums


def _resolve(model: str) -> Path:
    path = Path(model).expanduser()
    if path.exists():
        if not path.is_dir() or not (path / "config.json").is_file():
            raise ValueError("a turn-detection model is a directory holding config.json")
        return path.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, allow_patterns=list(_PATTERNS)))


def ensure_turns_weights(model: str, *, reuse_cache: bool = True, echo=print) -> Path:
    """Resolve, check and link a checkpoint into the serve cache; returns the prepared directory."""
    path = Path(model).expanduser()
    if path.is_dir() and (path / "turns.json").is_file():
        return path
    root = _resolve(model)
    config = json.loads((root / "config.json").read_text())
    tokenizer_path = root / "tokenizer.json"
    tokenizer = json.loads(tokenizer_path.read_text()) if tokenizer_path.is_file() else None
    _validate(config, tokenizer)
    shards = _weights(root)
    files = ["config.json", *shards]
    files += [
        name
        for name in ("mel_calibration.json", "model.safetensors.index.json", "tokenizer.json", "LICENSE", "NOTICE")
        if (root / name).is_file()
    ]
    # Files are identified by what the cache entry links to; a changed file is a new entry.
    identity = [(name, (root / name).stat().st_size, (root / name).stat().st_mtime_ns) for name in files]
    key = hashlib.sha256(json.dumps([_VERSION, str(root), identity]).encode()).hexdigest()[:24]
    cache = Path(os.environ.get("SUROGATE_SERVE_CACHE", Path.home() / ".cache/surogate/serve"))
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"turns-{key}"
    with FileLock(str(target) + ".lock"):
        if reuse_cache and (target / "turns.json").is_file():
            return target
        sums = {}
        if (root / "SHA256SUMS").is_file():
            sums = _read_sums(root / "SHA256SUMS")
            # Every file the server will read must be listed: an unlisted one would go unchecked.
            unlisted = [name for name in files if name not in sums]
            if unlisted:
                raise ValueError(f"SHA256SUMS does not list {', '.join(unlisted)}")
            echo("surogate serve: checking the turn-detection checkpoint against SHA256SUMS")
            for name in files:
                if _sha256(root / name) != sums[name]:
                    raise ValueError(f"{name} does not match SHA256SUMS")
        else:
            echo("surogate serve: the checkpoint has no SHA256SUMS; its files are not hash-checked")
        staging = cache / f".turns-{key}.{os.getpid()}"
        if staging.exists():
            for entry in staging.iterdir():
                entry.unlink()
            staging.rmdir()
        staging.mkdir()
        for name in files:
            (staging / name).symlink_to(root / name)
        (staging / "turns.json").write_text(json.dumps({
            "version": _VERSION,
            "model": model,
            "source": str(root),
            "architecture": _ARCHITECTURE,
            "files": {name: sums.get(name) for name in files},
        }, indent=1) + "\n")
        if target.exists():
            for entry in target.iterdir():
                entry.unlink()
            target.rmdir()
        staging.rename(target)
    return target
