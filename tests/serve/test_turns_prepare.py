"""Preparation of a turn-detection checkpoint (surogate/serve/turns.py), on a fake model directory."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from surogate.serve import turns

TURN_IDS = [252230, 252221, 252231, 252232, 252227, 252233, 252234, 252229]
CONFIG = {
    "architectures": ["FishAtdForConditionalGeneration"],
    "model_type": "fish_atd",
    "audio_encoder_config": {
        "d_model": 1280, "encoder_layers": 32, "encoder_attention_heads": 20, "encoder_ffn_dim": 5120,
        "downsample_hidden_size": 480, "num_mel_bins": 128, "output_dim": 2560, "pe_mode": "rope",
        "attention_segment_mode": "sample", "chunk_frames": 300, "chunk_encoder_frames": [35, 39],
    },
    "text_config": {
        "hidden_size": 2560, "num_hidden_layers": 32, "intermediate_size": 9216, "num_attention_heads": 16,
        "num_key_value_heads": 4, "head_dim": 256, "full_attention_interval": 4, "linear_num_key_heads": 16,
        "linear_num_value_heads": 32, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "vocab_size": 252288, "attn_output_gate": True, "use_qk_norm": True,
        "rotary_interleaved": False, "tie_word_embeddings": True,
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0, "rope_type": "default"},
    },
    "turn_detection": {
        "chunk_duration_sec": 0.32, "tokens_per_chunk": 8, "audio_slots_per_chunk": 4, "feedback": "none",
        "turn_token_names": list(turns._TURN_TOKENS), "turn_token_ids": TURN_IDS,
        "state_token_ids": {"playing": 252235, "idle": 252236}, "turn_slot_token_id": 252237,
        "audio_start_token_id": 248070, "audio_end_token_id": 248071, "audio_pad_token_id": 248076,
    },
}
ADDED = dict(zip(turns._TURN_TOKENS, TURN_IDS)) | {
    "<|asst_playing|>": 252235, "<|asst_idle|>": 252236, "<|turn_slot|>": 252237,
    "<|audio_start|>": 248070, "<|audio_end|>": 248071, "<|audio_pad|>": 248076,
}


def make_model(root: Path, config=CONFIG, added=ADDED, sums=True, sums_format="gnu", unlisted=()) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "config.json": json.dumps(config),
        "mel_calibration.json": json.dumps({"floor": -6.558402478694916, "norm_offset": 4.0, "norm_scale": 4.0}),
        "tokenizer.json": json.dumps({"added_tokens": [{"id": i, "content": c} for c, i in added.items()]}),
        "model.safetensors.index.json": json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                                                   "b": "model-00002-of-00002.safetensors"}}),
        "model-00001-of-00002.safetensors": "shard one",
        "model-00002-of-00002.safetensors": "shard two",
        "LICENSE": "license text",
        "NOTICE": "Built with Fish Audio",
        "modeling_fish_atd.py": "raise SystemExit('never imported')",
    }
    for name, text in files.items():
        (root / name).write_text(text)
    if sums:
        line = {
            "gnu": "{digest}  {name}",
            "binary": "{digest} *{name}",
            "dotted": "{digest}  ./{name}",
            "bsd": "SHA256 ({name}) = {digest}",
        }[sums_format]
        lines = [line.format(digest=hashlib.sha256(text.encode()).hexdigest(), name=name)
                 for name, text in files.items() if name not in unlisted]
        (root / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return root


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SUROGATE_SERVE_CACHE", str(tmp_path / "cache"))
    return tmp_path / "cache"


def test_prepares_links_and_reuses(tmp_path, cache, monkeypatch):
    model = make_model(tmp_path / "atd")
    prepared = turns.ensure_turns_weights(str(model), echo=lambda message: None)
    assert prepared.parent == cache and prepared.name.startswith("turns-")
    record = json.loads((prepared / "turns.json").read_text())
    assert record["architecture"] == "FishAtdForConditionalGeneration"
    assert set(record["files"]) == {
        "config.json", "mel_calibration.json", "model.safetensors.index.json", "tokenizer.json", "LICENSE", "NOTICE",
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
    }
    assert all(record["files"].values())  # every file was listed in SHA256SUMS and checked
    assert (prepared / "model-00001-of-00002.safetensors").resolve() == model / "model-00001-of-00002.safetensors"
    assert not (prepared / "modeling_fish_atd.py").exists()  # the model's code is never linked
    # A second start reuses the entry without hashing again; a prepared directory is taken as is.
    monkeypatch.setattr(turns, "_sha256", lambda path: pytest.fail("hashed again"))
    assert turns.ensure_turns_weights(str(model), echo=lambda message: None) == prepared
    assert turns.ensure_turns_weights(str(prepared)) == prepared


def test_no_cache_prepares_again(tmp_path, cache):
    model = make_model(tmp_path / "atd")
    first = turns.ensure_turns_weights(str(model), echo=lambda message: None)
    (first / "turns.json").write_text("{}")
    again = turns.ensure_turns_weights(str(model), reuse_cache=False, echo=lambda message: None)
    assert again == first and json.loads((again / "turns.json").read_text())["version"] == turns._VERSION


@pytest.mark.parametrize("section,key,value", [
    ("text_config", "hidden_size", 4096),
    ("text_config", "rotary_interleaved", True),
    ("audio_encoder_config", "encoder_layers", 24),
    ("turn_detection", "tokens_per_chunk", 10),
    ("turn_detection", "turn_token_names", list(reversed(turns._TURN_TOKENS))),
])
def test_refuses_another_geometry(tmp_path, cache, section, key, value):
    config = copy.deepcopy(CONFIG)
    config[section][key] = value
    model = make_model(tmp_path / "atd", config=config)
    with pytest.raises(ValueError, match=f"{section}.{key}"):
        turns.ensure_turns_weights(str(model), echo=lambda message: None)


def test_refuses_another_architecture(tmp_path, cache):
    config = copy.deepcopy(CONFIG)
    config["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    with pytest.raises(ValueError, match="not a Realtime1-Mini-ATD"):
        turns.ensure_turns_weights(str(make_model(tmp_path / "atd", config=config)), echo=lambda message: None)


def test_refuses_token_ids_the_tokenizer_does_not_hold(tmp_path, cache):
    added = dict(ADDED)
    added["<|user_turn_end|>"] = 252228
    with pytest.raises(ValueError, match="user_turn_end"):
        turns.ensure_turns_weights(str(make_model(tmp_path / "atd", added=added)), echo=lambda message: None)
    config = copy.deepcopy(CONFIG)
    config["turn_detection"]["state_token_ids"]["playing"] = "252235"
    with pytest.raises(ValueError, match="asst_playing"):
        turns.ensure_turns_weights(str(make_model(tmp_path / "b", config=config)), echo=lambda message: None)


def test_refuses_a_file_that_does_not_match_its_sum(tmp_path, cache):
    model = make_model(tmp_path / "atd")
    (model / "model-00002-of-00002.safetensors").write_text("changed")
    with pytest.raises(ValueError, match="model-00002-of-00002.safetensors does not match SHA256SUMS"):
        turns.ensure_turns_weights(str(model), echo=lambda message: None)
    assert not any(cache.glob("turns-*/turns.json"))


def test_without_sums_it_says_so(tmp_path, cache):
    messages = []
    prepared = turns.ensure_turns_weights(str(make_model(tmp_path / "atd", sums=False)), echo=messages.append)
    assert any("no SHA256SUMS" in message for message in messages)
    assert not any(json.loads((prepared / "turns.json").read_text())["files"].values())


def test_refuses_a_missing_shard(tmp_path, cache):
    model = make_model(tmp_path / "atd")
    (model / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(ValueError, match="missing or invalid weight shard"):
        turns.ensure_turns_weights(str(model), echo=lambda message: None)


@pytest.mark.parametrize("sums_format", ["binary", "dotted", "bsd"])
def test_reads_every_sums_format(tmp_path, cache, sums_format):
    prepared = turns.ensure_turns_weights(str(make_model(tmp_path / "atd", sums_format=sums_format)),
                                          echo=lambda message: None)
    assert all(json.loads((prepared / "turns.json").read_text())["files"].values())


@pytest.mark.parametrize("name", ["model-00001-of-00002.safetensors", "tokenizer.json", "LICENSE"])
def test_refuses_a_file_the_sums_do_not_list(tmp_path, cache, name):
    with pytest.raises(ValueError, match=f"SHA256SUMS does not list {name}"):
        turns.ensure_turns_weights(str(make_model(tmp_path / "atd", unlisted=(name,))), echo=lambda message: None)


def test_refuses_swapped_audio_token_ids(tmp_path, cache):
    added = dict(ADDED)
    added["<|audio_start|>"], added["<|audio_end|>"] = ADDED["<|audio_end|>"], ADDED["<|audio_start|>"]
    with pytest.raises(ValueError, match="audio_start"):
        turns.ensure_turns_weights(str(make_model(tmp_path / "atd", added=added)), echo=lambda message: None)


def test_refuses_a_shard_that_is_not_safetensors(tmp_path, cache):
    model = make_model(tmp_path / "atd")
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "config.json"}}))
    with pytest.raises(ValueError, match="invalid weight shard: config.json"):
        turns.ensure_turns_weights(str(model), echo=lambda message: None)


@pytest.mark.parametrize("line", ["not-a-digest  config.json", "g" * 64 + "  config.json", "0" * 64])
def test_refuses_an_unreadable_sums_line(tmp_path, cache, line):
    model = make_model(tmp_path / "atd")
    with (model / "SHA256SUMS").open("a") as sums:
        sums.write(line + "\n")
    with pytest.raises(ValueError, match="SHA256SUMS: cannot read the line"):
        turns.ensure_turns_weights(str(model), echo=lambda message: None)
