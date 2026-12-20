"""Muse-Glimmer 1.5 safetensors (ModelOpt MIXED_PRECISION) conversion contracts."""
import copy
import json
import math
import struct

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")

from surogate.serve.artifact.container import PAYLOAD_ALIGNMENT, PREFIX, align_up, parse_directory, parse_geometry
from surogate.serve.artifact.layouts import decode_nvfp4_words
from surogate.serve.convert.common import nvfp4
from surogate.serve.convert.muse_glimmer import hf

H, M, D, VOCAB, LAYERS = 128, 128, 128, 200, 2


def config():
    text = dict(model_type="muse_glimmer_text", hidden_size=H, intermediate_size=M, num_hidden_layers=LAYERS,
                num_attention_heads=1, num_key_value_heads=1, head_dim=D, vocab_size=VOCAB,
                layer_types=["sliding_attention", "full_attention"], layer_rope_theta=[500000.0, 0],
                rope_parameters={"rope_theta": 500000.0, "rope_type": "default"}, rms_norm_eps=1e-5,
                post_norm_eps=1e-8, qk_scale_factor=3.87, sliding_window=2048, max_position_embeddings=1048576,
                output_multiplier=0.19611613513818404, final_logit_softcapping=20.0, hidden_activation="silu",
                attention_bias=False, tie_word_embeddings=False)
    layers = {}
    for i in range(LAYERS):
        for p in ("q", "k", "v", "gate", "o"):
            layers[f"model.language_model.layers.{i}.self_attn.{p}_proj"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        for p in ("gate", "up", "down"):
            layers[f"model.language_model.layers.{i}.mlp.{p}_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
    for name in ("lm_head", "model.language_model.embed_tokens"):
        layers[name] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    return {"model_type": "muse_glimmer", "text_config": text,
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                    "quantized_layers": layers}}


def module(tensors, name, rows, cols, gen, second, act=None):
    tensors[name + ".weight"] = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen)
    tensors[name + ".weight_scale"] = (torch.rand(rows, cols // 16, generator=gen) * 4 + 0.5).to(torch.float8_e4m3fn)
    tensors[name + ".weight_scale_2"] = torch.tensor(second, dtype=torch.float32)
    if act is not None:
        tensors[name + ".input_scale"] = torch.tensor(act, dtype=torch.float32)


def checkpoint(tmp_path, cfg=None):
    gen = torch.Generator().manual_seed(0)
    t = {}
    module(t, "model.language_model.embed_tokens", VOCAB, H, gen, 1e-3)
    module(t, "lm_head", VOCAB, H, gen, 8e-4)
    t["model.language_model.norm.weight"] = torch.randn(H, generator=gen).to(torch.bfloat16)
    for i in range(LAYERS):
        p = f"model.language_model.layers.{i}."
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            t[p + n + ".weight"] = (torch.randn(H, generator=gen) * 0.1).to(torch.bfloat16)
        for proj, rows, cols in (("q", D, H), ("k", D, H), ("v", D, H), ("gate", D, H), ("o", H, D)):
            module(t, p + f"self_attn.{proj}_proj", rows, cols, gen, 2e-4 * (i + 1))
        module(t, p + "mlp.gate_proj", M, H, gen, 7e-5, 0.02)
        module(t, p + "mlp.up_proj", M, H, gen, 7e-5, 0.02)
        module(t, p + "mlp.down_proj", H, M, gen, 5e-5, 0.03)
    safetensors.save_file(t, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(cfg or config()))
    for name in hf.FRONTEND_FILES:
        (tmp_path / name).write_text(json.dumps({"name": name}) if name.endswith(".json") else "{{ messages }}")
    return t


def read_artifact(path):
    raw = path.read_bytes()
    _, length = PREFIX.unpack_from(raw)
    directory = raw[PREFIX.size:PREFIX.size + length]
    identity, objects = parse_directory(directory)
    base = align_up(PREFIX.size + length, PAYLOAD_ALIGNMENT)
    return identity, parse_geometry(directory), {o.name: (o, raw[base + o.offset: base + o.offset + o.bytes]) for o in objects}


def test_geometry_reads_the_release_config():
    g, types = hf.text_geometry(config())
    assert types == ["sliding_attention", "full_attention"]
    assert g["output_rows"] == 256 and g["token_domain"] == VOCAB
    assert g["rope_theta"] == 0 and g["sliding_rope_theta"] == 500000.0 and g["sliding_rotary_dim"] == D
    assert g["attention_scale"] == pytest.approx(3.87 / math.sqrt(D))
    assert g["norm_unit_offset"] == 1 and g["post_norm_epsilon"] == 1e-8 and g["logit_softcap"] == 20.0


@pytest.mark.parametrize("edit", [
    lambda t: t.update(layer_rope_theta=[500000.0, 10000.0]),  # a global layer with a position
    lambda t: t.update(layer_rope_theta=[0, 0]),              # a windowed layer without one
    lambda t: t.update(hidden_activation="gelu"),
    lambda t: t.update(rope_parameters={"rope_theta": 500000.0, "rope_type": "yarn"}),
    lambda t: t.update(tie_word_embeddings=True),
])
def test_geometry_refuses_what_the_target_does_not_serve(edit):
    cfg = config()
    edit(cfg["text_config"])
    with pytest.raises(ValueError):
        hf.text_geometry(cfg)


def test_convert_keeps_words_and_scales(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    t = checkpoint(src)
    out = hf.convert(src, tmp_path / "muse.sinfer", vision=False)
    identity, geometry, objects = read_artifact(out)
    assert identity.architecture == "muse_glimmer" and geometry["norm_unit_offset"] == 1

    # The fused feed-forward: gate rows then up rows, words as stored, one divisor 1 / weight_scale_2.
    obj, payload = objects["text/layers/1/mlp/gate_up"]
    assert obj.format == "NVFP4" and tuple(obj.shape) == (2 * M, H)
    codes, scales, divisor = decode_nvfp4_words(payload, (2 * M, H))
    p = "model.language_model.layers.1.mlp."
    assert torch.equal(codes, torch.cat([t[p + "gate_proj.weight"], t[p + "up_proj.weight"]]))
    assert torch.equal(scales, torch.cat([t[p + "gate_proj.weight_scale"], t[p + "up_proj.weight_scale"]]).view(torch.uint8))
    assert float(divisor) == pytest.approx(1 / 7e-5, rel=1e-6)
    _, act = objects["text/layers/1/mlp/gate_up/input_scale_divisor"]
    assert struct.unpack("<f", act)[0] == pytest.approx(1 / 0.02, rel=1e-6)

    # A weight-only projection keeps weight_scale_2 itself as the multiplier.
    obj, payload = objects["text/layers/1/attention/query"]
    assert obj.format == "NVFP4_A16"
    _, _, second = decode_nvfp4_words(payload, (D, H))
    assert float(second) == pytest.approx(4e-4, rel=1e-6)

    # The head gains zero rows up to a whole 128-row tile.
    obj, payload = objects["text/output_head"]
    assert tuple(obj.shape) == (256, H)
    codes, scales, _ = decode_nvfp4_words(payload, (256, H))
    assert torch.equal(codes[:VOCAB], t["lm_head.weight"]) and not codes[VOCAB:].any() and not scales[VOCAB:].any()

    # The embedding is e2m1 * (block * second) rounded once to BF16, padded with zero rows.
    obj, payload = objects["text/token_embedding"]
    table = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(256, H)
    e = "model.language_model.embed_tokens"
    want = (nvfp4.dequantize(t[e + ".weight"], t[e + ".weight_scale"], 1.0) * 1e-3).to(torch.bfloat16)
    assert torch.equal(table[:VOCAB], want) and not table[VOCAB:].any()

    # Sandwich norms as stored (the engine adds the one); weightless q/k norms are ones.
    norm = torch.frombuffer(bytearray(objects["text/layers/0/input_norm"][1]), dtype=torch.bfloat16)
    assert torch.equal(norm, t["model.language_model.layers.0.input_layernorm.weight"])
    qn = torch.frombuffer(bytearray(objects["text/layers/0/attention/query_norm"][1]), dtype=torch.bfloat16)
    assert torch.equal(qn, torch.ones(D, dtype=torch.bfloat16))


def test_convert_refuses_unshared_gate_up_scales(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    t = checkpoint(src)
    t["model.language_model.layers.0.mlp.up_proj.input_scale"] = torch.tensor(0.05, dtype=torch.float32)
    safetensors.save_file(t, str(src / "model.safetensors"))
    with pytest.raises(ValueError, match="input_scale"):
        hf.convert(src, tmp_path / "muse.sinfer", vision=False)


def test_convert_refuses_a_module_in_another_format(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    cfg = config()
    cfg["quantization_config"]["quantized_layers"]["model.language_model.layers.0.self_attn.q_proj"]["quant_algo"] = "FP8"
    checkpoint(src, cfg)
    with pytest.raises(ValueError, match="W4A16_NVFP4"):
        hf.convert(src, tmp_path / "muse.sinfer", vision=False)


def vision_config():
    layers = 8
    return {"out_hidden_size": 64 * 4, "projector_hidden_size": 128, "vision_config": {
        "hidden_size": 64, "num_attention_heads": 4, "intermediate_size": 96, "num_hidden_layers": layers,
        "merge_size": 2, "patch_size": 14, "patch_temporal": 2, "pos_emb_height": 32, "pos_emb_width": 32,
        "hidden_act": "gelu", "layer_norm_eps": 1e-5, "use_ij_pos_encoding": True, "video_compression_ratio": 4,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "layer_types": ["full_attention" if (i + 1) % 4 == 0 or i + 1 == layers else "window_attention"
                        for i in range(layers)]}}


def test_vision_geometry_states_the_pooled_tower():
    vg = hf.vision_geometry(vision_config(), {"hidden": 6656})
    assert vg["video_pool"] == 2 and vg["patch_dim"] == 3 * 14 * 14 * 2 and vg["position_embeddings"] == 1024
    assert vg["rotary_dim"] == 16 and vg["output_hidden"] == 6656


@pytest.mark.parametrize("edit", [
    lambda c: c["vision_config"].update(use_ij_pos_encoding=False),  # 1.0's swapped position grid
    lambda c: c["vision_config"].update(video_compression_ratio=3),  # not a square pool
    lambda c: c["vision_config"]["layer_types"].__setitem__(0, "full_attention"),
    lambda c: c.update(out_hidden_size=100),
])
def test_vision_geometry_refuses_other_towers(edit):
    cfg = vision_config()
    edit(cfg)
    with pytest.raises(ValueError):
        hf.vision_geometry(cfg, {"hidden": 6656})


def test_mxfp8_values_are_codes_times_power_of_two():
    gen = torch.Generator().manual_seed(1)
    values = torch.randn(4, 64, generator=gen)
    codes = values.to(torch.float8_e4m3fn)
    scales = torch.randint(110, 140, (4, 2), dtype=torch.uint8, generator=gen)
    reader = type("R", (), {"get": lambda self, n: codes if n.endswith(".weight") else scales})()
    release = type("Rel", (), {"reader": reader, "require_mxfp8": lambda self, m: None})()
    got = hf._mxfp8(release, "m", (4, 64))
    want = codes.to(torch.float32) * torch.exp2(scales.to(torch.float32) - 127).repeat_interleave(32, dim=1)
    assert got.dtype == torch.bfloat16 and torch.equal(got.to(torch.float32), want)


# `surogate serve` routing: a Muse-Glimmer 1.5 directory goes to this converter, keeps its tower (which lives under
# `model.vision_tower.`, not Qwen's `model.visual.`), and finds the separately published DFlash-2 assistant.
from surogate.serve import ingest


def test_serve_routes_muse_glimmer_15_to_the_safetensors_converter():
    target = ingest.converter_for_config(ingest._flatten_text_config(
        {"model_type": "muse_glimmer", "text_config": {"model_type": "muse_glimmer_text", "hidden_size": 6656,
                                                       "num_hidden_layers": 52}}))
    assert target.module == "surogate.serve.convert.muse_glimmer.hf"
    assert target.vision_prefix == "model.vision_tower."


def test_serve_sees_the_muse_tower_and_finds_its_assistant(tmp_path):
    model = tmp_path / "Muse-Glimmer-1.5-30B-NVFP4"
    model.mkdir()
    (model / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"model.vision_tower.ln_pre.weight": "a.safetensors", "lm_head.weight": "a.safetensors"}}))
    assert ingest._has_vision_tensors(model, "model.vision_tower.")
    assert not ingest._has_vision_tensors(model)
    (model / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 6656, "vocab_size": 202048}}))

    def drafter(name, hidden, vocab):
        path = tmp_path / name
        path.mkdir()
        (path / "config.json").write_text(json.dumps(
            {"architectures": ["DFlash2DraftModel"], "hidden_size": hidden, "vocab_size": vocab}))
        return path

    drafter("another-model-dflash2", 2048, 248320)  # another model's drafter beside it is never taken
    with pytest.raises(SystemExit):
        ingest._find_muse_assistant(model, None, "auto", print)
    assistant = drafter("Muse-Glimmer-1.5-30B-NVFP4-assistant", 6656, 202048)
    (tmp_path / "other").mkdir()
    assert ingest._find_muse_assistant(model, None, "auto", print) == assistant.resolve()
    assert ingest._find_muse_assistant(model, None, str(assistant), print) == assistant.resolve()
    with pytest.raises(SystemExit):
        ingest._find_muse_assistant(model, None, str(tmp_path / "other"), print)
