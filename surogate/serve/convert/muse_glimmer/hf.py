"""Prepare Muse-Glimmer 1.5 from its ModelOpt safetensors release (``MIXED_PRECISION``).

The release states each module's format in ``quantization_config.quantized_layers``, and that
map -- checked against the tensors beside each module -- decides what the artifact holds:

- ``NVFP4`` (the feed-forward gate, up and down): W4A4 with a static activation scale. Gate and
  up share their second level and activation scale in every layer (checked), so they are stacked
  into one ``mlp/gate_up`` NVFP4 object, gate rows first. The payload's trailing word is the
  weight divisor ``1 / weight_scale_2`` and ``<name>/input_scale_divisor`` holds
  ``1 / input_scale``, which is what ``artifact::bind_linear`` reads.
- ``W4A16_NVFP4`` (attention q, k, v, gate, o and the output head): NVFP4_A16 objects, codes and
  block scales as stored, the trailing word ``weight_scale_2`` as stored (it multiplies). The
  head's 202,048 rows are not whole 128-row scale tiles, so it gains zero rows up to the next
  tile; ``geometry.token_domain`` keeps sampling off them.
- The token embedding (``W4A16_NVFP4`` too) becomes a BF16 table: ``e2m1 * (block * second)``
  in FP32 rounded once, the value vLLM's NVFP4 embedding looks up, with the head's zero rows.
- The sandwich norms are stored zero-centred and applied as ``1 + w``: they are kept as stored
  and ``geometry.norm_unit_offset`` tells the engine to add the one in FP32. The final norm is a
  plain weight. The q/k norms have no weight (a ones vector), and ``qk_scale_factor`` folds into
  ``geometry.attention_scale``.
- The vision tower (``MXFP8`` attention and ``fc2``, ``W4A16_NVFP4`` ``fc1``) runs once per image, so
  it is stored in BF16, decoded exactly; its processor's video pooling (``video_compression_ratio``)
  becomes ``vision_geometry.video_pool``. ``--dflash-model`` adds the separately released DFlash-2
  assistant (``dflash2.py``).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import torch

from surogate.serve.artifact import ArtifactIdentity, ArtifactWriter, ResourceSpec, TensorSpec
from surogate.serve.artifact.layouts import encode_direct, encode_nvfp4, encode_nvfp4_a16
from surogate.serve.convert.common import nvfp4 as nvfp4_words
from surogate.serve.convert.common.safetensors import ShardReader

TEXT = "model.language_model."
BLOCK = "blockscale-k16-m128x4-v1"
CONTIGUOUS = "contiguous-le-v1"
FRONTEND_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")


def _positive(value: float, what: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{what} must be positive and finite, got {value}")
    return value


def text_geometry(config: dict) -> tuple[dict, list[str]]:
    """The text geometry and layer schedule from ``config.json``, refusing what this target
    does not serve."""
    if config.get("model_type") != "muse_glimmer":
        raise ValueError("expected a Muse-Glimmer config (model_type muse_glimmer)")
    t = config["text_config"]
    layers = int(t["num_hidden_layers"])
    types = list(t["layer_types"])
    thetas = list(t["layer_rope_theta"])
    theta = float(t["rope_parameters"]["rope_theta"])
    if t["rope_parameters"].get("rope_type", "default") != "default":
        raise ValueError("Muse-Glimmer: only the default RoPE is served")
    if len(types) != layers or len(thetas) != layers:
        raise ValueError("Muse-Glimmer: layer_types / layer_rope_theta do not cover every layer")
    for i, (kind, value) in enumerate(zip(types, thetas)):
        # Windowed layers rotate with the one theta; global layers carry no position (NoPE).
        if kind == "sliding_attention" and value != theta or kind == "full_attention" and value != 0 or \
                kind not in ("sliding_attention", "full_attention"):
            raise ValueError(f"Muse-Glimmer layer {i}: {kind} with rope theta {value} is not served")
    if t.get("hidden_activation") != "silu" or t.get("attention_bias") or t.get("tie_word_embeddings"):
        raise ValueError("Muse-Glimmer: expected a SiLU MLP, no attention bias and an untied head")
    heads, kv, dim = int(t["num_attention_heads"]), int(t["num_key_value_heads"]), int(t["head_dim"])
    vocab = int(t["vocab_size"])
    rows = -(-vocab // 128) * 128
    g = dict(hidden=int(t["hidden_size"]), residual=int(t["hidden_size"]), layers=layers,
             intermediate=int(t["intermediate_size"]), query_heads=heads, kv_heads=kv, head_dim=dim,
             rotary_dim=0, sliding_rotary_dim=dim, rope_theta=0, sliding_rope_theta=theta,
             rms_epsilon=_positive(float(t["rms_norm_eps"]), "rms_norm_eps"),
             post_norm_epsilon=_positive(float(t["post_norm_eps"]), "post_norm_eps"),
             attention_scale=_positive(float(t["qk_scale_factor"]), "qk_scale_factor") / math.sqrt(dim),
             embedding_scale=1, sliding_window=int(t["sliding_window"]),
             max_context=int(t["max_position_embeddings"]), output_rows=rows, token_domain=vocab,
             logit_scale=_positive(float(t["output_multiplier"]), "output_multiplier"),
             logit_softcap=_positive(float(t["final_logit_softcapping"]), "final_logit_softcapping"),
             norm_unit_offset=1)
    return g, types


class Release:
    """The checkpoint's tensors, read through the format each module declares."""

    def __init__(self, model_dir: Path, config: dict):
        self.reader = ShardReader.for_directory(model_dir)
        quant = config.get("quantization_config") or {}
        if quant.get("quant_method") != "modelopt":
            raise ValueError("expected a ModelOpt export (quantization_config.quant_method modelopt)")
        self.layers = {name: spec.get("quant_algo") for name, spec in quant.get("quantized_layers", {}).items()}
        for name, spec in quant.get("quantized_layers", {}).items():
            if spec.get("quant_algo") in ("NVFP4", "W4A16_NVFP4") and spec.get("group_size") != 16:
                raise ValueError(f"{name}: NVFP4 group size {spec.get('group_size')} is not 16")

    def algo(self, module: str) -> str | None:
        return self.layers.get(module)

    def require_mxfp8(self, module: str) -> None:
        if self.algo(module) != "MXFP8":
            raise ValueError(f"{module}: expected MXFP8, the export declares {self.algo(module)}")

    def require(self, module: str, algo: str) -> None:
        if self.algo(module) != algo:
            raise ValueError(f"{module}: expected {algo}, the export declares {self.algo(module)}")
        for suffix in (".weight", ".weight_scale", ".weight_scale_2") + ((".input_scale",) if algo == "NVFP4" else ()):
            if not self.reader.has(module + suffix):
                raise ValueError(f"{module}: {algo} module is missing {suffix}")
        if algo != "NVFP4" and self.reader.has(module + ".input_scale"):
            raise ValueError(f"{module}: a weight-only module carries an activation scale")

    def scalar(self, name: str) -> float:
        value = self.reader.get(name)
        if value.numel() != 1 or value.dtype != torch.float32:
            raise ValueError(f"{name}: expected one FP32 value")
        return _positive(float(value.reshape(())), name)

    def words(self, module: str) -> tuple[torch.Tensor, torch.Tensor]:
        codes, scales = self.reader.get(module + ".weight"), self.reader.get(module + ".weight_scale")
        if codes.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn:
            raise TypeError(f"{module}: expected uint8 codes and E4M3FN block scales")
        return codes, scales.view(torch.uint8)

    def bf16(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        value = self.reader.get(name)
        if tuple(value.shape) != shape or value.dtype != torch.bfloat16:
            raise ValueError(f"{name}: expected BF16 {shape}, got {value.dtype} {tuple(value.shape)}")
        return value

    def close(self) -> None:
        self.reader.close()


def _pad_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    if tensor.shape[0] == rows:
        return tensor.contiguous()
    pad = torch.zeros((rows - tensor.shape[0],) + tuple(tensor.shape[1:]), dtype=tensor.dtype)
    return torch.cat([tensor, pad]).contiguous()


def text_objects(release: Release, g: dict) -> tuple[list, dict]:
    """The text specs, in artifact order, and a producer for each payload."""
    h, m, rows = g["hidden"], g["intermediate"], g["output_rows"]
    q, kv = g["query_heads"] * g["head_dim"], g["kv_heads"] * g["head_dim"]
    specs, make = [], {}

    def bf16(name, shape, produce):
        specs.append(TensorSpec(name, shape, "BF16", CONTIGUOUS))
        make[name] = lambda: encode_direct(produce(), "BF16")

    def a16(name, module, shape, pad_to=None):
        release.require(module, "W4A16_NVFP4")
        out_shape = (pad_to or shape[0], shape[1])
        specs.append(TensorSpec(name, out_shape, "NVFP4_A16", BLOCK))

        def produce():
            codes, scales = release.words(module)
            if tuple(codes.shape) != (shape[0], shape[1] // 2):
                raise ValueError(f"{module}: codes {tuple(codes.shape)}, expected {(shape[0], shape[1] // 2)}")
            second = release.reader.get(module + ".weight_scale_2").reshape(1).to(torch.float32)
            _positive(float(second), module + ".weight_scale_2")
            return encode_nvfp4_a16(_pad_rows(codes, out_shape[0]), _pad_rows(scales, out_shape[0]),
                                    second.numpy().tobytes(), out_shape)
        make[name] = produce

    def w4a4_pair(name, modules, shape):
        for module in modules:
            release.require(module, "NVFP4")
        specs.append(TensorSpec(name, shape, "NVFP4", BLOCK))
        specs.append(TensorSpec(name + "/input_scale_divisor", (), "FP32", CONTIGUOUS))

        def shared(suffix):
            values = {release.scalar(module + suffix) for module in modules}
            if len(values) != 1:
                raise ValueError(f"{name}: {modules} do not share {suffix} ({sorted(values)}); "
                                 "one fused matrix carries one")
            return values.pop()

        def produce():
            parts = [release.words(module) for module in modules]
            codes = torch.cat([c for c, _ in parts]).contiguous()
            scales = torch.cat([s for _, s in parts]).contiguous()
            if tuple(codes.shape) != (shape[0], shape[1] // 2):
                raise ValueError(f"{name}: codes stack to {tuple(codes.shape)}")
            return encode_nvfp4(codes, scales, struct.pack("<f", 1.0 / shared(".weight_scale_2")), shape)
        make[name] = produce
        make[name + "/input_scale_divisor"] = lambda: struct.pack("<f", 1.0 / shared(".input_scale"))

    def embedding():
        module = TEXT + "embed_tokens"
        release.require(module, "W4A16_NVFP4")
        codes, scales = release.words(module)
        second = torch.tensor(release.scalar(module + ".weight_scale_2"), dtype=torch.float32)
        if tuple(codes.shape) != (g["token_domain"], h // 2):
            raise ValueError(f"{module}: codes {tuple(codes.shape)}, expected {(g['token_domain'], h // 2)}")
        table = torch.zeros((rows, h), dtype=torch.bfloat16)
        lut = nvfp4_words._e2m1_table(codes.device)
        for begin in range(0, codes.shape[0], 8192):  # a few hundred MB of FP32 at a time
            end = min(begin + 8192, codes.shape[0])
            values = lut[nvfp4_words.unpack_codes(codes[begin:end])]
            block = (scales[begin:end].view(torch.float8_e4m3fn).to(torch.float32) * second)
            table[begin:end] = (values * block.repeat_interleave(16, dim=1)).to(torch.bfloat16)
        return table

    bf16("text/token_embedding", (rows, h), embedding)
    a16("text/output_head", "lm_head", (g["token_domain"], h), pad_to=rows)
    bf16("text/final_norm", (h,), lambda: release.bf16(TEXT + "norm.weight", (h,)))
    ones = torch.ones(g["head_dim"], dtype=torch.bfloat16)
    for i in range(g["layers"]):
        p, src = f"text/layers/{i}/", f"{TEXT}layers.{i}."
        for name, module in (("input_norm", "input_layernorm"), ("post_attention_norm", "post_attention_layernorm"),
                             ("pre_feedforward_norm", "pre_feedforward_layernorm"),
                             ("post_feedforward_norm", "post_feedforward_layernorm")):
            bf16(p + name, (h,), lambda n=src + module + ".weight": release.bf16(n, (h,)))
        for name in ("attention/query_norm", "attention/key_norm"):
            bf16(p + name, (g["head_dim"],), lambda: ones)
        a16(p + "attention/query", src + "self_attn.q_proj", (q, h))
        a16(p + "attention/key", src + "self_attn.k_proj", (kv, h))
        a16(p + "attention/value", src + "self_attn.v_proj", (kv, h))
        a16(p + "attention/gate", src + "self_attn.gate_proj", (q, h))
        a16(p + "attention/output", src + "self_attn.o_proj", (h, q))
        w4a4_pair(p + "mlp/gate_up", (src + "mlp.gate_proj", src + "mlp.up_proj"), (2 * m, h))
        w4a4_pair(p + "mlp/down", (src + "mlp.down_proj",), (h, m))
    return specs, make


VISION = "model.vision_tower."


def vision_geometry(config: dict, g: dict) -> dict:
    """The tower's geometry, refusing what the engine's Muse tower (family/muse_vision.cpp) does not run."""
    v = config["vision_config"]
    h, heads, merge = int(v["hidden_size"]), int(v["num_attention_heads"]), int(v["merge_size"])
    side_h, side_w = int(v["pos_emb_height"]), int(v["pos_emb_width"])
    layers = int(v["num_hidden_layers"])
    types = list(v["layer_types"])
    # The tower attends globally every fourth layer and on its last, inside 32 x 32 windows otherwise.
    expected = ["full_attention" if (i + 1) % 4 == 0 or i + 1 == layers else "window_attention" for i in range(layers)]
    ratio = int(v.get("video_compression_ratio", 1))
    pool = int(round(ratio ** 0.5))
    if (types != expected or side_h != side_w or side_h != 32 or merge != 2 or h % heads or
            v.get("hidden_act") != "gelu" or not v.get("use_ij_pos_encoding") or pool * pool != ratio or
            pool not in (1, 2) or int(config["out_hidden_size"]) != h * merge * merge or
            float(v["rope_parameters"]["rope_theta"]) <= 0 or int(v.get("patch_temporal", 2)) != 2):
        raise ValueError("unsupported Muse-Glimmer 1.5 vision geometry")
    patch = int(v["patch_size"])
    return dict(muse_glimmer=1, layers=layers, hidden=h, intermediate=int(v["intermediate_size"]), heads=heads,
                patch_dim=3 * patch * patch * 2, merge=merge, position_embeddings=side_h * side_w,
                rotary_dim=h // heads, output_hidden=g["hidden"],
                rope_theta=float(v["rope_parameters"]["rope_theta"]),
                norm_epsilon=float(v["layer_norm_eps"]), projector_hidden=int(config["projector_hidden_size"]),
                max_image_tokens=4096, video_pool=pool)


def _mxfp8(release: Release, module: str, shape: tuple[int, int]) -> torch.Tensor:
    """An MXFP8 module's values in BF16: E4M3 codes times 2^(e8m0 - 127) per 32 columns, exact in BF16."""
    release.require_mxfp8(module)
    codes = release.reader.get(module + ".weight")
    scales = release.reader.get(module + ".weight_scale_inv")
    if (codes.dtype != torch.float8_e4m3fn or scales.dtype != torch.uint8 or tuple(codes.shape) != shape
            or tuple(scales.shape) != (shape[0], shape[1] // 32)):
        raise ValueError(f"{module}: expected MXFP8 words for {shape}")
    if bool((scales == 255).any()):
        raise ValueError(f"{module}: an E8M0 scale is NaN")
    factor = torch.exp2(scales.to(torch.float32) - 127.0).repeat_interleave(32, dim=1)
    return (codes.to(torch.float32) * factor).to(torch.bfloat16)


def vision_objects(release: Release, vg: dict, processor_config: dict) -> tuple[list, dict, dict]:
    h, m = vg["hidden"], vg["intermediate"]
    specs, make = [], {}

    def bf16(name, shape, produce):
        specs.append(TensorSpec(name, shape, "BF16", CONTIGUOUS))
        make[name] = lambda: encode_direct(produce(), "BF16")

    def stored(name, source, shape):
        bf16(name, shape, lambda: release.bf16(source, shape))

    stored("vision/patch_embedding", VISION + "patch_embedder.patch_embedding.weight", (h, vg["patch_dim"]))
    stored("vision/position_embedding", VISION + "patch_embedder.position_embedding_table.weight",
           (vg["position_embeddings"], h))
    for norm, source in (("pre_norm", "ln_pre"), ("post_norm", "ln_post")):
        for part in ("weight", "bias"):
            stored(f"vision/{norm}/{part}", f"{VISION}{source}.{part}", (h,))
    ph = vg["projector_hidden"]
    stored("vision/projector/0", "model.vision_adapter.fc1.weight", (ph, 4 * h))
    stored("vision/projector/1", "model.vision_adapter.fc2.weight", (ph, ph))
    stored("vision/projector/2", "model.vision_projection.weight", (vg["output_hidden"], ph))
    for i in range(vg["layers"]):
        p, src = f"vision/layers/{i}/", f"{VISION}layers.{i}."
        for role, module, rows, cols in (("attention/query", "attn.q_proj", h, h), ("attention/key", "attn.k_proj", h, h),
                                         ("attention/value", "attn.v_proj", h, h), ("attention/output", "attn.proj", h, h),
                                         ("mlp/fc1", "mlp.fc1", m, h), ("mlp/fc2", "mlp.fc2", h, m)):
            if role == "mlp/fc1":
                def weight(module=src + module, rows=rows, cols=cols):
                    release.require(module, "W4A16_NVFP4")
                    codes, scales = release.words(module)
                    second = release.scalar(module + ".weight_scale_2")
                    return (nvfp4_words.dequantize(codes, scales, 1.0) * second).to(torch.bfloat16)
                bf16(p + role, (rows, cols), weight)
            else:
                bf16(p + role, (rows, cols), lambda module=src + module, rows=rows, cols=cols:
                     _mxfp8(release, module, (rows, cols)))
            stored(p + role + "_bias", src + module + ".bias", (rows,))
        for norm in ("norm1", "norm2"):
            for part in ("weight", "bias"):
                stored(f"{p}{norm}/{part}", f"{src}{norm}.{part}", (h,))
    image = processor_config["image_processor"]
    video = processor_config["video_processor"]
    if (image.get("image_mean") != [0.5] * 3 or image.get("image_std") != [0.5] * 3 or
            int(image["patch_size"]) * 3 * int(image["patch_size"]) * 2 != vg["patch_dim"] or
            int(image["merge_size"]) != vg["merge"] or int(video.get("video_compression_ratio", 1)) != vg["video_pool"] ** 2):
        raise ValueError("the Muse-Glimmer 1.5 processor disagrees with its tower")
    processor = dict(muse_glimmer=True, gemma_version=0, image_token_id=200092, video_token_id=200091,
                     patch_size=int(image["patch_size"]), spatial_merge_size=vg["merge"],
                     position_embeddings=vg["position_embeddings"], max_soft_tokens=int(image["max_image_tokens"]),
                     resample=int(image["resample"]), image_token="<|patch|>", video_token="<|video|>",
                     boi_token="<|image_start|>", eoi_token="<|image_end|>", temporal_patch_size=2,
                     video_pool=vg["video_pool"], video_fps=float(video["fps"]),
                     max_video_frame_tokens=int(video["max_video_frame_tokens"]),
                     max_video_frames=int(video["num_frames"]))
    return specs, make, processor


def frontend_resources(model_dir: Path) -> dict[str, bytes]:
    resources = {"frontend/" + name: (model_dir / name).read_bytes() for name in FRONTEND_FILES}
    config = json.loads(resources["frontend/tokenizer_config.json"])
    # The engine's own Muse output parser (frontend.cpp), not the release's field map.
    config["response_template"] = {"type": "muse_glimmer"}
    resources["frontend/tokenizer_config.json"] = json.dumps(config).encode()
    return resources


def convert(model_dir, output, *, vision: bool = True, dflash_model=None) -> Path:
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    g, layer_types = text_geometry(config)
    release = Release(model_dir, config)
    drafter = None
    try:
        specs, make = text_objects(release, g)
        vg, targets, dg = {}, [], {}
        processor = None
        if vision:
            vg = vision_geometry(config, g)
            vspecs, vmake, processor = vision_objects(
                release, vg, json.loads((model_dir / "processor_config.json").read_text()))
            specs += vspecs
            make.update(vmake)
        if dflash_model:
            from surogate.serve.convert.common import dflash as dflash_common
            from . import dflash2
            d, _ = dflash2.geometry(dflash_model, g)
            drafter = dflash2.Drafter(dflash_model)
            dg, targets = dflash_common.geometry_block(d), list(d.target_feature_layers)
            draft_objects = dflash2.objects(d, g)
            drafter.preflight(draft_objects)
            for spec, enc, sources, pad in draft_objects:
                specs.append(spec)
                make[spec.name] = (lambda spec=spec, enc=enc, sources=sources, pad=pad:
                                   dflash2.payload(drafter, spec, enc, sources, pad))
        resources = frontend_resources(model_dir)
        if processor:
            resources["frontend/preprocessor_config.json"] = json.dumps(processor).encode()
        specs += [ResourceSpec(name, "raw-bytes-v1", len(data)) for name, data in resources.items()]
        for name, data in resources.items():
            make[name] = lambda data=data: data
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with ArtifactWriter(output, ArtifactIdentity("muse-glimmer", "groupwise-int", "muse_glimmer"), specs,
                            geometry=g, layer_types=layer_types, vision_geometry=vg,
                            dflash_geometry=dg or None, dflash_target_layers=targets or None) as writer:
            for obj in writer.objects:
                writer.write(obj.name, make[obj.name]())
        Path(str(output) + ".conversion.json").write_text(json.dumps(
            {"source": str(model_dir), "dflash_model": str(dflash_model) if dflash_model else None}))
        return Path(output)
    finally:
        release.close()
        if drafter is not None:
            drafter.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="the safetensors release directory")
    p.add_argument("--out", required=True)
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--dflash-model")
    # `surogate serve` passes its conversion device to every converter; this one only decodes on the CPU.
    p.add_argument("--device", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    convert(args.model, args.out, vision=not args.no_vision, dflash_model=args.dflash_model)


if __name__ == "__main__":
    main()
