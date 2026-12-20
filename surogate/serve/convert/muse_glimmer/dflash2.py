"""Muse-Glimmer 1.5's DFlash-2 assistant (``Muse-Glimmer-1.5-30B-NVFP4-assistant``), stored as the family's
``dflash/*`` objects (``family::bind_dflash``), the same objects and formats as every DFlash drafter: norms, conv
base kernels and selector codebooks as BF16 copies, the projections W8.

The assistant is a ModelOpt ``W4A16_NVFP4`` export: its projections arrive as NVFP4 words with a multiplying second
level, everything its ``exclude_modules`` names (the candidate selector and the two convolutions) as BF16. A
projection's W8 object is quantised from the values its words stand for, ``e2m1 * block * weight_scale_2`` in FP32
-- the drafter only proposes, so this costs acceptance at most, never an answer. ``target_layer_ids`` names the
target layers whose outputs the drafter reads (vLLM's ``aux_hidden_states`` at ``layer + 1``), the shared reader's
convention. The selector's codebooks span the target vocabulary and gain the target head's zero rows.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from surogate.serve.artifact import TensorSpec
from surogate.serve.convert.common import dflash as common
from surogate.serve.convert.common import nvfp4
from surogate.serve.convert.common.conversion import encode_tensor_payload
from surogate.serve.convert.common.inventory import W8, tensor_spec
from surogate.serve.convert.common.safetensors import ShardReader


def geometry(dflash_dir, g: dict) -> tuple[common.Geometry, dict]:
    config = json.loads((Path(dflash_dir) / "config.json").read_text())
    quant = config.get("quantization_config") or {}
    if quant and (quant.get("quant_method") != "modelopt" or quant.get("quant_algo") != "W4A16_NVFP4"
                  or quant.get("group_size", 16) != 16):
        raise ValueError("the Muse-Glimmer assistant is served from a ModelOpt W4A16_NVFP4 export or BF16")
    target = SimpleNamespace(hidden=g["hidden"], vocab=g["token_domain"], layers=g["layers"])
    d = common.geometry_from_config(config, target)
    if d.local_layers != d.layers or d.local_capacity != g["sliding_window"]:
        raise ValueError("the Muse-Glimmer assistant is served with the target's sliding window on every layer")
    return d, config


def objects(d: common.Geometry, g: dict) -> list[tuple[TensorSpec, object, tuple[str, ...], int]]:
    """(container spec, encoding spec, source modules or tensors, rows to pad to) in artifact order."""
    C, rows = g["hidden"], g["output_rows"]
    out = []

    def obj(name, shape, fmt, *sources, pad=0):
        enc = tensor_spec(name, tuple(shape), fmt)
        out.append((TensorSpec(enc.name, enc.shape, enc.format, enc.layout), enc, tuple(sources), pad))

    obj("dflash/feature_projection", (C, d.feature_rows), W8, "fc")
    obj("dflash/context_norm", (C,), "BF16", "hidden_norm.weight")
    for layer in range(d.layers):
        p, s = f"dflash/layers/{layer}/", f"layers.{layer}."
        obj(p + "input_norm", (C,), "BF16", s + "input_layernorm.weight")
        obj(p + "attention/query_key_value", (d.query_size + 2 * d.kv_size, C), W8,
            s + "self_attn.q_proj", s + "self_attn.k_proj", s + "self_attn.v_proj")
        obj(p + "attention/query_norm", (d.head_dim,), "BF16", s + "self_attn.q_norm.weight")
        obj(p + "attention/key_norm", (d.head_dim,), "BF16", s + "self_attn.k_norm.weight")
        obj(p + "attention/output", (C, d.query_size), W8, s + "self_attn.o_proj")
        obj(p + "post_attention_norm", (C,), "BF16", s + "post_attention_layernorm.weight")
        obj(p + "mlp/gate_up", (2 * d.intermediate, C), W8, s + "mlp.gate_proj", s + "mlp.up_proj")
        obj(p + "mlp/down", (C, d.intermediate), W8, s + "mlp.down_proj")
        for conv in ("attention_conv", "mlp_conv"):
            obj(p + conv + "/base_kernel", (2, d.conv_kernel, C), "BF16", s + conv + ".base_kernel")
            obj(p + conv + "/kernel_projection", (d.conv_rows, C), W8, s + conv + ".kernel_projection.weight")
    obj("dflash/final_norm", (C,), "BF16", "norm.weight")
    obj("dflash/selector/hidden_projection", (d.selector_rank, C), W8, "candidate_selector.hidden_projection.weight")
    obj("dflash/selector/predecessor_codebook", (rows, d.selector_rank), "BF16",
        "candidate_selector.predecessor_codebook", pad=rows)
    obj("dflash/selector/successor_codebook", (rows, d.selector_rank), "BF16",
        "candidate_selector.successor_codebook", pad=rows)
    return out


class Drafter:
    """The assistant's tensors; every one must be read by exactly one object (``unread`` ends empty)."""

    def __init__(self, dflash_dir):
        self.reader = ShardReader.for_directory(dflash_dir)
        self.exact = frozenset(self.reader.names)
        self.unread = set(self.exact)

    def _take(self, name):
        if name not in self.exact:
            raise ValueError(f"the assistant has no {name}")
        self.unread.discard(name)
        return self.reader.get(name)

    def preflight(self, objs) -> None:
        """Every assistant tensor is read by exactly one object, before anything is written."""
        wanted = set()
        for _, _, sources, _ in objs:
            for source in sources:
                names = {source} if source in self.exact else {
                    source + suffix for suffix in (".weight", ".weight_scale", ".weight_scale_2")}
                if wanted & names:
                    raise ValueError(f"{source} is read twice")
                wanted |= names
        missing, extra = sorted(wanted - self.unread), sorted(self.unread - wanted)
        if missing or extra:
            raise ValueError(f"the assistant disagrees with its declaration: missing {missing[:8]}, "
                             f"not carried {extra[:8]}")

    def values(self, source: str) -> torch.Tensor:
        """A BF16 tensor as stored, or the FP32 values of an NVFP4 module (``source`` without ``.weight``)."""
        if source in self.exact:
            value = self._take(source)
            if value.dtype != torch.bfloat16:
                raise TypeError(f"{source}: {value.dtype}, expected bfloat16")
            return value
        codes, scales = self._take(source + ".weight"), self._take(source + ".weight_scale")
        second = self._take(source + ".weight_scale_2")
        if codes.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn or second.numel() != 1:
            raise TypeError(f"{source}: expected NVFP4 words (uint8 codes, E4M3 scales, one FP32 second level)")
        # ModelOpt's second level multiplies; dividing by its reciprocal would round.
        return nvfp4.dequantize(codes, scales, 1.0) * float(second.reshape(()))

    def close(self):
        self.reader.close()


def payload(drafter: Drafter, spec: TensorSpec, enc, sources, pad: int) -> bytes:
    parts = [drafter.values(s) for s in sources]
    tensor = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    if pad and tensor.shape[0] < pad:
        tensor = torch.cat([tensor, tensor.new_zeros((pad - tensor.shape[0],) + tuple(tensor.shape[1:]))])
    if tuple(tensor.shape) != tuple(spec.shape):
        raise ValueError(f"{spec.name}: sources give {tuple(tensor.shape)}, expected {tuple(spec.shape)}")
    return encode_tensor_payload(tensor.contiguous(), enc, "cpu")


__all__ = ["Drafter", "geometry", "objects", "payload"]
