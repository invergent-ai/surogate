"""NemoChonk-Nano (Mistral 5 Nano, ``mistral_large5``) Mistral-format checkpoint -> SInfer v2 artifact.

The release is a Mistral checkpoint (``params.json``, ``consolidated-*.safetensors``, ``tekken.json``), not an HF one.
Its 72 sublayers (``hybrid_layer_pattern``) are served as 40 BLOCKS: one mixer (``M`` gated delta product, ``*``
sparse MQA) plus the FFN that follows it in the pattern (``-`` dense, ``E`` MoE, or none). The checkpoint names
tensors by sublayer: a dense FFN sits under its own index, an MoE FFN under its block's mixer index.

Every object is the checkpoint's words, never re-rounded: BF16 / FP32 tensors are bit copies (row-concatenated where
the engine runs one GEMM over several projections), the routed NVFP4 experts keep their codes and E4M3 block scales
(the scales only move into the layout's 128x4 tiles) with each expert's FP32 second level as ``<bank>_scale``. The
per-block FP8 ``qscale_weight`` tensors of the BF16 trunk are not carried (the BF16 weights are served).

The Pixtral vision tower rides along as ``vision/*`` (BF16 bit copies; ``--no-vision`` leaves it out): the patch
conv as a [2048, 3 x 14 x 14] linear, w1 | w3 of each block row-concatenated into one gate-up GEMM, and the 2 x 2
patch merger's columns reordered from vLLM's channel-major unfold order (c * 4 + k) to patch-major (k * 2048 + c), so
the engine pools four consecutive patch columns in merge order as a view (family/pixtral_vision.cpp).
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open

from surogate.serve.artifact.container import (
    RAW_BYTES_V1,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceSpec,
    TensorSpec,
)
from surogate.serve.artifact.layouts import encode_direct, encode_nvfp4

from surogate.serve.convert.common.conversion import encode_tensor_payload
from surogate.serve.convert.common.inventory import W8

from .tekken import tekken_to_tokenizer_json

ARCHITECTURE = "nemochonk"
SCHEMA = "nemochonk-artifact/1"
CONFIG_RESOURCE = "nemochonk/config.json"
PARAMS_RESOURCE = "nemochonk/params.json"
CONTIGUOUS = "contiguous-le-v1"
BLOCK_SCALE = "blockscale-k16-m128x4-v1"
ROW_SPLIT = "row-split-k128-v1"
_DTYPE = {"BF16": torch.bfloat16, "FP32": torch.float32}
_ST_DTYPE = {"BF16": "BF16", "FP32": "F32"}
_IDENTITY = torch.tensor(1.0, dtype=torch.float32)

#: GDP in-projection rows, in the order the engine's kernels read them.
GDP_IN_PARTS = ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")
#: Checkpoint tensors deliberately not carried.
SKIPPED_SUFFIXES = (".qscale_weight",)
VISION_PREFIXES = ("vision_encoder", "patch_merger", "pre_mm_projector_norm", "vision_language_adapter")


@dataclass(frozen=True)
class Block:
    index: int        #: block number 0..39
    mixer_layer: int  #: checkpoint sublayer index of the mixer
    mixer: str        #: "gdp" or "mqa"
    ffn: str | None   #: None, "dense" or "moe"
    ffn_layer: int | None  #: checkpoint sublayer index the FFN's tensors sit under


def blocks_of(pattern: str) -> list[Block]:
    out: list[list] = []
    for i, c in enumerate(pattern):
        if c in "M*":
            out.append([len(out), i, "gdp" if c == "M" else "mqa", None, None])
        elif c == "-":
            if not out or out[-1][3] is not None:
                raise ValueError(f"hybrid_layer_pattern: FFN at {i} has no mixer of its own")
            out[-1][3:] = ["dense", i]
        elif c == "E":
            if not out or out[-1][3] is not None:
                raise ValueError(f"hybrid_layer_pattern: FFN at {i} has no mixer of its own")
            out[-1][3:] = ["moe", out[-1][1]]
        else:
            raise ValueError(f"hybrid_layer_pattern: unknown sublayer {c!r}")
    return [Block(*b) for b in out]


@dataclass
class Geometry:
    params: dict
    blocks: list[Block]
    hidden: int
    vocab: int
    streams: int
    query_heads: int
    kv_heads: int
    head_dim: int
    dense_intermediate: int
    gdp_heads: int
    gdp_key_dim: int
    gdp_value_dim: int
    gdp_householder: int
    conv_kernel: int
    experts: int
    experts_per_token: int
    expert_hidden: int
    latent: int
    shared_hidden: int
    routed_scale: float
    eps: float
    indexer_heads: int
    indexer_head_dim: int
    indexer_top_k: int
    indexer_eps: float
    clamp: float
    max_forget: float
    max_context: int
    mtp: bool = False          #: carry the MTP draft head (mtp/*)

    @property
    def gdp_in_rows(self) -> int:
        h, dk, dv, n = self.gdp_heads, self.gdp_key_dim, self.gdp_value_dim, self.gdp_householder
        return h * dk + h * n * dk + h * n * dv + h * dv + h + h * n

    @property
    def gdp_conv_channels(self) -> int:
        h, dk, dv, n = self.gdp_heads, self.gdp_key_dim, self.gdp_value_dim, self.gdp_householder
        return h * dk + h * n * dk + h * n * dv


def geometry_of(params: dict) -> Geometry:
    p = params
    gdp, moe, dsa = p["gdp"], p["moe"], p["dsa"]
    wide = p["residual"]["wide_residual"]
    checks = {
        "nope": p.get("nope") == "nope",
        "ffn_type squared_relu": p.get("ffn_type") == "squared_relu",
        "unemb_logits_in_fp32": bool(p.get("unemb_logits_in_fp32")),
        "untied embeddings": p.get("tied_embeddings") is False,
        "gdp output_gate mamba2": gdp.get("output_gate") == "mamba2",
        "gdp decay softplus without a lower bound": gdp["decay"].get("activation") == "softplus"
        and gdp["decay"].get("lower_bound") is None,
        "gdp n_v_heads == n_qk_heads": gdp["n_v_heads"] == gdp["n_qk_heads"],
        "moe shortcut pos1": bool(moe.get("shortcut_moe_pos1")),
        "moe latent rms norm": bool(moe.get("expert_latent_rms_norm")),
        "moe normalized sigmoid": moe.get("renorm_strategy") == "NORMALIZED_SIGMOID",
        "moe bias in score space": moe.get("router_bias_space") == "score" and bool(moe.get("use_load_balancing_bias")),
        "one shared expert": moe.get("num_shared_experts") == 1,
        "one expert group": moe.get("num_expert_groups") == 1,
        "routed experts nvfp4": p.get("quantization", {}).get("routed_experts_qformat") == "nvfp4",
        "no residual discount": p["residual"].get("residual_discount") is None,
        "wide embedding off": wide.get("wide_embedding") is False,
        "dsa without rope": dsa.get("rope_head_dim") == 0,
    }
    mtp = p.get("mtp")
    if mtp is not None:
        checks.update({
            "mtp one layer": mtp.get("n_layers") == 1,
            "mtp megatron norms": mtp.get("norm_strategy") == "megatron",
            "mtp moe with shortcut": bool(mtp.get("is_moe")) and bool(mtp.get("shortcut_moe")),
            "mtp from the last layer": str(mtp.get("target_activation_layers")) == "-1",
            "mtp nope": mtp.get("nope") == "nope",
            "mtp no dspark": mtp.get("dspark") is None,
        })
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"params.json: not the architecture this converter serves: {failed}")
    return Geometry(
        params=p, blocks=blocks_of(p["hybrid_layer_pattern"]), hidden=p["dim"], vocab=p["vocab_size"],
        streams=wide["num_residuals"], query_heads=p["n_heads"], kv_heads=p["n_kv_heads"], head_dim=p["head_dim"],
        dense_intermediate=p["hidden_dim"], gdp_heads=gdp["n_qk_heads"], gdp_key_dim=gdp["qk_head_dim"],
        gdp_value_dim=gdp["v_head_dim"], gdp_householder=gdp["num_householder"], conv_kernel=gdp["conv_kernel_size"],
        experts=moe["num_experts"], experts_per_token=moe["num_experts_per_tok"], expert_hidden=moe["expert_hidden_dim"],
        latent=moe["expert_latent_dim"], shared_hidden=moe["expert_hidden_dim"], routed_scale=float(moe["routed_scale"]),
        eps=float(p["norm_eps"]), indexer_heads=dsa["n_heads"], indexer_head_dim=dsa["head_dim"],
        indexer_top_k=dsa["topk"], indexer_eps=float(dsa["norm_eps"]), clamp=float(p["squared_relu_tanh_clamp_scale"]),
        max_forget=float(wide["retention"]["max_forget"]), max_context=int(p["max_position_embeddings"]),
        mtp=mtp is not None)


@dataclass
class Entry:
    name: str
    shape: tuple[int, ...]
    format: str
    layout: str
    kind: str                      #: "direct" (concatenated sources) or "nvfp4" (an expert bank)
    sources: tuple[str, ...] = ()
    extra: dict = field(default_factory=dict)


def _round_up(n: int, m: int) -> int:
    return (n + m - 1) // m * m


def _rows_padded(tensor, shape):
    """The concatenated parts as `shape`, zero rows appended up to shape[0] (gdp/in_proj: 18528 -> 18560, so the W8
    MMA routes, which need whole 64s of rows, take it; the engine reads only the first 18528)."""
    flat = tensor.reshape(-1)
    if len(shape) != 2:
        return flat.reshape(shape)
    missing = shape[0] * shape[1] - flat.numel()
    if missing < 0 or missing % shape[1] != 0:
        raise ValueError(f"{shape}: {flat.numel()} source elements")
    if missing:
        flat = torch.cat([flat, flat.new_zeros(missing)])
    return flat.reshape(shape)


def _direct(name, shape, sources, fmt="BF16") -> Entry:
    return Entry(name, tuple(shape), fmt, CONTIGUOUS, "direct", tuple(sources))


def build_inventory(g: Geometry) -> list[Entry]:
    D, S = g.hidden, g.streams
    out = [
        _direct("text/embedding", (g.vocab, D), ["tok_embeddings.weight"]),
        _direct("text/output_head", (g.vocab, D), ["output.weight"]),
        _direct("text/final_norm", (D,), ["norm.weight"]),
        _direct("text/readout", (S,), ["wide_residual_readout.read_logit"]),
    ]
    for b in g.blocks:
        p = f"text/blocks/{b.index}/"
        m = f"layers.{b.mixer_layer}."
        a = m + "attention."
        out += [
            _direct(p + "attn_read", (S,), [m + "attention_connection.reader.read_logit"]),
            _direct(p + "attn_write", (S,), [m + "attention_connection.writer.write_logit"]),
            _direct(p + "attn_retention", (S,), [m + "attention_connection.writer.discount.retention_logit"]),
            _direct(p + "attn_norm", (D,), [m + "attention_norm.weight"]),
        ]
        if b.mixer == "gdp":
            H, dk, dv = g.gdp_heads, g.gdp_key_dim, g.gdp_value_dim
            out += [
                Entry(p + "gdp/in_proj", (_round_up(g.gdp_in_rows, 64), D), "BF16", CONTIGUOUS, "direct",
                      tuple(a + part + ".weight" for part in GDP_IN_PARTS)),
                _direct(p + "gdp/conv", (g.gdp_conv_channels, g.conv_kernel),
                        [a + f"{x}_conv1d.weight" for x in "qkv"]),
                _direct(p + "gdp/a_log", (H,), [a + "decay.A_log"]),
                _direct(p + "gdp/dt_bias", (H,), [a + "decay.dt_bias"]),
                _direct(p + "gdp/o_norm", (H * dv,), [a + "o_norm.weight"]),
                _direct(p + "gdp/wo", (D, H * dv), [a + "wo.weight"]),
            ]
        else:
            out += _mqa_entries(g, p, a)
        if b.ffn is None:
            continue
        f = f"layers.{b.ffn_layer}."
        out += [
            _direct(p + "ffn_read", (S,), [f + "ffn_connection.reader.read_logit"]),
            _direct(p + "ffn_write", (S,), [f + "ffn_connection.writer.write_logit"]),
            _direct(p + "ffn_retention", (S,), [f + "ffn_connection.writer.discount.retention_logit"]),
            _direct(p + "ffn_norm", (D,), [f + "ffn_norm.weight"]),
        ]
        if b.ffn == "dense":
            out += [
                _direct(p + "ffn/w1", (g.dense_intermediate, D), [f + "ffn.ffn.w1.weight"]),
                _direct(p + "ffn/w2", (D, g.dense_intermediate), [f + "ffn.ffn.w2.weight"]),
            ]
            continue
        out.append(_direct(p + "moe/shortcut_read", (S,), [f + "shortcut_moe_reader.read_logit"]))
        out += _moe_entries(g, p, f)
    if g.mtp:
        out += _mtp_entries(g)
    return out


def _mqa_entries(g: Geometry, p: str, a: str) -> list[Entry]:
    """An MQA mixer (and its DSA indexer) at engine prefix `p` from checkpoint prefix `a` (`...attention.`)."""
    D = g.hidden
    q, kv = g.query_heads * g.head_dim, g.kv_heads * g.head_dim
    i = a + "indexer."
    return [
        _direct(p + "attn/wqkv", (q + 2 * kv, D), [a + "wq.weight", a + "wk.weight", a + "wv.weight"]),
        _direct(p + "attn/wo", (D, q), [a + "wo.weight"]),
        _direct(p + "indexer/q_norm", (D,), [i + "q_input_norm.weight"]),
        _direct(p + "indexer/q_norm_bias", (D,), [i + "q_input_norm.bias"]),
        _direct(p + "indexer/wq", (g.indexer_heads * g.indexer_head_dim, D), [i + "wq_b.weight"]),
        _direct(p + "indexer/wk", (g.indexer_head_dim, D), [i + "wk.weight"]),
        _direct(p + "indexer/k_norm", (g.indexer_head_dim,), [i + "k_norm.weight"]),
        _direct(p + "indexer/k_norm_bias", (g.indexer_head_dim,), [i + "k_norm.bias"]),
        _direct(p + "indexer/weights", (g.indexer_heads, D), [i + "weights_proj.weight"]),
    ]


def _moe_entries(g: Geometry, p: str, f: str) -> list[Entry]:
    """A shortcut latent MoE at engine prefix `p` from checkpoint prefix `f` (the shortcut reader excluded)."""
    D = g.hidden
    E, L, I = g.experts, g.latent, g.expert_hidden
    out = [
        _direct(p + "moe/shortcut_norm", (D,), [f + "shortcut_moe_pre_norm.weight"]),
        _direct(p + "moe/gate", (E, D), [f + "gate.weight"]),
        _direct(p + "moe/router_bias", (E,), [f + "router_biases"], "FP32"),
        _direct(p + "moe/latent_down", (L, D), [f + "routed_expert_down_proj.weight"]),
        _direct(p + "moe/latent_norm", (L,), [f + "routed_expert_norm.weight"]),
        _direct(p + "moe/latent_up", (D, L), [f + "routed_expert_up_proj.weight"]),
        _direct(p + "moe/shared_w1", (g.shared_hidden, D), [f + "shared_experts.w1.weight"]),
        _direct(p + "moe/shared_w2", (D, g.shared_hidden), [f + "shared_experts.w2.weight"]),
    ]
    for w, rows, cols in (("w1", I, L), ("w2", L, I)):
        out.append(Entry(p + f"moe/{w}", (E * rows, cols), "NVFP4", BLOCK_SCALE, "nvfp4",
                         tuple(f"{f}experts.{e}.{w}" for e in range(E)), {"rows": rows, "cols": cols}))
        out.append(Entry(p + f"moe/{w}_scale", (E,), "FP32", CONTIGUOUS, "expert_scale",
                         tuple(f"{f}experts.{e}.{w}.weight_scale_2" for e in range(E))))
    return out


def _mtp_entries(g: Geometry) -> list[Entry]:
    """The MTP draft head (Megatron norms, one MQA + shortcut-MoE layer on a single residual stream):
    x = fc([norm_e(embed(token)); norm_h(h)]), h the target's final normed hidden; then
    r = x + attn(attn_norm(x)); out = norm(r + routed(shortcut_norm(x)) + shared(ffn_norm(r)))."""
    D = g.hidden
    m = "mtp_layers.0."
    out = [
        _direct("mtp/fc", (D, 2 * D), ["mtp_linear.weight"]),
        _direct("mtp/norm_e", (D,), ["mtp_norm_e.weight"]),
        _direct("mtp/norm_h", (D,), ["mtp_norm_h.weight"]),
        _direct("mtp/norm", (D,), ["mtp_norm.weight"]),
        _direct("mtp/attn_norm", (D,), [m + "attention_norm.weight"]),
        _direct("mtp/ffn_norm", (D,), [m + "ffn_norm.weight"]),
    ]
    out += _mqa_entries(g, "mtp/", m + "attention.")
    out += _moe_entries(g, "mtp/", m)
    return out


def vision_geometry(params: dict) -> dict[str, int | float]:
    """The root ``vision_geometry`` member for params.json's ``vision_encoder`` (vLLM pixtral.py VisionTransformer +
    PatchMerger + VisionLanguageAdapter, as MistralLarge5ForConditionalGeneration configures them)."""
    v = params["vision_encoder"]
    hidden, heads, patch, merge = (int(v[k]) for k in ("hidden_size", "num_attention_heads", "patch_size",
                                                         "spatial_merge_size"))
    side = int(v["max_image_size"]) // patch  # the largest patch grid side
    if (v.get("mm_projector_id") != "patch_merge" or merge != 2 or not v.get("add_pre_mm_projector_layer_norm") or
            v.get("adapter_bias", True) or not v.get("projector_gelu_tanh_approximate") or
            int(v["num_channels"]) != 3 or hidden % heads or hidden // heads != 128 or side % merge or
            float(params["norm_eps"]) != 1e-5):
        raise ValueError(f"unsupported Pixtral vision_encoder: {dict(v)}")
    return {
        "pixtral": 1, "layers": int(v["num_hidden_layers"]), "hidden": hidden,
        "intermediate": int(v["intermediate_size"]), "heads": heads, "patch_dim": 3 * patch * patch, "merge": merge,
        # No learned position table: the grid bound, which the control arithmetic sizes from.
        "position_embeddings": side * side,
        "rotary_dim": hidden // heads, "rope_theta": float(v["rope_theta"]),
        # The adapter maps to the decoder's width through a hidden layer of that same width.
        "projector_hidden": int(params["dim"]), "output_hidden": int(params["dim"]),
        "max_image_tokens": (side // merge) ** 2,
        # The tower's RMSNorms are 1e-5 (pixtral.py); the pre-merger norm takes the text eps, checked equal above.
        "norm_epsilon": 1e-5,
    }


def vision_entries(params: dict) -> list[Entry]:
    vg = vision_geometry(params)
    h, m, d = vg["hidden"], vg["intermediate"], vg["output_hidden"]
    ve = "vision_encoder."
    out = [
        _direct("vision/patch_embedding", (h, vg["patch_dim"]), [ve + "patch_conv.weight"]),
        _direct("vision/pre_norm", (h,), [ve + "ln_pre.weight"]),
        _direct("vision/merge_norm", (h,), ["pre_mm_projector_norm.weight"]),
        Entry("vision/merger", (h, 4 * h), "BF16", CONTIGUOUS, "merger", ("patch_merger.merging_layer.weight",)),
        _direct("vision/projector/in", (d, h), ["vision_language_adapter.w_in.weight"]),
        _direct("vision/projector/out", (d, d), ["vision_language_adapter.w_out.weight"]),
    ]
    for i in range(vg["layers"]):
        p, src = f"vision/layers/{i}/", f"{ve}transformer.layers.{i}."
        out += [
            _direct(p + "attention_norm", (h,), [src + "attention_norm.weight"]),
            _direct(p + "ffn_norm", (h,), [src + "ffn_norm.weight"]),
            _direct(p + "attention/query", (h, h), [src + "attention.wq.weight"]),
            _direct(p + "attention/key", (h, h), [src + "attention.wk.weight"]),
            _direct(p + "attention/value", (h, h), [src + "attention.wv.weight"]),
            _direct(p + "attention/output", (h, h), [src + "attention.wo.weight"]),
            _direct(p + "mlp/gate_up", (2 * m, h), [src + "feed_forward.w1.weight", src + "feed_forward.w3.weight"]),
            _direct(p + "mlp/down", (h, m), [src + "feed_forward.w2.weight"]),
        ]
    return out


class Checkpoint:
    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        self.params = json.loads((self.dir / "params.json").read_text())
        index = json.loads((self.dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self.map = index
        self.files = {f: safe_open(str(self.dir / f), "pt", device="cpu") for f in sorted(set(index.values()))}
        self.headers: dict[str, tuple[str, list[int]]] = {}
        for f in self.files:
            with open(self.dir / f, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            for k, v in h.items():
                self.headers[k] = (v["dtype"], v["shape"])

    def get(self, name: str) -> torch.Tensor:
        return self.files[self.map[name]].get_tensor(name)

    def carried_names(self, vision: bool) -> list[str]:
        return [n for n in self.map
                if (vision or not n.startswith(VISION_PREFIXES)) and not n.endswith(SKIPPED_SUFFIXES)]

    def has_vision(self) -> bool:
        return "vision_encoder" in self.params and any(n.startswith(VISION_PREFIXES) for n in self.map)


def covered_sources(entries: list[Entry]) -> list[str]:
    out = []
    for e in entries:
        if e.kind == "nvfp4":
            for s in e.sources:
                out += [s + ".weight", s + ".weight_scale"]
        else:
            out += list(e.sources)
    return out


def preflight(ckpt: Checkpoint, entries: list[Entry], vision: bool = False) -> None:
    """Every carried checkpoint tensor is read exactly once, with the declared dtype and element count."""
    problems: list[str] = []
    counts: dict[str, int] = {}
    for name in covered_sources(entries):
        counts[name] = counts.get(name, 0) + 1
    problems += [f"{n} is read by {c} objects" for n, c in counts.items() if c != 1]
    expected = set(ckpt.carried_names(vision))
    problems += [f"checkpoint tensor not carried: {n}" for n in sorted(expected - set(counts))]
    problems += [f"object reads a tensor the checkpoint lacks: {n}" for n in sorted(set(counts) - expected)]
    for e in entries:
        if e.kind == "nvfp4":
            rows, cols = e.extra["rows"], e.extra["cols"]
            for s in e.sources[:1] + e.sources[-1:]:
                if ckpt.headers.get(s + ".weight") != ("U8", [rows, cols // 2]) or \
                        ckpt.headers.get(s + ".weight_scale") != ("F8_E4M3", [rows, cols // 16]):
                    problems.append(f"{e.name}: {s} is not NVFP4 [{rows}, {cols}]")
            continue
        want = "F32" if e.kind == "expert_scale" else "BF16" if e.kind == "w8" else _ST_DTYPE[e.format]
        total = 0
        for s in e.sources:
            if s not in ckpt.headers:
                continue
            dtype, shape = ckpt.headers[s]
            if dtype != want:
                problems.append(f"{e.name}: source {s} is {dtype}, object is {want}")
            n = 1
            for d in shape:
                n *= d
            total += n
        elements = 1
        for d in e.shape:
            elements *= d
        padded = e.name.endswith("gdp/in_proj") and total % e.shape[1] == 0 and \
            e.shape[0] == _round_up(total // e.shape[1], 64)  # zero rows up to a whole 64
        if total != elements and not padded:
            problems.append(f"{e.name}: sources hold {total} values, object {e.shape} needs {elements}")
    if problems:
        raise ValueError("inventory disagrees with the checkpoint:\n  " + "\n  ".join(problems[:20]))


#: The dense projections `--dense w8` stores W8G32_F16S (int8, one binary16 scale per 32): the decode GEMV route reads
#: half the bytes. The router gate (FP32 logits), the embedding (a gather) and every vector stay BF16 / FP32.
W8_SUFFIXES = ("gdp/in_proj", "gdp/wo", "attn/wqkv", "attn/wo", "ffn/w1", "ffn/w2", "moe/latent_down", "moe/latent_up",
               "moe/shared_w1", "moe/shared_w2")
W8_GLOBALS = ("text/output_head", "mtp/fc")
DENSE_MODES = ("bf16", "w8")
WEIGHTS_IDS = {"bf16": "release-bf16-trunk+nvfp4-experts", "w8": "w8-trunk+nvfp4-experts"}


def apply_dense_mode(entries: list[Entry], dense: str) -> list[Entry]:
    if dense not in DENSE_MODES:
        raise ValueError(f"--dense {dense}: expected one of {DENSE_MODES}")
    if dense == "bf16":
        return entries
    out = []
    for e in entries:
        if e.kind == "direct" and (e.name in W8_GLOBALS or e.name.endswith(W8_SUFFIXES)):
            e = Entry(e.name, e.shape, W8, ROW_SPLIT, "w8", e.sources, e.extra)
        out.append(e)
    return out


#: Tekken's control tokens ([THINK], [/THINK], [TOOL_CALLS], [ARGS], EOS, ...): always in the draft shortlist, which
#: frequencies counted over decoded text never see.
TEKKEN_SPECIALS = 1000


def draft_shortlist(counts_path: str | Path, rows: int, vocab: int) -> list[int]:
    """The draft head's token ids: every control token, then the most frequent of `counts_path` (an int64 [vocab]
    .npy of token counts), ties by id; ascending."""
    import numpy as np

    counts = np.load(counts_path)
    if counts.shape != (vocab,):
        raise ValueError(f"{counts_path}: {counts.shape}, expected ({vocab},) token counts")
    if not TEKKEN_SPECIALS < rows <= vocab:
        raise ValueError(f"--draft-vocab {rows}: expected ({TEKKEN_SPECIALS}, {vocab}]")
    order = [int(t) for t in np.argsort(-counts, kind="stable") if t >= TEKKEN_SPECIALS]
    return sorted(list(range(TEKKEN_SPECIALS)) + order[: rows - TEKKEN_SPECIALS])


def draft_head_entries(g: Geometry, ids: list[int], dense: str) -> list[Entry]:
    """`text/draft_head` (the output head's rows for `ids`, in the head's format) + `text/draft_head_token_ids`: the
    runtime's shortlist proposal head (an MTP draft reads N rows instead of 262144). Derived: not in preflight."""
    fmt, layout = (W8, ROW_SPLIT) if dense == "w8" else ("BF16", CONTIGUOUS)
    return [Entry("text/draft_head", (len(ids), g.hidden), fmt, layout, "head_rows", (), {"ids": ids}),
            Entry("text/draft_head_token_ids", (len(ids),), "I32", CONTIGUOUS, "token_ids", (), {"ids": ids})]


def payload(ckpt: Checkpoint, e: Entry) -> bytes:
    if e.kind == "head_rows":
        rows = ckpt.get("output.weight")[torch.tensor(e.extra["ids"], dtype=torch.long)].contiguous()
        if e.format == "BF16":
            return encode_direct(rows, "BF16")
        return encode_tensor_payload(rows, TensorSpec(e.name, e.shape, e.format, e.layout), "cpu")
    if e.kind == "token_ids":
        return encode_direct(torch.tensor(e.extra["ids"], dtype=torch.int32), "I32")
    if e.kind == "w8":
        parts = [ckpt.get(s).reshape(-1) for s in e.sources]
        tensor = parts[0] if len(parts) == 1 else torch.cat(parts)
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"{e.name}: {tensor.dtype}, expected BF16 to quantise")
        return encode_tensor_payload(_rows_padded(tensor, e.shape), TensorSpec(e.name, e.shape, e.format, e.layout), "cpu")
    if e.kind == "merger":
        # [out, c * 4 + k] (vLLM's F.unfold / _merge_patches_by_index order) -> [out, k * hidden + c]
        w = ckpt.get(e.sources[0])
        rows, cols = e.shape
        return encode_direct(w.reshape(rows, cols // 4, 4).permute(0, 2, 1).contiguous().reshape(rows, cols), "BF16")
    if e.kind in ("direct", "expert_scale"):
        parts = [ckpt.get(s).reshape(-1) for s in e.sources]
        tensor = parts[0] if len(parts) == 1 else torch.cat(parts)
        if tensor.dtype != _DTYPE[e.format]:
            raise TypeError(f"{e.name}: {tensor.dtype}, expected {e.format}")
        return encode_direct(_rows_padded(tensor, e.shape), e.format)
    if e.kind == "nvfp4":
        codes = torch.cat([ckpt.get(s + ".weight") for s in e.sources])
        scales = torch.cat([ckpt.get(s + ".weight_scale") for s in e.sources])
        if codes.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn:
            raise TypeError(f"{e.name}: expected U8 codes and E4M3 scales")
        return encode_nvfp4(codes, scales.view(torch.uint8), _IDENTITY, e.shape)
    raise ValueError(f"unknown entry kind {e.kind}")


def text_geometry(g: Geometry, draft_vocab: int = 0) -> dict[str, int | float]:
    """The root ``geometry`` member, in existing TextGeometry fields. ``layers`` counts BLOCKS."""
    return {
        "hidden": g.hidden, "residual": g.streams * g.hidden, "layers": len(g.blocks),
        "intermediate": g.expert_hidden, "dense_intermediate": g.dense_intermediate,
        "shared_intermediate": g.shared_hidden, "output_rows": g.vocab, "token_domain": g.vocab,
        "query_heads": g.query_heads, "kv_heads": g.kv_heads, "head_dim": g.head_dim,
        "rotary_dim": 0, "rope_theta": 0.0, "rms_epsilon": g.eps, "max_context": g.max_context,
        "attention_scale": float(g.head_dim) ** -0.5,
        "gdn_conv_kernel": g.conv_kernel, "gdn_key_heads": g.gdp_heads, "gdn_key_head_dim": g.gdp_key_dim,
        "gdn_value_heads": g.gdp_heads, "gdn_value_head_dim": g.gdp_value_dim,
        "gdn_scale": float(g.gdp_key_dim) ** -0.5,
        "experts": g.experts, "experts_per_token": g.experts_per_token, "routed_scale": g.routed_scale,
        "indexer_heads": g.indexer_heads, "indexer_head_dim": g.indexer_head_dim,
        "indexer_top_k": g.indexer_top_k, "indexer_norm_epsilon": g.indexer_eps,
        "mtp_layers": 1 if g.mtp else 0, "draft_vocab": draft_vocab,
    }


def layer_types(g: Geometry) -> list[str]:
    return ["linear_attention" if b.mixer == "gdp" else "full_attention" for b in g.blocks]


def config_document(g: Geometry, model_dir: Path) -> dict:
    return {
        "schema": SCHEMA,
        "source": {"repo": "primitive-ai/NemoChonk-Nano-95B-A7B-Preview-NVFP4A16", "dir": str(model_dir)},
        "converter": {"module": "surogate.serve.convert.nemochonk", "git_commit": _git_commit()},
        "blocks": [{"block": b.index, "mixer": b.mixer, "ffn": b.ffn or "none",
                    "mixer_layer": b.mixer_layer, "ffn_layer": b.ffn_layer} for b in g.blocks],
        "text": {
            "hidden": g.hidden, "streams": g.streams, "vocab": g.vocab, "eps": g.eps,
            "max_forget": g.max_forget, "clamp": g.clamp, "gdp_householder": g.gdp_householder,
            "latent": g.latent, "routed_scale": g.routed_scale, "bos_token_id": 1, "eos_token_id": 2,
            "pad_token_id": 11,
        },
    }


def _git_commit() -> str:
    root = Path(__file__).resolve().parents[4]
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "surogate/serve"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def frontend_resources(model_dir: Path) -> list[tuple[str, bytes]]:
    tokenizer, facts = tekken_to_tokenizer_json(model_dir / "tekken.json")
    specials = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>"}
    config = {**specials, "add_bos_token": True, "add_eos_token": False,
              "model_max_length": 1048576, "tokenizer_class": "TekkenTokenizer"}
    generation = {"bos_token_id": facts["bos_token_id"], "eos_token_id": facts["eos_token_id"],
                  "pad_token_id": facts["pad_token_id"],
                  "do_sample": True, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
    dump = lambda doc: (json.dumps(doc, ensure_ascii=False, indent=1) + "\n").encode("utf-8")  # noqa: E731
    return [
        ("frontend/tokenizer.json", json.dumps(tokenizer, ensure_ascii=False).encode("utf-8")),
        ("frontend/tokenizer_config.json", dump(config)),
        ("frontend/generation_config.json", dump(generation)),
    ]


def convert(model_dir: str | Path, out_path: str | Path, *, dense: str = "w8", draft_counts: str | Path | None = None,
            draft_vocab: int = 65536, vision: bool = True, log=print) -> dict:
    started = time.time()
    ckpt = Checkpoint(model_dir)
    g = geometry_of(ckpt.params)
    vision = vision and ckpt.has_vision()
    entries = apply_dense_mode(build_inventory(g), dense)
    if vision:
        entries += vision_entries(ckpt.params)
    preflight(ckpt, entries, vision)
    ids = draft_shortlist(draft_counts, draft_vocab, g.vocab) if draft_counts is not None else []
    if ids:
        entries += draft_head_entries(g, ids, dense)
    resources = [(CONFIG_RESOURCE, (json.dumps(config_document(g, ckpt.dir), indent=1) + "\n").encode()),
                 (PARAMS_RESOURCE, (ckpt.dir / "params.json").read_bytes())]
    resources += frontend_resources(ckpt.dir)
    specs = [ResourceSpec(name, RAW_BYTES_V1, len(data)) for name, data in resources]
    specs += [TensorSpec(e.name, e.shape, e.format, e.layout) for e in entries]
    identity = ArtifactIdentity(model_id="primitive-ai/NemoChonk-Nano-95B-A7B-Preview-NVFP4A16",
                                weights_id=WEIGHTS_IDS[dense], architecture=ARCHITECTURE)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    with ArtifactWriter(partial, identity, specs, geometry=text_geometry(g, len(ids)), layer_types=layer_types(g),
                        vision_geometry=vision_geometry(ckpt.params) if vision else None) as writer:
        for name, data in resources:
            writer.write(name, data)
        for i, e in enumerate(entries):
            writer.write(e.name, payload(ckpt, e))
            if i % 50 == 0 or e.kind in ("nvfp4",) or e.name in W8_GLOBALS:
                log(f"[{time.time() - started:7.1f}s] {i + 1}/{len(entries)} {e.name} {e.format} {list(e.shape)}")
    partial.replace(out)
    log(f"wrote {out} ({out.stat().st_size} bytes) in {time.time() - started:.1f}s")
    return {"objects": len(specs), "tensors": len(entries), "bytes": out.stat().st_size,
            "seconds": time.time() - started}


__all__ = ["ARCHITECTURE", "CONFIG_RESOURCE", "PARAMS_RESOURCE", "SCHEMA", "blocks_of", "build_inventory",
           "convert", "geometry_of", "layer_types", "payload", "preflight", "text_geometry", "vision_entries",
           "vision_geometry"]
