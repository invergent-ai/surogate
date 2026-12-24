#!/usr/bin/env python3
"""Write a trainer view of the NemoChonk-Nano release (Mistral consolidated layout).

The release has no HF config and stores its tensors under Mistral names (params.json, consolidated-*.safetensors,
tekken.json). The trainer's declaration (surogate/dsl/models/nemochonk.py) maps those names as they are; this script
writes the directory the trainer loads:

  config.json                    model_type ``nemochonk``, the 40 blocks (or the first ``--layers N``) as the lists
                                 block_mixers / block_ffns / block_mixer_layers / block_ffn_layers, the geometry from
                                 params.json, and a ModelOpt MIXED_PRECISION quantization_config: the routed experts
                                 NVFP4 (``layers.{m}.experts``), every other weight of the view BF16 as stored
  model.safetensors.index.json   the release index (same tensor names, same shard files)
  consolidated-*.safetensors     symlinks to the release shards
  tokenizer.json, tokenizer_config.json
                                 from tekken.json (surogate/serve/convert/nemochonk/tekken.py, the engine's tokenizer)

Pure Python: the standard library and the safetensors header format (8-byte length + JSON) only, no torch. Before
writing, it checks params.json describes the architecture the declaration computes and that every tensor the view's
blocks map is in the shards with the dtype and shape the declaration expects (``--no-check`` skips the shard scan).

    python scripts/nemochonk_training_view.py --release /path/to/NemoChonk-Nano --out /path/to/view [--layers N]
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

RELEASE_INDEX = "consolidated.safetensors.index.json"
VIEW_INDEX = "model.safetensors.index.json"


def _repo_import():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))


def block_schedule(pattern: str):
    """The release's blocks (the declaration's schedule, which is the serving converter's ``blocks_of``)."""
    _repo_import()
    from surogate.dsl.models.nemochonk import nemochonk_block_schedule

    return nemochonk_block_schedule(pattern)


# ---- params.json -> geometry ------------------------------------------------------------------------------------


def architecture_problems(p: dict) -> list[str]:
    """What in params.json differs from the function the declaration computes (the serving converter's checks)."""
    gdp, moe, dsa = p.get("gdp") or {}, p.get("moe") or {}, p.get("dsa") or {}
    residual = p.get("residual") or {}
    wide = residual.get("wide_residual") or {}
    decay = gdp.get("decay") or {}
    checks = {
        "nope": p.get("nope") == "nope",
        "ffn_type squared_relu": p.get("ffn_type") == "squared_relu",
        "untied embeddings": p.get("tied_embeddings") is False,
        "gdp output_gate mamba2": gdp.get("output_gate") == "mamba2",
        "gdp decay softplus without a lower bound": decay.get("activation") == "softplus"
        and decay.get("lower_bound") is None,
        "gdp n_v_heads == n_qk_heads": gdp.get("n_v_heads") == gdp.get("n_qk_heads"),
        "moe shortcut pos1": bool(moe.get("shortcut_moe_pos1")),
        "moe latent rms norm": bool(moe.get("expert_latent_rms_norm")),
        "moe normalized sigmoid": moe.get("renorm_strategy") == "NORMALIZED_SIGMOID",
        "moe bias in score space": moe.get("router_bias_space") == "score" and bool(moe.get("use_load_balancing_bias")),
        "one shared expert": moe.get("num_shared_experts") == 1,
        "one expert group": moe.get("num_expert_groups") == 1,
        "routed experts nvfp4": (p.get("quantization") or {}).get("routed_experts_qformat") == "nvfp4",
        "no residual discount": residual.get("residual_discount") is None,
        "wide embedding off": wide.get("wide_embedding") is False,
        "dsa without rope": dsa.get("rope_head_dim") == 0,
    }
    return [name for name, ok in checks.items() if not ok]


def view_config(params: dict, n_blocks: int | None = None, tokens: dict | None = None) -> dict:
    """config.json of a view of the first ``n_blocks`` blocks (all of them by default)."""
    p = params
    gdp, moe, dsa = p["gdp"], p["moe"], p["dsa"]
    wide = p["residual"]["wide_residual"]
    plans = block_schedule(p["hybrid_layer_pattern"])
    if n_blocks is None:
        n_blocks = len(plans)
    if not 1 <= n_blocks <= len(plans):
        raise ValueError(f"--layers must be 1..{len(plans)}, got {n_blocks}")
    plans = plans[:n_blocks]
    heads, key_dim, value_dim = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"]
    config = {
        "architectures": ["NemoChonkForCausalLM"],
        "model_type": "nemochonk",
        "torch_dtype": "bfloat16",
        "vocab_size": p["vocab_size"],
        "hidden_size": p["dim"],
        "num_hidden_layers": n_blocks,
        "hybrid_layer_pattern": p["hybrid_layer_pattern"],
        "block_mixers": [b.mixer for b in plans],
        "block_ffns": [b.ffn for b in plans],
        "block_mixer_layers": [b.mixer_layer for b in plans],
        "block_ffn_layers": [b.ffn_layer for b in plans],
        "num_streams": wide["num_residuals"],
        "max_forget": float(wide["retention"]["max_forget"]),
        "rms_norm_eps": float(p["norm_eps"]),
        "num_attention_heads": p["n_heads"],
        "num_key_value_heads": p["n_kv_heads"],
        "head_dim": p["head_dim"],
        "intermediate_size": p["hidden_dim"],
        "gdp_num_heads": heads,
        "gdp_key_head_dim": key_dim,
        "gdp_value_head_dim": value_dim,
        "gdp_num_householder": gdp["num_householder"],
        "conv_kernel": gdp["conv_kernel_size"],
        # The trainer's GDN kernels are compiled from these keys.
        "linear_num_value_heads": heads,
        "linear_num_key_heads": heads,
        "linear_key_head_dim": key_dim,
        "linear_value_head_dim": value_dim,
        "linear_conv_kernel_dim": gdp["conv_kernel_size"],
        "num_experts": moe["num_experts"],
        "num_experts_per_tok": moe["num_experts_per_tok"],
        "moe_intermediate_size": moe["expert_hidden_dim"],
        "moe_latent_size": moe["expert_latent_dim"],
        "shared_expert_intermediate_size": moe["expert_hidden_dim"],
        "routed_scaling_factor": float(moe["routed_scale"]),
        "relu2_clamp": float(p["squared_relu_tanh_clamp_scale"]),
        "dsa_top_k": dsa["topk"],
        "dsa_n_heads": dsa["n_heads"],
        "dsa_head_dim": dsa["head_dim"],
        "dsa_norm_eps": float(dsa["norm_eps"]),
        "max_position_embeddings": int(p["max_position_embeddings"]),
        "tie_word_embeddings": False,
        "unemb_logits_in_fp32": bool(p.get("unemb_logits_in_fp32")),
    }
    if any(b.ffn == "moe" for b in plans):
        # A view without MoE blocks holds no NVFP4 tensor: it loads as a plain BF16 checkpoint.
        config["quantization_config"] = quantization_config(plans)
    if tokens:
        config.update({k: tokens[k] for k in ("bos_token_id", "eos_token_id", "pad_token_id") if k in tokens})
    return config


def quantization_config(plans) -> dict:
    """ModelOpt MIXED_PRECISION, the form of the Qwen4 release: the routed experts of every MoE block NVFP4
    (group 16), and an ``ignore`` list naming every other module of the view, which the trainer's pre-quantized
    loader then reads as stored (BF16; router_biases FP32)."""
    quantized = {f"layers.{b.ffn_layer}.experts": {"quant_algo": "NVFP4", "group_size": 16}
                 for b in plans if b.ffn == "moe"}
    ignore = ["tok_embeddings", "output", "norm", "wide_residual_readout"]
    for b in plans:
        m = f"layers.{b.mixer_layer}"
        ignore += [f"{m}.attention_connection", f"{m}.attention_norm", f"{m}.attention"]
        if b.ffn == "none":
            continue
        f = f"layers.{b.ffn_layer}"
        ignore += [f"{f}.ffn_connection", f"{f}.ffn_norm"]
        if b.ffn == "dense":
            ignore.append(f"{f}.ffn")
        else:
            ignore += [
                f"{f}.shortcut_moe_reader",
                f"{f}.shortcut_moe_pre_norm",
                f"{f}.gate",
                f"{f}.router_biases",
                f"{f}.routed_expert_down_proj",
                f"{f}.routed_expert_norm",
                f"{f}.routed_expert_up_proj",
                f"{f}.shared_experts",
            ]
    return {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": quantized,
        "ignore": ignore,
    }


# ---- the tensors the declaration maps -----------------------------------------------------------------------------


def expected_tensors(params: dict, n_blocks: int | None = None) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Release name -> (safetensors dtype, shape) of every tensor the view's declaration reads (the routed experts
    as ModelOpt NVFP4: U8 codes two per byte, E4M3 scales per 16, an FP32 second-level scale)."""
    p = params
    gdp, moe, dsa = p["gdp"], p["moe"], p["dsa"]
    D, V, S = p["dim"], p["vocab_size"], p["residual"]["wide_residual"]["num_residuals"]
    IH, ID = dsa["n_heads"], dsa["head_dim"]
    H, K, Vd, N, CK = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"], gdp["num_householder"], \
        gdp["conv_kernel_size"]
    Hq, Hkv, hd = p["n_heads"], p["n_kv_heads"], p["head_dim"]
    F = p["hidden_dim"]
    E, L, I = moe["num_experts"], moe["expert_latent_dim"], moe["expert_hidden_dim"]
    plans = block_schedule(p["hybrid_layer_pattern"])
    plans = plans[: (len(plans) if n_blocks is None else n_blocks)]
    bf16 = "BF16"
    out: dict[str, tuple[str, tuple[int, ...]]] = {
        "tok_embeddings.weight": (bf16, (V, D)),
        "output.weight": (bf16, (V, D)),
        "norm.weight": (bf16, (D,)),
        "wide_residual_readout.read_logit": (bf16, (S,)),
    }

    def connection(prefix: str, kind: str) -> None:
        out[f"{prefix}.{kind}_connection.reader.read_logit"] = (bf16, (S,))
        out[f"{prefix}.{kind}_connection.writer.write_logit"] = (bf16, (S,))
        out[f"{prefix}.{kind}_connection.writer.discount.retention_logit"] = (bf16, (S,))
        out[f"{prefix}.{kind}_norm.weight"] = (bf16, (D,))

    for b in plans:
        m = f"layers.{b.mixer_layer}"
        a = f"{m}.attention"
        connection(m, "attention")
        if b.mixer == "gdp":
            out.update({
                f"{a}.wq.weight": (bf16, (H * K, D)),
                f"{a}.wk.weight": (bf16, (H * N * K, D)),
                f"{a}.wv.weight": (bf16, (H * N * Vd, D)),
                f"{a}.wo_gate.weight": (bf16, (H * Vd, D)),
                f"{a}.w_decay.weight": (bf16, (H, D)),
                f"{a}.w_beta.weight": (bf16, (H * N, D)),
                f"{a}.wo.weight": (bf16, (D, H * Vd)),
                f"{a}.q_conv1d.weight": (bf16, (H * K, CK)),
                f"{a}.k_conv1d.weight": (bf16, (H * N * K, CK)),
                f"{a}.v_conv1d.weight": (bf16, (H * N * Vd, CK)),
                f"{a}.decay.A_log": (bf16, (H,)),
                f"{a}.decay.dt_bias": (bf16, (H,)),
                f"{a}.o_norm.weight": (bf16, (H * Vd,)),
            })
        else:
            out.update({
                f"{a}.wq.weight": (bf16, (Hq * hd, D)),
                f"{a}.wk.weight": (bf16, (Hkv * hd, D)),
                f"{a}.wv.weight": (bf16, (Hkv * hd, D)),
                f"{a}.wo.weight": (bf16, (D, Hq * hd)),
                # the frozen DSA indexer
                f"{a}.indexer.wq_b.weight": (bf16, (IH * ID, D)),
                f"{a}.indexer.wk.weight": (bf16, (ID, D)),
                f"{a}.indexer.weights_proj.weight": (bf16, (IH, D)),
                f"{a}.indexer.q_input_norm.weight": (bf16, (D,)),
                f"{a}.indexer.q_input_norm.bias": (bf16, (D,)),
                f"{a}.indexer.k_norm.weight": (bf16, (ID,)),
                f"{a}.indexer.k_norm.bias": (bf16, (ID,)),
            })
        if b.ffn == "none":
            continue
        f = f"layers.{b.ffn_layer}"
        connection(f, "ffn")
        if b.ffn == "dense":
            out[f"{f}.ffn.ffn.w1.weight"] = (bf16, (F, D))
            out[f"{f}.ffn.ffn.w2.weight"] = (bf16, (D, F))
            continue
        out.update({
            f"{f}.shortcut_moe_reader.read_logit": (bf16, (S,)),
            f"{f}.shortcut_moe_pre_norm.weight": (bf16, (D,)),
            f"{f}.gate.weight": (bf16, (E, D)),
            f"{f}.router_biases": ("F32", (E,)),
            f"{f}.routed_expert_down_proj.weight": (bf16, (L, D)),
            f"{f}.routed_expert_norm.weight": (bf16, (L,)),
            f"{f}.routed_expert_up_proj.weight": (bf16, (D, L)),
            f"{f}.shared_experts.w1.weight": (bf16, (I, D)),
            f"{f}.shared_experts.w2.weight": (bf16, (D, I)),
        })
        for e in range(E):
            for w, rows, cols in (("w1", I, L), ("w2", L, I)):
                name = f"{f}.experts.{e}.{w}.weight"
                out[name] = ("U8", (rows, cols // 2))
                out[name + "_scale"] = ("F8_E4M3", (rows, cols // 16))
                out[name + "_scale_2"] = ("F32", (1,))
    return out


def read_safetensors_header(path: Path) -> dict[str, dict]:
    """The tensor entries of a safetensors file (name -> {dtype, shape, data_offsets}), header bytes only."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: not a safetensors file")
        (length,) = struct.unpack("<Q", raw)
        if length > 512 * 1024 * 1024:
            raise ValueError(f"{path}: header of {length} bytes")
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header


def release_index(release: Path) -> dict:
    """The release's shard index ({"metadata": ..., "weight_map": name -> shard file}); a release without one
    (a single consolidated.safetensors) gets one built from its shard headers."""
    path = release / RELEASE_INDEX
    if path.is_file():
        index = json.loads(path.read_text())
        if not isinstance(index.get("weight_map"), dict) or not index["weight_map"]:
            raise ValueError(f"{path}: no weight_map")
        return index
    shards = sorted(release.glob("consolidated*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"{release}: neither {RELEASE_INDEX} nor consolidated*.safetensors")
    weight_map = {}
    for shard in shards:
        for name in read_safetensors_header(shard):
            weight_map[name] = shard.name
    return {"metadata": {}, "weight_map": weight_map}


def check_tensors(release: Path, index: dict, expected: dict[str, tuple[str, tuple[int, ...]]]) -> list[str]:
    """Problems with the tensors the view maps: missing from the index or the shard, or another dtype / shape."""
    weight_map = index["weight_map"]
    problems = [f"{name}: not in the index" for name in expected if name not in weight_map]
    by_shard: dict[str, list[str]] = {}
    for name in expected:
        if name in weight_map:
            by_shard.setdefault(weight_map[name], []).append(name)
    for shard, names in sorted(by_shard.items()):
        header = read_safetensors_header(release / shard)
        for name in names:
            entry = header.get(name)
            if entry is None:
                problems.append(f"{name}: not in {shard}")
                continue
            dtype, shape = expected[name]
            got_shape = tuple(int(d) for d in entry.get("shape", ()))
            ok_shape = got_shape == shape or (shape == (1,) and got_shape == ())
            if entry.get("dtype") != dtype or not ok_shape:
                problems.append(f"{name}: {entry.get('dtype')} {list(got_shape)}, expected {dtype} {list(shape)}")
    return problems


# ---- tokenizer ------------------------------------------------------------------------------------------------------


def tokenizer_files(release: Path) -> tuple[dict, dict, dict]:
    """(tokenizer.json, tokenizer_config.json, token facts) from tekken.json: the engine's own conversion
    (surogate/serve/convert/nemochonk/tekken.py, standard library only). The class is transformers'
    PreTrainedTokenizerFast (the engine's artifact names its own TekkenTokenizer)."""
    _repo_import()
    from surogate.serve.convert.nemochonk.tekken import tekken_to_tokenizer_json

    tokenizer, facts = tekken_to_tokenizer_json(release / "tekken.json")
    config = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "add_bos_token": True,
        "add_eos_token": False,
        "model_max_length": 1048576,
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    return tokenizer, config, facts


# ---- the view -----------------------------------------------------------------------------------------------------


def _write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _link(target: Path, link: Path) -> None:
    if link.is_symlink():
        if Path(os.readlink(link)) == target:
            return
        link.unlink()
    elif link.exists():
        raise FileExistsError(f"{link} exists and is not a symlink; the view links the release shards")
    os.symlink(target, link)


def build_view(release: str | Path, out: str | Path, layers: int | None = None, *, check: bool = True,
               tokenizer: bool = True, log=print) -> dict:
    """Write the view; returns its config.json."""
    release = Path(release).resolve()
    out = Path(out)
    params = json.loads((release / "params.json").read_text())
    problems = architecture_problems(params)
    if problems:
        raise ValueError(f"{release}/params.json: not the architecture the trainer declares: {problems}")
    index = release_index(release)
    if check:
        missing = check_tensors(release, index, expected_tensors(params, layers))
        if missing:
            shown = "\n  ".join(missing[:20])
            raise ValueError(f"{len(missing)} tensors of the view do not match the declaration:\n  {shown}")

    tok_files = tokenizer_files(release) if tokenizer else None
    config = view_config(params, layers, tok_files[2] if tok_files else None)

    if out.resolve() == release:
        raise ValueError("--out must not be the release directory")
    out.mkdir(parents=True, exist_ok=True)
    for shard in sorted(set(index["weight_map"].values())):
        _link(release / shard, out / shard)
    _write_json(out / VIEW_INDEX, {"metadata": index.get("metadata") or {}, "weight_map": index["weight_map"]})
    _write_json(out / "config.json", config)
    if tok_files:
        tok, tok_config, _ = tok_files
        (out / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
        _write_json(out / "tokenizer_config.json", tok_config)
    n = config["num_hidden_layers"]
    log(f"{out}: {n} blocks ({sum(1 for f in config['block_ffns'] if f == 'moe')} MoE), "
        f"{len(set(index['weight_map'].values()))} shards linked from {release}")
    return config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True, help="the release directory (params.json, consolidated-*.safetensors)")
    ap.add_argument("--out", required=True, help="the view directory to write")
    ap.add_argument("--layers", type=int, default=None, help="keep the first N blocks (truncated-depth parity)")
    ap.add_argument("--no-check", action="store_true", help="skip the shard header check of the mapped tensors")
    ap.add_argument("--no-tokenizer", action="store_true", help="do not write tokenizer.json / tokenizer_config.json")
    args = ap.parse_args(argv)
    build_view(args.release, args.out, args.layers, check=not args.no_check, tokenizer=not args.no_tokenizer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
