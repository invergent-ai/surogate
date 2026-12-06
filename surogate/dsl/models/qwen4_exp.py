"""Qwen3.8-Flash-Next (qwen4_exp) models — hyper-connected hybrid GDN/attention MoE.

The single-source-of-truth declaration for the unified train/serve programme: a
qwen3_5_moe core (GDN mixers 3-of-4 layers, gated full attention every 4th, 512-expert
top-10 MoE with a sigmoid-gated shared expert) wrapped in hyper-connections — ``hc_count``
parallel residual streams whose mix/combine pairs REPLACE every layer norm. The final mix
before the LM head (``output_hc``, no inject weights) is the output norm; there is no
``model.norm`` tensor in the checkpoint.

Differences from Qwen3.5-MoE expressed here:
  * hyper-connections instead of RMSNormPlus1 pre-norms (and no final norm);
  * GDN output gate is **sigmoid** (``output_gate_type``), not SiLU;
  * router renormalises the top-k probabilities (``norm_topk_prob=True``).

Captured in config but NOT yet part of the training graph (deferred, in priority order):
  * **PLE n-gram memory** (layer ``ple_layer_ids``): load-bearing at inference — a
    training run of the real checkpoint is NOT numerically faithful until it lands.
    Needs an n-gram row-index input, a signed-sqrt gate primitive and a dilated causal
    conv; the ~320M-row table also needs offload-aware handling. All its hyperparameters
    are declared below so the serve-spec generator sees them.
  * **QSA indexer**: Flash-Next trains dense attention (identical below the 2048-token
    budget). Qwen4 (``qwen4_moe``) declares the frozen indexer and follows its block
    selection past the budget, as served (``_qsa_in_graph_``; SUROGATE_TRAIN_QSA=0 = dense).
  * **MTP draft head**: dropped by every serving stack (no tensors in the GGUF export);
    no DSL precedent. Not declared.
  * **Vision tower**: text-only declaration, like the serve target.
"""

from __future__ import annotations

import os
import warnings

from .. import nn
from ..block_schema import ServeObject
from ..blocks.qwen4_exp import (
    _PLE_SERVE_OBJECTS,
    Qwen4ExpAttentionBlock,
    Qwen4ExpLinearBlock,
    Qwen4ExpPleLinearBlock,
)
from ..hf import expand_module_mapping
from ..modules import Embedding, HyperConnection, LMHead, StreamBroadcast
from ..modules.attention import _resolve_rotary_dim
from ..modules.moe import MoESharedExpert
from ..specs import ActivationScope
from .qwen3_5 import (
    QWEN3_5_VISION_HEAD_OBJECTS,
    QWEN3_5_VISION_MERGER_OBJECTS,
    QWEN3_5_VISION_SERVE_SECTION,
    _parse_qwen3_5_layer_types,
    capture_vision_geometry,
)


#: Model-level objects as a serving artifact stores them. The per-layer objects are
#: declared on the block schemas; these are the ones outside the stack. There is no
#: final norm — the output hyper-connection mix is it — and the n-gram table travels
#: as a raw resource rather than a tensor, so only its hash parameters appear here.
QWEN4_EXP_MODEL_SERVE_OBJECTS: tuple[ServeObject, ...] = (
    ServeObject("text/token_embedding", "w8", ("Vocab", "C"), ("embedding",), scope="model"),
    ServeObject("text/output_hc/norm", "fp32", ("HcWidth",), ("output_hc_norm",), scope="model"),
    ServeObject("text/output_hc/down", "bf16", ("HcLowRank", "HcWidth"),
                ("output_hc_down",), scope="model"),
    ServeObject("text/output_hc/up", "bf16", ("HcWidth", "HcLowRank"),
                ("output_hc_up",), scope="model"),
    ServeObject("text/output_head", "w8", ("Vocab", "C"), ("lm_head",), scope="model"),
    ServeObject("text/ple/multipliers", "i32", ("PleMultipliers",), scope="model"),
    ServeObject("text/ple/head_offsets", "i32", ("PleHeads",), scope="model"),
    ServeObject("text/ple/head_vocab_sizes", "i32", ("PleHeads",), scope="model"),
    # Serving carries the vision tower on every target.
    *QWEN3_5_VISION_HEAD_OBJECTS,
    *QWEN3_5_VISION_MERGER_OBJECTS,
)

#: Objects that exist only on the layer carrying the n-gram memory.
QWEN4_EXP_PLE_SERVE_OBJECTS = _PLE_SERVE_OBJECTS

QWEN4_EXP_MODEL_NAME_REMAP: dict[str, str] = {
    # --- embedding ---
    "embedding_weight": "embedding",
    "embedding_out": "x0",
    # --- stream_init (StreamBroadcast) ---
    "stream_init_res": "residual0",
    # --- output_hc (final HyperConnection mix, no inject) — this IS the output norm ---
    "output_hc_mixed": "xF",
    # --- lm_head ---
    "lm_head_weight": "lm_head",
    "lm_head_loss": "loss",
    "lm_head_x_flat": "xF_flat",
}


def _build_qwen4_exp_block_mappings(layer_prefix: str, model_prefix: str) -> dict[str, object]:
    """HF mappings for qwen4_exp. Tensor names from the HF checkpoint layout
    (``attn_hyper_connection``/``mlp_hyper_connection`` per layer,
    ``hyper_connection_mixer`` at the head, ``linear_attn``/``self_attn``/``mlp`` as in
    Qwen3.5-MoE, batched pre-fused experts)."""

    moe_prefix = f"{layer_prefix}.mlp"
    return {
        # Hyper-connections (per layer, two sets)
        "hc_attn_norm": f"{layer_prefix}.attn_hyper_connection.hc_norm.weight",
        "hc_attn_down": f"{layer_prefix}.attn_hyper_connection.input_mix_weight_down.weight",
        "hc_attn_up": f"{layer_prefix}.attn_hyper_connection.input_mix_weight_up.weight",
        "hc_attn_inject": f"{layer_prefix}.attn_hyper_connection.block_inject_weight.weight",
        "hc_ffn_norm": f"{layer_prefix}.mlp_hyper_connection.hc_norm.weight",
        "hc_ffn_down": f"{layer_prefix}.mlp_hyper_connection.input_mix_weight_down.weight",
        "hc_ffn_up": f"{layer_prefix}.mlp_hyper_connection.input_mix_weight_up.weight",
        "hc_ffn_inject": f"{layer_prefix}.mlp_hyper_connection.block_inject_weight.weight",
        # Full-attention params
        "full_q_proj_weight": f"{layer_prefix}.self_attn.q_proj.weight",
        "full_q_proj_bias": f"{layer_prefix}.self_attn.q_proj.bias",
        "full_k_proj_weight": f"{layer_prefix}.self_attn.k_proj.weight",
        "full_k_proj_bias": f"{layer_prefix}.self_attn.k_proj.bias",
        "full_v_proj_weight": f"{layer_prefix}.self_attn.v_proj.weight",
        "full_v_proj_bias": f"{layer_prefix}.self_attn.v_proj.bias",
        "full_out_weight": f"{layer_prefix}.self_attn.o_proj.weight",
        "full_out_bias": f"{layer_prefix}.self_attn.o_proj.bias",
        "q_norm_weight": f"{layer_prefix}.self_attn.q_norm.weight",
        "k_norm_weight": f"{layer_prefix}.self_attn.k_norm.weight",
        # QSA indexer (full-attention layers of Qwen4; frozen): query rows then key rows, zero-centred gains.
        "self_attn_indexer_qk_weight": f"{layer_prefix}.self_attn.indexer.index_qk_proj.weight",
        "self_attn_indexer_q_norm_weight": f"{layer_prefix}.self_attn.indexer.q_layernorm.weight",
        "self_attn_indexer_k_norm_weight": f"{layer_prefix}.self_attn.indexer.k_layernorm.weight",
        # Linear-attention params (identical layout to Qwen3.5-MoE)
        "lin_in_proj_qkv_weight": f"{layer_prefix}.linear_attn.in_proj_qkv.weight",
        "lin_in_proj_z_weight": f"{layer_prefix}.linear_attn.in_proj_z.weight",
        "lin_in_proj_b_weight": f"{layer_prefix}.linear_attn.in_proj_b.weight",
        "lin_in_proj_a_weight": f"{layer_prefix}.linear_attn.in_proj_a.weight",
        "lin_conv_weight": f"{layer_prefix}.linear_attn.conv1d.weight",
        "lin_A_log": f"{layer_prefix}.linear_attn.A_log",
        "lin_dt_bias": f"{layer_prefix}.linear_attn.dt_bias",
        "lin_norm_weight": f"{layer_prefix}.linear_attn.norm.weight",
        "lin_out_weight": f"{layer_prefix}.linear_attn.out_proj.weight",
        # PLE n-gram layer (its one layer only; Qwen4ExpPleLinearBlock). Frozen.
        "ple_key_weight": f"{layer_prefix}.ple.key_proj.weight",
        "ple_value_weight": f"{layer_prefix}.ple.value_proj.weight",
        "ple_norm_key": f"{layer_prefix}.ple.norm_key.weight",
        "ple_norm_query": f"{layer_prefix}.ple.norm_query.weight",
        "ple_norm_conv": f"{layer_prefix}.ple.norm_conv.weight",
        "ple_conv_weight": f"{layer_prefix}.ple.conv1d.weight",
        # MoE: batched pre-fused experts (Qwen3-Next-style layout, passthrough)
        "router_weight": f"{moe_prefix}.gate.weight",
        "experts_gate_up": f"{moe_prefix}.experts.gate_up_proj",
        "experts_down": f"{moe_prefix}.experts.down_proj",
        **expand_module_mapping(
            MoESharedExpert._hf_mapping_defaults_,
            hf_prefix=moe_prefix,
            param_prefix="shared_expert_",
        ),
        "shared_expert_gate_proj_weight": f"{moe_prefix}.shared_expert_gate.weight",
        # Model-level weights. NO final_norm — the output_hc mix replaces it.
        "embedding": f"{model_prefix}.embed_tokens.weight",
        "output_hc_norm": f"{model_prefix}.hyper_connection_mixer.hc_norm.weight",
        "output_hc_down": f"{model_prefix}.hyper_connection_mixer.input_mix_weight_down.weight",
        "output_hc_up": f"{model_prefix}.hyper_connection_mixer.input_mix_weight_up.weight",
        "lm_head": "lm_head.weight",
    }


_QWEN4_EXP_TEXT_CONFIG_MAPPING: dict[str, str] = {
    "d_model": "hidden_size",
    "n_layers": "num_hidden_layers",
    "num_query_heads": "num_attention_heads",
    "num_kv_heads": "num_key_value_heads",
    "d_ff": "moe_intermediate_size",
    "vocab_size": "vocab_size",
    "max_seq": "max_position_embeddings",
    "head_size": "head_dim",
    "eps": "rms_norm_eps",
    "use_qkv_bias": "attention_bias",
    "num_experts": "num_experts",
    "num_experts_per_tok": "num_experts_per_tok",
    "shared_expert_intermediate": "shared_expert_intermediate_size",
    "partial_rotary_factor": "rope_parameters.partial_rotary_factor",
    "mrope_section": "rope_parameters.mrope_section",
    "linear_conv_kernel_dim": "linear_conv_kernel_dim",
    "linear_key_head_dim": "linear_key_head_dim",
    "linear_value_head_dim": "linear_value_head_dim",
    "linear_num_key_heads": "linear_num_key_heads",
    "linear_num_value_heads": "linear_num_value_heads",
    "layer_types": "layer_types",
    "full_attention_interval": "full_attention_interval",
    "hc_count": "hc_count",
    "hc_lowrank": "hc_lowrank",
    "output_gate_type": "output_gate_type",
    # Captured for the serve-spec generator; not yet in the training graph (see module
    # docstring): PLE n-gram memory, QSA indexer, MTP.
    "ple_layer_ids": "ple_layer_ids",
    "ngram_size": "ngram_size",
    "heads_per_ngram": "heads_per_ngram",
    "ple_conv_kernel_size": "ple_conv_kernel_size",
    "ple_embed_dim": "ple_embed_dim",
    "ngram_vocab_size_base": "ngram_vocab_size_base",
    "make_ngram_vocab_size_divisible_by": "make_ngram_vocab_size_divisible_by",
    "split_ngram_parts": "split_ngram_parts",
    "indexer_n_heads": "indexer_n_heads",
    "indexer_kv_heads": "indexer_kv_heads",
    "indexer_head_dim": "indexer_head_dim",
    "indexer_budget": "indexer_budget",
    "indexer_compress_ratio": "indexer_compress_ratio",
    "indexer_rope_theta": "rope_parameters.rope_theta",
    "mtp_num_hidden_layers": "mtp_num_hidden_layers",
    "ple_eos_token_id": "eos_token_id",
}


def _qsa_unsupported(indexer: dict, indexer_kv_heads, query_heads: int, kv_heads: int, head_dim: int,
                     rotary_dim: int) -> str | None:
    """What the training kernels of QSA (kernels/qwen4_qsa.cu, kernels/triton/qwen4_qsa.py) do not cover, or None."""
    pow2 = lambda n: n > 0 and n & (n - 1) == 0  # noqa: E731
    if indexer_kv_heads not in (None, 1):
        return f"{indexer_kv_heads} indexer key heads"
    if indexer["head_dim"] != 128 or indexer["block"] != 4 or indexer["heads"] not in (4, 8):
        return f"an indexer of {indexer['heads']} heads of {indexer['head_dim']} over blocks of {indexer['block']}"
    if indexer["top_k"] % indexer["block"]:
        return f"a budget of {indexer['top_k']} positions"
    if float(indexer["rope_theta"]) != int(indexer["rope_theta"]):
        return f"rope_theta {indexer['rope_theta']}"
    if not (0 < rotary_dim <= 128 and rotary_dim % 2 == 0):
        return f"a rotary dimension of {rotary_dim}"
    if not (pow2(query_heads) and pow2(head_dim) and kv_heads > 0 and query_heads % kv_heads == 0
            and pow2(query_heads // kv_heads) and query_heads // kv_heads >= 8):
        return f"attention of {query_heads} query / {kv_heads} key-value heads of {head_dim}"
    return None


def _with_text_config_prefix(mapping: dict[str, str]) -> dict[str, str]:
    return {k: f"text_config.{v}" for k, v in mapping.items()}


class _Qwen4ExpBase(nn.Model):
    """Shared constructor/forward for the CausalLM and ConditionalGeneration variants."""

    #: Whether full attention reads K / V after the FP4 round trip. Qwen4 checkpoints are trained and served that
    #: way (SGLang applies it for source model type qwen4_moe only; our engine's geometry.kv_fp4_round_trip);
    #: Flash-Next is not. SUROGATE_TRAIN_KV_FP4_ROUND_TRIP=0 switches the rounding off at run time.
    _kv_fp4_round_trip_: bool = False
    #: Whether the PLE n-gram layer is part of the training graph (Qwen4ExpPleLinearBlock on its layer). Qwen4: yes
    #: (FP8 table, ops/qwen4_ple.cpp). Flash-Next keeps the earlier declaration (no PLE in the graph).
    _ple_in_graph_: bool = False
    #: Whether full attention follows the QSA indexer's block selection (qsa_select + sparse flash_attention,
    #: ops/qwen4_qsa.cpp), as the served model does past top_k + block - 1 positions. Qwen4: yes. Flash-Next keeps
    #: dense attention. SUROGATE_TRAIN_QSA=0 builds the dense graph (on / off comparisons); see _qsa_indexer.
    _qsa_in_graph_: bool = False

    #: How a serving artifact stores this model. Per-layer objects live on the
    #: block schemas; these are the ones outside the stack, plus the group that
    #: exists only on the layer carrying the n-gram memory.
    _serve_objects_ = QWEN4_EXP_MODEL_SERVE_OBJECTS
    _serve_layer_objects_ = {"ple": QWEN4_EXP_PLE_SERVE_OBJECTS}
    _serve_sections_ = (QWEN3_5_VISION_SERVE_SECTION,)
    _serve_blocks_ = {
        "attention": Qwen4ExpAttentionBlock,
        "mamba": Qwen4ExpLinearBlock,
    }

    def _init_qwen4_exp(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        num_query_heads: int,
        num_kv_heads: int,
        d_ff: int,
        max_seq: int,
        head_size: int,
        eps: float,
        use_qkv_bias: bool,
        num_experts: int,
        num_experts_per_tok: int,
        shared_expert_intermediate: int,
        partial_rotary_factor: float,
        mrope_section,
        linear_conv_kernel_dim: int,
        linear_key_head_dim: int,
        linear_value_head_dim: int,
        linear_num_key_heads: int,
        linear_num_value_heads: int,
        layer_types,
        full_attention_interval: int,
        hc_count: int,
        hc_lowrank: int,
        output_gate_type: str,
        ple_layer_ids,
        ngram_size: int,
        heads_per_ngram: int,
        ple_conv_kernel_size: int,
        ple_embed_dim: int,
        ngram_vocab_size_base: int,
        make_ngram_vocab_size_divisible_by: int,
        split_ngram_parts: int,
        indexer_n_heads: int,
        indexer_kv_heads: int,
        indexer_head_dim: int,
        indexer_budget: int,
        indexer_compress_ratio: int,
        mtp_num_hidden_layers: int,
        chunk_size: int,
        ep_size: int,
        use_visual_inputs: bool | dict | None = False,
        ple_eos_token_id: int = 248044,
        indexer_rope_theta: float = 10_000_000.0,
    ) -> None:
        if output_gate_type not in ("silu", "sigmoid"):
            raise ValueError(f"qwen4_exp output_gate_type must be 'silu' or 'sigmoid', got {output_gate_type!r}")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.d_ff = d_ff
        self.max_seq = max_seq
        self.head_size = head_size
        self.eps = eps
        self.use_qkv_bias = use_qkv_bias
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.shared_expert_intermediate = shared_expert_intermediate

        self.partial_rotary_factor = partial_rotary_factor
        if mrope_section is None or len(mrope_section) < 3:
            mrope_section = (11, 11, 10)
        self.mrope_section = list(mrope_section)
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.full_attention_interval = full_attention_interval
        self.chunk_size = chunk_size

        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        # dispatch-PP hands the wide residual between stages (csrc DslModel::stage_boundary_fields).
        self.stage_boundary_fields = "layer{L}.res_out,blocks[{L}].mlp_down"
        self.output_gate_type = output_gate_type
        self.gdn_gate_sigmoid = output_gate_type == "sigmoid"

        # Deferred subsystems: hyperparameters captured (ints/bools reach the runtime
        # config and the serve-spec generator), graph participation pending.
        self.ple_layer_ids = list(ple_layer_ids) if ple_layer_ids else []
        self.has_ple = bool(self.ple_layer_ids)
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.ple_conv_kernel_size = ple_conv_kernel_size
        self.ple_embed_dim = ple_embed_dim
        self.ngram_vocab_size_base = ngram_vocab_size_base
        self.make_ngram_vocab_size_divisible_by = make_ngram_vocab_size_divisible_by
        self.split_ngram_parts = split_ngram_parts
        self.indexer_n_heads = indexer_n_heads
        self.indexer_kv_heads = indexer_kv_heads
        self.indexer_head_dim = indexer_head_dim
        self.indexer_budget = indexer_budget
        self.indexer_compress_ratio = indexer_compress_ratio
        self.indexer_rope_theta = indexer_rope_theta
        self.mtp_num_hidden_layers = mtp_num_hidden_layers
        self.use_visual_inputs = bool(use_visual_inputs)
        for _key, _value in capture_vision_geometry(use_visual_inputs).items():
            setattr(self, _key, _value)

        # Derived
        self.D = head_size if head_size > 0 else d_model // num_query_heads
        self.rotary_dim = _resolve_rotary_dim(self.D, self.partial_rotary_factor)

        self.block_types = _parse_qwen3_5_layer_types(
            layer_types=layer_types,
            n_layers=n_layers,
            full_attention_interval=full_attention_interval,
        )
        self.layer_types = (
            layer_types
            if layer_types is not None
            else ["linear_attention" if t == "mamba" else "full_attention" for t in self.block_types]
        )
        # PLE in the graph: its layer becomes a "ple_mamba" block (Qwen4ExpPleLinearBlock). ple_layer_ids are
        # one-based (Qwen4: [2] -> the checkpoint's layers.1, as the engine's geometry.ple_layer).
        self.ple_in_graph = bool(type(self)._ple_in_graph_ and self.has_ple)
        self.ple_layer = -1
        if self.ple_in_graph:
            if len(self.ple_layer_ids) != 1:
                raise ValueError(f"qwen4: one PLE layer expected, got ple_layer_ids={self.ple_layer_ids}")
            ple_layer = int(self.ple_layer_ids[0]) - 1
            if not 0 <= ple_layer < n_layers or self.block_types[ple_layer] != "mamba":
                raise ValueError(f"qwen4: the PLE layer {ple_layer} must be a linear-attention layer")
            self.block_types = list(self.block_types)
            self.block_types[ple_layer] = "ple_mamba"
            self.ple_layer = ple_layer
        self.n_ple_mamba_blocks = 1 if self.ple_in_graph else 0
        self.n_linear_blocks = sum(1 for t in self.block_types if t == "mamba")
        self.n_attn_blocks = sum(1 for t in self.block_types if t == "attention")
        self.has_linear_blocks = self.n_linear_blocks > 0
        self.has_attn_blocks = self.n_attn_blocks > 0

        # Use mamba_blocks / attn_blocks naming for HybridBlockStack
        self.n_mamba_blocks = self.n_linear_blocks
        self.n_attention_blocks = self.n_attn_blocks

        block_configs = []
        if self.n_linear_blocks > 0:
            block_configs.append(
                (
                    "mamba_blocks",
                    Qwen4ExpLinearBlock,
                    self.n_linear_blocks,
                    dict(
                        d_model=d_model,
                        d_ff=d_ff,
                        num_experts=num_experts,
                        num_experts_per_tok=num_experts_per_tok,
                        shared_expert_intermediate=shared_expert_intermediate,
                        hc_count=hc_count,
                        hc_lowrank=hc_lowrank,
                        linear_conv_kernel_dim=linear_conv_kernel_dim,
                        linear_key_head_dim=linear_key_head_dim,
                        linear_value_head_dim=linear_value_head_dim,
                        linear_num_key_heads=linear_num_key_heads,
                        linear_num_value_heads=linear_num_value_heads,
                        chunk_size=chunk_size,
                        eps=eps,
                        gate_activation=output_gate_type,
                        ep_size=ep_size,
                    ),
                )
            )
        if self.ple_in_graph:
            linear_kwargs = dict(block_configs[0][3]) if block_configs and block_configs[0][0] == "mamba_blocks" else None
            if linear_kwargs is None:
                raise ValueError("qwen4: the PLE layer needs the linear-attention block configuration")
            block_configs.append(
                (
                    "ple_mamba_blocks",
                    Qwen4ExpPleLinearBlock,
                    1,
                    dict(
                        linear_kwargs,
                        ple_layer=self.ple_layer,
                        ngram_size=ngram_size,
                        heads_per_ngram=heads_per_ngram,
                        ple_embed_dim=ple_embed_dim,
                        ple_conv_kernel_size=ple_conv_kernel_size,
                        table_parts=split_ngram_parts,
                        eos_token=ple_eos_token_id,
                    ),
                )
            )
        if self.n_attn_blocks > 0:
            block_configs.append(
                (
                    "attn_blocks",
                    Qwen4ExpAttentionBlock,
                    self.n_attn_blocks,
                    dict(
                        d_model=d_model,
                        num_query_heads=num_query_heads,
                        num_kv_heads=num_kv_heads,
                        head_size=head_size,
                        d_ff=d_ff,
                        max_seq=max_seq,
                        num_experts=num_experts,
                        num_experts_per_tok=num_experts_per_tok,
                        shared_expert_intermediate=shared_expert_intermediate,
                        hc_count=hc_count,
                        hc_lowrank=hc_lowrank,
                        eps=eps,
                        use_qkv_bias=use_qkv_bias,
                        partial_rotary_factor=partial_rotary_factor,
                        mrope_section=mrope_section,
                        ep_size=ep_size,
                        kv_fp4_round_trip=type(self)._kv_fp4_round_trip_,
                        qsa_indexer=self._qsa_indexer(),
                    ),
                )
            )

        self.embedding = Embedding(vocab_size, d_model)
        self.stream_init = StreamBroadcast(d_model, hc_count)
        self.hybrid_blocks = nn.HybridBlockStack(
            block_configs=block_configs,
            block_types=self.block_types,
            n_layers=n_layers,
        )
        # The final mix before the LM head IS the output norm; it has no inject weights.
        self.output_hc = HyperConnection(d_model, hc_count, hc_lowrank, eps=eps, include_inject=False)
        self.lm_head = LMHead(vocab_size, d_model)

    def _qsa_indexer(self) -> dict | None:
        """The QSA indexer geometry for the attention blocks, or None for dense attention.

        SUROGATE_TRAIN_QSA: "0" = dense attention; "1" = sparse as served, an error where the trainer cannot follow
        (an unsupported geometry here, an uncovered layout at run time); unset = sparse where the trainer can follow,
        dense with a warning elsewhere."""
        mode = os.environ.get("SUROGATE_TRAIN_QSA", "")
        if mode not in ("", "0", "1"):
            raise ValueError(f"SUROGATE_TRAIN_QSA must be 0, 1 or unset, got {mode!r}")
        if not type(self)._qsa_in_graph_ or mode == "0":
            return None
        if not self.indexer_n_heads or not self.indexer_budget:
            return None
        geometry = dict(
            heads=self.indexer_n_heads,
            head_dim=self.indexer_head_dim,
            top_k=self.indexer_budget,
            block=self.indexer_compress_ratio,
            rope_theta=self.indexer_rope_theta,
        )
        problem = _qsa_unsupported(geometry, self.indexer_kv_heads, self.num_query_heads, self.num_kv_heads, self.D,
                                   self.rotary_dim)
        if problem is None:
            return geometry
        if mode == "1":
            raise ValueError(f"qwen4: QSA sparse attention has no training kernels for {problem}")
        warnings.warn(f"qwen4: full attention trains dense (the served model attends sparsely past "
                      f"{geometry['top_k'] + geometry['block'] - 1} positions): no QSA kernels for {problem}",
                      stacklevel=2)
        return None

    def forward(self, token_ids, position_ids, targets):
        G = ActivationScope.GLOBAL

        # IO slots
        self._register_activation("token_ids", ("B", "T"), dtype="int32", scope=G)
        self._register_activation("position_ids", (3, "B", "T"), dtype="int32", scope=G)
        self._register_activation("targets", ("B", "T"), dtype="int32", scope=G, aliases=["labels"])
        self._register_activation(
            "freq_cis", ("max_seq", "rotary_dim // 2", 2), dtype="fp32", scope=G, aliases=["rope_freqs"]
        )

        # Global intermediate slots. The residual is hc_count streams wide; there is no
        # residual_final/ln_final_rstd — the output_hc mix replaces the final norm.
        _h = ("B", "T", "d_model")
        _wide = ("B", "T", "hc_count * d_model")
        self._register_activation("residual0", _wide, scope=G)
        self._register_activation("x0", _h, aliases=["encoded"], scope=G)
        self._register_activation("xN", _h, scope=G)
        self._register_activation("residualN", _wide, scope=G)
        self._register_activation("xF", _h, aliases=["ln_final"], scope=G)
        self._register_activation("xF_flat", ("B * T", "d_model"), scope=G)
        self._register_activation("loss", ("B * T",), dtype="fp32", aliases=["losses"], scope=G)

        x = self.embedding(token_ids)
        residual = self.stream_init(x)
        x, residual = self.hybrid_blocks(x, residual, position_ids)
        xf = self.output_hc(residual)
        loss = self.lm_head(xf, targets)
        return loss


_QWEN4_EXP_INIT_DEFAULTS = dict(
    vocab_size=248320,
    d_model=2560,
    n_layers=48,
    num_query_heads=24,
    num_kv_heads=2,
    d_ff=640,
    max_seq=262144,
    head_size=256,
    eps=1e-6,
    use_qkv_bias=False,
    num_experts=512,
    num_experts_per_tok=10,
    shared_expert_intermediate=640,
)


@nn.hf_config(
    architecture="Qwen4ExpForCausalLM",
    model_type="qwen4_exp_text",
    **_QWEN4_EXP_TEXT_CONFIG_MAPPING,
)
class Qwen4ExpCausalModel(_Qwen4ExpBase):
    """Qwen3.8-Flash-Next text model for ``Qwen4ExpForCausalLM``."""

    _name_remap_ = QWEN4_EXP_MODEL_NAME_REMAP
    _hf_block_mappings_ = _build_qwen4_exp_block_mappings("model.layers.{layer}", "model")

    def __init__(
        self,
        vocab_size: int = 248320,
        d_model: int = 2560,
        n_layers: int = 48,
        num_query_heads: int = 24,
        num_kv_heads: int = 2,
        d_ff: int = 640,
        max_seq: int = 262144,
        head_size: int = 256,
        eps: float = 1e-6,
        use_qkv_bias: bool = False,
        num_experts: int = 512,
        num_experts_per_tok: int = 10,
        shared_expert_intermediate: int = 640,
        partial_rotary_factor: float = 0.25,
        mrope_section: tuple[int, int, int] | list[int] | None = None,
        linear_conv_kernel_dim: int = 4,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 48,
        layer_types: list[str] | None = None,
        full_attention_interval: int = 4,
        hc_count: int = 4,
        hc_lowrank: int = 320,
        output_gate_type: str = "sigmoid",
        ple_layer_ids: list[int] | None = None,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ple_conv_kernel_size: int = 4,
        ple_embed_dim: int = 0,
        ngram_vocab_size_base: int = 0,
        make_ngram_vocab_size_divisible_by: int = 128,
        split_ngram_parts: int = 128,
        indexer_n_heads: int = 0,
        indexer_kv_heads: int = 0,
        indexer_head_dim: int = 0,
        indexer_budget: int = 0,
        indexer_compress_ratio: int = 0,
        mtp_num_hidden_layers: int = 0,
        chunk_size: int = 64,
        ep_size: int = 1,
        use_visual_inputs: bool | dict | None = False,
        ple_eos_token_id: int = 248044,
    ):
        super().__init__()
        self._init_qwen4_exp(
            vocab_size, d_model, n_layers, num_query_heads, num_kv_heads, d_ff, max_seq,
            head_size, eps, use_qkv_bias, num_experts, num_experts_per_tok,
            shared_expert_intermediate, partial_rotary_factor, mrope_section,
            linear_conv_kernel_dim, linear_key_head_dim, linear_value_head_dim,
            linear_num_key_heads, linear_num_value_heads, layer_types,
            full_attention_interval, hc_count, hc_lowrank, output_gate_type,
            ple_layer_ids, ngram_size, heads_per_ngram, ple_conv_kernel_size,
            ple_embed_dim, ngram_vocab_size_base, make_ngram_vocab_size_divisible_by,
            split_ngram_parts, indexer_n_heads, indexer_kv_heads, indexer_head_dim,
            indexer_budget, indexer_compress_ratio, mtp_num_hidden_layers,
            chunk_size, ep_size, use_visual_inputs,
            ple_eos_token_id=ple_eos_token_id,
        )


@nn.hf_config(
    architecture="Qwen4ExpForConditionalGeneration",
    model_type="qwen4_exp",
    **_with_text_config_prefix(_QWEN4_EXP_TEXT_CONFIG_MAPPING),
    use_visual_inputs="vision_config",
)
class Qwen4ExpConditionalModel(_Qwen4ExpBase):
    """Qwen3.8-Flash-Next text model for ``Qwen4ExpForConditionalGeneration``.

    Text-only, like the serve target: the checkpoint's vision tower is not declared and
    its tensors are simply unused at import."""

    _name_remap_ = QWEN4_EXP_MODEL_NAME_REMAP
    _hf_block_mappings_ = _build_qwen4_exp_block_mappings(
        "model.language_model.layers.{layer}", "model.language_model"
    )

    def __init__(
        self,
        vocab_size: int = 248320,
        d_model: int = 2560,
        n_layers: int = 48,
        num_query_heads: int = 24,
        num_kv_heads: int = 2,
        d_ff: int = 640,
        max_seq: int = 262144,
        head_size: int = 256,
        eps: float = 1e-6,
        use_qkv_bias: bool = False,
        num_experts: int = 512,
        num_experts_per_tok: int = 10,
        shared_expert_intermediate: int = 640,
        partial_rotary_factor: float = 0.25,
        mrope_section: tuple[int, int, int] | list[int] | None = None,
        linear_conv_kernel_dim: int = 4,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 48,
        layer_types: list[str] | None = None,
        full_attention_interval: int = 4,
        hc_count: int = 4,
        hc_lowrank: int = 320,
        output_gate_type: str = "sigmoid",
        ple_layer_ids: list[int] | None = None,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ple_conv_kernel_size: int = 4,
        ple_embed_dim: int = 0,
        ngram_vocab_size_base: int = 0,
        make_ngram_vocab_size_divisible_by: int = 128,
        split_ngram_parts: int = 128,
        indexer_n_heads: int = 0,
        indexer_kv_heads: int = 0,
        indexer_head_dim: int = 0,
        indexer_budget: int = 0,
        indexer_compress_ratio: int = 0,
        mtp_num_hidden_layers: int = 0,
        chunk_size: int = 64,
        ep_size: int = 1,
        use_visual_inputs: bool | dict | None = False,
        ple_eos_token_id: int = 248044,
    ):
        super().__init__()
        self._init_qwen4_exp(
            vocab_size, d_model, n_layers, num_query_heads, num_kv_heads, d_ff, max_seq,
            head_size, eps, use_qkv_bias, num_experts, num_experts_per_tok,
            shared_expert_intermediate, partial_rotary_factor, mrope_section,
            linear_conv_kernel_dim, linear_key_head_dim, linear_value_head_dim,
            linear_num_key_heads, linear_num_value_heads, layer_types,
            full_attention_interval, hc_count, hc_lowrank, output_gate_type,
            ple_layer_ids, ngram_size, heads_per_ngram, ple_conv_kernel_size,
            ple_embed_dim, ngram_vocab_size_base, make_ngram_vocab_size_divisible_by,
            split_ngram_parts, indexer_n_heads, indexer_kv_heads, indexer_head_dim,
            indexer_budget, indexer_compress_ratio, mtp_num_hidden_layers,
            chunk_size, ep_size, use_visual_inputs,
            ple_eos_token_id=ple_eos_token_id,
        )


# ---------------------------------------------------------------------------------------
# Qwen4 (`qwen4_moe`): Qwen4-35B-A3B and its releases. The same architecture family as
# Flash-Next (SGLang serves it through its qwen4_exp model; our engine's target is
# qwen4exp), under its own architecture / model_type names. Differences from Flash-Next are
# geometry only (hidden 2048, 40 layers, 256 experts top-8, hc_lowrank 256, 32 GDN value
# heads), all read from the config. The release's routed experts are stored one tensor per
# expert and projection; the IR builder maps them onto stacked experts
# (ir_builder._stack_per_expert_checkpoint).
# ---------------------------------------------------------------------------------------


@nn.hf_config(
    architecture="Qwen4MoeForCausalLM",
    model_type="qwen4_moe_text",
    **_QWEN4_EXP_TEXT_CONFIG_MAPPING,
)
class Qwen4MoeCausalModel(Qwen4ExpCausalModel):
    """Qwen4 (`qwen4_moe_text`) text model for ``Qwen4MoeForCausalLM``."""

    _kv_fp4_round_trip_ = True
    _ple_in_graph_ = True
    _qsa_in_graph_ = True


@nn.hf_config(
    architecture="Qwen4MoeForConditionalGeneration",
    model_type="qwen4_moe",
    **_with_text_config_prefix(_QWEN4_EXP_TEXT_CONFIG_MAPPING),
    use_visual_inputs="vision_config",
)
class Qwen4MoeConditionalModel(Qwen4ExpConditionalModel):
    """Qwen4-35B-A3B (`qwen4_moe`) text model for ``Qwen4MoeForConditionalGeneration``.

    Text-only, like Flash-Next's declaration: the vision tower and the MTP block are present
    in the checkpoint and unused here. The QSA indexer is frozen in the graph (qsa_select)."""

    _kv_fp4_round_trip_ = True
    _ple_in_graph_ = True
    _qsa_in_graph_ = True
