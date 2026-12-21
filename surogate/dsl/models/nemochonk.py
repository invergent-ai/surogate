"""NemoChonk-Nano (Mistral 5 Nano, ``mistral_large5``) in the trainer: the served function, block for block.

The release is a Mistral checkpoint (params.json, consolidated-*.safetensors, tekken.json). Its 72 sublayers
(``hybrid_layer_pattern``) run as 40 BLOCKS, as the serving engine runs them (forward.cpp run_block, converter
``blocks_of``): each ``M`` (gated delta product) or ``*`` (MQA) starts a block; a following ``-`` gives the block a
dense FFN whose tensors sit under that ``-``'s sublayer index, a following ``E`` a latent MoE whose tensors sit under
the MIXER's index; otherwise the block has no FFN. The trainer reads a training view of the release
(scripts/nemochonk_training_view.py): config.json with the block schedule as lists, the release's shards linked.

The residual is ``num_streams`` (3) parallel streams; the embedding fills each with the token embedding
(StreamBroadcast), every sublayer reads / writes them through frozen logits, and the LM head reads them through
the readout logits and the final RMSNorm (no 1 + w anywhere).

The MQA blocks follow the frozen DSA indexer as served: a query that sees more than ``dsa_top_k`` (2,048) positions
attends to the 2,048 its indexer selects (nemochonk_dsa_select + flash_attention's sparse route, csrc
runtime/ops/nemochonk_dsa.cpp); below that the selection is everything and the dense kernels run unchanged.
SUROGATE_TRAIN_DSA=0 builds dense attention instead (on / off comparisons).

Deliberately not in this version: the MTP head and the vision tower (not declared; their tensors are unused).
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

from .. import nn
from ..blocks.nemochonk import NEMOCHONK_BLOCK_CLASSES
from ..hf import fuse, stack_experts
from ..modules import Embedding, LMHead, StreamBroadcast
from ..modules.nemochonk import NemoChonkConnection
from ..specs import ActivationScope

#: ``hybrid_layer_pattern`` of the NemoChonk-Nano release (72 sublayers, 40 blocks).
NEMOCHONK_NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"

#: Block FFN kinds (``block_ffns``) and mixers (``block_mixers``).
FFN_KINDS = ("none", "dense", "moe")
MIXER_KINDS = ("gdp", "mqa")


@dataclass(frozen=True)
class NemoChonkBlockPlan:
    index: int        #: block number
    mixer_layer: int  #: release sublayer index of the mixer
    mixer: str        #: "gdp" or "mqa"
    ffn: str          #: "none", "dense" or "moe"
    ffn_layer: int    #: release sublayer index the FFN's tensors sit under, -1 without an FFN

    @property
    def block_type(self) -> str:
        return block_type_of(self.mixer, self.ffn)


def nemochonk_block_schedule(pattern: str) -> list[NemoChonkBlockPlan]:
    """The blocks of a ``hybrid_layer_pattern``, exactly as the serving converter's ``blocks_of`` groups them."""
    out: list[list] = []
    for i, c in enumerate(pattern):
        if c in "M*":
            out.append([len(out), i, "gdp" if c == "M" else "mqa", "none", -1])
        elif c in "-E":
            if not out or out[-1][3] != "none":
                raise ValueError(f"hybrid_layer_pattern: FFN at {i} has no mixer of its own")
            out[-1][3:] = ["dense", i] if c == "-" else ["moe", out[-1][1]]
        else:
            raise ValueError(f"hybrid_layer_pattern: unknown sublayer {c!r}")
    return [NemoChonkBlockPlan(*b) for b in out]


def block_type_of(mixer: str, ffn: str) -> str:
    """The hybrid stack's block type: ``gdp``, ``gdp_dense``, ``gdp_moe``, ``mqa``, ``mqa_dense``, ``mqa_moe``."""
    return mixer if ffn == "none" else f"{mixer}_{ffn}"


#: The runtime's per-layer kind (csrc dsl_model.cpp parse_hybrid_pattern_to_overrides): a GDP block keeps
#: recurrent (Mamba-typed) state, an MQA block KV; lower case adds the MoE.
_HYBRID_CHAR = {"gdp": "M", "gdp_dense": "M", "gdp_moe": "k", "mqa": "A", "mqa_dense": "A", "mqa_moe": "a"}

NEMOCHONK_MODEL_NAME_REMAP: dict[str, str] = {
    "embedding_weight": "embedding",
    "embedding_out": "x0",
    "stream_init_res": "residual0",
    # The readout of the streams and the final norm (the LM head's input).
    "readout_read_logit": "readout_logit",
    "readout_read": "readout_x",
    "readout_norm_weight": "final_norm",
    "readout_y": "xF",
    "readout_rstd": "ln_final_rstd",
    "lm_head_weight": "lm_head",
    "lm_head_loss": "loss",
    "lm_head_x_flat": "xF_flat",
}


def _connection(prefix: str, sublayer: str, kind: str) -> dict[str, str]:
    """A sublayer connection's four tensors (``kind`` = attention / ffn) under release prefix ``layers.{sublayer}``."""
    c = f"layers.{{{sublayer}}}.{kind}_connection"
    return {
        f"{prefix}_read_logit": f"{c}.reader.read_logit",
        f"{prefix}_write_logit": f"{c}.writer.write_logit",
        f"{prefix}_retention_logit": f"{c}.writer.discount.retention_logit",
        f"{prefix}_norm_weight": f"layers.{{{sublayer}}}.{kind}_norm.weight",
    }


def _build_nemochonk_block_mappings() -> dict[str, object]:
    """Release tensor names per block parameter. ``{mixer_layer}`` / ``{ffn_layer}`` are the block's sublayer
    indices (the model's ``_hf_layer_placeholders_``); ``{expert}`` is stack_experts'."""
    a = "layers.{mixer_layer}.attention"
    f = "layers.{ffn_layer}"
    return {
        **_connection("attn", "mixer_layer", "attention"),
        # GDP mixer (the converter's GDP_IN_PARTS order: wq, wk, wv; the conv rows in the same order).
        "lin_in_proj_qkv_weight": fuse(f"{a}.wq.weight", f"{a}.wk.weight", f"{a}.wv.weight", dim=0),
        "lin_in_proj_z_weight": f"{a}.wo_gate.weight",
        "lin_in_proj_a_weight": f"{a}.w_decay.weight",
        "lin_in_proj_b_weight": f"{a}.w_beta.weight",
        "lin_conv_weight": fuse(f"{a}.q_conv1d.weight", f"{a}.k_conv1d.weight", f"{a}.v_conv1d.weight", dim=0),
        "lin_A_log": f"{a}.decay.A_log",
        "lin_dt_bias": f"{a}.decay.dt_bias",
        "lin_norm_weight": f"{a}.o_norm.weight",
        "lin_out_weight": f"{a}.wo.weight",
        # MQA mixer and its frozen DSA indexer.
        "qkv_weight": fuse(f"{a}.wq.weight", f"{a}.wk.weight", f"{a}.wv.weight", dim=0),
        "out_weight": f"{a}.wo.weight",
        "indexer_wq_weight": f"{a}.indexer.wq_b.weight",
        "indexer_wk_weight": f"{a}.indexer.wk.weight",
        "indexer_weights_weight": f"{a}.indexer.weights_proj.weight",
        "indexer_q_norm_weight": f"{a}.indexer.q_input_norm.weight",
        "indexer_q_norm_bias": f"{a}.indexer.q_input_norm.bias",
        "indexer_k_norm_weight": f"{a}.indexer.k_norm.weight",
        "indexer_k_norm_bias": f"{a}.indexer.k_norm.bias",
        # FFN connection (dense: under the "-" sublayer; MoE: under the mixer's).
        **_connection("ffn", "ffn_layer", "ffn"),
        # Dense FFN.
        "mlp_up_weight": f"{f}.ffn.ffn.w1.weight",
        "mlp_down_weight": f"{f}.ffn.ffn.w2.weight",
        # Latent MoE (its mlp_up / mlp_down are the latent projections: _MOE_BLOCK_MAPPINGS).
        "shortcut_read_logit": f"{f}.shortcut_moe_reader.read_logit",
        "shortcut_norm_weight": f"{f}.shortcut_moe_pre_norm.weight",
        "router_weight": f"{f}.gate.weight",
        "e_score_correction_bias": f"{f}.router_biases",
        "latent_norm_weight": f"{f}.routed_expert_norm.weight",
        # ModelOpt NVFP4 per expert: <name> (U8 codes) + <name>_scale (E4M3) + <name>_scale_2 (FP32).
        "experts_up": stack_experts(f"{f}.experts.{{expert}}.w1.weight"),
        "experts_down": stack_experts(f"{f}.experts.{{expert}}.w2.weight"),
        "shared_expert_up": f"{f}.shared_experts.w1.weight",
        "shared_expert_down": f"{f}.shared_experts.w2.weight",
        # Model level.
        "embedding": "tok_embeddings.weight",
        "readout_logit": "wide_residual_readout.read_logit",
        "final_norm": "norm.weight",
        "lm_head": "output.weight",
    }


#: An MoE block's mlp_up / mlp_down are the latent projections, not a dense FFN.
_MOE_BLOCK_MAPPINGS: dict[str, object] = {
    "mlp_up_weight": "layers.{ffn_layer}.routed_expert_down_proj.weight",
    "mlp_down_weight": "layers.{ffn_layer}.routed_expert_up_proj.weight",
}

_NEMOCHONK_CONFIG_MAPPING: dict[str, str] = {
    "vocab_size": "vocab_size",
    "d_model": "hidden_size",
    "n_layers": "num_hidden_layers",
    "block_mixers": "block_mixers",
    "block_ffns": "block_ffns",
    "block_mixer_layers": "block_mixer_layers",
    "block_ffn_layers": "block_ffn_layers",
    "hybrid_layer_pattern": "hybrid_layer_pattern",
    "num_streams": "num_streams",
    "max_forget": "max_forget",
    "eps": "rms_norm_eps",
    "num_query_heads": "num_attention_heads",
    "num_kv_heads": "num_key_value_heads",
    "head_size": "head_dim",
    "d_ff": "intermediate_size",
    "gdp_num_heads": "gdp_num_heads",
    "gdp_key_head_dim": "gdp_key_head_dim",
    "gdp_value_head_dim": "gdp_value_head_dim",
    "gdp_num_householder": "gdp_num_householder",
    "conv_kernel": "conv_kernel",
    "linear_num_value_heads": "linear_num_value_heads",
    "linear_num_key_heads": "linear_num_key_heads",
    "linear_key_head_dim": "linear_key_head_dim",
    "linear_value_head_dim": "linear_value_head_dim",
    "num_experts": "num_experts",
    "num_experts_per_tok": "num_experts_per_tok",
    "moe_intermediate_size": "moe_intermediate_size",
    "moe_latent_size": "moe_latent_size",
    "shared_expert_intermediate": "shared_expert_intermediate_size",
    "routed_scaling_factor": "routed_scaling_factor",
    "relu2_clamp": "relu2_clamp",
    "max_seq": "max_position_embeddings",
    "tie_word_embeddings": "tie_word_embeddings",
    "dsa_top_k": "dsa_top_k",
    "dsa_n_heads": "dsa_n_heads",
    "dsa_head_dim": "dsa_head_dim",
    "dsa_norm_eps": "dsa_norm_eps",
    # The release computes its logits in FP32; the runtime reads this key (csrc build_runtime_config) and gives the
    # LM head an FP32 logits buffer.
    "unemb_logits_in_fp32": "unemb_logits_in_fp32",
}


def _dsa_unsupported(heads: int, head_dim: int, top_k: int, query_heads: int, kv_heads: int,
                     head_size: int) -> str | None:
    """What the DSA training kernels (kernels/nemochonk_dsa.cu, kernels/triton/qwen4_qsa.py at block 1) do not cover, or
    None."""
    pow2 = lambda n: n > 0 and n & (n - 1) == 0  # noqa: E731
    if (heads, head_dim, top_k) != (4, 128, 2048):
        return f"an indexer of {heads} heads of {head_dim} selecting {top_k} positions"
    if not (pow2(query_heads) and pow2(head_size) and kv_heads > 0 and query_heads % kv_heads == 0
            and pow2(query_heads // kv_heads)):
        return f"attention of {query_heads} query / {kv_heads} key-value heads of {head_size}"
    return None


def _resolve_schedule(
    n_layers: int,
    block_mixers,
    block_ffns,
    block_mixer_layers,
    block_ffn_layers,
    hybrid_layer_pattern: str | None,
) -> list[NemoChonkBlockPlan]:
    """The first ``n_layers`` blocks, from the config lists (or, without them, from the pattern). With both, the
    lists must be the pattern's schedule."""
    lists = (block_mixers, block_ffns, block_mixer_layers, block_ffn_layers)
    from_pattern = nemochonk_block_schedule(hybrid_layer_pattern) if hybrid_layer_pattern else None
    if all(v is None for v in lists):
        plans = from_pattern if from_pattern is not None else nemochonk_block_schedule(NEMOCHONK_NANO_PATTERN)
        if n_layers > len(plans):
            raise ValueError(f"nemochonk: {n_layers} blocks asked, the pattern has {len(plans)}")
        return plans[:n_layers]
    if any(v is None for v in lists):
        raise ValueError("nemochonk: block_mixers, block_ffns, block_mixer_layers and block_ffn_layers go together")
    for name, value in zip(("block_mixers", "block_ffns", "block_mixer_layers", "block_ffn_layers"), lists):
        if len(value) != n_layers:
            raise ValueError(f"nemochonk: {name} has {len(value)} entries, num_hidden_layers is {n_layers}")
    plans = []
    for i, (mixer, ffn, m, f) in enumerate(zip(*lists)):
        ffn = "none" if ffn in (None, "") else ffn
        f = -1 if f is None else int(f)
        m = int(m)
        if mixer not in MIXER_KINDS:
            raise ValueError(f"nemochonk: block {i} has mixer {mixer!r}, expected one of {MIXER_KINDS}")
        if ffn not in FFN_KINDS:
            raise ValueError(f"nemochonk: block {i} has FFN {ffn!r}, expected one of {FFN_KINDS}")
        if (ffn == "none") != (f < 0) or (ffn == "moe" and f != m) or (ffn == "dense" and f <= m):
            raise ValueError(f"nemochonk: block {i} ({mixer} at {m}, {ffn} at {f}) is not a release block")
        plans.append(NemoChonkBlockPlan(i, m, mixer, ffn, f))
    if from_pattern is not None and plans != from_pattern[:n_layers]:
        raise ValueError("nemochonk: the block lists are not the first blocks of hybrid_layer_pattern")
    return plans


@nn.hf_config(
    architecture="NemoChonkForCausalLM",
    model_type="nemochonk",
    **_NEMOCHONK_CONFIG_MAPPING,
)
class NemoChonkModel(nn.Model):
    """NemoChonk-Nano text model (gated delta product + NoPE MQA blocks, latent MoE, 3-stream residual)."""

    _name_remap_ = NEMOCHONK_MODEL_NAME_REMAP
    _hf_block_mappings_ = _build_nemochonk_block_mappings()
    _hf_block_type_mappings_ = {"gdp_moe": _MOE_BLOCK_MAPPINGS, "mqa_moe": _MOE_BLOCK_MAPPINGS}

    def __init__(
        self,
        vocab_size: int = 262144,
        d_model: int = 3072,
        n_layers: int = 40,
        block_mixers: list[str] | None = None,
        block_ffns: list[str] | None = None,
        block_mixer_layers: list[int] | None = None,
        block_ffn_layers: list[int] | None = None,
        hybrid_layer_pattern: str | None = None,
        num_streams: int = 3,
        max_forget: float = 0.1,
        eps: float = 1e-5,
        num_query_heads: int = 16,
        num_kv_heads: int = 1,
        head_size: int = 256,
        d_ff: int = 12288,
        gdp_num_heads: int = 24,
        gdp_key_head_dim: int = 128,
        gdp_value_head_dim: int = 64,
        gdp_num_householder: int = 3,
        conv_kernel: int = 4,
        linear_num_value_heads: int | None = None,
        linear_num_key_heads: int | None = None,
        linear_key_head_dim: int | None = None,
        linear_value_head_dim: int | None = None,
        num_experts: int = 512,
        num_experts_per_tok: int = 10,
        moe_intermediate_size: int = 4096,
        moe_latent_size: int = 768,
        shared_expert_intermediate: int = 4096,
        routed_scaling_factor: float = 3.16,
        relu2_clamp: float = 16.0,
        max_seq: int = 1048576,
        tie_word_embeddings: bool = False,
        dsa_top_k: int = 2048,
        dsa_n_heads: int = 4,
        dsa_head_dim: int = 128,
        dsa_norm_eps: float = 1e-6,
        chunk_size: int = 64,
        ep_size: int = 1,
        sequence_len: int | None = None,
        unemb_logits_in_fp32: bool = False,
    ):
        super().__init__()
        if tie_word_embeddings:
            raise ValueError("nemochonk: the release's embeddings are untied (output.weight is its own tensor)")
        if not 1 <= int(num_streams) <= 4:
            raise ValueError(f"nemochonk: num_streams must be 1..4, got {num_streams}")
        # The GDN kernels are compiled from the linear_* keys: they must describe the GDP heads.
        expected = {
            "linear_num_value_heads": gdp_num_heads,
            "linear_num_key_heads": gdp_num_heads,
            "linear_key_head_dim": gdp_key_head_dim,
            "linear_value_head_dim": gdp_value_head_dim,
        }
        given = {
            "linear_num_value_heads": linear_num_value_heads,
            "linear_num_key_heads": linear_num_key_heads,
            "linear_key_head_dim": linear_key_head_dim,
            "linear_value_head_dim": linear_value_head_dim,
        }
        for key, value in given.items():
            if value is not None and int(value) != int(expected[key]):
                raise ValueError(f"nemochonk: {key}={value} does not match the GDP geometry ({expected[key]})")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.num_streams = num_streams
        self.max_forget = max_forget
        self.eps = eps
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.d_ff = d_ff
        self.gdp_num_heads = gdp_num_heads
        self.gdp_key_head_dim = gdp_key_head_dim
        self.gdp_value_head_dim = gdp_value_head_dim
        self.gdp_num_householder = gdp_num_householder
        self.conv_kernel = conv_kernel
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.shared_expert_intermediate = shared_expert_intermediate
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.relu2_clamp = relu2_clamp
        self.max_seq = max_seq
        self.tie_word_embeddings = False
        self.dsa_top_k = dsa_top_k
        self.dsa_n_heads = dsa_n_heads
        self.dsa_head_dim = dsa_head_dim
        self.dsa_norm_eps = float(dsa_norm_eps)
        # FP32 logits (the release's unemb_logits_in_fp32): the runtime's LM head writes FP32 logits, the loss reads
        # them (csrc DslRuntimeConfig::logits_fp32).
        self.unemb_logits_in_fp32 = bool(unemb_logits_in_fp32)
        # The runtime's buffer plan sizes MoE temps / slack only when the graph holds routed experts (a truncated view
        # of the first N blocks may have none; csrc DslRuntimeConfig::moe_plan_from_graph).
        self.moe_plan_from_graph = True
        self.chunk_size = chunk_size
        self.ep_size = ep_size
        # Runtime config keys (csrc dsl_model.cpp parse_dsl_config): the GDN kernels' geometry, and the activation
        # family (ReLU-type, not gated: up projections are M wide, not 2 M).
        self.linear_num_value_heads = gdp_num_heads
        self.linear_num_key_heads = gdp_num_heads
        self.linear_key_head_dim = gdp_key_head_dim
        self.linear_value_head_dim = gdp_value_head_dim
        self.linear_conv_kernel_dim = conv_kernel
        self.mlp_activation = "relu2"
        # dispatch-PP hands the wide residual between stages (csrc DslModel::stage_boundary_fields).
        self.stage_boundary_fields = "layer{L}.res_out,blocks[{L}].mlp_down"

        plans = _resolve_schedule(
            n_layers, block_mixers, block_ffns, block_mixer_layers, block_ffn_layers, hybrid_layer_pattern
        )
        self.block_plans = plans
        self.block_types = [plan.block_type for plan in plans]
        self.hybrid_pattern = "".join(_HYBRID_CHAR[t] for t in self.block_types)
        # Per-block sublayer indices for the {mixer_layer} / {ffn_layer} placeholders of the HF mappings
        # (py_compiler._expand_hybrid_hf_mappings).
        self._hf_layer_placeholders_ = {
            "mixer_layer": [plan.mixer_layer for plan in plans],
            "ffn_layer": [plan.ffn_layer for plan in plans],
        }
        self.n_moe_layers = sum(1 for plan in plans if plan.ffn == "moe")
        self.has_mqa_blocks = any(plan.mixer == "mqa" for plan in plans)

        dsa_indexer = self._dsa_indexer(sequence_len) if self.has_mqa_blocks else None

        block_kwargs = dict(
            d_model=d_model,
            num_streams=num_streams,
            max_forget=max_forget,
            eps=eps,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            max_seq=max_seq,
            d_ff=d_ff,
            gdp_num_heads=gdp_num_heads,
            gdp_key_head_dim=gdp_key_head_dim,
            gdp_value_head_dim=gdp_value_head_dim,
            gdp_num_householder=gdp_num_householder,
            conv_kernel=conv_kernel,
            chunk_size=chunk_size,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            moe_latent_size=moe_latent_size,
            shared_expert_intermediate=shared_expert_intermediate,
            routed_scaling_factor=routed_scaling_factor,
            relu2_clamp=relu2_clamp,
            ep_size=ep_size,
            dsa_indexer=dsa_indexer,
        )
        block_configs = []
        for block_type, block_cls in NEMOCHONK_BLOCK_CLASSES.items():
            count = sum(1 for t in self.block_types if t == block_type)
            # HybridBlockStack sizes each block array from the model attribute n_<type>_blocks.
            setattr(self, f"n_{block_type}_blocks", count)
            if count:
                block_configs.append((f"{block_type}_blocks", block_cls, count, dict(block_kwargs)))

        self.embedding = Embedding(vocab_size, d_model)
        self.stream_init = StreamBroadcast(d_model, num_streams)
        self.hybrid_blocks = nn.HybridBlockStack(
            block_configs=block_configs,
            block_types=self.block_types,
            n_layers=n_layers,
        )
        # The LM head's input: the readout of the streams, then the final RMSNorm (norm.weight).
        self.readout = NemoChonkConnection(d_model, num_streams, max_forget, eps)
        self.lm_head = LMHead(vocab_size, d_model)

    def _dsa_indexer(self, sequence_len: int | None) -> dict | None:
        """The DSA indexer geometry for the MQA blocks, or None for dense attention.

        SUROGATE_TRAIN_DSA: "0" = dense attention; "1" = sparse as served, an error where the trainer cannot follow
        (an unsupported geometry here, an uncovered layout at run time); unset = sparse where the trainer can follow,
        dense with a warning elsewhere. Dense attention is the served function only while a query sees at most
        dsa_top_k positions."""
        mode = os.environ.get("SUROGATE_TRAIN_DSA", "")
        if mode not in ("", "0", "1"):
            raise ValueError(f"SUROGATE_TRAIN_DSA must be 0, 1 or unset, got {mode!r}")
        top_k = int(self.dsa_top_k)
        dense_note = (f"MQA trains DENSE attention, the served function only while a query sees at most {top_k} "
                      f"positions (past that the served model attends to its DSA indexer's top {top_k})")
        if mode == "0":
            if sequence_len is None or int(sequence_len) > top_k:
                warnings.warn(f"nemochonk: SUROGATE_TRAIN_DSA=0: {dense_note}", stacklevel=3)
            return None
        problem = _dsa_unsupported(int(self.dsa_n_heads), int(self.dsa_head_dim), top_k, int(self.num_query_heads),
                                   int(self.num_kv_heads), int(self.head_size))
        if problem is None:
            return dict(heads=int(self.dsa_n_heads), head_dim=int(self.dsa_head_dim), top_k=top_k,
                        eps=self.dsa_norm_eps)
        if mode == "1":
            raise ValueError(f"nemochonk: DSA sparse attention has no training kernels for {problem}")
        warnings.warn(f"nemochonk: no DSA kernels for {problem}: {dense_note}", stacklevel=3)
        return None

    def forward(self, token_ids, position_ids, targets):
        G = ActivationScope.GLOBAL

        # IO slots. No rotary table: neither mixer has positions.
        self._register_activation("token_ids", ("B", "T"), dtype="int32", scope=G)
        self._register_activation("position_ids", ("T",), dtype="int32", scope=G)
        self._register_activation("targets", ("B", "T"), dtype="int32", scope=G, aliases=["labels"])

        _h = ("B", "T", "d_model")
        _wide = ("B", "T", "num_streams * d_model")
        self._register_activation("residual0", _wide, scope=G)
        self._register_activation("x0", _h, aliases=["encoded"], scope=G)
        self._register_activation("xN", _h, scope=G)
        self._register_activation("residualN", _wide, scope=G)
        self._register_activation("xF", _h, aliases=["ln_final"], scope=G)
        self._register_activation("xF_flat", ("B * T", "d_model"), scope=G)
        self._register_activation("ln_final_rstd", ("B", "T"), dtype="fp32", save=True, scope=G)
        self._register_activation("loss", ("B * T",), dtype="fp32", aliases=["losses"], scope=G)

        x = self.embedding(token_ids)
        residual = self.stream_init(x)
        x, residual = self.hybrid_blocks(x, residual, position_ids)
        xf = self.readout(residual)
        loss = self.lm_head(xf, targets)
        return loss
