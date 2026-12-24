"""NemoChonk-Nano decoder blocks (engine forward.cpp run_block).

A block is one mixer (``gdp`` gated delta product or ``mqa`` multi-query attention without rotary embedding) plus
the FFN that follows it in the release's ``hybrid_layer_pattern`` (``none``, ``dense`` or a latent ``moe``), on a
residual of ``num_streams`` parallel streams (x [B, T, streams * D]):

    xa = rmsnorm(wide_read(x, attn_read), attn_norm)
    sc = rmsnorm(wide_read(x, shortcut_read), shortcut_norm)          (MoE only: from the block-START residual)
    x  = wide_write(x, mixer(xa), attn_write, attn_retention)
    xf = rmsnorm(wide_read(x, ffn_read), ffn_norm)                    (dense / MoE)
    dense: u = w2(clamped_relu2(w1 xf))
    MoE:   u = routed(sc) + shared_w2(clamped_relu2(shared_w1 xf))    (BF16 sum)
    x  = wide_write(x, u, ffn_write, ffn_retention)

Six block classes cover the mixer x FFN combinations; the release uses four (gdp, gdp_dense, gdp_moe, mqa_moe).

Parameter names follow the runtime's canon where one exists: GDP = the Qwen3.5 GDN names (``lin_*``), MQA =
``qkv_weight`` / ``out_weight``, dense FFN = ``mlp_up_weight`` / ``mlp_down_weight``, routed experts =
``router_weight`` / ``e_score_correction_bias`` / ``experts_up`` / ``experts_down``, shared expert =
``shared_expert_up`` / ``shared_expert_down``. The MoE block's latent projections are ``mlp_up_weight``
(routed_expert_down_proj, D -> L, LoRA ``up``) and ``mlp_down_weight`` (routed_expert_up_proj, L -> D, LoRA
``down``): the runtime sizes the ``up`` / ``down`` adapters as [D -> M] / [M -> D] with M the layer's
``mlp_down_weight`` columns (per_layer_dims.cpp, lora_weights_manager.cpp), which is L here.
"""

from __future__ import annotations

from .. import nn
from ..block_schema import (
    BlockSchema,
    DistributionDecl,
    EPTopology,
    RoutingSchema,
    SlotDecl,
    StreamingHint,
)
from ..dim import B, T
from ..modules import NemotronAttention
from ..modules.nemochonk import (
    NemoChonkConnection,
    NemoChonkDenseFFN,
    NemoChonkGdpMixer,
    NemoChonkLatentMoE,
    NemoChonkSharedExpert,
)

#: MQA (NemotronAttention under the attribute ``mixer``) -> the runtime's attention names.
_MQA_REMAP: dict[str, str] = {
    "mixer_qkv_weight": "qkv_weight",
    "mixer_qkv_bias": "qkv_bias",
    "mixer_out_weight": "out_weight",
    "mixer_out_bias": "out_bias",
    "mixer_x_flat": "x_flat",
    "mixer_qkv_flat": "qkv_flat",
    "mixer_qkv": "qkv",
    "mixer_att": "att",
    "mixer_att_flat": "att_flat",
    "mixer_attn": "attn",
    "mixer_lse": "lse",
    "mixer_att_out_flat": "att_out_flat",
    "mixer_att_out": "att_out",
    # The frozen DSA indexer (NemotronAttention._trace_dsa_select).
    "mixer_indexer_wq_weight": "indexer_wq_weight",
    "mixer_indexer_wk_weight": "indexer_wk_weight",
    "mixer_indexer_weights_weight": "indexer_weights_weight",
    "mixer_indexer_q_norm_weight": "indexer_q_norm_weight",
    "mixer_indexer_q_norm_bias": "indexer_q_norm_bias",
    "mixer_indexer_k_norm_weight": "indexer_k_norm_weight",
    "mixer_indexer_k_norm_bias": "indexer_k_norm_bias",
    "mixer_dsa_selection": "dsa_selection",
}

#: Latent MoE (NemoChonkLatentMoE under the attribute ``moe``) -> the runtime's MoE names.
_MOE_REMAP: dict[str, str] = {
    "moe_router_weight": "router_weight",
    "moe_e_score_correction_bias": "e_score_correction_bias",
    "moe_experts_up": "experts_up",
    "moe_experts_down": "experts_down",
    "moe_latent_down_weight": "mlp_up_weight",
    "moe_latent_up_weight": "mlp_down_weight",
    "moe_latent_norm_weight": "latent_norm_weight",
    "moe_router_logits": "router_logits",
    "moe_router_probs": "router_probs",
    "moe_routing_weights": "routing_weights",
    "moe_routing_indices": "routing_indices",
    "moe_permuted_input": "permuted_input",
    "moe_scatter_indices": "scatter_indices",
    "moe_ep_recv_input": "ep_recv_input",
    "moe_ep_recv_scatter": "ep_recv_scatter",
    "moe_expert_up": "expert_up",
    "moe_expert_act": "expert_act",
    "moe_expert_down": "expert_down",
    "moe_ep_combined": "ep_combined",
}


def _schema(family: str, *, moe: bool) -> BlockSchema:
    if not moe:
        return BlockSchema(attrs={"block_family": family})
    # Expert shapes: "E" / "M" resolve to the runtime's expert count / moe_intermediate_size; "Latent" to the experts'
    # in / out width (768 for the release; csrc buffer_plan.cpp BufferPlan::MoeIOWidth, from the expert weight shapes).
    return BlockSchema(
        slots=(
            SlotDecl("router_weight", kind="param", shape=("E", "C"), distribution=DistributionDecl.router_replicated()),
            SlotDecl(
                "experts_up",
                kind="param",
                shape=("E", "M", "Latent"),
                residency="auto",
                distribution=DistributionDecl.expert_parallel(global_experts="num_experts"),
                grouped=True,
                streaming_hint=StreamingHint(prefetch_distance=1),
            ),
            SlotDecl(
                "experts_down",
                kind="param",
                shape=("E", "Latent", "M"),
                residency="auto",
                distribution=DistributionDecl.expert_parallel(global_experts="num_experts"),
                grouped=True,
                streaming_hint=StreamingHint(prefetch_distance=1),
            ),
            SlotDecl("permuted_input", shape=("dispatched_tokens", "Latent"), distribution=DistributionDecl.expert_parallel()),
        ),
        routing=RoutingSchema(
            kind="topk_sigmoid",
            topk="num_experts_per_tok",
            norm_topk_prob=True,
            scoring_bias=True,
            shared_experts="shared_expert_intermediate",
        ),
        ep_topology=EPTopology(ep_size_param="ep_size"),
        attrs={"block_family": family},
    )


class _NemoChonkBlock(nn.Block):
    """One NemoChonk block; subclasses fix the mixer (``gdp`` / ``mqa``) and the FFN (``none`` / ``dense`` /
    ``moe``)."""

    MIXER = "gdp"
    FFN = "none"

    def __init__(
        self,
        d_model: int,
        num_streams: int = 3,
        max_forget: float = 0.1,
        eps: float = 1e-5,
        num_query_heads: int = 16,
        num_kv_heads: int = 1,
        head_size: int = 256,
        max_seq: int = 1048576,
        d_ff: int = 12288,
        gdp_num_heads: int = 24,
        gdp_key_head_dim: int = 128,
        gdp_value_head_dim: int = 64,
        gdp_num_householder: int = 3,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        num_experts: int = 512,
        num_experts_per_tok: int = 10,
        moe_intermediate_size: int = 4096,
        moe_latent_size: int = 768,
        shared_expert_intermediate: int = 4096,
        routed_scaling_factor: float = 3.16,
        relu2_clamp: float = 16.0,
        ep_size: int = 1,
        dsa_indexer: dict | None = None,
    ):
        super().__init__()
        mixer, ffn = type(self).MIXER, type(self).FFN
        self.d_model = d_model
        self.num_streams = num_streams
        self.max_forget = max_forget
        self.eps = eps
        self.ep_size = ep_size

        # Concrete dimensions for shape resolution (NemotronAttention reads C / Hq / Hkv / D / QKV / AttnDim).
        self.C = d_model
        self.SC = num_streams * d_model
        self.Hq = num_query_heads
        self.Hkv = num_kv_heads
        self.D = head_size
        self.MaxSeq = max_seq
        self.QKV = (num_query_heads + 2 * num_kv_heads) * head_size
        self.AttnDim = num_query_heads * head_size

        self.attn = NemoChonkConnection(d_model, num_streams, max_forget, eps)
        if mixer == "gdp":
            self.lin = NemoChonkGdpMixer(
                d_model,
                num_heads=gdp_num_heads,
                key_head_dim=gdp_key_head_dim,
                value_head_dim=gdp_value_head_dim,
                num_householder=gdp_num_householder,
                conv_kernel=conv_kernel,
                chunk_size=chunk_size,
                eps=eps,
            )
        elif mixer == "mqa":
            # NoPE MQA with the fused [wq; wk; wv] projection; scale head_size^-0.5 (the kernel default). With
            # dsa_indexer, past top_k positions it attends to the frozen DSA indexer's selection, as served.
            self.mixer = NemotronAttention(
                d_model,
                num_query_heads=num_query_heads,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                max_seq=max_seq,
                attention_bias=False,
                use_rope=False,
                dsa_indexer=dsa_indexer,
            )
        else:
            raise ValueError(f"NemoChonk block: unknown mixer {mixer!r}")

        if ffn not in ("none", "dense", "moe"):
            raise ValueError(f"NemoChonk block: unknown FFN {ffn!r}")
        if ffn != "none":
            self.ffn = NemoChonkConnection(d_model, num_streams, max_forget, eps)
        if ffn == "dense":
            self.M = d_ff
            self.mlp = NemoChonkDenseFFN(d_model, d_ff, clamp=relu2_clamp)
        if ffn == "moe":
            self.M = moe_intermediate_size
            self.E = num_experts
            self.Latent = moe_latent_size
            self.num_experts = num_experts
            self.num_experts_per_tok = num_experts_per_tok
            self.shared_expert_intermediate = shared_expert_intermediate
            self.shortcut = NemoChonkConnection(d_model, num_streams, max_forget, eps)
            self.moe = NemoChonkLatentMoE(
                d_model,
                latent_size=moe_latent_size,
                moe_intermediate_size=moe_intermediate_size,
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                routed_scaling_factor=routed_scaling_factor,
                clamp=relu2_clamp,
                eps=eps,
                ep_size=ep_size,
            )
            self.shared_expert = NemoChonkSharedExpert(d_model, shared_expert_intermediate, clamp=relu2_clamp)

    def _block_residual(self, residual):
        """The residual streams leaving the block (``blocks[L].res_out`` / ``layer{L}.res_out``): the tensor a
        dispatch-PP stage hands to the next (the model's ``stage_boundary_fields``)."""
        self._register_activation(
            "res_out",
            ("B", "T", self.SC),
            share_policy="per_layer",
            description="Residual streams leaving the block (dispatch-PP stage boundary)",
        )
        return self._view(residual, [B, T, self.SC], name="res_out")

    def forward(self, x, residual, position_ids):
        del x  # Blocks read only the wide residual streams.
        mixer, ffn = type(self).MIXER, type(self).FFN
        C = self.d_model

        xa = self.attn(residual)
        # The routed experts read the block-START streams (shortcut_moe_pos1).
        sc = self.shortcut(residual) if ffn == "moe" else None
        if mixer == "gdp":
            del position_ids  # No positions in a recurrent mixer.
            u = self.lin(xa)
        else:
            u = self.mixer(xa, position_ids)
        residual = self.attn(residual, u)

        if ffn == "dense":
            xf = self.ffn(residual)
            u = self.mlp(self._view(xf, [B * T, C], name="ffn_x_flat"))
            residual = self.ffn(residual, u)
        elif ffn == "moe":
            xf = self.ffn(residual)
            shared = self.shared_expert(self._view(xf, [B * T, C], name="ffn_x_flat"))
            routed = self.moe(self._view(sc, [B * T, C], name="shortcut_x_flat"))
            u = self._add(routed, shared, name="moe_combined")
            residual = self.ffn(residual, u)

        self._register_activation(
            "mlp_down",
            ("B", "T", "C"),
            aliases=["mlp_down_flat"],
            share_policy="per_layer",
            description="The block's last update (FFN output, or the mixer's when the block has no FFN)",
        )
        out = self._view(u, [B, T, C], name="mlp_down")
        return out, self._block_residual(residual)


class NemoChonkGdpBlock(_NemoChonkBlock):
    """GDP mixer, no FFN."""

    MIXER, FFN = "gdp", "none"
    schema = _schema("nemochonk_linear_gdp", moe=False)


class NemoChonkGdpDenseBlock(_NemoChonkBlock):
    """GDP mixer + dense FFN."""

    MIXER, FFN = "gdp", "dense"
    schema = _schema("nemochonk_linear_gdp_dense", moe=False)


class NemoChonkGdpMoEBlock(_NemoChonkBlock):
    """GDP mixer + latent MoE (shortcut-routed experts + shared expert)."""

    MIXER, FFN = "gdp", "moe"
    _name_remap_ = _MOE_REMAP
    schema = _schema("nemochonk_gdp_moe", moe=True)


class NemoChonkMqaBlock(_NemoChonkBlock):
    """NoPE MQA mixer, no FFN."""

    MIXER, FFN = "mqa", "none"
    _name_remap_ = _MQA_REMAP
    schema = _schema("nemochonk_mqa", moe=False)


class NemoChonkMqaDenseBlock(_NemoChonkBlock):
    """NoPE MQA mixer + dense FFN."""

    MIXER, FFN = "mqa", "dense"
    _name_remap_ = _MQA_REMAP
    schema = _schema("nemochonk_mqa_dense", moe=False)


class NemoChonkMqaMoEBlock(_NemoChonkBlock):
    """NoPE MQA mixer + latent MoE."""

    MIXER, FFN = "mqa", "moe"
    _name_remap_ = {**_MQA_REMAP, **_MOE_REMAP}
    schema = _schema("nemochonk_mqa_moe", moe=True)


#: Block class per (mixer, ffn), keyed by the hybrid stack's block type name.
NEMOCHONK_BLOCK_CLASSES: dict[str, type[_NemoChonkBlock]] = {
    "gdp": NemoChonkGdpBlock,
    "gdp_dense": NemoChonkGdpDenseBlock,
    "gdp_moe": NemoChonkGdpMoEBlock,
    "mqa": NemoChonkMqaBlock,
    "mqa_dense": NemoChonkMqaDenseBlock,
    "mqa_moe": NemoChonkMqaMoEBlock,
}
