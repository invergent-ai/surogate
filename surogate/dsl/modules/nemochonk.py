"""NemoChonk-Nano modules: the wide-residual connection, the gated delta product (GDP) mixer, the dense FFN,
the shared expert and the latent routed MoE.

The served function is the engine's (csrc/src/serve/targets/nemochonk/impl/forward.cpp, kernels.cu); every module
here computes the same arithmetic with the trainer's ops. Spec: rl/nemo-2026-12-20/train/SPEC-DSL.md.

The residual holds ``streams`` (3) parallel streams of width D: x [B, T, streams * D], stream s at columns
[s * D, (s + 1) * D). A sublayer reads it (``nemochonk_wide_read`` then a plain RMSNorm with weight w, not 1 + w)
and writes its update back (``nemochonk_wide_write``); the read / write / retention logits are frozen.

Every shape is a concrete integer from the constructor: the latent MoE and the GDP mixer have widths that no
symbolic dimension of the runtime names (768, 16896, ...).
"""

from __future__ import annotations

from typing import Any

from ..dim import B, T
from ..nn import Module, Proxy, Tracer
from ..specs import LoRATarget


class NemoChonkConnection(Module):
    """One sublayer's connection to the wide residual.

    ``conn(x)`` reads: ``rmsnorm(wide_read(x, read_logit), norm_weight)`` -> [B, T, D] (the norm is plain RMSNorm,
    weight w, eps ``eps``). ``conn(x, u)`` writes the update u [B, T, D] (or [B * T, D]) back:
    ``wide_write(x, u, write_logit, retention_logit)`` -> [B, T, streams * D].

    Parameters (local names; the module attribute name is the prefix, e.g. ``attn`` -> ``attn_read_logit``):
    ``read_logit`` / ``norm_weight`` (read), ``write_logit`` / ``retention_logit`` (write). All frozen.
    """

    def __init__(self, d_model: int, streams: int = 3, max_forget: float = 0.1, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.streams = int(streams)
        self.max_forget = float(max_forget)
        self.eps = float(eps)

    def _trace(self, tracer: Tracer, *args: Proxy, **kwargs: Any) -> Proxy:
        if len(args) == 1:
            return self._read(tracer, args[0])
        if len(args) == 2:
            return self._write(tracer, args[0], args[1])
        raise ValueError(f"NemoChonkConnection expects (x,) to read or (x, u) to write, got {len(args)} inputs")

    def _read(self, tracer: Tracer, x: Proxy) -> Proxy:
        g = tracer.graph
        D, S = self.d_model, self.streams
        frozen = dict(frozen=True, quantizable=False)
        logit = tracer.register_param("read_logit", (S,), **frozen)
        norm = tracer.register_param("norm_weight", (D,), **frozen)
        read_slot = tracer.register_activation(
            "read", ("B", "T", D), share_policy="per_layer", description="Wide-residual read (before the norm)"
        )
        y_slot = tracer.register_activation(
            "y", ("B", "T", D), share_policy="per_layer", description="Normalised wide-residual read (sublayer input)"
        )
        rstd_slot = tracer.register_activation("rstd", ("B", "T"), dtype="fp32", save=True, share_policy="per_layer")
        r = g.nemochonk_wide_read(x.ref, logit, streams=S, out_name=read_slot)
        y, _ = g.rmsnorm(r, norm, eps=self.eps, y_name=y_slot, rstd_name=rstd_slot)
        return Proxy(y_slot, y)

    def _write(self, tracer: Tracer, x: Proxy, u: Proxy) -> Proxy:
        g = tracer.graph
        D, S = self.d_model, self.streams
        frozen = dict(frozen=True, quantizable=False)
        write = tracer.register_param("write_logit", (S,), **frozen)
        retention = tracer.register_param("retention_logit", (S,), **frozen)
        res_slot = tracer.register_activation(
            "res", ("B", "T", S * D), share_policy="per_layer", description="Wide residual after the sublayer's write"
        )
        u_bt = g.view(u.ref, shape=[B, T, D], out_name=tracer.prefixed("update"))
        out = g.nemochonk_wide_write(
            x.ref, u_bt, write, retention, streams=S, max_forget=self.max_forget, out_name=res_slot
        )
        return Proxy(res_slot, out)


class NemoChonkGdpMixer(Module):
    """Gated delta product mixer (engine ``gdp``: kernels gdp_conv / gdp_recurrent), on the trainer's GDN kernels.

    proj: qkv = [wq; wk; wv] x (16896 rows), gate = wo_gate x, dec = w_decay x, bet = w_beta x; depthwise causal
    conv (kernel 4) + SiLU over the qkv rows. Per head h and token t, with the N = 3 Householder steps j:
    ``S *= exp(-exp(A_log) softplus(dec + dt_bias)); S += sigmoid(bet_j) (v_j - S k_j) k_j^T (k_j L2-normalised);
    o = S q / |q| * K^-0.5``. Lowered onto ``chunk_gated_delta_rule`` over T' = N T micro-steps (fla's
    GatedDeltaProduct): micro-step N t + j carries k_j, v_j, beta_j; the log decay sits on j = 0, q on j = N - 1;
    the output is read at j = N - 1. Then ``y = rms_V(o * silu(gate)) * o_norm`` per head (Mamba2 order:
    ``mamba_gated_rmsnorm`` with n_groups = H) and ``u = wo y``.

    Conv-output layouts: q row h K + d; k row (h N + j) K + d; v row (h N + j) V + d; beta index h N + j.

    Parameters (module attribute ``lin`` gives the Qwen3.5 GDN names): ``in_proj_qkv_weight`` (LoRA ``lin_qkv``,
    one adapter over the fused rows), ``in_proj_z_weight`` (wo_gate, ``lin_z``), ``in_proj_a_weight`` (w_decay,
    ``lin_a``), ``in_proj_b_weight`` (w_beta, ``lin_b``), ``conv_weight`` [ConvDim, ConvK], ``A_log`` / ``dt_bias``
    (FP32), ``norm_weight`` (o_norm, frozen), ``out_weight`` (wo, ``lin_out``).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 24,
        key_head_dim: int = 128,
        value_head_dim: int = 64,
        num_householder: int = 3,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.key_head_dim = int(key_head_dim)
        self.value_head_dim = int(value_head_dim)
        self.num_householder = int(num_householder)
        self.conv_kernel = int(conv_kernel)
        self.chunk_size = int(chunk_size)
        self.eps = float(eps)
        H, K, V, N = self.num_heads, self.key_head_dim, self.value_head_dim, self.num_householder
        if min(H, K, V, N, self.conv_kernel) <= 0:
            raise ValueError("NemoChonkGdpMixer: heads, head dims, Householder steps and the conv kernel must be > 0")
        self.QDim = H * K
        self.KDim = H * N * K
        self.VDim = H * N * V
        self.ConvDim = self.QDim + self.KDim + self.VDim
        self.ODim = H * V
        self.BetaDim = H * N

    def _trace(self, tracer: Tracer, *args: Proxy, **kwargs: Any) -> Proxy:
        g = tracer.graph
        (x,) = args
        D = self.d_model
        H, K, V, N = self.num_heads, self.key_head_dim, self.value_head_dim, self.num_householder
        QD, KD, VD, CD, OD, BD = self.QDim, self.KDim, self.VDim, self.ConvDim, self.ODim, self.BetaDim
        p = tracer.prefixed

        # -- params ----------------------------------------------------------
        qkv_w = tracer.register_param(
            "in_proj_qkv_weight", (CD, D), lora_targets=[LoRATarget(name="lin_qkv", size=CD)]
        )
        z_w = tracer.register_param("in_proj_z_weight", (OD, D), lora_targets=[LoRATarget(name="lin_z", size=OD)])
        a_w = tracer.register_param("in_proj_a_weight", (H, D), lora_targets=[LoRATarget(name="lin_a", size=H)])
        b_w = tracer.register_param("in_proj_b_weight", (BD, D), lora_targets=[LoRATarget(name="lin_b", size=BD)])
        conv_w = tracer.register_param("conv_weight", (CD, self.conv_kernel), quantizable=False)
        a_log = tracer.register_param("A_log", (H,), dtype="fp32", quantizable=False)
        dt_bias = tracer.register_param("dt_bias", (H,), dtype="fp32", quantizable=False)
        norm_w = tracer.register_param("norm_weight", (OD,), frozen=True, quantizable=False)
        out_w = tracer.register_param("out_weight", (D, OD), lora_targets=[LoRATarget(name="lin_out", size=D)])

        # -- activation slots ------------------------------------------------
        out_slot = tracer.register_activation(
            "out", ("B", "T", D), share_policy="per_layer", description="GDP mixer output"
        )
        tracer.register_activation(
            "g_pad", ("B * T", (N - 1) * H), dtype="fp32", share_policy="per_layer",
            description="Zero log decay of the Householder micro-steps j > 0",
        )
        tracer.register_activation(
            "q_pad", ("B * T", (N - 1) * QD), share_policy="per_layer",
            description="Zero queries of the Householder micro-steps j < N - 1",
        )

        # -- projections + conv ----------------------------------------------
        x_flat = g.view(x.ref, shape=[B * T, D], out_name=p("x_flat"))
        mixed_flat = g.matmul(x_flat, qkv_w, transpose="NT", out_name=p("mixed_qkv_flat"))
        mixed = g.view(mixed_flat, shape=[B, T, CD], out_name=p("mixed_qkv"))
        mixed_cf = g.transpose(mixed, dim0=1, dim1=2)
        conv_w2d = g.view(conv_w, shape=[CD, self.conv_kernel], out_name=p("conv_w2d"))
        conv_cf = g.mamba_conv1d(mixed_cf, conv_w2d, None, activation="silu", out_name=p("conv_out_cf"))
        conv = g.transpose(conv_cf, dim0=1, dim1=2)
        q_part, k_part, v_part = g.split(conv, split_size=[QD, KD, VD], dim=2)

        # -- micro-step layouts [B, N T, H, *] ---------------------------------
        # q: zeros at j < N - 1, the token's query at j = N - 1.
        q_flat = g.view(q_part, shape=[B * T, QD], out_name=p("q_flat"))
        q_pad = g.zeros(shape=[B * T, (N - 1) * QD], dtype="bf16", out_name=p("q_pad"))
        q_ms = g.concat(q_pad, q_flat, dim=1, split_size=[(N - 1) * QD, QD], out_name=p("q_steps_flat"))
        query = g.view(q_ms, shape=[B, T * N, H, K], out_name=p("query"))
        # k / v: (h, j, d) -> (j, h, d) per token, by splitting the Householder axis and concatenating it outermost.
        key = self._steps_outermost(g, tracer, k_part, K, "key")
        value = self._steps_outermost(g, tracer, v_part, V, "value")

        # beta: sigmoid(w_beta x), raw index h N + j -> (j, h).
        b_flat = g.matmul(x_flat, b_w, transpose="NT", out_name=p("b_flat"))
        b_parts = g.split(g.view(b_flat, shape=[B * T * H, N], out_name=p("b_heads")), split_size=[1] * N, dim=1)
        b_steps = g.concat(
            *[g.view(b_j, shape=[B * T, H]) for b_j in b_parts], dim=1, split_size=[H] * N, out_name=p("b_steps_flat")
        )
        beta = g.sigmoid(g.view(b_steps, shape=[B, T * N, H], out_name=p("b_steps")), out_name=p("beta"))

        # g: log decay -exp(A_log) softplus(w_decay x + dt_bias) on j = 0, zero on j > 0.
        a_flat = g.matmul(x_flat, a_w, transpose="NT", out_name=p("a_flat"))
        a = g.view(a_flat, shape=[B, T, H], out_name=p("a"))
        decay = g.qwen3_5_decay(a, a_log, dt_bias, out_name=p("decay"))
        decay_flat = g.view(decay, shape=[B * T, H], out_name=p("decay_flat"))
        g_pad = g.zeros(shape=[B * T, (N - 1) * H], dtype="fp32", out_name=p("g_pad"))
        g_ms = g.concat(decay_flat, g_pad, dim=1, split_size=[H, (N - 1) * H], out_name=p("decay_steps_flat"))
        g_steps = g.view(g_ms, shape=[B, T * N, H], out_name=p("decay_steps"))

        # -- recurrence ----------------------------------------------------------
        core_steps, _ = g.custom(
            "chunk_gated_delta_rule",
            query,
            key,
            value,
            g_steps,
            beta,
            num_outputs=2,
            scale=0.0,  # K^-0.5
            chunk_size=self.chunk_size,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        # The token's output is micro-step j = N - 1.
        core_all = g.view(core_steps, shape=[B * T, N * OD], out_name=p("core_steps_flat"))
        # (split, not narrow: the compiler has a shape rule for split outputs)
        _, core = g.split(core_all, split_size=[(N - 1) * OD, OD], dim=1)

        # -- gated per-head RMSNorm (gate before the norm) + output projection ----
        z = g.matmul(x_flat, z_w, transpose="NT", out_name=p("z_flat"))
        gated = g.mamba_gated_rmsnorm(
            core,
            z,
            norm_w,
            eps=self.eps,
            n_groups=H,
            norm_before_gate=False,
            gate_activation="silu",
            out_name=p("gated_flat"),
        )
        out_flat = g.matmul(gated, out_w, transpose="NT", out_name=p("out_flat"))
        out = g.view(out_flat, shape=[B, T, D], out_name=out_slot)
        return Proxy(out_slot, out)

    def _steps_outermost(self, g, tracer: Tracer, part, head_dim: int, name: str):
        """[B, T, H * N * hd] laid out (h, j, d) -> [B, N T, H, hd], micro-step N t + j."""
        H, N = self.num_heads, self.num_householder
        p = tracer.prefixed
        rows = g.view(part, shape=[B * T * H, N * head_dim], out_name=p(f"{name}_heads"))
        steps = g.split(rows, split_size=[head_dim] * N, dim=1)
        flat = g.concat(
            *[g.view(s, shape=[B * T, H * head_dim]) for s in steps],
            dim=1,
            split_size=[H * head_dim] * N,
            out_name=p(f"{name}_steps_flat"),
        )
        return g.view(flat, shape=[B, T * N, H, head_dim], out_name=p(name))


class NemoChonkDenseFFN(Module):
    """Dense FFN: ``w2(clamped_relu2(w1 x))``. Module attribute ``mlp`` gives ``mlp_up_weight`` (w1, LoRA ``up``)
    and ``mlp_down_weight`` (w2, LoRA ``down``). Input / output [B * T, D]."""

    def __init__(self, d_model: int, d_ff: int, clamp: float = 16.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.clamp = float(clamp)

    def _trace(self, tracer: Tracer, *args: Proxy, **kwargs: Any) -> Proxy:
        g = tracer.graph
        (x,) = args
        D, F = self.d_model, self.d_ff
        up = tracer.register_param("up_weight", (F, D), lora_targets=[LoRATarget(name="up", size=F)])
        down = tracer.register_param("down_weight", (D, F), lora_targets=[LoRATarget(name="down", size=D)])
        h_slot = tracer.register_activation("h", ("B * T", F), share_policy="when_recomputed")
        act_slot = tracer.register_activation("act", ("B * T", F), share_policy="when_recomputed")
        out_slot = tracer.register_activation("out", ("B * T", D), share_policy="when_recomputed")
        h = g.matmul(x.ref, up, transpose="NT", out_name=h_slot)
        act = g.nemochonk_clamped_relu2(h, clamp=self.clamp, out_name=act_slot)
        out = g.matmul(act, down, transpose="NT", out_name=out_slot)
        return Proxy(out_slot, out)


class NemoChonkSharedExpert(Module):
    """The MoE block's shared expert, ``w2(clamped_relu2(w1 x))`` on the FFN read. Module attribute
    ``shared_expert`` gives ``shared_expert_up`` (LoRA ``shared_up``) and ``shared_expert_down`` (``shared_down``),
    the names the runtime keeps in BF16 (matmul.cpp is_shared_expert_weight_name). Input / output [B * T, D]."""

    def __init__(self, d_model: int, intermediate: int, clamp: float = 16.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.intermediate = int(intermediate)
        self.clamp = float(clamp)

    def _trace(self, tracer: Tracer, *args: Proxy, **kwargs: Any) -> Proxy:
        g = tracer.graph
        (x,) = args
        D, F = self.d_model, self.intermediate
        up = tracer.register_param("up", (F, D), quantizable=False, lora_targets=[LoRATarget(name="shared_up", size=F)])
        down = tracer.register_param(
            "down", (D, F), quantizable=False, lora_targets=[LoRATarget(name="shared_down", size=D)]
        )
        up_slot = tracer.register_activation("up_out", ("B * T", F), share_policy="when_recomputed")
        act_slot = tracer.register_activation("act", ("B * T", F), share_policy="when_recomputed")
        out_slot = tracer.register_activation("out", ("B * T", D), share_policy="when_recomputed")
        h = g.matmul(x.ref, up, transpose="NT", out_name=up_slot)
        act = g.nemochonk_clamped_relu2(h, clamp=self.clamp, out_name=act_slot)
        out = g.matmul(act, down, transpose="NT", out_name=out_slot)
        return Proxy(out_slot, out)


class NemoChonkLatentMoE(Module):
    """The routed experts of a NemoChonk MoE block (engine ``routed``, kernels::route), on the shortcut read sc.

    logits = gate sc (FP32); scores = sigmoid(logits); the top k of scores + router_biases pick the experts;
    weights = scores / sum(selected scores) * routed_scale. z = latent_down sc [L]; per pair
    y = w2_e clamped_relu2(w1_e z); lat = sum_slot weight * y; r = latent_up rmsnorm(lat, latent_norm).

    Local parameter names (the block remaps them): ``router_weight`` and ``e_score_correction_bias`` (frozen, no
    LoRA), ``latent_down_weight`` [L, D] (LoRA ``up``: C -> L, like an MLP up projection), ``experts_up``
    [E, I, L] (``expert_up``), ``experts_down`` [E, L, I] (``expert_down``), ``latent_norm_weight`` [L] (frozen),
    ``latent_up_weight`` [D, L] (LoRA ``down``: L -> C). Input sc [B * T, D], output [B * T, D].
    """

    def __init__(
        self,
        d_model: int,
        latent_size: int,
        moe_intermediate_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        routed_scaling_factor: float = 1.0,
        clamp: float = 16.0,
        eps: float = 1e-5,
        ep_size: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.latent_size = int(latent_size)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.num_experts = int(num_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.clamp = float(clamp)
        self.eps = float(eps)
        self.ep_size = int(ep_size)

    def _trace(self, tracer: Tracer, *args: Proxy, **kwargs: Any) -> Proxy:
        g = tracer.graph
        (sc,) = args
        D, L, I = self.d_model, self.latent_size, self.moe_intermediate_size
        E, K = self.num_experts, self.num_experts_per_tok
        frozen = dict(frozen=True, quantizable=False)
        p = tracer.prefixed

        # -- params ----------------------------------------------------------
        router = tracer.register_param("router_weight", (E, D), **frozen)
        bias = tracer.register_param("e_score_correction_bias", (E,), dtype="fp32", **frozen)
        latent_down = tracer.register_param(
            "latent_down_weight", (L, D), lora_targets=[LoRATarget(name="up", size=L)]
        )
        experts_up = tracer.register_param(
            "experts_up", (E, I, L), offload_group="moe_experts",
            lora_targets=[LoRATarget(name="expert_up", size=I, grouped=True)],
        )
        experts_down = tracer.register_param(
            "experts_down", (E, L, I), offload_group="moe_experts",
            lora_targets=[LoRATarget(name="expert_down", size=L, grouped=True)],
        )
        latent_norm = tracer.register_param("latent_norm_weight", (L,), **frozen)
        latent_up = tracer.register_param("latent_up_weight", (D, L), lora_targets=[LoRATarget(name="down", size=D)])

        # -- activation slots ------------------------------------------------
        rows, pairs = "B * T", f"B * T * {K}"
        recompute = dict(save=True, share_policy="when_recomputed")
        tracer.register_activation("router_logits", (rows, E), dtype="fp32", **recompute)
        tracer.register_activation("router_probs", (rows, E), dtype="fp32", **recompute)
        tracer.register_activation("routing_weights", (rows, K), dtype="fp32", **recompute)
        tracer.register_activation("routing_indices", (rows, K), dtype="int32", **recompute)
        tracer.register_activation("latent_in", (rows, L), **recompute)
        tracer.register_activation("permuted_input", (pairs, L), **recompute)
        tracer.register_activation("scatter_indices", (pairs,), dtype="int32", **recompute)
        if self.ep_size > 1:
            tracer.register_activation("ep_recv_input", (pairs, L), save=True, when="ep_size > 1")
            tracer.register_activation("ep_recv_scatter", (pairs,), dtype="int32", save=True, when="ep_size > 1")
        tracer.register_activation("expert_up", (pairs, I), **recompute)
        tracer.register_activation("expert_act", (pairs, I), **recompute)
        tracer.register_activation("expert_down", (pairs, L), **recompute)
        if self.ep_size > 1:
            tracer.register_activation("ep_combined", (pairs, L), save=True, when="ep_size > 1")
        tracer.register_activation("latent_out", (rows, L), **recompute)
        tracer.register_activation("latent_normed", (rows, L), **recompute)
        tracer.register_activation("latent_rstd", (rows,), dtype="fp32", save=True, share_policy="per_layer")
        out_slot = tracer.register_activation("out", (rows, D), **recompute)

        # -- routing -----------------------------------------------------------
        logits = g.matmul(sc.ref, router, transpose="NT", out_name=p("router_logits"))
        probs = g.moe_sigmoid(logits, out_name=p("router_probs"))
        weights, indices = g.moe_topk(
            probs,
            top_k=K,
            normalize=True,
            scaling_factor=self.routed_scaling_factor,
            correction_bias=bias,
            weights_name=p("routing_weights"),
            indices_name=p("routing_indices"),
        )

        # -- latent experts ----------------------------------------------------
        z = g.matmul(sc.ref, latent_down, transpose="NT", out_name=p("latent_in"))
        permuted, scatter = g.moe_permute(
            z, indices, top_k=K, out_name=p("permuted_input"), scatter_name=p("scatter_indices")
        )
        gemm_input, gemm_scatter = permuted, scatter
        if self.ep_size > 1:
            gemm_input, gemm_scatter = g.ep_dispatch(
                permuted,
                indices,
                scatter,
                num_experts=E,
                ep_size=self.ep_size,
                top_k=K,
                out_name=p("ep_recv_input"),
                recv_scatter_name=p("ep_recv_scatter"),
            )
        h = g.moe_grouped_gemm(gemm_input, experts_up, gemm_scatter, out_name=p("expert_up"))
        act = g.nemochonk_clamped_relu2(h, clamp=self.clamp, out_name=p("expert_act"))
        y = g.moe_grouped_gemm_down(act, experts_down, gemm_scatter, out_name=p("expert_down"))
        if self.ep_size > 1:
            y = g.ep_combine(y, num_experts=E, ep_size=self.ep_size, top_k=K, out_name=p("ep_combined"))
        lat = g.moe_unpermute(y, weights, scatter, top_k=K, out_name=p("latent_out"))

        # -- latent norm + up projection -----------------------------------------
        latn, _ = g.rmsnorm(lat, latent_norm, eps=self.eps, y_name=p("latent_normed"), rstd_name=p("latent_rstd"))
        out = g.matmul(latn, latent_up, transpose="NT", out_name=out_slot)
        return Proxy(out_slot, out)
