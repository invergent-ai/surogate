"""NemoChonk-Nano end to end on a GPU: the trainer's forward and LoRA gradients against a PyTorch reference.

A small random model in the release's own layout (``M-*EMEM``: GDP + dense FFN, MQA + MoE, GDP + MoE, GDP; hidden 256,
GDP heads of the release's size (k 128, v 64, 3 Householder steps), MQA 2 x 256, 32 NVFP4 experts routed top 10 in a
latent of 64) goes through the training view and the trainer (one GPU, no pipeline), with a random adapter on every
LoRA target group. The reference below is written from the model's definition (the module docstrings in
surogate/dsl/modules/nemochonk.py and the serving engine's arithmetic: BF16 storage, FP32 math, BF16 rounding at the
same points); its GDP is the plain per-token recurrence, not the chunked kernel.

Checks: per-token log-probs agree (mean |difference| < 0.03 nats, with and without the adapter); every adapter
tensor's gradient points the same way as autograd's through the reference (cosine > 0.98 per tensor for the dense
groups, > 0.98 over each layer's stack of expert adapters) with one common norm ratio (the trainer's gradient is of
the summed token loss). A row longer than the DSA budget (2,048 positions) is checked the same way: the reference's MQA
then attends, past 2,048 positions, only to the positions its DSA indexer selects (the serving engine's arithmetic:
LayerNorm'd queries, e4m3 keys and queries under power-of-two scales, the top 2,048 scores, ties to the lower
position), and its log-probs differ from those of dense attention there. Skipped without CUDA or without the extension.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
F32, BF = torch.float32, torch.bfloat16

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

PARAMS = {
    "dim": 256, "vocab_size": 512, "n_heads": 2, "n_kv_heads": 1, "head_dim": 256, "hidden_dim": 512,
    "norm_eps": 1e-05, "max_position_embeddings": 4096, "tied_embeddings": False, "nope": "nope",
    "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": True,
    "hybrid_layer_pattern": "M-*EMEM",
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4,
            "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
    "moe": {"num_experts": 32, "num_experts_per_tok": 10, "num_expert_groups": 1, "routed_scale": 3.16,
            "expert_hidden_dim": 128, "num_shared_experts": 1, "expert_latent_dim": 64, "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True,
            "router_bias_space": "score"},
    "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-06},
    "residual": {"residual_discount": None,
                 "wide_residual": {"num_residuals": 3, "wide_embedding": False, "retention": {"max_forget": 0.1}}},
    "quantization": {"routed_experts_qformat": "nvfp4"},
}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "in_proj_a",
           "in_proj_b", "out_proj"]
RANK, ALPHA = 16, 32


def _view_module():
    spec = importlib.util.spec_from_file_location("nemochonk_training_view", REPO / "scripts/nemochonk_training_view.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _random_tensor(name: str, dtype: str, shape: tuple[int, ...], g: torch.Generator) -> torch.Tensor:
    if dtype == "U8":  # NVFP4 codes, two per byte
        return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)
    if dtype == "F8_E4M3":
        return (torch.rand(shape, generator=g) * 1.75 + 0.25).to(torch.float8_e4m3fn)
    if dtype == "F32" and name.endswith("weight_scale_2"):
        return (torch.rand(shape, generator=g) * 1.5 + 0.5) * 0.02
    if dtype == "F32":
        return torch.randn(shape, generator=g) * 0.05
    if "logit" in name:
        return torch.randn(shape, generator=g).to(BF)
    if name.endswith("norm.weight") or name.endswith("_norm.weight") or "o_norm" in name:
        return (1 + torch.randn(shape, generator=g) * 0.1).to(BF)
    if "conv1d" in name:
        return (torch.randn(shape, generator=g) * 0.3).to(BF)
    if "A_log" in name or "dt_bias" in name:
        return (torch.randn(shape, generator=g) * 0.5).to(BF)
    if name == "tok_embeddings.weight":
        return torch.randn(shape, generator=g).to(BF)
    if name.endswith("gate.weight"):  # the router: soft scores, no near-saturated ties
        return (torch.randn(shape, generator=g) * 0.05).to(BF)
    return (torch.randn(shape, generator=g) * 0.05).to(BF)


def _build_mini(root: Path, scales: dict[str, float] | None = None) -> dict:
    try:
        from safetensors.torch import save_file
        from tokenizers import Tokenizer, models
    except ImportError:
        pytest.skip("safetensors / tokenizers not installed")
    view = _view_module()
    release = root / "release"
    release.mkdir()
    (release / "params.json").write_text(json.dumps(PARAMS))
    g = torch.Generator().manual_seed(7)
    tensors = {n: _random_tensor(n, d, s, g) for n, (d, s) in sorted(view.expected_tensors(PARAMS).items())}
    for name, factor in (scales or {}).items():
        tensors[name] = (tensors[name].to(F32) * factor).to(tensors[name].dtype)
    shard = "consolidated-00001-of-00001.safetensors"
    save_file(tensors, str(release / shard))
    (release / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {n: shard for n in tensors}}))
    out = root / "view"
    view.build_view(release, out, None, tokenizer=False, log=lambda *_: None)
    vocab = {f"t{i}": i for i in range(PARAMS["vocab_size"])}
    Tokenizer(models.WordLevel(vocab=vocab, unk_token="t0")).save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "t1", "eos_token": "t2", "unk_token": "t0",
        "pad_token": "t0"}))
    return {"root": root, "release": release, "view": out, "tensors": tensors}


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    return _build_mini(tmp_path_factory.mktemp("nemochonk"))


@pytest.fixture(scope="module")
def mini_sharp(tmp_path_factory):
    """The same model with the MQA's queries and keys 4x larger: peaked attention, so the positions the DSA indexer
    leaves out change the attention output and the log-probs."""
    a = "layers.2.attention."
    return _build_mini(tmp_path_factory.mktemp("nemochonk_sharp"), {a + "wq.weight": 4.0, a + "wk.weight": 4.0})


# ---- the reference --------------------------------------------------------------------------------------------------

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=F32)


def bfr(x):
    return x.to(BF).to(F32)


TOPK = PARAMS["dsa"]["topk"]


def ue8m0(amax):
    """amax / 448 (FP32) rounded up to a power of two (the indexer's scales)."""
    bits = (amax.float() / 448.0).contiguous().view(torch.int32)
    return ((bits + 0x007FFFFF) & 0x7F800000).view(torch.float32)


def e4m3_scaled(x):
    """x [..., d] -> (e4m3 values of x / scale, scale [...]) with one power-of-two scale per row."""
    scale = ue8m0(x.abs().amax(-1))
    inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    return (x * inv[..., None]).to(torch.float8_e4m3fn).to(F32), scale


class Reference:
    def __init__(self, tensors, adapter=None, scale=ALPHA / RANK, dev="cuda", dsa=True):
        self.t = {k: v.to(dev) for k, v in tensors.items()}
        self.dsa = dsa
        self.ad = adapter or {}
        self.scale, self.dev = scale, dev
        p = PARAMS
        self.D, self.eps = p["dim"], p["norm_eps"]
        self.mf = p["residual"]["wide_residual"]["retention"]["max_forget"]
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        gdp, moe = p["gdp"], p["moe"]
        self.H, self.DK, self.DV, self.NH = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"], gdp["num_householder"]
        self.E, self.K, self.RS = moe["num_experts"], moe["num_experts_per_tok"], float(moe["routed_scale"])
        self.blocks = []
        for i, c in enumerate(p["hybrid_layer_pattern"]):
            if c in "M*":
                self.blocks.append([i, "gdp" if c == "M" else "mqa", None, None])
            elif c == "-":
                self.blocks[-1][2:] = ["dense", i]
            elif c == "E":
                self.blocks[-1][2:] = ["moe", self.blocks[-1][0]]

    def T(self, name):
        return self.t[name]

    def lora(self, x, name):
        if name not in self.ad:
            return 0
        a, b = self.ad[name]
        return (x @ a.t()) @ b.t() * self.scale

    def lin(self, x, w, name=None):
        return bfr(x @ w.to(F32).t() + (self.lora(x, name) if name else 0))

    def read(self, x, logit):
        f = torch.sigmoid(bfr(logit.to(F32)))
        D = self.D
        acc = x[:, 0:D] * f[0]
        for s in range(1, 3):
            acc = acc + x[:, s * D:(s + 1) * D] * f[s]
        return bfr(acc)

    def rms(self, x, w):
        return bfr(x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * w.to(F32))

    def write(self, x, u, wl, rl):
        wr = 2 * torch.sigmoid(bfr(wl.to(F32)))
        ret = 1 - self.mf * torch.sigmoid(-bfr(rl.to(F32)))
        D = self.D
        return torch.cat([bfr(x[:, s * D:(s + 1) * D] * ret[s] + u * wr[s]) for s in range(3)], 1)

    def crelu2(self, x):
        y = torch.clamp(bfr(self.clamp * torch.tanh(x / self.clamp)), min=0)
        return bfr(y * y)

    def gdp(self, xa, a):
        H, DK, DV, NH = self.H, self.DK, self.DV, self.NH
        qkv = self.lin(xa, torch.cat([self.T(a + w + ".weight") for w in ("wq", "wk", "wv")], 0), a + "wqkv")
        conv_w = torch.cat([self.T(a + f"{c}_conv1d.weight") for c in "qkv"], 0).to(F32)
        n = qkv.shape[0]
        pad = torch.cat([torch.zeros(3, qkv.shape[1], device=self.dev), qkv], 0)
        conv = sum(pad[j:j + n] * conv_w[:, j] for j in range(4))
        conv = bfr(conv * torch.sigmoid(conv))
        q = conv[:, :H * DK].view(n, H, DK)
        k = conv[:, H * DK:H * DK + H * NH * DK].view(n, H, NH, DK)
        v = conv[:, H * DK + H * NH * DK:].view(n, H, NH, DV)
        gate = self.lin(xa, self.T(a + "wo_gate.weight"), a + "wo_gate").view(n, H, DV)
        dec = self.lin(xa, self.T(a + "w_decay.weight"), a + "w_decay")
        bet = torch.sigmoid(self.lin(xa, self.T(a + "w_beta.weight"), a + "w_beta")).view(n, H, NH)
        a_log, dt = bfr(self.T(a + "decay.A_log").to(F32)), bfr(self.T(a + "decay.dt_bias").to(F32))
        decay = torch.exp(-torch.exp(a_log) * torch.nn.functional.softplus(dec + dt))
        q = q / torch.clamp(q.norm(dim=-1, keepdim=True), min=1e-6) * DK ** -0.5
        k = k / torch.clamp(k.norm(dim=-1, keepdim=True), min=1e-6)
        S = torch.zeros(H, DV, DK, device=self.dev)
        outs = []
        for t in range(n):
            S = S * decay[t].view(H, 1, 1)
            for j in range(NH):
                kj, vj = k[t, :, j], v[t, :, j]
                pred = torch.einsum("hvk,hk->hv", S, kj)
                S = S + torch.einsum("hv,hk->hvk", (vj - pred) * bet[t, :, j:j + 1], kj)
            outs.append(torch.einsum("hvk,hk->hv", S, q[t]))
        o = bfr(torch.stack(outs))
        y = o * (gate * torch.sigmoid(gate))
        y = y * torch.rsqrt((y * y).mean(-1, keepdim=True) + self.eps)
        y = bfr(y.reshape(n, H * DV) * self.T(a + "o_norm.weight").to(F32))
        return self.lin(y, self.T(a + "wo.weight"), a + "wo")

    @torch.no_grad()
    def dsa_hidden(self, xa, a):
        """[n, n] True where a query does NOT attend: later positions, and past TOPK positions the ones its DSA indexer
        leaves out (the frozen indexer: no gradient)."""
        n = xa.shape[0]
        hidden = torch.triu(torch.ones(n, n, dtype=torch.bool, device=self.dev), 1)
        if not self.dsa or n <= TOPK:
            return hidden
        ix, dsa = a + "indexer.", PARAMS["dsa"]
        heads, hd, eps = dsa["n_heads"], dsa["head_dim"], dsa["norm_eps"]

        def layernorm(x, w, b):
            mean = x.mean(-1, keepdim=True)
            var = ((x - mean) ** 2).mean(-1, keepdim=True)
            return bfr((x - mean) * torch.rsqrt(var + eps) * w.to(F32) + b.to(F32))

        x = xa.detach()
        key = layernorm(bfr(x @ self.T(ix + "wk.weight").to(F32).t()), self.T(ix + "k_norm.weight"),
                        self.T(ix + "k_norm.bias"))
        k8, k_scale = e4m3_scaled(key)
        qin = layernorm(x, self.T(ix + "q_input_norm.weight"), self.T(ix + "q_input_norm.bias"))
        q = bfr(qin @ self.T(ix + "wq_b.weight").to(F32).t()).view(n, heads, hd)
        w = bfr(x @ self.T(ix + "weights_proj.weight").to(F32).t())
        q8, q_scale = e4m3_scaled(q)
        wq = (w * q_scale) * (torch.tensor(hd ** -0.5, dtype=F32) * heads ** -0.5)
        v = torch.einsum("thd,sd->ths", q8.double(), k8.double()).float().clamp_min(0) * wq[..., None]
        score = ((v[:, 0] + v[:, 1]) + (v[:, 2] + v[:, 3])) * k_scale[None, :]
        score = score.masked_fill(hidden, float("-inf"))
        order = torch.argsort(-score.double(), dim=1, stable=True)  # equal scores: the lower position first
        keep = torch.zeros_like(hidden)
        keep.scatter_(1, order[:, :TOPK], True)
        rows = torch.arange(n, device=self.dev) >= TOPK  # queries that see more than TOPK positions
        hidden[rows] |= ~keep[rows]
        return hidden

    def mqa(self, xa, a):
        n, hd = xa.shape[0], PARAMS["head_dim"]
        q = self.lin(xa, self.T(a + "wq.weight"), a + "wq").view(n, -1, hd).transpose(0, 1)
        k = self.lin(xa, self.T(a + "wk.weight"), a + "wk").view(n, 1, hd).transpose(0, 1)
        v = self.lin(xa, self.T(a + "wv.weight"), a + "wv").view(n, 1, hd).transpose(0, 1)
        s = (q @ k.transpose(1, 2)) * hd ** -0.5
        s = s.masked_fill(self.dsa_hidden(xa, a), float("-inf"))
        o = bfr(torch.softmax(s, -1) @ v)
        return self.lin(o.transpose(0, 1).reshape(n, -1), self.T(a + "wo.weight"), a + "wo")

    def nvfp4(self, name):
        codes = self.T(name + ".weight")
        lut = E2M1.to(self.dev)
        vals = torch.stack([lut[(codes & 0xF).long()], lut[(codes >> 4).long()]], -1).reshape(codes.shape[0], -1)
        return vals * self.T(name + ".weight_scale").to(F32).repeat_interleave(16, dim=1) * self.T(name + ".weight_scale_2").to(F32)

    def routed(self, sc, f):
        scores = torch.sigmoid(sc @ self.T(f + "gate.weight").to(F32).t())
        _, ids = torch.topk(scores + self.T(f + "router_biases").to(F32), self.K, dim=-1)
        w = torch.gather(scores, 1, ids)
        w = w / w.sum(-1, keepdim=True) * self.RS
        z = self.lin(sc, self.T(f + "routed_expert_down_proj.weight"), f + "routed_expert_down_proj")
        lat = torch.zeros(sc.shape[0], z.shape[1], device=self.dev)
        for e in ids.unique().tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            e1, e2 = f + f"experts.{e}.w1", f + f"experts.{e}.w2"
            h = self.crelu2(bfr(z[rows] @ self.nvfp4(e1).t() + self.lora(z[rows], e1)))
            y = h @ self.nvfp4(e2).t() + self.lora(h, e2)
            lat = lat.index_add(0, rows, w[rows, slot].unsqueeze(1) * y)
        latn = self.rms(bfr(lat), self.T(f + "routed_expert_norm.weight"))
        return self.lin(latn, self.T(f + "routed_expert_up_proj.weight"), f + "routed_expert_up_proj")

    def forward(self, ids):
        e = self.T("tok_embeddings.weight")[torch.tensor(ids, device=self.dev)].to(F32)
        x = torch.cat([e, e, e], 1)
        for m, mixer, ffn, fl in self.blocks:
            p = f"layers.{m}."
            xa = self.rms(self.read(x, self.T(p + "attention_connection.reader.read_logit")), self.T(p + "attention_norm.weight"))
            if ffn == "moe":
                sc = self.rms(self.read(x, self.T(p + "shortcut_moe_reader.read_logit")), self.T(p + "shortcut_moe_pre_norm.weight"))
            u = self.gdp(xa, p + "attention.") if mixer == "gdp" else self.mqa(xa, p + "attention.")
            x = self.write(x, u, self.T(p + "attention_connection.writer.write_logit"),
                           self.T(p + "attention_connection.writer.discount.retention_logit"))
            if ffn is None:
                continue
            q = f"layers.{fl}."
            xf = self.rms(self.read(x, self.T(q + "ffn_connection.reader.read_logit")), self.T(q + "ffn_norm.weight"))
            if ffn == "dense":
                u = self.lin(self.crelu2(self.lin(xf, self.T(q + "ffn.ffn.w1.weight"), q + "ffn.ffn.w1")),
                             self.T(q + "ffn.ffn.w2.weight"), q + "ffn.ffn.w2")
            else:
                sh = self.lin(self.crelu2(self.lin(xf, self.T(q + "shared_experts.w1.weight"), q + "shared_experts.w1")),
                              self.T(q + "shared_experts.w2.weight"), q + "shared_experts.w2")
                u = bfr(self.routed(sc, q) + sh)
            x = self.write(x, u, self.T(q + "ffn_connection.writer.write_logit"),
                           self.T(q + "ffn_connection.writer.discount.retention_logit"))
        h = self.rms(self.read(x, self.T("wide_residual_readout.read_logit")), self.T("norm.weight"))
        return h @ self.T("output.weight").to(F32).t()


# ---- the trainer ----------------------------------------------------------------------------------------------------


def _trainer(view: Path, tmp: Path, seq: int):
    try:
        import yaml

        from surogate import _surogate
        from surogate.core.config.loader import load_config
        from surogate.core.config.sft_config import SFTConfig
        from surogate.dsl.ir_builder import build_dsl_ir_for_model
        from surogate.kernels.jit_compile import compile_jit_kernels
        from surogate.utils.hf import get_model_weights_path
        from surogate.utils.tensor import to_surogate_dtype
    except ImportError as e:
        pytest.skip(f"surogate extension not available: {e}")
    cfg = {"model": str(view), "gpus": 1, "recipe": "bf16", "sequence_len": seq, "per_device_train_batch_size": 1,
           "gradient_accumulation_steps": 1, "lora": True, "lora_rank": RANK, "lora_alpha": ALPHA,
           "lora_dropout": 0.0, "lora_dtype": "fp32", "lora_target_modules": TARGETS, "recompute": False,
           "qlora_recompute": False, "fp8_weight_cache": "off", "qlora_offload_experts": False,
           "router_aux_loss_coef": 0.0, "router_z_loss_coef": 0.0}
    path = tmp / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    config = load_config(SFTConfig, str(path))
    config.__post_init__()
    config.runtime_config.dsl_ir_json = build_dsl_ir_for_model(config.model_dir)
    manifests = compile_jit_kernels(config.runtime_config.dsl_ir_json)
    if manifests:
        config.runtime_config.jit_kernel_manifests = manifests
    trainer = _surogate.SurogateTrainer(
        ngpu=1, config=_surogate.PretrainedConfig.from_pretrained(config.model_dir, to_surogate_dtype(config.torch_dtype)),
        options=config.runtime_config, batch_size=1, seq_len=config.trainer_seq_len, grad_accum=1,
        memcpy_all_gather=True, memcpy_send_recv=True, lora_config=config.lora_config, qlora_config=config.qlora_config)
    trainer.import_weights(get_model_weights_path(config.model_dir))
    return trainer


def _dpp_trainer(view: Path, tmp: Path, seq: int, plan: str, monkeypatch, chunks: int = 1, packing: bool = False):
    """The trainer under dispatch-PP on one GPU: the blocks in stages `plan` (comma-separated block counts), rows of
    `seq` tokens run as `chunks` windows."""
    try:
        import yaml

        from surogate import _surogate
        from surogate.core.config.loader import load_config
        from surogate.core.config.sft_config import SFTConfig
        from surogate.dsl.ir_builder import build_dsl_ir_for_model
        from surogate.kernels.jit_compile import compile_jit_kernels
        from surogate.train.dispatch_pp import layers_per_gpu
        from surogate.utils.hf import get_model_weights_path
        from surogate.utils.tensor import to_surogate_dtype
    except ImportError as e:
        pytest.skip(f"surogate extension not available: {e}")
    sizes = [int(x) for x in plan.split(",")]
    los = [sum(sizes[:i]) for i in range(len(sizes))]
    his = [lo + n - 1 for lo, n in zip(los, sizes)]
    monkeypatch.setenv("SUROGATE_DISPATCH_STAGE_PLAN", plan)
    monkeypatch.setenv("SUROGATE_DISPATCH_STAGE_BLOCKS", str(max(sizes)))
    monkeypatch.setenv("SUROGATE_DISPATCH_LORA_LOCAL", "1")
    monkeypatch.setenv("SUROGATE_DISPATCH_PREFETCH_BLOCKS", str(layers_per_gpu(los, his, 1) + 2))
    cfg = {"model": str(view), "gpus": 1, "parallelism": "dispatch_pp", "offload_master": True, "recipe": "bf16",
           "sequence_len": seq, "sequence_chunks": chunks, "sample_packing": packing,
           "per_device_train_batch_size": 1, "gradient_accumulation_steps": 1, "lora": True, "lora_rank": RANK,
           "lora_alpha": ALPHA, "lora_dropout": 0.0, "lora_dtype": "fp32", "lora_target_modules": TARGETS,
           "recompute": False, "qlora_recompute": False, "fp8_weight_cache": "off", "qlora_offload_experts": False,
           "router_aux_loss_coef": 0.0, "router_z_loss_coef": 0.0}
    path = tmp / f"dpp-{chunks}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    config = load_config(SFTConfig, str(path))
    config.__post_init__()
    config.runtime_config.dsl_ir_json = build_dsl_ir_for_model(config.model_dir)
    manifests = compile_jit_kernels(config.runtime_config.dsl_ir_json)
    if manifests:
        config.runtime_config.jit_kernel_manifests = manifests
    trainer = _surogate.SurogateTrainer(
        ngpu=1, config=_surogate.PretrainedConfig.from_pretrained(config.model_dir, to_surogate_dtype(config.torch_dtype)),
        options=config.runtime_config, batch_size=1, seq_len=config.trainer_seq_len, grad_accum=1,
        memcpy_all_gather=True, memcpy_send_recv=True, lora_config=config.lora_config, qlora_config=config.qlora_config)
    trainer.import_weights(get_model_weights_path(config.model_dir))
    return trainer, los, his


def _packed(docs: list[list[int]], seq: int):
    """One row packing `docs` back to back (each from position 0), padded with a last document of token 0."""
    inp = np.zeros((1, seq), dtype=np.int32)
    tgt = np.full((1, seq), -100, dtype=np.int32)
    pos = np.zeros((1, seq), dtype=np.int32)
    at = 0
    for ids in docs:
        n = len(ids)
        inp[0, at:at + n] = ids
        tgt[0, at:at + n - 1] = ids[1:]
        pos[0, at:at + n] = np.arange(n)
        at += n
    pos[0, at:] = np.arange(seq - at)
    return inp, tgt, pos


def _row(n: int, seq: int, seed: int):
    rng = np.random.default_rng(seed)
    ids = [1] + rng.integers(16, PARAMS["vocab_size"], n - 1).tolist()
    inp = np.zeros((1, seq), dtype=np.int32)
    tgt = np.full((1, seq), -100, dtype=np.int32)
    inp[0, :n] = ids
    tgt[0, : n - 1] = ids[1:]
    return ids, inp, tgt


def _ref_logprobs(ref: Reference, ids):
    logits = ref.forward(ids)
    return torch.log_softmax(logits, -1)[:-1].gather(1, torch.tensor(ids[1:], device="cuda").unsqueeze(1)).squeeze(1)


def test_forward_and_lora_gradients_match_the_reference(mini, tmp_path):
    seq, n = 256, 200
    trainer = _trainer(mini["view"], tmp_path, seq)
    ids, inp, tgt = _row(n, seq, seed=3)

    # 1. base forward
    base = np.asarray(trainer.compute_logprobs(inp, tgt, False, None, None))[0, : n - 1]
    with torch.no_grad():
        want = _ref_logprobs(Reference(mini["tensors"]), ids).cpu().numpy()
    d_base = float(np.mean(np.abs(base - want)))
    assert d_base < 0.03, d_base

    _check_adapter(trainer, mini, tmp_path, ids, inp, tgt, n, base)


def test_a_long_row_follows_the_dsa_selection(mini_sharp, tmp_path):
    """2,600 positions: past 2,048 the MQA attends to the indexer's selection, in the trainer as in the reference;
    the reference with dense attention differs there by much more than the trainer does from the sparse one."""
    mini = mini_sharp
    seq, n = 2688, 2600
    trainer = _trainer(mini["view"], tmp_path, seq)
    ids, inp, tgt = _row(n, seq, seed=11)
    base = np.asarray(trainer.compute_logprobs(inp, tgt, False, None, None))[0, : n - 1]
    with torch.no_grad():
        want = _ref_logprobs(Reference(mini["tensors"]), ids).cpu().numpy()
        dense = _ref_logprobs(Reference(mini["tensors"], dsa=False), ids).cpu().numpy()
    late = slice(TOPK, n - 1)  # targets predicted from positions that see more than 2,048 positions
    d_all = float(np.mean(np.abs(base - want)))
    d_late = float(np.mean(np.abs(base[late] - want[late])))
    selection_effect = float(np.mean(np.abs(dense[late] - want[late])))
    d_dense = float(np.mean(np.abs(base[late] - dense[late])))
    print(f"long row: |trainer - sparse ref| {d_all:.4f} (late {d_late:.4f}); |trainer - dense ref| late "
          f"{d_dense:.4f}; |dense ref - sparse ref| late {selection_effect:.4f}")
    assert d_all < 0.03 and d_late < 0.03, (d_all, d_late)
    assert d_dense > 3 * d_late and selection_effect > 3 * d_late, (d_dense, selection_effect, d_late)

    _check_adapter(trainer, mini, tmp_path, ids, inp, tgt, n, base)


def _check_adapter(trainer, mini, tmp_path, ids, inp, tgt, n, base):
    """A random adapter on every target group, through export -> import: log-probs against the reference, then the
    trainer's LoRA gradients against autograd through it."""
    from safetensors.torch import load_file, save_file

    trainer.export_adapter(str(tmp_path / "zero"))
    zero = load_file(str(tmp_path / "zero" / "adapter_model.safetensors"))
    g = torch.Generator().manual_seed(5)
    rand = {k: torch.randn(v.shape, generator=g) * 0.04 for k, v in sorted(zero.items())}
    save_file(rand, str(tmp_path / "adapter_model.safetensors"))
    trainer.import_adapter(str(tmp_path / "adapter_model.safetensors"))
    adapter = {}
    for k in rand:
        m = k.split(".lora_")[0]
        if m not in adapter:
            adapter[m] = tuple(rand[f"{m}.lora_{x}.weight"].cuda().requires_grad_(True) for x in "AB")
    groups = {m.split(".", 2)[2].split(".")[0] if ".experts." not in m else "experts" for m in adapter}
    assert {"attention", "ffn", "shared_experts", "routed_expert_down_proj", "routed_expert_up_proj",
            "experts"} <= groups, groups

    lora = np.asarray(trainer.compute_logprobs(inp, tgt, True, None, None))[0, : n - 1]
    ref = Reference(mini["tensors"], adapter)
    lp = _ref_logprobs(ref, ids)
    d_lora = float(np.mean(np.abs(lora - lp.detach().cpu().numpy())))
    assert d_lora < 0.03, d_lora
    assert float(np.mean(np.abs(lora - base))) > 5 * d_lora  # the adapter matters

    # gradients: the trainer's (summed token loss) against autograd of the mean loss
    trainer.step(inp, tgt)
    grads = {k: torch.utils.dlpack.from_dlpack(v).float().cpu() for k, v in trainer.get_lora_gradients(0).items()}
    (-lp.mean()).backward()
    ratios, cos_dense, stacks = [], [], {}
    for name, arr in grads.items():
        if ".experts." in name:  # grouped [E, ...] -> per expert
            pre, rest = name.split(".experts.")
            part = "A" if "lora_A" in rest else "B"
            for e in range(arr.shape[0]):
                r = adapter[f"{pre}.experts.{e}.{rest.split('.')[0]}"][0 if part == "A" else 1].grad.cpu()
                stacks.setdefault((pre, rest), ([], []))
                stacks[(pre, rest)][0].append(arr[e].flatten())
                stacks[(pre, rest)][1].append(r.flatten())
            continue
        m = name.split(".lora_")[0]
        r = adapter[m][0 if ".lora_A" in name else 1].grad.cpu().flatten()
        t = arr.flatten()
        cos_dense.append((float(torch.dot(t, r) / (t.norm() * r.norm())), name))
        ratios.append(float(t.norm() / r.norm()))
    assert cos_dense, "no dense adapter gradients"
    worst = min(cos_dense)
    assert worst[0] > 0.98, worst
    for key, (t, r) in stacks.items():
        t, r = torch.cat(t), torch.cat(r)
        cos = float(torch.dot(t, r) / (t.norm() * r.norm()))
        assert cos > 0.98, (key, cos)
        ratios.append(float(t.norm() / r.norm()))
    med = float(np.median(ratios))
    mqa = [c for c in cos_dense if ".attention.w" in c[1] and "wqkv" not in c[1] and not any(
        g in c[1] for g in ("wo_gate", "w_decay", "w_beta"))]
    print(f"adapter: |trainer - ref| {d_lora:.4f}; gradient cosine min {worst[0]:.4f} ({worst[1]}), MQA min "
          f"{min(mqa)[0] if mqa else float('nan'):.4f}; norm ratio / targets {med / (n - 1):.4f}")
    assert abs(med / (n - 1) - 1) < 0.05, med  # the summed loss over n - 1 targets
    assert max(abs(x / med - 1) for x in ratios) < 0.05, ratios


def test_a_chunked_long_row_carries_its_indexer_keys(mini_sharp, tmp_path, monkeypatch):
    """dispatch-PP, a row of 2,900 tokens in windows of 1,024: the first two windows attend densely (their rows see at
    most 2,048 positions) and keep their indexer keys; the third selects over all three windows' keys. Its log-probs,
    loss and gradient norm are those of the whole row, past 2,048 as before it. A train step that restores the chunk
    state from the log-prob pass's snapshot (the keys included) gives the same gradients, bit for bit, as one that
    rebuilds it."""
    from surogate import _surogate

    n, seq = 2900, 3072
    ids, inp, tgt = _row(n, seq, seed=31)
    _, inp2, tgt2 = _row(n, seq, seed=32)  # a different row: no chunk state left by one row passes for the other's
    rows = np.concatenate([inp, inp2]), np.concatenate([tgt, tgt2])
    opt = _surogate.OptimizerConfig(optimizer="adamw", learning_rate=0.0, weight_decay=0.0, grad_clip=0.0)
    results = {}
    for chunks in (1, 3):
        trainer, los, his = _dpp_trainer(mini_sharp["view"], tmp_path, seq, "2,2", monkeypatch, chunks=chunks)
        lp = np.asarray(trainer.dispatch_pp_forward_logprobs_multigpu(inp, tgt, los, his, 1))[0, : n - 1]
        loss = float(trainer.dispatch_pp_train_step_multigpu(*rows, los, his, opt, 0, False, 2))
        norm = float(trainer.dispatch_pp_last_grad_norm())
        kept = None
        if chunks > 1:
            # The same rows again: the log-prob pass keeps its boundaries and snapshots each row's chunk state, the
            # train step reuses them (restore) instead of re-running the earlier windows (sweep).
            trainer.dispatch_pp_forward_logprobs_multigpu(*rows, los, his, 2, keep_boundaries=True)
            kept_loss = float(trainer.dispatch_pp_train_step_multigpu(*rows, los, his, opt, 1, False, 2, None, True))
            kept = (kept_loss, float(trainer.dispatch_pp_last_grad_norm()))
        results[chunks] = (lp, loss, norm, kept)
        del trainer
    (lp1, loss1, norm1, _), (lp3, loss3, norm3, kept) = results[1], results[3]
    late = slice(2048, n - 1)
    d_all = float(np.mean(np.abs(lp3 - lp1)))
    d_late = float(np.mean(np.abs(lp3[late] - lp1[late])))
    with torch.no_grad():
        want = _ref_logprobs(Reference(mini_sharp["tensors"]), ids).cpu().numpy()
        dense = _ref_logprobs(Reference(mini_sharp["tensors"], dsa=False), ids).cpu().numpy()
    d_ref = float(np.mean(np.abs(lp3[late] - want[late])))
    d_dense = float(np.mean(np.abs(lp3[late] - dense[late])))
    print(f"chunked vs whole: |d| {d_all:.4f} (late {d_late:.4f}); chunked vs sparse reference late {d_ref:.4f}, "
          f"vs dense {d_dense:.4f}; loss {loss3:.5f} / {loss1:.5f}, grad norm {norm3:.5f} / {norm1:.5f}; restored "
          f"{kept}")
    assert d_all < 0.03 and d_late < 0.03, (d_all, d_late)
    assert d_dense > 3 * d_ref, (d_dense, d_ref)
    assert abs(loss3 - loss1) < 2e-3 * abs(loss1) and abs(norm3 - norm1) < 1e-2 * norm1
    assert kept == (loss3, norm3), (kept, loss3, norm3)


def test_packed_documents_are_scored_apart(mini, tmp_path):
    """A row packing two documents, its position ids resetting at the second: each document's log-probs are those of
    the document alone -- attention, the gated delta product's recurrence (three steps per token) and the short
    convolutions all restart at the reset."""
    seq = 256
    a, _, _ = _row(120, seq, seed=21)
    b, _, _ = _row(100, seq, seed=22)
    trainer = _trainer(mini["view"], tmp_path, seq)
    inp, tgt, pos = _packed([a, b], seq)
    packed = np.asarray(trainer.compute_logprobs(inp, tgt, False, pos, None))[0]
    alone = []
    for ids in (a, b):
        i, t, p = _packed([ids], seq)
        alone.append(np.asarray(trainer.compute_logprobs(i, t, False, p, None))[0, : len(ids) - 1])
    d_a = float(np.mean(np.abs(packed[: len(a) - 1] - alone[0])))
    d_b = float(np.mean(np.abs(packed[len(a): len(a) + len(b) - 1] - alone[1])))
    print(f"packed vs alone: document a {d_a:.5f}, document b {d_b:.5f}")
    assert d_a < 2e-3 and d_b < 2e-3, (d_a, d_b)


def test_dispatch_pp_keeps_packed_documents_apart(mini, tmp_path, monkeypatch):
    """dispatch-PP with the rows' position ids: a packed row scores and trains as its documents would alone. Without
    them the second document reads the first (the row is one sequence), far from its own log-probs."""
    seq = 256
    a, _, _ = _row(120, seq, seed=21)
    b, _, _ = _row(100, seq, seed=22)
    trainer, los, his = _dpp_trainer(mini["view"], tmp_path, seq, "2,2", monkeypatch, packing=True)
    inp, tgt, pos = _packed([a, b], seq)
    sep_inp, sep_tgt, sep_pos = (np.concatenate(x) for x in zip(_packed([a], seq), _packed([b], seq)))

    def lp(x, y, p, rows):
        return np.asarray(trainer.dispatch_pp_forward_logprobs_multigpu(x, y, los, his, rows, position_ids=p))

    packed = lp(inp, tgt, pos, 1)[0]
    unmasked = lp(inp, tgt, None, 1)[0]
    alone = lp(sep_inp, sep_tgt, sep_pos, 2)
    span_b = slice(len(a), len(a) + len(b) - 1)
    d_a = float(np.mean(np.abs(packed[: len(a) - 1] - alone[0, : len(a) - 1])))
    d_b = float(np.mean(np.abs(packed[span_b] - alone[1, : len(b) - 1])))
    d_unmasked = float(np.mean(np.abs(unmasked[span_b] - alone[1, : len(b) - 1])))
    print(f"dispatch-PP packed vs alone: a {d_a:.5f}, b {d_b:.5f}; without position ids b {d_unmasked:.4f}")
    assert d_a < 2e-3 and d_b < 2e-3, (d_a, d_b)
    assert d_unmasked > 50 * max(d_b, 1e-4), d_unmasked

    # A train step over the packed row: the loss of its documents' tokens (learning rate 0: nothing moves).
    from surogate import _surogate

    opt = _surogate.OptimizerConfig(optimizer="adamw", learning_rate=0.0, weight_decay=0.0, grad_clip=0.0)
    loss_packed = float(trainer.dispatch_pp_train_step_multigpu(inp, tgt, los, his, opt, 0, False, 1, position_ids=pos))
    norm_packed = float(trainer.dispatch_pp_last_grad_norm())
    loss_alone = float(trainer.dispatch_pp_train_step_multigpu(sep_inp, sep_tgt, los, his, opt, 1, False, 2,
                                                               position_ids=sep_pos))
    norm_alone = float(trainer.dispatch_pp_last_grad_norm())
    print(f"train step: loss packed {loss_packed:.5f} alone {loss_alone:.5f}; grad norm {norm_packed:.5f} / "
          f"{norm_alone:.5f}")
    assert abs(loss_packed - loss_alone) < 2e-3 * abs(loss_alone), (loss_packed, loss_alone)
    assert abs(norm_packed - norm_alone) < 1e-2 * norm_alone, (norm_packed, norm_alone)


def test_dispatch_pp_refuses_packed_rows_in_windows(mini, tmp_path, monkeypatch):
    """Under sequence chunks only attention keeps packed documents apart: the gated delta product and the convolutions
    would carry one document's state into the next. A packed row with supervised tokens after a document start is
    refused before any work, and the trainer stays usable for rows of one document."""
    seq = 512
    a, _, _ = _row(120, seq, seed=21)
    b, _, _ = _row(100, seq, seed=22)
    trainer, los, his = _dpp_trainer(mini["view"], tmp_path, seq, "2,2", monkeypatch, chunks=2, packing=True)
    inp, tgt, pos = _packed([a, b], seq)
    with pytest.raises(ValueError, match="packs several documents"):
        trainer.dispatch_pp_forward_logprobs_multigpu(inp, tgt, los, his, 1, position_ids=pos)
    one, one_t, one_p = _packed([a], seq)  # one document and its padding segment: not refused
    lp = np.asarray(trainer.dispatch_pp_forward_logprobs_multigpu(one, one_t, los, his, 1, position_ids=one_p))
    assert np.isfinite(lp[0, : len(a) - 1]).all() and (lp[0, : len(a) - 1] < 0).all()
