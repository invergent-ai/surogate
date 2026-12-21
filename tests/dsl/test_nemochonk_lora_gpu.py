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
the summed token loss). Skipped without CUDA or without the extension.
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


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    try:
        from safetensors.torch import save_file
        from tokenizers import Tokenizer, models
    except ImportError:
        pytest.skip("safetensors / tokenizers not installed")
    root = tmp_path_factory.mktemp("nemochonk")
    view = _view_module()
    release = root / "release"
    release.mkdir()
    (release / "params.json").write_text(json.dumps(PARAMS))
    g = torch.Generator().manual_seed(7)
    tensors = {n: _random_tensor(n, d, s, g) for n, (d, s) in sorted(view.expected_tensors(PARAMS).items())}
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


# ---- the reference --------------------------------------------------------------------------------------------------

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=F32)


def bfr(x):
    return x.to(BF).to(F32)


class Reference:
    def __init__(self, tensors, adapter=None, scale=ALPHA / RANK, dev="cuda"):
        self.t = {k: v.to(dev) for k, v in tensors.items()}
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

    def mqa(self, xa, a):
        n, hd = xa.shape[0], PARAMS["head_dim"]
        q = self.lin(xa, self.T(a + "wq.weight"), a + "wq").view(n, -1, hd).transpose(0, 1)
        k = self.lin(xa, self.T(a + "wk.weight"), a + "wk").view(n, 1, hd).transpose(0, 1)
        v = self.lin(xa, self.T(a + "wv.weight"), a + "wv").view(n, 1, hd).transpose(0, 1)
        s = (q @ k.transpose(1, 2)) * hd ** -0.5
        s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool, device=self.dev), 1), float("-inf"))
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
    from safetensors.torch import load_file, save_file

    seq, n = 256, 200
    trainer = _trainer(mini["view"], tmp_path, seq)
    ids, inp, tgt = _row(n, seq, seed=3)

    # 1. base forward
    base = np.asarray(trainer.compute_logprobs(inp, tgt, False, None, None))[0, : n - 1]
    with torch.no_grad():
        want = _ref_logprobs(Reference(mini["tensors"]), ids).cpu().numpy()
    d_base = float(np.mean(np.abs(base - want)))
    assert d_base < 0.03, d_base

    # 2. a random adapter on every target group, through export -> import
    trainer.export_adapter(str(tmp_path / "zero"))
    zero = load_file(str(tmp_path / "zero" / "adapter_model.safetensors"))
    g = torch.Generator().manual_seed(5)
    rand = {k: torch.randn(v.shape, generator=g) * 0.02 for k, v in sorted(zero.items())}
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
    assert float(np.mean(np.abs(lora - base))) > 10 * d_lora  # the adapter matters

    # 3. gradients: the trainer's (summed token loss) against autograd of the mean loss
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
    assert abs(med / (n - 1) - 1) < 0.05, med  # the summed loss over n - 1 targets
    assert max(abs(x / med - 1) for x in ratios) < 0.05, ratios
