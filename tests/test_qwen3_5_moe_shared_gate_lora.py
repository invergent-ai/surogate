"""Shared-expert gate_proj LoRA and the routed-expert rank (`expert_rank`), on a tiny random Qwen3.5-MoE.

Two gaps:
  * The shared expert declares a gate_proj LoRA target, but the trainer allocated adapters for its up_proj and
    down_proj only: with gate_proj targeted, the shared expert's gate was silently left untrained and the export had
    no `mlp.shared_experts.gate_proj` pair (a serving engine that adapts the shared gate then got nothing).
  * One rank served every target. `expert_rank` gives the routed experts their own rank (PEFT `rank_pattern` in the
    export) under one alpha, so each target's scale is alpha over its own rank.

GPU, no checkpoint needed (a 4-layer, 8-expert random fixture: 3 GatedDeltaNet layers + 1 full-attention layer):
  1. a fresh adapter has a shared-expert gate pair on every layer (A ~ N(0, 1/(3 C)), B = 0), and one step gives its
     lora_B a gradient;
  2. a shared-gate-only adapter moves the log-probs exactly as merging it into the shared expert's gate_proj does;
  3. with expert_rank, the routed experts' adapters have that rank, every other target keeps `rank`, the export
     records the rank_pattern, and an all-targets adapter matches the checkpoint merged with alpha over each module's
     own rank;
  4. an adapter exported before the shared gate existed (no shared gate pair) still imports, with the same function.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

RANK, ALPHA, EXPERT_RANK = 8, 16, 4
SEQ = 256
TEXT = dict(hidden_size=128, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=128,
            vocab_size=512, max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False,
            linear_num_key_heads=2, linear_key_head_dim=32, linear_num_value_heads=4, linear_value_head_dim=64,
            linear_conv_kernel_dim=4, eos_token_id=1, attention_bias=False,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
            rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=.5,
                                 mrope_section=[11, 11, 10], mrope_interleaved=True))
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z",
           "in_proj_a", "in_proj_b", "out_proj"]
SHARED_GATE = re.compile(r"\.mlp\.shared_experts\.gate_proj\.lora_")
ROUTED = re.compile(r"\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.lora_")

torch = None


def _gpu_setup():
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    try:
        import surogate._surogate  # noqa: F401
    except ImportError:
        pytest.skip("surogate._surogate C++ extension not built")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory):
    """Random qwen3_5_moe_text checkpoint (bf16 on disk, fused experts as the real checkpoint stores them)."""
    _gpu_setup()
    import transformers
    from safetensors.torch import save_file

    out = tmp_path_factory.mktemp("qwen35moe_shared_gate")
    cfg = dict(TEXT, architectures=["Qwen3_5MoeForCausalLM"])
    torch.manual_seed(409)
    model = transformers.Qwen3_5MoeForCausalLM(transformers.AutoConfig.for_model("qwen3_5_moe_text", **cfg)).float()
    hv = TEXT["linear_num_value_heads"]
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.log(torch.linspace(0.02, 1.0, hv)))
            elif name.endswith("dt_bias"):
                p.copy_(torch.linspace(-4.0, 0.0, hv))
            elif p.dim() == 1:
                p.copy_(0.1 * torch.randn_like(p))
            elif name.endswith("mlp.gate.weight"):
                p.copy_(0.1 * torch.randn_like(p))
    save_file({k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()},
              str(out / "model.safetensors"), metadata={"format": "pt"})
    model.config.save_pretrained(out)
    written = json.loads((out / "config.json").read_text())
    written["architectures"] = cfg["architectures"]
    (out / "config.json").write_text(json.dumps(written, indent=1))
    return out


@pytest.fixture(scope="module", autouse=True)
def _rope_table_size():
    with pytest.MonkeyPatch.context() as env:
        env.setenv("SUROGATE_ROPE_MAX_SEQ", str(SEQ))
        yield


def _trainer(model_dir, lora=True, expert_rank=0, graphs=False):
    from surogate import _surogate as sg
    from surogate.dsl.ir_builder import build_dsl_ir_for_model
    from surogate.kernels.jit_compile import compile_jit_kernels
    from surogate.utils.hf import get_model_weights_path

    opts = sg.RuntimeOptions(recipe="bf16", use_cuda_graphs=graphs, offload_master=False, offload_grads=False,
                             offload_optimizer=False, offload_residual=False, shard_gradients=True)
    opts.recompute = "true"
    opts.router_aux_loss_coef = 0.0
    opts.router_z_loss_coef = 0.0
    opts.dsl_ir_json = build_dsl_ir_for_model(str(model_dir))
    manifests = compile_jit_kernels(opts.dsl_ir_json)
    if manifests:
        opts.jit_kernel_manifests = manifests
    lora_config = (sg.LoRAAdapterConfig(rank=RANK, alpha=ALPHA, dropout=0, dtype="bf16", target_modules=TARGETS,
                                        expert_rank=expert_rank) if lora else None)
    tr = sg.SurogateTrainer(ngpu=1, config=sg.PretrainedConfig.from_pretrained(str(model_dir), "bf16"),
                            options=opts, batch_size=1, seq_len=SEQ, grad_accum=1, memcpy_all_gather=True,
                            memcpy_send_recv=True, lora_config=lora_config, qlora_config=None)
    tr.import_weights(get_model_weights_path(str(model_dir)))
    return tr


def _tokens(seed=11):
    rng = np.random.default_rng(seed)
    x = rng.integers(3, 500, size=(1, SEQ), dtype=np.int32)
    y = np.concatenate([x[:, 1:], np.full((1, 1), -100, np.int32)], axis=1).astype(np.int32)
    return x, y


def _export(tr, model_dir, path):
    from safetensors.torch import load_file

    tr.export_adapter(str(path), str(model_dir))
    return load_file(str(path / "adapter_model.safetensors")), json.loads((path / "adapter_config.json").read_text())


def _scale(name, expert_rank):
    return ALPHA / (expert_rank if (expert_rank and ROUTED.search(name)) else RANK)


def _merged_checkpoint(model_dir, adapter, dst, expert_rank=0):
    """The checkpoint with every adapter pair merged (W + s B @ A; the fused experts' gate rows first, then up)."""
    from safetensors.torch import load_file, save_file

    dst.mkdir()
    (dst / "config.json").write_bytes((model_dir / "config.json").read_bytes())
    w = {k: v.float() for k, v in load_file(str(model_dir / "model.safetensors")).items()}
    d_moe = TEXT["moe_intermediate_size"]
    for k in adapter:
        if ".lora_A." not in k:
            continue
        module = k[: k.index(".lora_A.")]
        delta = _scale(k, expert_rank) * (adapter[module + ".lora_B.weight"].float() @ adapter[k].float())
        hf = module[len("base_model.model."):].replace(".shared_experts.", ".shared_expert.")
        m = re.match(r"(.*\.mlp\.experts)\.(\d+)\.(\w+)$", hf)
        if m:
            e = int(m[2])
            if m[3] == "down_proj":
                w[m[1] + ".down_proj"][e] += delta
            else:
                rows = slice(0, d_moe) if m[3] == "gate_proj" else slice(d_moe, 2 * d_moe)
                w[m[1] + ".gate_up_proj"][e][rows] += delta
        else:
            w[hf + ".weight"] += delta
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in w.items()}, str(dst / "model.safetensors"),
              metadata={"format": "pt"})
    return dst


def _compare_with_merged(model_dir, tmp_path, adapter, expert_rank, label):
    from safetensors.torch import save_file

    x, y = _tokens()
    valid = y[0] != -100
    tr = _trainer(model_dir, expert_rank=expert_rank)
    save_file(adapter, str(tmp_path / f"{label}.safetensors"))
    tr.import_adapter(str(tmp_path / f"{label}.safetensors"))
    lp_lora = tr.compute_logprobs(x, y, use_lora=True)[0][valid].astype(np.float64)
    lp_base = tr.compute_logprobs(x, y, use_lora=False)[0][valid].astype(np.float64)
    del tr
    torch.cuda.empty_cache()
    plain = _trainer(_merged_checkpoint(model_dir, adapter, tmp_path / f"{label}_merged", expert_rank), lora=False)
    lp_merged = plain.compute_logprobs(x, y)[0][valid].astype(np.float64)
    del plain
    torch.cuda.empty_cache()
    effect = np.abs(lp_merged - lp_base).mean()
    diff = np.abs(lp_lora - lp_merged)
    print(json.dumps({label: {"effect": float(effect), "lora_vs_merged_mean": float(diff.mean()),
                              "lora_vs_merged_max": float(diff.max())}}))
    assert effect > 0.01, effect
    assert diff.mean() <= 0.1 * effect, (float(diff.mean()), float(effect))
    assert diff.max() <= 0.1, float(diff.max())


@pytest.mark.gpu
def test_shared_gate_lora_is_allocated_and_trainable(fixture_dir, tmp_path):
    x, y = _tokens()
    tr = _trainer(fixture_dir)
    init, cfg = _export(tr, fixture_dir, tmp_path / "init")
    keys = sorted(k for k in init if SHARED_GATE.search(k))
    assert len(keys) == 2 * TEXT["num_hidden_layers"], keys
    std = 1.0 / np.sqrt(3.0 * TEXT["hidden_size"])
    for k in keys:
        t = init[k].float()
        if ".lora_A." in k:
            assert tuple(t.shape) == (RANK, TEXT["hidden_size"]), (k, tuple(t.shape))
            assert 0.7 * std < float(t.std()) < 1.3 * std, (k, float(t.std()), std)
        else:
            assert tuple(t.shape) == (TEXT["shared_expert_intermediate_size"], RANK), (k, tuple(t.shape))
            assert float(t.abs().max()) == 0.0, k
    assert "rank_pattern" not in cfg, cfg
    tr.step(x, y)
    grads = {k: torch.from_dlpack(v).float().cpu() for k, v in tr.get_lora_gradients(0).items()}
    gate_b = [k for k in grads if re.search(r"\.mlp\.shared_experts\.gate_proj", k) and "lora_B" in k]
    assert len(gate_b) == TEXT["num_hidden_layers"], sorted(grads)[:8]
    for k in gate_b:
        assert float(grads[k].norm()) > 0.0, f"{k}: no gradient (shared gate LoRA cannot train)"
    del tr
    torch.cuda.empty_cache()


@pytest.mark.gpu
def test_shared_gate_lora_forward_matches_merged(fixture_dir, tmp_path):
    tr = _trainer(fixture_dir)
    init, _ = _export(tr, fixture_dir, tmp_path / "init")
    del tr
    torch.cuda.empty_cache()
    g = torch.Generator().manual_seed(20261209)
    adapter = {}
    for k, v in init.items():
        if SHARED_GATE.search(k):
            adapter[k] = (torch.randn(v.shape, generator=g) * 0.1).to(v.dtype)
        else:
            adapter[k] = v if ".lora_A." in k else torch.zeros_like(v)
    _compare_with_merged(fixture_dir, tmp_path, adapter, 0, "shared_gate")


@pytest.mark.gpu
def test_expert_rank_shapes_export_and_scale(fixture_dir, tmp_path):
    tr = _trainer(fixture_dir, expert_rank=EXPERT_RANK)
    init, cfg = _export(tr, fixture_dir, tmp_path / "init")
    del tr
    torch.cuda.empty_cache()
    assert cfg["r"] == RANK and cfg["lora_alpha"] == ALPHA, cfg
    assert list(cfg["rank_pattern"].values()) == [EXPERT_RANK], cfg
    pattern = next(iter(cfg["rank_pattern"]))
    n_routed = 0
    for k, v in init.items():
        r = v.shape[0] if ".lora_A." in k else v.shape[1]
        module = k[: k.index(".lora_")][len("base_model.model."):]
        peft_match = re.fullmatch(rf"(.*\.)?({pattern})", module) is not None
        if ROUTED.search(k):
            n_routed += 1
            assert r == EXPERT_RANK and peft_match, (k, tuple(v.shape))
        else:
            assert r == RANK and not peft_match, (k, tuple(v.shape))
    assert n_routed == 2 * 3 * TEXT["num_experts"] * TEXT["num_hidden_layers"], n_routed
    g = torch.Generator().manual_seed(20261210)
    adapter = {k: (torch.randn(v.shape, generator=g) * (0.05 if ".lora_A." in k else 0.03)).to(v.dtype)
               for k, v in sorted(init.items())}
    _compare_with_merged(fixture_dir, tmp_path, adapter, EXPERT_RANK, "expert_rank")


@pytest.mark.gpu
def test_adapter_without_shared_gate_imports_unchanged(fixture_dir, tmp_path):
    """An adapter exported before the shared gate pair existed imports with that adapter reset (fresh A, B = 0), even
    over a trainer whose shared gate was nonzero: its function is the adapter's own, with no shared-gate delta."""
    from safetensors.torch import save_file

    x, y = _tokens()
    valid = y[0] != -100
    tr = _trainer(fixture_dir)
    init, _ = _export(tr, fixture_dir, tmp_path / "init")
    g = torch.Generator().manual_seed(20261211)
    full = {k: (torch.randn(v.shape, generator=g) * (0.05 if ".lora_A." in k else 0.02)).to(v.dtype)
            for k, v in sorted(init.items())}
    zero_gate = {k: (torch.zeros_like(v) if SHARED_GATE.search(k) and ".lora_B." in k else v) for k, v in full.items()}
    old = {k: v for k, v in full.items() if not SHARED_GATE.search(k)}
    assert len(old) == len(full) - 2 * TEXT["num_hidden_layers"]
    for name, tensors in (("full", full), ("zero_gate", zero_gate), ("old", old)):
        save_file(tensors, str(tmp_path / f"{name}.safetensors"))
    tr.import_adapter(str(tmp_path / "zero_gate.safetensors"))
    lp_ref = tr.compute_logprobs(x, y, use_lora=True)[0][valid]
    tr.import_adapter(str(tmp_path / "full.safetensors"))
    lp_full = tr.compute_logprobs(x, y, use_lora=True)[0][valid]
    tr.import_adapter(str(tmp_path / "old.safetensors"))
    lp_old = tr.compute_logprobs(x, y, use_lora=True)[0][valid]
    back, _ = _export(tr, fixture_dir, tmp_path / "back")
    del tr
    torch.cuda.empty_cache()
    assert not np.array_equal(lp_full, lp_ref), "the nonzero shared gate must change the log-probs"
    assert np.array_equal(lp_old, lp_ref), float(np.abs(lp_old - lp_ref).max())
    for k in back:
        if SHARED_GATE.search(k) and ".lora_B." in k:
            assert float(back[k].abs().max()) == 0.0, k
        elif SHARED_GATE.search(k):
            assert not torch.equal(back[k], full[k]), f"{k}: the shared gate's A was not reset"
        else:
            assert torch.equal(back[k], old[k]), k


@pytest.mark.gpu
@pytest.mark.parametrize("missing", [".lora_A.", ".lora_B."])
def test_half_a_shared_gate_pair_is_refused(fixture_dir, tmp_path, missing):
    from safetensors.torch import save_file

    tr = _trainer(fixture_dir)
    init, _ = _export(tr, fixture_dir, tmp_path / "init")
    half = {k: v for k, v in init.items() if not (SHARED_GATE.search(k) and missing in k)}
    save_file(half, str(tmp_path / "half.safetensors"))
    with pytest.raises(Exception, match="lacks"):
        tr.import_adapter(str(tmp_path / "half.safetensors"))
    del tr
    torch.cuda.empty_cache()


@pytest.mark.gpu
def test_checkpoint_without_shared_gate_resumes(fixture_dir, tmp_path, capfd):
    """A checkpoint from before the shared gate adapter: its adapter has no shared gate pair and its optimizer state
    covers fewer parameters. It resumes: the adapter loads (fresh shared gate), the optimizer state is skipped, and the
    optimizer restarts as a fresh one: the first update after the resume equals a fresh trainer's first update from the
    same adapter (zero moments AND bias correction from step 1, though the caller's step count goes on). A trainer
    that already holds optimizer state refuses such a checkpoint."""
    from safetensors.torch import load_file, save_file
    from surogate import _surogate as sg

    x, y = _tokens()
    opt = sg.OptimizerConfig(optimizer="adamw_8bit", learning_rate=1e-4)
    tr = _trainer(fixture_dir)
    tr.step(x, y)
    tr.update_with_config(opt, 0)
    ckpt = tmp_path / "ckpt"
    tr.save_checkpoint(str(ckpt), 1)
    del tr
    torch.cuda.empty_cache()
    step_dir = next(p for p in ckpt.rglob("adapter_model.safetensors")).parent
    adapter = load_file(str(step_dir / "adapter_model.safetensors"))
    gate = {k: v for k, v in adapter.items() if SHARED_GATE.search(k)}
    assert len(gate) == 2 * TEXT["num_hidden_layers"]
    save_file({k: v for k, v in adapter.items() if k not in gate}, str(step_dir / "adapter_model.safetensors"))
    meta_path = step_dir / "lora_optimizer.json"
    meta = json.loads(meta_path.read_text())
    meta["total_params"] -= sum(v.numel() for v in gate.values())
    meta["num_tensors"] -= len(gate)
    meta_path.write_text(json.dumps(meta))
    capfd.readouterr()
    tr = _trainer(fixture_dir)
    tr.load_checkpoint(str(ckpt), 1)
    err = capfd.readouterr().err
    assert "predates the shared-expert gate_proj adapter" in err, err[-2000:]
    back, _ = _export(tr, fixture_dir, tmp_path / "back")
    tr.step(x, y)
    tr.update_with_config(opt, 1)
    resumed, _ = _export(tr, fixture_dir, tmp_path / "resumed")
    # The same checkpoint into a trainer that already took a step: its moments would leak into the restart.
    tr.step(x, y)
    with pytest.raises(Exception, match="fresh trainer"):
        tr.load_checkpoint(str(ckpt), 1)
    del tr
    torch.cuda.empty_cache()
    for k, v in back.items():
        if SHARED_GATE.search(k) and ".lora_B." in k:
            assert float(v.abs().max()) == 0.0, k
        elif not SHARED_GATE.search(k):
            assert torch.equal(v, adapter[k]), k
    # Reference: a fresh trainer from the resumed adapter (the filled shared gate included), its first update.
    tr = _trainer(fixture_dir)
    tr.import_adapter(str(tmp_path / "back" / "adapter_model.safetensors"))
    tr.step(x, y)
    tr.update_with_config(opt, 0)
    fresh, _ = _export(tr, fixture_dir, tmp_path / "fresh")
    del tr
    torch.cuda.empty_cache()
    d_res = torch.cat([(resumed[k].float() - back[k].float()).flatten() for k in sorted(back)])
    d_new = torch.cat([(fresh[k].float() - back[k].float()).flatten() for k in sorted(back)])
    assert float(d_new.norm()) > 0
    # A step-2 bias correction on zero moments makes the update ~0.74x the step-1 one (norm ratio); the restart must
    # match step 1. Norm ratio and direction, not elementwise: a near-zero gradient may flip sign between the two runs.
    ratio = float(d_res.norm() / d_new.norm())
    cos = float(torch.nn.functional.cosine_similarity(d_res, d_new, dim=0))
    assert 0.97 <= ratio <= 1.03 and cos >= 0.99, (ratio, cos)


@pytest.mark.gpu
@pytest.mark.parametrize("optimizer,path", [("adamw", "update"), ("adamw_8bit", "update"),
                                            ("adamw", "graphed_eager"), ("adamw", "graphed")])
def test_resume_after_restart_continues_the_optimizer_step(fixture_dir, tmp_path, capfd, optimizer, path):
    """The optimizer's step count survives a checkpoint whatever step the caller passes. A checkpoint saved before
    the first update has no optimizer state: the trainer that loads it restarts Adam at step 1 while the caller's
    steps go on (10, 11). Its next checkpoint records the optimizer's step (2), and a fresh trainer resuming it takes
    the same update as the first trainer continuing (step 3), not a step-13 bias correction (~0.76x). Paths: step +
    update_with_config; train_step_graphed without CUDA graphs (its eager branch); train_step_graphed with them (the
    device step buffer, or the eager fallback where the model cannot be captured)."""
    from surogate import _surogate as sg

    x, y = _tokens()
    opt = sg.OptimizerConfig(optimizer=optimizer, learning_rate=1e-4)
    graphs = path == "graphed"

    def train(tr, step):
        if path == "update":
            tr.step(x, y)
            tr.update_with_config(opt, step)
        else:
            tr.train_step_graphed(x, y, opt, step)

    tr = _trainer(fixture_dir, graphs=graphs)
    tr.save_checkpoint(str(tmp_path / "ckpt0"), 0)
    del tr
    torch.cuda.empty_cache()
    capfd.readouterr()
    tr = _trainer(fixture_dir, graphs=graphs)
    tr.load_checkpoint(str(tmp_path / "ckpt0"), 0)
    err = capfd.readouterr().err
    assert "has no optimizer state" in err, err[-2000:]
    for step in (10, 11):
        train(tr, step)
    tr.save_checkpoint(str(tmp_path / "ckpt1"), 12)
    meta = json.loads(next((tmp_path / "ckpt1").rglob("lora_optimizer.json")).read_text())
    assert meta.get("optimizer_step") == 2, meta
    saved, _ = _export(tr, fixture_dir, tmp_path / "saved")
    train(tr, 12)
    cont, _ = _export(tr, fixture_dir, tmp_path / "cont")
    del tr
    torch.cuda.empty_cache()
    tr = _trainer(fixture_dir, graphs=graphs)
    tr.load_checkpoint(str(tmp_path / "ckpt1"), 12)
    train(tr, 12)
    resumed, _ = _export(tr, fixture_dir, tmp_path / "resumed")
    del tr
    torch.cuda.empty_cache()
    d_cont = torch.cat([(cont[k].float() - saved[k].float()).flatten() for k in sorted(saved)])
    d_res = torch.cat([(resumed[k].float() - saved[k].float()).flatten() for k in sorted(saved)])
    assert float(d_cont.norm()) > 0
    ratio = float(d_res.norm() / d_cont.norm())
    cos = float(torch.nn.functional.cosine_similarity(d_res, d_cont, dim=0))
    assert 0.99 <= ratio <= 1.01 and cos >= 0.999, (ratio, cos)


@pytest.mark.gpu
@pytest.mark.parametrize("optimizer", ["adamw", "adamw_8bit"])
def test_reset_lora_optimizer_matches_a_fresh_trainer(fixture_dir, tmp_path, optimizer):
    """reset_lora_optimizer restarts Adam in a live trainer (one process training several adapters in turn). After
    two updates, an adapter import and a reset, the next update (caller step 7) equals a fresh trainer's first update
    (caller step 0 = optimizer step 1) from the same adapter. A checkpoint saved right after the reset records step 0,
    so resuming it also starts at optimizer step 1."""
    from surogate import _surogate as sg

    x, y = _tokens()
    opt = sg.OptimizerConfig(optimizer=optimizer, learning_rate=1e-4)

    def first_update(tr, step):
        tr.step(x, y)
        tr.update_with_config(opt, step)

    tr = _trainer(fixture_dir)
    for step in (0, 1):
        first_update(tr, step)
    start, _ = _export(tr, fixture_dir, tmp_path / "start")
    tr.import_adapter(str(tmp_path / "start" / "adapter_model.safetensors"))
    tr.reset_lora_optimizer()
    tr.save_checkpoint(str(tmp_path / "ck"), 7)
    meta = json.loads(next((tmp_path / "ck").rglob("lora_optimizer.json")).read_text())
    assert meta.get("optimizer_step") == 0, meta
    first_update(tr, 7)
    live, _ = _export(tr, fixture_dir, tmp_path / "live")
    del tr
    torch.cuda.empty_cache()

    tr = _trainer(fixture_dir)
    tr.import_adapter(str(tmp_path / "start" / "adapter_model.safetensors"))
    first_update(tr, 0)
    fresh, _ = _export(tr, fixture_dir, tmp_path / "fresh")
    del tr
    torch.cuda.empty_cache()

    tr = _trainer(fixture_dir)
    tr.load_checkpoint(str(tmp_path / "ck"), 7)
    first_update(tr, 7)
    resumed, _ = _export(tr, fixture_dir, tmp_path / "resumed")
    del tr
    torch.cuda.empty_cache()

    def delta(d):
        return torch.cat([(d[k].float() - start[k].float()).flatten() for k in sorted(start)])

    d_fresh = delta(fresh)
    assert float(d_fresh.norm()) > 0
    for label, d in (("live", delta(live)), ("resumed", delta(resumed))):
        ratio = float(d.norm() / d_fresh.norm())
        cos = float(torch.nn.functional.cosine_similarity(d, d_fresh, dim=0))
        assert 0.99 <= ratio <= 1.01 and cos >= 0.999, (label, ratio, cos)
