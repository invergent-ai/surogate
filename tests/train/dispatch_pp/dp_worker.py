"""One pipeline of a dispatch-PP cross-pipeline data-parallel check (or the one-pipeline reference).

Run as a script, one process per pipeline (``--size 1`` = the reference over every row). Every process builds the same
miniature Qwen3.5-MoE checkpoint and the same starting adapter (all LoRA groups, nonzero A and B) from fixed seeds, then
trains the same schedule of steps on the same global rows:

* steps 1-3: built-in cross-entropy (token mean over the global batch);
* steps 4-6: a sample mean over the global batch through ``custom_dloss``;
* steps 7-9: several calls per optimizer step (pipeline p splits its rows over p + 1 calls; the reference uses one).

A checkpoint is saved after step 5; after step 9 the run reloads it and replays steps 6-9 (resume check). Under data
parallelism ``dispatch_pp_dp_check_sync`` runs after every step and every load. Then the fault checks:

* F1: a planted fault (one pipeline's adapter moved by one ulp in one element) must be caught by the sync check;
* F2: an apply whose step index differs between the pipelines (after an ``apply_update=False`` call) is refused on
  every pipeline, data parallelism stays up and the open step is dropped; so is an apply in value-head mode (a
  critic step) on one pipeline against one without (an actor step) on the other;
* F4: a digest of the caller's own state (``extra_digest``) that differs between the pipelines is caught;
* close: the collective teardown with both pipelines up; then data parallelism is set up again for each check below;
* F6: the pipelines' calls out of step (one sums host values, the other checks its state) are refused on both and
  data parallelism goes down on both;
* F5: set up again with a 20 s timeout; pipeline 1 stalls for 60 s before its apply. Pipeline 0 must end in a
  clear timeout, pipeline 1 must then fail promptly, and neither may change its adapter;
* F7: pipeline 1 fails after its gradient sums, before the commit (test hook): neither pipeline changes its adapter;
* F3: pipeline 1 fails on its own (a call that continues a step none left open); pipeline 0's apply must then fail
  promptly (well inside its timeout) instead of waiting, and both trainers stay usable without data parallelism.

Results: ``<work>/result.json`` plus the summed gradients and adapters per step (``<work>/step_XX.npz``).

``--shadow DIR`` (one pipeline): for every step, import the adapter pipeline DIR started that step from and compute
the one-pipeline gradient and loss over all rows with a frozen optimizer (``shadow_step_XX.npz``).
``--reorder`` (one pipeline): each step's rows in the calls the two pipelines make, applied as one optimizer step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

STEPS = 9
SCHEDULE = {s: ("ce" if s <= 3 else "sample" if s <= 6 else "accum") for s in range(1, STEPS + 1)}
CKPT_STEP = 5
LR = 2e-3
# Low enough that every step clips: the clip scale then carries the grad norm's last bits into the update, so a norm
# summed in another order on one pipeline would show as pipelines that are not bitwise equal.
GRAD_CLIP = 1e-3
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z",
           "in_proj_a", "in_proj_b", "out_proj"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--plan", default="2,2")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--size", type=int, default=1)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=29517)
    ap.add_argument("--more-ports", default="",
                    help="rendezvous ports of the set-ups after the close (F6, F3, F5, F7), comma separated "
                         "(default --port + 1 .. + 4)")
    ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--shadow", default="", help="a pipeline's work dir: one-pipeline gradients at its states")
    ap.add_argument("--reorder", action="store_true",
                    help="one pipeline, each step's rows in the calls the two pipelines would make")
    ap.add_argument("--expect-link-refusal", action="store_true",
                    help="F5: the late pipeline must fail with the liveness link's refusal to start an exchange "
                         "(the shared-memory transport, where the peer's stale data could complete it)")
    ap.add_argument("--replicated", action="store_true",
                    help="replicated adapters (every GPU holds all of them; GPU 0 applies the update) instead of "
                         "stage-local ones")
    return ap.parse_args()


# F3: pipeline 0's apply must fail this fast after pipeline 1 left (its timeout is DP_TIMEOUT_S).
DP_TIMEOUT_S = 600.0
F3_LIMIT_S = 120.0
# F5: data parallelism set up again with this timeout; pipeline 1 stalls for F5_STALL_S before its apply.
F5_TIMEOUT_S = 20.0
F5_STALL_S = 60.0


def make_model(root: Path, layers: int) -> Path:
    """A miniature Qwen3.5-MoE checkpoint with fixed random BF16 weights (same bytes on every host)."""
    import torch
    from safetensors.torch import save_file as save_torch
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    from examples.sft.glm.create_dummy import dummy_tokenizer

    kinds = ["linear_attention", "full_attention"]
    # The miniature Qwen3.5-MoE of tests/grpo/shared_model_configs.py, untied, without MTP, `layers` deep.
    raw = dict(architectures=["Qwen3_5MoeForCausalLM"], model_type="qwen3_5_moe_text", hidden_size=128,
               intermediate_size=256, num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1,
               head_dim=128, vocab_size=512, max_position_embeddings=4096, rms_norm_eps=1e-6,
               tie_word_embeddings=False, linear_num_key_heads=2, linear_key_head_dim=32, linear_num_value_heads=4,
               linear_value_head_dim=64, linear_conv_kernel_dim=4,
               layer_types=[kinds[i % 2] for i in range(layers)], mtp_num_hidden_layers=0, eos_token_id=1,
               rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=.5,
                                    mrope_section=[11, 11, 10], mrope_interleaved=True),
               num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128, shared_expert_intermediate_size=128)
    model_dir = root / "model"
    if (model_dir / "model.safetensors").exists():
        return model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(raw))
    torch.manual_seed(5)
    config = Qwen3_5MoeTextConfig(**{k: v for k, v in raw.items() if k not in ("architectures", "model_type")})
    model = Qwen3_5MoeForCausalLM(config)
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, std=0.1)
    save_torch({k: v.detach().clone().to(torch.bfloat16) for k, v in model.state_dict().items()},
               str(model_dir / "model.safetensors"), metadata={"format": "pt"})
    dummy_tokenizer().save_pretrained(model_dir)
    return model_dir


def build_trainer(args, model_dir: Path, work: Path):
    sizes = [int(x) for x in args.plan.split(",")]
    os.environ["SUROGATE_DISPATCH_STAGE_PLAN"] = args.plan
    os.environ["SUROGATE_DISPATCH_STAGE_BLOCKS"] = str(max(sizes))
    if args.replicated:
        os.environ.pop("SUROGATE_DISPATCH_LORA_LOCAL", None)
    else:
        os.environ["SUROGATE_DISPATCH_LORA_LOCAL"] = "1"
    os.environ["SUROGATE_DISPATCH_PREFETCH_BLOCKS"] = str(sum(sizes) + 2)
    import yaml

    from surogate import _surogate
    from surogate.core.config.loader import load_config
    from surogate.core.config.sft_config import SFTConfig
    from surogate.dsl.ir_builder import build_dsl_ir_for_model
    from surogate.utils.hf import get_model_weights_path
    from surogate.utils.tensor import to_surogate_dtype

    cfg = {
        "model": str(model_dir), "output_dir": str(work / "out"), "gpus": args.gpus, "parallelism": "dispatch_pp",
        "offload_master": True, "recipe": "bf16", "sequence_len": args.seq, "sequence_chunks": args.chunks,
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 1, "lora": True, "lora_rank": 16,
        "lora_alpha": 32, "lora_dropout": 0.0, "lora_dtype": "fp32", "lora_target_modules": TARGETS,
        "recompute": False, "qlora_recompute": False, "fp8_weight_cache": "off", "train_router": False,
        "router_aux_loss_coef": 0.0, "router_z_loss_coef": 0.0,
    }
    path = work / "train.yaml"
    path.write_text(yaml.safe_dump(cfg))
    config = load_config(SFTConfig, str(path))
    config.__post_init__()
    config.runtime_config.dsl_ir_json = build_dsl_ir_for_model(config.model_dir)
    from surogate.kernels.jit_compile import compile_jit_kernels

    manifests = compile_jit_kernels(config.runtime_config.dsl_ir_json)
    if manifests:
        config.runtime_config.jit_kernel_manifests = manifests
    trainer = _surogate.SurogateTrainer(
        ngpu=args.gpus,
        config=_surogate.PretrainedConfig.from_pretrained(config.model_dir, to_surogate_dtype(config.torch_dtype)),
        options=config.runtime_config, batch_size=1, seq_len=config.trainer_seq_len, grad_accum=1,
        memcpy_all_gather=True, memcpy_send_recv=True, lora_config=config.lora_config,
        qlora_config=config.qlora_config)
    trainer.import_weights(get_model_weights_path(config.model_dir))
    los, his, lo = [], [], 0
    for s in sizes:
        los.append(lo)
        his.append(lo + s - 1)
        lo += s
    return trainer, los, his


def export(trainer, path: Path) -> dict:
    from safetensors.numpy import load_file

    if path.exists():
        shutil.rmtree(path)
    trainer.export_adapter(str(path), "", "")
    return load_file(str(path / "adapter_model.safetensors"))


def theta0(trainer, work: Path, seed: int) -> Path:
    """Every A and B nonzero (B = 0 would leave A without a gradient at step 1); same values on every host."""
    from safetensors.numpy import save_file

    raw = export(trainer, work / "init_raw")
    rng = np.random.default_rng(seed)
    th = {}
    for k in sorted(raw):
        a = raw[k]
        if k.endswith("lora_A.weight"):
            th[k] = (rng.standard_normal(a.shape) / np.sqrt(3.0 * a.shape[1])).astype(np.float32)
        else:
            th[k] = (rng.standard_normal(a.shape) * 0.02).astype(np.float32)
    d = work / "theta0"
    d.mkdir(exist_ok=True)
    save_file(th, str(d / "adapter_model.safetensors"))
    shutil.copy(work / "init_raw" / "adapter_config.json", d / "adapter_config.json")
    shutil.rmtree(work / "init_raw")
    return d / "adapter_model.safetensors"


def global_rows(step: int, args, vocab: int):
    rng = np.random.default_rng(args.seed * 100 + step)
    S = args.seq  # the trainer's sequence length; it runs in args.chunks windows
    lens = rng.integers(S // 3, S + 1, args.rows)
    inp = np.zeros((args.rows, S), np.int32)
    tgt = np.full((args.rows, S), -100, np.int32)
    for i, n in enumerate(lens):
        ids = rng.integers(3, vocab, int(n))
        p = int(rng.integers(4, max(5, int(n) // 3)))
        inp[i, :n] = ids
        tgt[i, p - 1:n - 1] = ids[p:]
    return inp, tgt, [int(n) for n in lens]


def gradients(trainer, gpus: int, replicated: bool = False) -> dict:
    """The step's LoRA gradients: stage-local, each GPU holds its own stages'; replicated, GPU 0 holds them all (the
    other GPUs keep only their partial stage gradients)."""
    import torch

    out = {}
    for g in range(1 if replicated else gpus):
        for name, arr in trainer.get_lora_gradients(g).items():
            t = torch.from_dlpack(arr)
            if t.numel() == 0:
                continue
            v = t.detach().to("cpu", torch.float32).numpy().copy()
            if name in out and np.any(out[name]) and np.any(v):
                raise RuntimeError(f"gradient {name} on more than one GPU")
            if name not in out or np.any(v):
                out[name] = v
    return out


def tree_sha(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def check_devices(gpus: int) -> None:
    """Run only on the GPUs reserved for this process: CUDA_VISIBLE_DEVICES must name exactly `gpus` devices."""
    import torch

    vis = [c for c in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if c.strip()]
    if len(vis) != gpus or torch.cuda.device_count() != gpus:
        raise SystemExit(f"dp_worker: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} must name "
                         f"exactly the {gpus} GPU(s) reserved for this process (torch sees "
                         f"{torch.cuda.device_count()})")


def main():
    args = parse()
    check_devices(args.gpus)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    from surogate import _surogate
    from surogate.train import dispatch_pp_dp as dp

    model_dir = make_model(work, args.layers)
    model_sha = hashlib.sha256((model_dir / "model.safetensors").read_bytes()).hexdigest()[:16]
    vocab = json.loads((model_dir / "config.json").read_text())["vocab_size"]
    trainer, los, his = build_trainer(args, model_dir, work)
    th = theta0(trainer, work, args.seed)
    trainer.import_adapter(str(th))
    theta_sha = hashlib.sha256(th.read_bytes()).hexdigest()[:16]
    res = {"rank": args.rank, "size": args.size, "gpus": args.gpus, "plan": args.plan,
           "replicated": bool(args.replicated), "model_sha": model_sha,
           "theta0_sha": theta_sha, "nccl": None, "steps": {}, "replay": {}}
    if args.size > 1:
        fp = dp.fingerprint(plan=args.plan, gpus=args.gpus, seq=args.seq, chunks=args.chunks, rows=args.rows,
                            model=model_sha, theta0=theta_sha, seed=args.seed, replicated=args.replicated)
        t0 = time.time()
        dp.setup(trainer, args.rank, args.size, args.host, args.port, config_fingerprint=fp, timeout_s=DP_TIMEOUT_S)
        res["setup_s"] = round(time.time() - t0, 2)
        res["digests_start"] = [f"{d:016x}" for d in trainer.dispatch_pp_dp_check_sync()]
    opt = _surogate.OptimizerConfig(optimizer="adamw", learning_rate=LR, weight_decay=0.0, grad_clip=GRAD_CLIP)

    def pipeline_calls(st: int, lens: list, rank: int, size: int) -> list:
        """The global rows of each call pipeline `rank` makes at step `st` (accum steps: rank + 1 calls)."""
        mine = list(range(args.rows)) if size == 1 else dp.shard_rows(lens, rank, size)
        n = 1 if (SCHEDULE[st] != "accum" or size == 1) else min(len(mine), rank + 1)
        return [[mine[i] for i in part] for part in np.array_split(np.arange(len(mine)), n)]

    def train_calls(st: int, call_rows: list, optimizer):
        inp, tgt, _ = global_rows(st, args, vocab)
        losses = []
        for c, rows in enumerate(call_rows):
            y = np.ascontiguousarray(tgt[rows])
            # A pipeline seeds its own rows, with the global number of samples.
            seeds = dp.sample_mean_dloss(y, global_samples=args.rows) if SCHEDULE[st] == "sample" else None
            losses.append(float(trainer.dispatch_pp_train_step_multigpu(
                np.ascontiguousarray(inp[rows]), y, los, his, optimizer, st - 1, False, len(rows), seeds, False,
                c == 0, c == len(call_rows) - 1)))
        return losses

    if args.shadow:
        # The one-pipeline gradient and loss of every step at the state a data-parallel pipeline started it from.
        from safetensors.numpy import save_file

        src = Path(args.shadow)
        frozen = _surogate.OptimizerConfig(optimizer="adamw", learning_rate=0.0, weight_decay=0.0, grad_clip=0.0)
        state = work / "shadow_state"
        state.mkdir(exist_ok=True)
        shutil.copy(th.parent / "adapter_config.json", state / "adapter_config.json")
        res["shadow_of"] = str(src)
        for st in range(1, STEPS + 1):
            if st == 1:
                trainer.import_adapter(str(th))
            else:
                z = np.load(src / f"step_{st - 1:02d}.npz")
                save_file({k[2:]: z[k] for k in z.files if k.startswith("a/")}, str(state / "adapter_model.safetensors"))
                trainer.import_adapter(str(state / "adapter_model.safetensors"))
            losses = train_calls(st, [list(range(args.rows))], frozen)
            g = gradients(trainer, args.gpus, args.replicated)
            np.savez(work / f"shadow_step_{st:02d}.npz", **{"g/" + k: v for k, v in g.items()})
            res["steps"][str(st)] = {"mode": SCHEDULE[st], "step_loss": losses[0]}
            print(f"SHADOW {st} {losses[0]}", flush=True)
        (work / "result.json").write_text(json.dumps(res, indent=1))
        print("DP_WORKER_DONE", flush=True)
        return

    def run_step(st: int, record: dict):
        _, _, lens = global_rows(st, args, vocab)
        if args.reorder:
            call_rows = [c for r in range(2) for c in pipeline_calls(st, lens, r, 2)]
        else:
            call_rows = pipeline_calls(st, lens, args.rank, args.size)
        mine = sorted(r for c in call_rows for r in c)
        mode = SCHEDULE[st]
        t0 = time.time()
        losses = train_calls(st, call_rows, opt)
        calls = len(call_rows)
        rec = {"mode": mode, "rows": mine, "calls": calls, "call_losses": losses,
               "step_loss": float(trainer.dispatch_pp_last_step_loss()),
               "grad_norm": float(trainer.dispatch_pp_last_grad_norm()), "sec": round(time.time() - t0, 3)}
        if args.size > 1:
            rec["dp_timing"] = dict(trainer.dispatch_pp_dp_last_timing())
            rec["digests"] = [f"{d:016x}" for d in trainer.dispatch_pp_dp_check_sync()]
        g = gradients(trainer, args.gpus, args.replicated)
        a = export(trainer, work / "adapter_tmp")
        np.savez(work / f"{'replay_' if record is res['replay'] else ''}step_{st:02d}.npz",
                 **{"g/" + k: v for k, v in g.items()}, **{"a/" + k: v for k, v in a.items()})
        record[str(st)] = rec
        print(f"STEP {st} {json.dumps(rec)}", flush=True)

    ck = work / "ckpt"
    if ck.exists():
        shutil.rmtree(ck)
    for st in range(1, STEPS + 1):
        run_step(st, res["steps"])
        if st == CKPT_STEP:
            trainer.save_checkpoint(str(ck), st)
            res["ckpt_sha"] = tree_sha(ck)
    final = export(trainer, work / "final")
    # Resume: reload the step-5 checkpoint and replay steps 6-9; the result must be the same bits.
    trainer.load_checkpoint(str(ck), CKPT_STEP)
    if args.size > 1:
        res["digests_after_load"] = [f"{d:016x}" for d in trainer.dispatch_pp_dp_check_sync()]
    for st in range(CKPT_STEP + 1, STEPS + 1):
        run_step(st, res["replay"])
    again = export(trainer, work / "final_replay")
    res["replay_bitwise_equal"] = all(np.array_equal(final[k], again[k]) for k in final) and set(final) == set(again)
    if args.size > 1:
        # Planted fault: pipeline 1 moves one element of its adapter by one ulp; the check must refuse on every pipeline.
        from safetensors.numpy import save_file

        bad = {k: v.copy() for k, v in again.items()}
        if args.rank == 1:
            k0 = sorted(bad)[len(bad) // 2]
            flat = bad[k0].reshape(-1)
            flat[0] = np.nextafter(flat[0], np.float32(np.inf))
        save_file(bad, str(work / "fault.safetensors"))
        trainer.import_adapter(str(work / "fault.safetensors"))
        try:
            trainer.dispatch_pp_dp_check_sync()
            res["planted_fault_caught"] = False
        except RuntimeError as e:
            res["planted_fault_caught"] = "LoRA state differs" in str(e)
            res["planted_fault_error"] = str(e)[:400]
        # Restore the agreed adapter, so F2 / F3 start from equal states.
        trainer.import_adapter(str(work / "final_replay" / "adapter_model.safetensors"))
        res["digests_after_restore"] = [f"{d:016x}" for d in trainer.dispatch_pp_dp_check_sync()]
        # F2: an apply whose step index differs between the pipelines is refused on every pipeline, before any
        # update; data parallelism stays up, and the step left open by the first call is dropped.
        _, _, lens = global_rows(1, args, vocab)
        rows = pipeline_calls(1, lens, args.rank, args.size)[0]
        inp, tgt, _ = global_rows(1, args, vocab)
        x, y = np.ascontiguousarray(inp[rows]), np.ascontiguousarray(tgt[rows])

        def call(step_idx, zero_grads, apply_update, seeds=None):
            return float(trainer.dispatch_pp_train_step_multigpu(x, y, los, his, opt, step_idx, False, len(rows),
                                                                 seeds, False, zero_grads, apply_update))

        call(100, True, False)  # opens a step (local, no exchange)
        try:
            call(100 + args.rank, False, True)
            res["step_mismatch_refused"] = False
        except RuntimeError as e:
            res["step_mismatch_refused"] = "different steps (step index differ" in str(e)
            res["step_mismatch_error"] = str(e)[:400]
        # F2b: a critic apply (value-head mode on) on pipeline 1 against an actor apply (off) on pipeline 0, both with
        # custom seeds, is refused on both as well.
        hidden = json.loads((model_dir / "config.json").read_text())["hidden_size"]
        seeds = dp.sample_mean_dloss(y, global_samples=args.rows)
        if args.rank == 1:
            trainer.set_value_head(np.random.default_rng(args.seed).standard_normal(hidden).astype(np.float32) * 0.02)
        try:
            call(100, True, True, seeds)
            res["head_mismatch_refused"] = False
        except RuntimeError as e:
            res["head_mismatch_refused"] = "different steps (value-head mode differ" in str(e)
            res["head_mismatch_error"] = str(e)[:400]
        if args.rank == 1:
            trainer.set_value_head(None)
        res["dp_active_after_refusal"] = bool(trainer.dispatch_pp_dp_active)
        res["digests_after_refusal"] = [f"{d:016x}" for d in trainer.dispatch_pp_dp_check_sync()]
        # F4: the caller's own state (extra_digest) is compared too: refused when it differs, accepted when equal.
        try:
            trainer.dispatch_pp_dp_check_sync(extra_digest=(1 << 63) + args.rank)
            res["extra_digest_mismatch_caught"] = False
        except RuntimeError as e:
            res["extra_digest_mismatch_caught"] = "caller state (extra_digest) differs" in str(e)
        trainer.dispatch_pp_dp_check_sync(extra_digest=(1 << 64) - 1)
        res["extra_digest_equal_accepted"] = True
        # The collective teardown with both pipelines up, then a new set-up (rendezvous) for each check below.
        more = [int(p) for p in args.more_ports.split(",") if p] or [args.port + i for i in range(1, 5)]
        trainer.dispatch_pp_dp_close()
        res["close_ok"] = not trainer.dispatch_pp_dp_active

        def again(i, **kw):
            dp.setup(trainer, args.rank, args.size, args.host, more[i], config_fingerprint=f"{fp}-{i}",
                     timeout_s=kw.get("timeout_s", DP_TIMEOUT_S), barrier_timeout_s=kw.get("barrier_timeout_s"))
            return bool(trainer.dispatch_pp_dp_active)

        # F6: the calls out of step: pipeline 0 sums host values, pipeline 1 checks its state. Both are refused at
        # the header and data parallelism goes down on both.
        res["f6_setup"] = again(0)
        try:
            if args.rank == 0:
                trainer.dispatch_pp_dp_allreduce([1.0, 2.0, 3.0])
            else:
                trainer.dispatch_pp_dp_check_sync()
            res["f6_refused"] = False
        except RuntimeError as e:
            res["f6_refused"] = "out of step" in str(e)
            res["f6_error"] = str(e)[:400]
        res["f6_dp_active_after"] = bool(trainer.dispatch_pp_dp_active)
        # F3: pipeline 1 fails on its own: it continues a step, but the refusal above dropped the open one. Its
        # data parallelism goes down with the error, and pipeline 0's next apply must fail promptly.
        res["f3_setup"] = again(1)
        t0 = time.time()
        try:
            if args.rank == 1:
                call(101, False, True)
            else:
                call(101, True, True)
            res["f3_raised"] = False
        except RuntimeError as e:
            res["f3_raised"] = True
            res["f3_error"] = str(e)[:400]
        res["f3_seconds"] = round(time.time() - t0, 2)
        res["f3_dp_active_after"] = bool(trainer.dispatch_pp_dp_active)
        if args.rank == 1:
            res["f3_expected_error"] = "no earlier call left one open" in res.get("f3_error", "")
        else:
            res["f3_expected_error"] = "PairCommunicator" in res.get("f3_error", "")
        # Both trainers stay usable without data parallelism: one local step.
        try:
            loss = call(102, True, True)
            res["f3_trainer_alive"] = bool(np.isfinite(loss))
        except RuntimeError as e:
            res["f3_trainer_alive"] = False
            res["f3_alive_error"] = str(e)[:400]
        # F5: a stalled peer. Data parallelism again (a new rendezvous), with a short timeout; pipeline 1 stalls past
        # it. Pipeline 0's apply ends in a timeout and tears down; pipeline 1's apply then fails at once. Neither
        # pipeline applies the update.
        res["f5_setup"] = again(2, timeout_s=F5_TIMEOUT_S, barrier_timeout_s=F5_TIMEOUT_S)
        before = export(trainer, work / "f5_before")
        if args.rank == 1:
            time.sleep(F5_STALL_S)
        t0 = time.time()
        try:
            call(103, True, True)
            res["f5_raised"] = False
        except RuntimeError as e:
            res["f5_raised"] = True
            res["f5_error"] = str(e)[:400]
        res["f5_seconds"] = round(time.time() - t0, 2)
        res["f5_dp_active_after"] = bool(trainer.dispatch_pp_dp_active)
        after = export(trainer, work / "f5_after")
        res["f5_adapter_unchanged"] = set(before) == set(after) and all(np.array_equal(before[k], after[k])
                                                                         for k in before)
        if args.rank == 0:
            res["f5_expected_error"] = "did not finish" in res.get("f5_error", "")
        elif args.expect_link_refusal:
            res["f5_expected_error"] = "another pipeline left before this exchange started" in res.get("f5_error", "")
        else:
            res["f5_expected_error"] = "PairCommunicator" in res.get("f5_error", "")
        # F7: pipeline 1 fails right after its gradient sums succeeded, before the commit (test hook, read at the
        # set-up). Pipeline 0's sums succeed too, so only the commit keeps it from applying the update: neither
        # pipeline may change its adapter.
        if args.rank == 1:
            os.environ["SUROGATE_DPP_DP_TEST_FAULT"] = "after_sum"
        res["f7_setup"] = again(3)
        os.environ.pop("SUROGATE_DPP_DP_TEST_FAULT", None)
        before = export(trainer, work / "f7_before")
        try:
            call(104, True, True)
            res["f7_raised"] = False
        except RuntimeError as e:
            res["f7_raised"] = True
            res["f7_error"] = str(e)[:400]
        res["f7_dp_active_after"] = bool(trainer.dispatch_pp_dp_active)
        after = export(trainer, work / "f7_after")
        res["f7_adapter_unchanged"] = set(before) == set(after) and all(np.array_equal(before[k], after[k])
                                                                         for k in before)
        res["f7_expected_error"] = ("test fault after the gradient sums" if args.rank == 1 else "PairCommunicator") \
            in res.get("f7_error", "")
        trainer.dispatch_pp_dp_close()  # a no-op once torn down
    (work / "result.json").write_text(json.dumps(res, indent=1))
    print("DP_WORKER_DONE", flush=True)


if __name__ == "__main__":
    main()
