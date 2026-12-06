"""Main GRPO trainer

Training loop:
    1. Wait for batch from orchestrator (packer on master, transport to all ranks)
    2. For each micro-batch (packed sequence with multiple samples):
       a. step_grpo_native() on packed batch -> forward + native GRPO dloss + backward
    3. update_with_config() -> optimizer step
    4. Broadcast updated weights to inference engine

Document-level attention masking (Flash Attention varlen) can be enabled to
prevent cross-sample attention in packed sequences.
"""

import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np

from surogate import _surogate
from surogate.grpo.config import GRPOTrainConfig
from surogate.grpo.data import GRPODataLoader
from surogate.grpo.loss import compute_grpo_per_token_grads, shift_to_target, unshift_to_logical
from surogate.grpo.routing_replay import moe_layer_ids, trainer_rows
from surogate.grpo.turn_stats import TurnAccumulator
from surogate.grpo.weight_broadcast import SurogateWeightBroadcast
from surogate.train.lr_schedule import LRSchedule
from surogate.train.metrics_writer import MetricsWriter
from surogate.utils.hf import get_model_weights_path
from surogate.utils.logger import get_logger
from surogate.utils.tensor import to_surogate_dtype

logger = get_logger()

# Host memory a dispatch-PP call holds per token of its rows until its training step ends (stage boundaries and
# chunk states), for sizing the calls of a step (GRPOTrainer._dispatch_pp_call_groups).
_DPP_HOST_BYTES_PER_TOKEN = 120_000


def _host_available_bytes() -> int | None:
    """MemAvailable from /proc/meminfo, or None where there is none."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


# Step metrics that are per-sample means (compute_grpo_per_token_grads averages them over a row's policy samples), and
# the token counts the OPD / replay means are taken over.
_SAMPLE_MEAN_METRICS = (
    "policy_loss",
    "mismatch_kl",
    "masked_mismatch_kl",
    "unmasked_mismatch_kl",
    "is_masked",
    "is_masked_low",
    "is_masked_high",
    "ratio_clipped",
    "teacher_kl",
    "seq_log_ratio",
)
_TOKEN_MEAN_METRICS = {"opd_loss": "opd_tokens", "opd_gate": "opd_tokens", "opd_shift": "opd_tokens",
                       "replay_loss": "replay_tokens"}


def _combine_row_metrics(rows: list[dict]) -> dict:
    """A step's GRPO metrics from its rows' compute_grpo_per_token_grads metrics, as the native path reports them.

    The native step reports per-sample means averaged over all of the step's samples, and sums the token counts
    (DslModel::consume_grpo_native_metrics). A row's metrics are already means over its own policy samples, so the
    step weights each row by that count. The dispatch-PP step passes no replay rows, so every sample with loss tokens
    is a policy sample, policy_loss's included. The OPD and replay means weight by their own token counts.
    """
    out: dict = {}
    for key in dict.fromkeys(k for r in rows for k in r):
        if key in _SAMPLE_MEAN_METRICS:
            have = [r for r in rows if key in r]
            n = sum(r["policy_sample_count"] for r in have)
            out[key] = sum(r[key] * r["policy_sample_count"] for r in have) / n if n else 0.0
        elif key in _TOKEN_MEAN_METRICS:
            weight = _TOKEN_MEAN_METRICS[key]
            n = sum(r[weight] for r in rows)
            out[key] = sum(r[key] * r[weight] for r in rows) / n if n else 0.0
        else:
            out[key] = sum(r[key] for r in rows)
    return out


def _check_loss_options(config, dispatch_pp: bool) -> None:
    """Refuse loss settings this trainer would run differently from what they say."""
    if config.teacher_from_base and not dispatch_pp:
        raise ValueError("teacher_from_base needs parallelism: dispatch_pp (its log-prob pass scores the base)")
    if config.teacher_from_base and config.loss.teacher_tau == 0.0:
        # A run without the anchor must not pay for the base pass (one more forward per call, ~18 % of a step).
        raise ValueError("teacher_from_base with loss.teacher_tau = 0 runs a base-model pass that only feeds the "
                         "teacher_kl metric; set teacher_from_base: false for a run without the KL anchor")
    if config.loss.variant == "gspo" and not dispatch_pp:
        raise ValueError("loss.variant gspo needs parallelism: dispatch_pp (its sequence ratio needs each "
                         "sequence's log-probs before its backward; the native step seeds window by window)")
    if getattr(config, "minibatches", 1) > 1 and not dispatch_pp:
        raise ValueError("minibatches > 1 needs parallelism: dispatch_pp")
    if getattr(config, "max_policy_lag", None) is not None and not dispatch_pp:
        raise ValueError("max_policy_lag needs parallelism: dispatch_pp (the dispatch-PP step drops the rows)")
    if config.loss.variant == "gspo" and config.loss.seq_ratio_old == "step_start" and (
            getattr(config, "max_policy_lag", None) != 0):
        # The weights a step starts from sampled its rows only when every row is on-policy.
        raise ValueError("loss.seq_ratio_old step_start takes pi_old from the weights the step starts from, which "
                         "sampled the rows only for on-policy batches: set max_policy_lag: 0")


def _step_trial_count(micro_batches) -> int:
    """GSPO's step normalizer: the number of trials whose samples the step trains on.

    Samples with the same trial_idx are one trial (the producer divides their advantages by their count, so each
    trial counts once); a sample without one (-1, or no trial_idx at all) is a trial of its own. Samples without loss
    tokens, padding included, do not count.
    """
    trials: set[int] = set()
    single = 0
    for mb in micro_batches:
        pos = mb["position_ids"].flatten()
        if not len(pos):
            continue
        # The sample starts of _find_sample_boundaries (every position that does not advance its predecessor by one),
        # vectorized: a step holds millions of tokens.
        starts = np.concatenate([[0], np.flatnonzero(np.diff(pos) != 1) + 1])
        trained = np.add.reduceat(mb["loss_mask"].flatten().astype(np.int64), starts) > 0
        ids = mb.get("trial_idx")
        tids = ids.flatten()[starts] if ids is not None else np.full(len(starts), -1)
        trials.update(int(t) for t in tids[trained & (tids >= 0)])
        single += int(np.count_nonzero(trained & (tids < 0)))
    return len(trials) + single


def _minibatch_summary(prepared, part_metrics, k: int, trials: int, grad_norm: float) -> dict[str, float]:
    """Mini-batch k's sequence ratios: quantiles of its sequences' log s_i, the shares of its A < 0 and A > 0
    sequences that are clipped (no gradient), its trial count and its update's grad norm."""
    log_s, neg, pos = [], [], []
    for i, m in part_metrics:
        if not m.get("policy_sample_count"):
            continue
        mask = prepared[i]["loss_mask"].astype(bool)
        adv = float(prepared[i]["advantages"][mask].mean())
        if "seq_log_ratio" in m:
            log_s.append(m["seq_log_ratio"])
        if adv < 0:
            neg.append(m.get("is_masked_low", 0.0) > 0.0)
        elif adv > 0:
            pos.append(m.get("is_masked_high", 0.0) > 0.0)
    q = np.quantile(log_s, [0.05, 0.5, 0.95]) if log_s else np.zeros(3)
    return {f"mb{k}/log_s_p05": float(q[0]), f"mb{k}/log_s_p50": float(q[1]), f"mb{k}/log_s_p95": float(q[2]),
            f"mb{k}/clip_neg": float(np.mean(neg)) if neg else 0.0,
            f"mb{k}/clip_pos": float(np.mean(pos)) if pos else 0.0,
            f"mb{k}/trials": float(trials), f"mb{k}/grad_norm": float(grad_norm)}


def _filtered_config_for_logging(config: GRPOTrainConfig) -> dict:
    """Flatten config into JSON-serializable scalars for metrics_writer.log_config()."""
    raw = dict(vars(config))
    raw.pop("model_info", None)
    raw.pop("model", None)
    raw.pop("tokenizer", None)
    out: dict[str, bool | int | float | str] = {}
    for k, v in raw.items():
        if v is None:
            out[k] = ""
        elif isinstance(v, (bool, int, float, str)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _find_sample_boundaries(position_ids_flat: np.ndarray) -> list[tuple[int, int]]:
    """Find sample boundaries in packed position_ids.

    Packed sequences reset position_ids at each sample boundary (e.g.
    [0,1,2,0,1,0,1,2,3]).  Returns (start, end) tuples for each sample.

    A boundary is any position that does not advance its predecessor by exactly
    one. Every producer writes a sample's positions as ``range(n)``
    (``batch.py:22``, and ``batch.py:140`` for padding), so within a sample the
    delta is always 1 and this test is exact rather than heuristic. It is the
    same rule the engine uses to derive attention documents from the same array
    (``compute_doc_masking``, ``causal_lm_execution_profile.cpp``), so the two no
    longer disagree about where a sample ends. They are not identical: ranges are
    built from the unpadded ``position_ids`` while the engine sees the padded
    row, whose sequence padding continues monotonically and so joins the last
    document. Nothing depends on that tail agreeing, but do not read this as a
    guarantee that it does.

    This replaced ``pos[i] == 0 and pos[i-1] != 0`` plus a ``pos[i+1] == 1``
    lookahead, which silently dropped the boundary of any 1-token sample: a
    trailing single pad token merged into the sample before it, and an interior
    one collapsed both its neighbours into a single range, so the next-token
    shift ran across the join and one sample's gradient landed on another's
    token. The delta rule splits those correctly instead of guessing.

    Assumes non-mrope position ids. mrope packs multi-axis positions that do not
    increment by one, and the engine branches on ``curr < prev`` for that case.
    Image samples still arrive with one-plane ``range(n)`` positions; their MRoPE
    planes are built in the trainer (``surogate.grpo.vision``) and only reach the
    engine.
    """
    boundaries = [0]
    for i in range(1, len(position_ids_flat)):
        if position_ids_flat[i] - position_ids_flat[i - 1] != 1:
            boundaries.append(i)
    ranges: list[tuple[int, int]] = []
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < len(boundaries) else len(position_ids_flat)
        ranges.append((start, end))
    return ranges


class GRPOTrainer:
    """GRPO RL trainer using Surogate's C++ engine."""

    def __init__(self, config: GRPOTrainConfig, *, resume_checkpoint=None, broadcast_dir=None):
        # broadcast_dir: where the orchestrator polls for weights. The train
        # config does not carry the orchestrator's output_dir, so a caller that
        # has both must pass it; see SurogateWeightBroadcast for what happens
        # when nobody does.
        self.phase_controller = None
        self.config = config

        # Build DSL IR for the model (same pattern as SurogateTrainerWrapper)
        from surogate.dsl.ir_builder import build_dsl_ir_for_model

        dsl_extra = {}
        if getattr(config, "ep_size", 1) > 1:
            dsl_extra["ep_size"] = config.ep_size
        ir_json = build_dsl_ir_for_model(config.model_dir, extra_config=dsl_extra or None)
        config.runtime_config.dsl_ir_json = ir_json

        # Compile JIT kernels (e.g. gated delta rule Triton kernels)
        from surogate.kernels.jit_compile import compile_jit_kernels

        jit_manifests = compile_jit_kernels(ir_json, rollout_parity=getattr(config.runtime_config, "moe_rollout_parity", False))
        if jit_manifests:
            config.runtime_config.jit_kernel_manifests = jit_manifests

        # dispatch-PP: stage the forward/backward across the GPU pool so a model
        # whose weights do not fit resident can still train. GRPO drives the
        # two halves itself (staged forward -> Python per-token grads -> staged
        # backward seeded with them), because its gradients do not come from
        # cross-entropy. The stages are planned BEFORE the native trainer exists,
        # as the SFT trainer does: the weight managers read the residency window
        # from the env at construction, and with the default two-layer window every
        # stage re-streams its weights for every microbatch (8 microbatches x 3
        # passes = 24 copies of the base per step, measured 2026-10-29).
        self._dispatch_pp = getattr(config, "parallelism", None) == "dispatch_pp"
        _check_loss_options(config, self._dispatch_pp)
        self._teacher_warned = False
        self._dpp_los: list[int] | None = None
        self._dpp_his: list[int] | None = None
        if self._dispatch_pp:
            from surogate.train.dispatch_pp import layers_per_gpu, plan_stages

            self._dpp_los, self._dpp_his, n_layers, n_stages, max_stage, sb = plan_stages(
                config.model_info.config, config.gpus
            )
            os.environ["SUROGATE_DISPATCH_STAGE_BLOCKS"] = str(sb)
            # Stage-local LoRA: each GPU allocates and trains only the adapters of the stages it runs (stage s on
            # GPU s % gpus) instead of all of them replicated; set 0 to replicate.
            os.environ.setdefault("SUROGATE_DISPATCH_LORA_LOCAL", "1")
            # Every stage of a GPU resident + double-buffer margin (an explicit setting wins).
            os.environ.setdefault(
                "SUROGATE_DISPATCH_PREFETCH_BLOCKS", str(layers_per_gpu(self._dpp_los, self._dpp_his, config.gpus) + 2)
            )
            logger.info(
                f"[dispatch_pp] GRPO: {n_stages} stages over {n_layers} layers "
                f"(max {max_stage} blocks/stage, stage_blocks={sb}, "
                f"resident window {os.environ['SUROGATE_DISPATCH_PREFETCH_BLOCKS']} layers)"
            )

        if config.lora_fp32_forward:
            # The LoRA forward reads the fp32 masters, not their bf16 work copies (read once by the engine).
            os.environ["SUROGATE_LORA_FP32_FORWARD"] = "1"

        # Create C++ trainer using inherited config objects
        logger.info(f"Creating GRPO trainer for {config.model} ({config.gpus} GPUs)")
        self.trainer = _surogate.SurogateTrainer(
            ngpu=config.gpus,
            config=_surogate.PretrainedConfig.from_pretrained(config.model_dir, to_surogate_dtype(config.torch_dtype)),
            options=config.runtime_config,
            batch_size=config.per_device_train_batch_size,
            # Graph sequence length is the CHUNK size under chunked-sequence
            # training (trainer_seq_len = sequence_len // sequence_chunks),
            # exactly as the SFT wrapper passes it. Passing the full
            # sequence_len here built an unchunked graph whose saved-tensor
            # cache cannot fit long sequences (found 2026-07-27 bringing up
            # the first chunked GRPO run, on the 27B hybrid).
            seq_len=config.trainer_seq_len,
            grad_accum=1,  # Set dynamically per step via set_grad_accumulation()
            memcpy_all_gather=config.memcpy_all_gather,
            memcpy_send_recv=config.memcpy_send_recv,
            lora_config=config.lora_config,
            qlora_config=config.qlora_config,
        )

        # uses shift_tensor_right with pad_value=log(1/vocab_size).
        self._pad_logprob = None
        try:
            from surogate.core.model.hf_config import HfConfigFactory

            vocab_size = HfConfigFactory.get_config_attr(config.model_info.config, "vocab_size")
        except Exception:
            vocab_size = None
        if vocab_size:
            self._pad_logprob = float(np.log(1.0 / float(vocab_size)))

        # Rollout Routing Replay (R3): the engine's rows follow the model's MoE layers in order; the trainer's
        # replay buffer is indexed by block. Resolved once from the HF config (see routing_replay.moe_layer_ids).
        self._r3_num_layers = None
        self._r3_moe_layers = None
        try:
            from surogate.core.model.hf_config import HfConfigFactory

            get_attr = HfConfigFactory.get_config_attr
            self._r3_num_layers = int(get_attr(config.model_info.config, "num_hidden_layers"))
            self._r3_moe_layers = moe_layer_ids(config.model_info.config, get_attr)
        except Exception:
            pass
        self._r3_active = False
        self._r3_stats: dict[str, float] = {}
        self._r3_warned_pp = False
        self._r3_step_summary: dict[str, float] = {}

        # Image prompts (train_vision): the engine's vision tower encodes each image micro-batch's images again and
        # MRoPE positions go to the engine one plane per axis. Off, a micro-batch with images is refused.
        self._vision = None
        if getattr(config, "train_vision", False):
            if self._dispatch_pp:
                raise ValueError("train_vision does not support dispatch_pp in GRPO")
            if int(getattr(config, "sequence_chunks", 1) or 1) > 1:
                raise ValueError("train_vision in GRPO needs sequence_chunks: 1 (chunks cannot carry MRoPE planes)")
            from surogate.grpo.vision import GRPOVision

            self._vision = GRPOVision(config.model_dir, gpus=config.gpus)

        # Import pretrained weights.
        #
        # Adapter-init protocol (2026-07-27): the SFT wrapper calls
        # configure_initial_adapter BEFORE import (adapter_init_mode=merge
        # registers the adapter via set_adapter_path so the native import
        # merges it in-stream) and import_initial_trainable_adapter after.
        # GRPOTrainer skipped both, silently IGNORING adapter_path — a run
        # configured to start from base+adapter would have trained from the
        # raw base.
        from surogate.train.adapter_init import (
            configure_initial_adapter,
            import_initial_trainable_adapter,
        )

        # Resume protocol (2026-07-29, mirrors the SFT wrapper): before this,
        # resume_from_checkpoint was silently IGNORED — every restart began
        # at step 0 with a fresh adapter and re-trained all on-disk batches
        # (2h of redundant GPU on the r5b relaunch), and the re-run's
        # broadcast sequence desynced the orchestrator's get_weight_dir.
        # ``self.start_step`` is the NEXT batch to train: checkpoint at step
        # S = trained through batch S, so resume trains S+1.
        resume_step = -1
        resume_source = config.checkpoint_dir
        if resume_checkpoint is not None:
            resume_source, resume_step = resume_checkpoint
        elif getattr(config, "resume_from_checkpoint", False) and config.checkpoint_dir:
            resume_step = _surogate.find_latest_checkpoint(str(config.checkpoint_dir))
        self.start_step = 0
        fresh_run = resume_step < 0

        initial_adapter = configure_initial_adapter(
            config, self.trainer, fresh_run=fresh_run)
        model_weights_path = get_model_weights_path(config.model_dir)
        logger.info(f"Importing weights from {model_weights_path}")
        self.trainer.import_weights(model_weights_path)
        if fresh_run:
            import_initial_trainable_adapter(self.trainer, initial_adapter)
        else:
            from surogate.utils.lora_compat import ensure_surogate_lora_compat

            if config.lora:
                ensure_surogate_lora_compat(
                    Path(resume_source) / f"step_{resume_step:08d}",
                    config.model_dir,
                )
            logger.info(f"Resuming from checkpoint step {resume_step} "
                        f"(next batch: {resume_step + 1})")
            self.trainer.load_checkpoint(str(resume_source), resume_step)
            self.start_step = resume_step + 1

        # loss_scale is computed dynamically per pack — see train() loop

        # LR schedule — max_steps here is "orchestrator steps" (one per pack() cycle).
        # The internal micro-step counter is separate.
        lr_max_steps = config.max_steps if config.max_steps > 0 else 1_000_000
        warmup_steps = config.warmup_steps
        if warmup_steps == 0 and config.warmup_ratio > 0:
            warmup_steps = int(lr_max_steps * config.warmup_ratio)

        self.lr_schedule = LRSchedule(
            base_lr=config.learning_rate,
            max_steps=lr_max_steps,
            warmup_steps=warmup_steps,
            cooldown_steps=config.cooldown_steps,
            final_lr=config.learning_rate * config.final_lr_fraction,
            schedule_type=config.lr_scheduler_type,
            wsd_decay_steps_fraction=config.wsd_decay_steps_fraction,
        )

        # Weight broadcast (with optional QeRL noise injection)
        self.broadcast = SurogateWeightBroadcast(
            output_dir=config.output_dir,
            adapter_only=config.lora,
            max_async_level=config.max_async_level,
            noise_config=config.noise_scheduler,
            base_model_dir=config.model_dir,
            max_steps=config.max_steps,
            broadcast_dir=broadcast_dir,
            adapter_dtype=config.broadcast_dtype,
        )

        # Data loader setup is deferred to train() since packer must run first
        self.data_loader: GRPODataLoader | None = None
        self.packer = None

        # Metrics from the Python loss path (turn_diagnostics mode only)
        self._diag_metrics: dict[str, float] | None = None
        self._turn_rows_path = Path(config.output_dir) / "turn_stats.jsonl"

        # Optional metrics writers (driven by config.report_to)
        self.metrics_writer: MetricsWriter | None = None
        backends = config.report_to or []
        if isinstance(backends, str):
            backends = [backends]
        if "surogate" in backends:
            self.metrics_writer = MetricsWriter(output_path=config.surogate_metrics_path)
            self.metrics_writer.log_config(**_filtered_config_for_logging(config))

    def _copy_tokenizer_files(self, src_dir: str, dst_dir: str):
        """Copy tokenizer, vocab, and config files from source model to output directory."""
        tokenizer_files = [
            "config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "added_tokens.json",
            "chat_template.jinja",
            "generation_config.json",
        ]
        src_path = Path(src_dir)
        dst_path = Path(dst_dir)
        for filename in tokenizer_files:
            src = src_path / filename
            if src.exists():
                shutil.copy(src, dst_path / filename)

    def _log_step(self, *, step, orch_step, step_metrics, result, lr, n_mb,
                  expected_loss_scale, step_time, turn_acc) -> None:
        """Turn diagnostics + step logging + metrics; shared by the native,
        diagnostic and dispatch-PP micro-step paths so all three report identically."""
        config = self.config
        # 5b. Turn-resolved diagnostics
        turn_summary: dict[str, float] = {}
        if turn_acc is not None:
            turn_summary = turn_acc.summary()
            self._write_turn_rows(step, orch_step, turn_acc)
            if turn_summary:
                logger.info(
                    f"  turns={turn_summary['turn/num_turns_observed']:.0f} "
                    f"deep/shallow_kl={turn_summary['turn/deep_shallow_kl_ratio']:.0%} "
                    f"deep_support={turn_summary['turn/deep_support']:.1%} "
                    f"deep_kl_budget={turn_summary['turn/deep_kl_budget']:.1%} "
                    f"deep_loss_budget={turn_summary['turn/deep_loss_budget']:.1%} "
                    f"turn0_budget={turn_summary['turn/turn0_loss_budget']:.1%}"
                )
            else:
                logger.warning(
                    "turn_diagnostics enabled but no turn ids reached the trainer "
                    "(single-turn env, or orchestrator predates the turn_ids plumbing)"
                )

        # 6. Logging
        if step % config.logging_steps == 0:
            logger.info(
                f"step={step} loss={step_metrics.get('policy_loss', 0):.4f} "
                f"grad_norm={result['norm']:.4f} lr={lr:.2e} "
                f"kl={step_metrics.get('mismatch_kl', 0):.4f} "
                f"masked={step_metrics.get('is_masked', 0):.2%} "
                f"tokens={step_metrics.get('total_tokens', 0)} "
                f"micro_batches={n_mb} "
                f"expected={expected_loss_scale} "
                f"time={step_time:.2f}s"
            )
            k = 1
            while f"mb{k}/trials" in step_metrics:  # minibatches > 1: one line per update
                logger.info(
                    f"  mini-batch {k}: trials={int(step_metrics[f'mb{k}/trials'])} "
                    f"log_s p5/p50/p95={step_metrics[f'mb{k}/log_s_p05']:+.5f}/{step_metrics[f'mb{k}/log_s_p50']:+.5f}/"
                    f"{step_metrics[f'mb{k}/log_s_p95']:+.5f} clipped A<0={step_metrics[f'mb{k}/clip_neg']:.0%} "
                    f"A>0={step_metrics[f'mb{k}/clip_pos']:.0%} grad_norm={step_metrics[f'mb{k}/grad_norm']:.4f}"
                )
                k += 1

            if self.metrics_writer is not None:
                duration_ms = step_time * 1000.0
                total_tokens = int(step_metrics.get("total_tokens", 0))
                tps = total_tokens / step_time if step_time > 0 else 0.0
                self.metrics_writer.track(
                    step,
                    **{
                        "train/policy_loss": float(step_metrics.get("policy_loss", 0.0)),
                        "train/mismatch_kl": float(step_metrics.get("mismatch_kl", 0.0)),
                        "train/masked_mismatch_kl": float(step_metrics.get("masked_mismatch_kl", 0.0)),
                        "train/unmasked_mismatch_kl": float(step_metrics.get("unmasked_mismatch_kl", 0.0)),
                        "train/is_masked": float(step_metrics.get("is_masked", 0.0)),
                        "train/is_masked_low": float(step_metrics.get("is_masked_low", 0.0)),
                        "train/is_masked_high": float(step_metrics.get("is_masked_high", 0.0)),
                        "train/teacher_kl": float(step_metrics.get("teacher_kl", 0.0)),
                        "train/keep_tokens": float(step_metrics.get("keep_tokens", 0.0)),
                        "train/total_tokens": float(total_tokens),
                        "train/grad_norm": float(result["norm"]),
                        "train/lr": float(lr),
                        "train/micro_batches": float(n_mb),
                        "train/expected_loss_scale": float(expected_loss_scale),
                        "train/duration_ms": duration_ms,
                        "train/tokens_per_second": tps,
                        "train/orch_step": float(orch_step),
                        # GSPO: the mean over the step's sequences of log s_i (is_masked* are its clip shares).
                        **({"train/seq_log_ratio": float(step_metrics["seq_log_ratio"])}
                           if "seq_log_ratio" in step_metrics else {}),
                        # minibatches > 1 (train/mb<k>/...) and max_policy_lag (train/offpolicy_*, unversioned_samples)
                        **{f"train/{key}": float(v) for key, v in step_metrics.items()
                           if key.startswith(("mb", "offpolicy_", "unversioned_", "engine_"))},
                        **turn_summary,
                        **self._r3_step_summary,
                    },
                )

    def _r3_set_rows(self, mb, seq_len: int, ngpu: int) -> None:
        """Hand this micro-batch's rollout routing to the native MoE top-k (or clear a previous one)."""
        routed = mb.get("routed_experts")
        rows = None
        if routed is not None and self._r3_num_layers:
            rows = trainer_rows(routed, seq_len, self._r3_num_layers, self._r3_moe_layers)
            if rows is None:
                self._r3_stats["train/r3_unmapped_micro_batches"] = self._r3_stats.get(
                    "train/r3_unmapped_micro_batches", 0.0) + 1.0
        if rows is None:
            if self._r3_active:
                self.trainer.clear_routing_replay()
                self._r3_active = False
            return
        # np.repeat, not ascontiguousarray(broadcast_to(...)): with one GPU the broadcast view is already contiguous, so
        # ascontiguousarray returned it as is - read-only - and the binding (writable int16 ndarray) refused it
        # ("set_routing_replay(): incompatible function arguments"; found 2026-10-16 on a 1-GPU trainer).
        rows = np.repeat(rows[None], ngpu, axis=0)
        self.trainer.set_routing_replay(rows)
        self._r3_active = True
        replayed = float((routed[:, 0, 0] >= 0).sum())
        self._r3_stats["train/r3_replayed_tokens"] = self._r3_stats.get("train/r3_replayed_tokens", 0.0) + replayed

    def _r3_after_micro_step(self) -> None:
        """Accumulate the native replay diagnostics of the micro-step that just ran."""
        if not self._r3_active:
            return
        for bad_rows, mismatches in self.trainer.routing_replay_diagnostics():
            self._r3_stats["train/r3_bad_rows"] = self._r3_stats.get("train/r3_bad_rows", 0.0) + float(bad_rows)
            self._r3_stats["train/r3_shape_mismatches"] = self._r3_stats.get(
                "train/r3_shape_mismatches", 0.0) + float(mismatches)

    def _r3_end_step(self) -> dict[str, float]:
        """Clear replay after the optimizer step's micro-steps; return and reset this step's R3 metrics."""
        if self._r3_active:
            self.trainer.clear_routing_replay()
            self._r3_active = False
        stats, self._r3_stats = self._r3_stats, {}
        if stats.get("train/r3_shape_mismatches") or stats.get("train/r3_bad_rows"):
            logger.warning(f"routing replay: {stats} (mismatched forwards ran with the trainer's own routing)")
        return stats

    def _set_visual_inputs(self, mb, input_padded, pos_padded, sample_ranges, ngpu: int, pos_step):
        """Hand the engine this micro-batch's image features; return the positions to step with.

        A micro-batch with images holds that one sample (batch.py never packs it), so its images fill the
        placeholders of the first range and its positions become [3, rows, T] MRoPE planes. A text micro-batch
        keeps its one-plane positions -- the same array as without vision -- and clears the previous features.
        """
        images = mb.get("images")
        if self._vision is None:
            if images:
                raise ValueError("this batch has image prompts: set train_vision: true in the GRPO train config")
            return pos_step
        from surogate.grpo.vision import tile_rows

        if not images:
            if (input_padded == self._vision.tower.image_token_id).any():
                raise ValueError("a micro-batch holds image placeholder tokens but no images reached the trainer")
            self.trainer.set_visual_inputs(*tile_rows(self._vision.empty(input_padded.shape[1]), ngpu))
            return pos_step
        row = self._vision.row(input_padded[0], sample_ranges[0][1], images, pos_padded[0])
        self.trainer.set_visual_inputs(*tile_rows(row, ngpu))
        return np.ascontiguousarray(np.tile(row["position_ids"], (1, ngpu, 1)))

    def _prepare_micro_batch(self, mb, seq_len: int) -> dict:
        """Pad one micro-batch's per-token arrays to seq_len.

        Shared by the native, diagnostic and dispatch-PP paths so all three see
        identical inputs; the only difference between them is how the gradients
        are produced and applied.
        """
        orig_input_ids = mb["input_ids"]
        orig_position_ids = mb["position_ids"]
        orig_targets = mb["targets"]
        T_actual = orig_input_ids.shape[1]
        loss_mask_flat = mb["loss_mask"].flatten()

        sample_ranges = _find_sample_boundaries(orig_position_ids.flatten())

        input_padded = np.zeros((1, seq_len), dtype=np.int32)
        input_padded[0, :T_actual] = orig_input_ids[0, :T_actual]

        pos_padded = np.zeros((1, seq_len), dtype=np.int32)
        pos_padded[0, :T_actual] = orig_position_ids[0, :T_actual]
        if T_actual < seq_len:
            last_pos = int(pos_padded[0, T_actual - 1])
            pos_padded[0, T_actual:] = np.arange(last_pos + 1, last_pos + 1 + seq_len - T_actual, dtype=np.int32)

        temp_padded = np.ones((1, seq_len), dtype=np.float32)
        temp_padded[0, :T_actual] = mb["temperatures"].flatten()[:T_actual]

        targets_padded = np.full((1, seq_len), -100, dtype=np.int32)
        targets_padded[0, :T_actual] = orig_targets[0, :T_actual]
        tmask = loss_mask_flat[:T_actual].astype(bool)
        tmask_shifted = np.zeros_like(tmask)
        if T_actual > 1:
            tmask_shifted[:-1] = tmask[1:]
        targets_padded[0, :T_actual][~tmask_shifted] = -100

        inference_padded = np.zeros(seq_len, dtype=np.float32)
        inference_padded[:T_actual] = mb["inference_logprobs"].flatten()[:T_actual]
        advantages_padded = np.zeros(seq_len, dtype=np.float32)
        advantages_padded[:T_actual] = mb["advantages"].flatten()[:T_actual]
        loss_mask_padded = np.zeros(seq_len, dtype=np.uint8)
        loss_mask_padded[:T_actual] = loss_mask_flat[:T_actual].astype(np.uint8)

        teacher_padded = None
        if mb["teacher_logprobs"] is not None:
            teacher_padded = np.zeros(seq_len, dtype=np.float32)
            teacher_padded[:T_actual] = mb["teacher_logprobs"].flatten()[:T_actual]

        turn_ids_padded = None
        if mb.get("turn_ids") is not None:
            turn_ids_padded = np.full(seq_len, -1, dtype=np.int32)
            turn_ids_padded[:T_actual] = mb["turn_ids"].flatten()[:T_actual]

        trial_idx_padded = group_idx_padded = None
        if mb.get("trial_idx") is not None:
            trial_idx_padded = np.full(seq_len, -1, dtype=np.int32)
            trial_idx_padded[:T_actual] = mb["trial_idx"].flatten()[:T_actual]
        if mb.get("group_idx") is not None:
            group_idx_padded = np.full(seq_len, -1, dtype=np.int32)
            group_idx_padded[:T_actual] = mb["group_idx"].flatten()[:T_actual]

        return {
            "input": input_padded,
            "position_ids": pos_padded,
            "temperatures": temp_padded,
            "targets": targets_padded,
            "inference": inference_padded,
            "advantages": advantages_padded,
            "loss_mask": loss_mask_padded,
            "teacher": teacher_padded,
            "turn_ids": turn_ids_padded,
            "trial_idx": trial_idx_padded,
            "group_idx": group_idx_padded,
            "sample_ranges": sample_ranges,
            "T_actual": T_actual,
        }

    def _check_teacher_rows(self, micro_batches) -> None:
        """Warn once when the KL anchor and the rows' teacher log-probs disagree, which would otherwise pass silently:
        teacher_tau > 0 with rows that have no teacher (no anchor on them), or teacher log-probs nobody uses."""
        if getattr(self, "_teacher_warned", False) or self.config.teacher_from_base:
            return
        tau = self.config.loss.teacher_tau
        without = sum(mb["teacher_logprobs"] is None for mb in micro_batches)
        if tau != 0.0 and without:
            logger.warning(f"loss.teacher_tau = {tau} but {without} of {len(micro_batches)} rows have no teacher "
                           "log-probs and teacher_from_base is off: the KL anchor is off for those rows")
            self._teacher_warned = True
        elif tau == 0.0 and without < len(micro_batches):
            logger.warning("rows carry teacher log-probs but loss.teacher_tau = 0: they only feed the teacher_kl "
                           "metric (turn the producer's teacher scorer off for a run without the anchor)")
            self._teacher_warned = True

    def _dispatch_pp_step(self, micro_batches, loss_scale: float, opt_config, step: int, turn_acc,
                          version: int | None = None) -> dict:
        """One rollout batch under dispatch-PP: one optimizer update, or `minibatches` of them.

        GRPO's gradients do not come from cross-entropy, so the fused dispatch step
        cannot be used as-is. Instead the two halves are driven explicitly:

          1. staged forward through the loss stage -> per-token logprobs
          2. Python forms the GRPO per-token gradients from them
          3. staged backward seeded with those gradients (custom_dloss), then the
             existing collect + optimizer + broadcast

        GRPO's micro-batches map onto dispatch-PP's M microbatches directly: each is
        already [1, seq_len].

        A call holds its rows' stage boundaries in host memory from the log-prob pass
        to the end of its training step. An update whose rows do not fit runs as several
        calls (_dispatch_pp_call_groups), each with its own log-prob pass and staged
        backward: the gradients accumulate on the stages' GPUs, and the update follows
        the last call.

        With max_policy_lag, rows sampled by too old a policy version (`version` is the step's) are dropped first.
        loss.seq_ratio_old step_start then scores the remaining rows once at the step's starting weights, the
        rollout policy pi_old. With minibatches > 1 the rows are partitioned into mini-batches of whole trials,
        each updated in turn and normalized by its own trial count (gspo) or loss tokens; otherwise the one update
        is normalized by the caller's loss_scale.
        """
        config = self.config
        seq_len = config.sequence_len
        prepared = [self._prepare_micro_batch(mb, seq_len) for mb in micro_batches]
        dropped = self._drop_off_policy_samples(prepared, micro_batches, version)
        n_updates = max(1, int(getattr(config, "minibatches", 1)))
        rows = list(range(len(prepared)))
        if dropped["samples"] or n_updates > 1:
            rows = [i for i in rows if prepared[i]["loss_mask"].any()]

        # The log-prob pass keeps every stage's output so the training step below,
        # over the same rows and weights, takes them as its stage inputs instead of
        # running the same forward pipeline a second time (SUROGATE_DPP_REUSE_FORWARD=0
        # turns this off).
        reuse_forward = os.environ.get("SUROGATE_DPP_REUSE_FORWARD", "1") != "0"
        engine_metrics: dict[str, float] = {}
        if config.loss.variant == "gspo" and config.loss.seq_ratio_old == "step_start" and rows:
            # pi_old: the trainer's own log-probs at the weights the step starts from, before its first update. The
            # rollout engine's log-probs it replaces still give the engine/trainer mismatch, per row then averaged.
            kl, log_ratio = [], []
            for i, lp in self._dispatch_pp_score(prepared, rows, step).items():
                m = prepared[i]["loss_mask"].astype(bool)
                if m.any():
                    r = lp[m].astype(np.float64) - prepared[i]["inference"][m]
                    kl.append(float(np.mean(np.exp(r) - r - 1.0)))
                    log_ratio.append(float(np.mean(r)))
                prepared[i]["inference"] = lp
            if kl:
                engine_metrics = {"engine_mismatch_kl": float(np.mean(kl)), "engine_log_ratio": float(np.mean(log_ratio))}

        parts = [rows] if n_updates == 1 else self._minibatch_parts(prepared, rows, n_updates, step)
        row_metrics: list[dict] = []
        minibatch_metrics: dict[str, float] = {}
        loss_sum, norms = 0.0, []
        for k, part in enumerate(parts):
            if not part:
                continue
            trials = _step_trial_count([{"position_ids": micro_batches[i]["position_ids"],
                                         "loss_mask": prepared[i]["loss_mask"][None, :micro_batches[i]["loss_mask"].shape[1]],
                                         "trial_idx": micro_batches[i].get("trial_idx")} for i in part])
            scale = loss_scale
            if n_updates > 1 or dropped["samples"]:
                if config.loss.variant == "gspo":
                    scale = float(max(trials, 1))
                else:
                    scale = float(max(sum(int(prepared[i]["loss_mask"].sum()) for i in part), 1))
            part_metrics, part_loss = self._dispatch_pp_update(
                prepared, part, scale, opt_config, n_updates * step + k, turn_acc, reuse_forward, step)
            row_metrics += [m for _, m in part_metrics]
            loss_sum += part_loss
            norms.append(float(self.trainer.dispatch_pp_last_grad_norm()))
            if n_updates > 1:
                minibatch_metrics.update(_minibatch_summary(prepared, part_metrics, k + 1, trials, norms[-1]))
        # Over all of the step's rows, not the last one's.
        self._diag_metrics = _combine_row_metrics(row_metrics)
        self._diag_metrics.update(minibatch_metrics)
        self._diag_metrics.update(engine_metrics)
        if version is not None and getattr(config, "max_policy_lag", None) is not None:
            self._diag_metrics.update({"offpolicy_dropped_samples": dropped["samples"],
                                       "offpolicy_dropped_tokens": dropped["tokens"],
                                       "unversioned_samples": dropped["unversioned"]})
        norm = norms[-1] if len(norms) == 1 else (float(np.mean(norms)) if norms else 0.0)
        return {"loss": loss_sum / max(len(rows), 1), "norm": norm}

    def _dispatch_pp_update(self, prepared, rows, loss_scale: float, opt_config, step_idx: int, turn_acc,
                            reuse_forward: bool, step: int):
        """One optimizer update (Adam step index step_idx) over rows, in as many dispatch calls as host memory
        needs. Returns each row's (index, metrics) and the summed loss."""
        seq_len = self.config.sequence_len
        groups = [[rows[j] for j in g] for g in self._dispatch_pp_call_groups([prepared[i] for i in rows], step)]
        row_metrics: list[tuple[int, dict]] = []
        loss_sum = 0.0
        for g, call in enumerate(groups):
            M = len(call)
            inputs = np.ascontiguousarray(np.concatenate([prepared[i]["input"] for i in call], axis=0))
            targets = np.ascontiguousarray(np.concatenate([prepared[i]["targets"] for i in call], axis=0))
            if self.config.teacher_from_base:
                # The base model's log-probs of the same rows (LoRA delta off), as the teacher of the KL anchor.
                # Before the policy pass, whose boundaries the train step takes.
                base_rows = self.trainer.dispatch_pp_forward_logprobs_multigpu(
                    inputs, targets, self._dpp_los, self._dpp_his, M, keep_boundaries=False, base_model=True
                )
                for j, i in enumerate(call):
                    prepared[i]["teacher"] = unshift_to_logical(
                        np.asarray(base_rows[j, :seq_len], dtype=np.float32), prepared[i]["sample_ranges"]
                    )
            logprob_rows = self.trainer.dispatch_pp_forward_logprobs_multigpu(
                inputs, targets, self._dpp_los, self._dpp_his, M, keep_boundaries=reuse_forward
            )

            custom_dloss = np.zeros((M, seq_len), dtype=np.float32)
            for j, i in enumerate(call):
                p = prepared[i]
                # Un-shift from target-slot layout to logical layout (see
                # _diagnostic_micro_step for why this is required).
                trainer_lp = unshift_to_logical(
                    np.asarray(logprob_rows[j, :seq_len], dtype=np.float32), p["sample_ranges"]
                )

                grads, metrics = compute_grpo_per_token_grads(
                    trainer_logprobs=trainer_lp,
                    inference_logprobs=p["inference"],
                    advantages=p["advantages"],
                    loss_mask=p["loss_mask"].astype(bool),
                    loss_config=self.config.loss,
                    sample_ranges=p["sample_ranges"],
                    teacher_logprobs=p["teacher"],
                )
                row_metrics.append((i, metrics))

                if turn_acc is not None and p["turn_ids"] is not None:
                    reference_lp = p["teacher"] if p["teacher"] is not None else p["inference"]
                    turn_acc.update(
                        turn_ids=p["turn_ids"],
                        loss_mask=p["loss_mask"].astype(bool),
                        per_token_kl=trainer_lp - reference_lp,
                        per_token_loss=grads,
                        sample_ranges=p["sample_ranges"],
                    )

                custom_dloss[j] = shift_to_target(grads, p["sample_ranges"])
            custom_dloss /= loss_scale

            loss_sum += M * float(
                self.trainer.dispatch_pp_train_step_multigpu(
                    inputs,
                    targets,
                    self._dpp_los,
                    self._dpp_his,
                    opt_config,
                    step_idx,
                    False,
                    M,
                    custom_dloss,
                    reuse_forward=reuse_forward,
                    zero_grads=g == 0,
                    apply_update=g == len(groups) - 1,
                )
            )
        return row_metrics, loss_sum

    def _dispatch_pp_score(self, prepared, rows, step: int) -> dict[int, np.ndarray]:
        """The trainer's log-probs of rows at the current weights (logical layout), in dispatch calls; no boundaries
        are kept, so a following update's own log-prob pass is unaffected."""
        seq_len = self.config.sequence_len
        out: dict[int, np.ndarray] = {}
        for g in self._dispatch_pp_call_groups([prepared[i] for i in rows], step):
            call = [rows[j] for j in g]
            inputs = np.ascontiguousarray(np.concatenate([prepared[i]["input"] for i in call], axis=0))
            targets = np.ascontiguousarray(np.concatenate([prepared[i]["targets"] for i in call], axis=0))
            lp = self.trainer.dispatch_pp_forward_logprobs_multigpu(
                inputs, targets, self._dpp_los, self._dpp_his, len(call), keep_boundaries=False
            )
            for j, i in enumerate(call):
                out[i] = unshift_to_logical(np.asarray(lp[j, :seq_len], dtype=np.float32), prepared[i]["sample_ranges"])
        return out

    def _drop_off_policy_samples(self, prepared, micro_batches, version: int | None) -> dict[str, int]:
        """max_policy_lag: clear the loss mask of every sample whose trained tokens were sampled by several policy
        versions, by one older than `version` by more than the lag, or partly by an unknown one. A sample with no
        versions at all is kept and counted as unversioned."""
        counts = {"samples": 0, "tokens": 0, "unversioned": 0}
        lag = getattr(self.config, "max_policy_lag", None)
        if lag is None or version is None:
            return counts
        for p, mb in zip(prepared, micro_batches):
            mask = p["loss_mask"]
            ids = mb.get("policy_version")
            ids = ids.flatten() if ids is not None else None
            for start, end in p["sample_ranges"]:
                trained = mask[start:end].astype(bool)
                if not trained.any():
                    continue
                vs = ids[start:end][trained] if ids is not None else np.array([], np.int32)
                if not len(vs) or (vs < 0).all():
                    counts["unversioned"] += 1
                    continue
                distinct = set(int(v) for v in vs)
                if len(distinct) > 1 or not version - lag <= distinct.pop() <= version:
                    counts["samples"] += 1
                    counts["tokens"] += int(trained.sum())
                    mask[start:end] = 0
        if counts["samples"]:
            logger.warning(f"max_policy_lag {lag}: dropped {counts['samples']} samples ({counts['tokens']} loss tokens) "
                           f"not sampled by policy version {version - lag}..{version} alone")
        return counts

    def _minibatch_parts(self, prepared, rows, n_parts: int, step: int) -> list[list[int]]:
        """Rows into n_parts mini-batches of whole GRPO groups, or of whole trials where rows carry no group_idx.
        A row's group and trial are those of its first loss token; a row without a trial_idx is a trial of its own.
        The units are shuffled with a seed per step and dealt round-robin, so the mini-batch size follows the batch."""
        units: dict[object, list[int]] = {}
        for i in rows:
            first = int(np.flatnonzero(prepared[i]["loss_mask"])[0])
            gids, tids = prepared[i].get("group_idx"), prepared[i].get("trial_idx")
            if gids is not None and int(gids[first]) >= 0:
                key = ("group", int(gids[first]))
            elif tids is not None and int(tids[first]) >= 0:
                key = ("trial", int(tids[first]))
            else:
                key = ("row", i)
            units.setdefault(key, []).append(i)
        keys = list(units)
        random.Random(f"{getattr(self.config, 'train_seed', 0)}:{step}").shuffle(keys)
        parts: list[list[int]] = [[] for _ in range(n_parts)]
        for q, key in enumerate(keys):
            parts[q % n_parts] += units[key]
        return [sorted(p) for p in parts]

    def _dispatch_pp_call_groups(self, prepared, step: int) -> list[list[int]]:
        """Split a step's rows into dispatch calls that fit host memory.

        A call holds its rows' stage boundaries (and the log-prob pass's chunk states) on the host until its
        training step ends. So the calls take consecutive rows, about equal in tokens, each at most a budget:
        SUROGATE_DPP_CALL_TOKENS, or else half the host's available memory at
        SUROGATE_DPP_HOST_BYTES_PER_TOKEN bytes per token. A row counts the windows up to its last target, as the
        staged passes run them.
        """
        seq_len = self.config.sequence_len
        window = self.config.trainer_seq_len
        tokens = []
        for p in prepared:
            if window >= seq_len:
                tokens.append(seq_len)
                continue
            valid = np.flatnonzero(p["targets"][0] >= 0)
            tokens.append((int(valid[-1]) // window + 1 if valid.size else 1) * window)
        env = os.environ.get("SUROGATE_DPP_CALL_TOKENS")
        if env:
            budget = max(1, int(env))
        else:
            available = _host_available_bytes()
            per_token = float(os.environ.get("SUROGATE_DPP_HOST_BYTES_PER_TOKEN", _DPP_HOST_BYTES_PER_TOKEN))
            budget = max(1, int(0.5 * available / per_token)) if available else sum(tokens)
        total = sum(tokens)
        calls = max(1, -(-total // budget))
        target = total / calls
        groups, cur, cur_tokens = [], [], 0
        for i, n in enumerate(tokens):
            if cur and cur_tokens + n > budget:
                groups.append(cur)
                cur, cur_tokens = [], 0
            cur.append(i)
            cur_tokens += n
            if cur_tokens >= target and len(groups) < calls - 1:
                groups.append(cur)
                cur, cur_tokens = [], 0
        if cur:
            groups.append(cur)
        if len(groups) > 1:
            logger.info(
                f"dispatch-PP step {step}: {len(prepared)} rows, {total} tokens in {len(groups)} calls "
                f"(at most {budget} tokens each): " + ", ".join(str(sum(tokens[i] for i in g)) for g in groups)
            )
        return groups

    def _write_turn_rows(self, step: int, orch_step: int, turn_acc) -> None:
        """Append per-turn detail for this step to turn_stats.jsonl (for plotting)."""
        rows = turn_acc.as_rows()
        if not rows:
            return
        self._turn_rows_path.parent.mkdir(parents=True, exist_ok=True)
        with self._turn_rows_path.open("a") as fh:
            for row in rows:
                fh.write(json.dumps({"step": step, "orch_step": orch_step, **row}) + "\n")

    def _diagnostic_micro_step(
        self,
        *,
        turn_acc,
        turn_ids,
        input_step,
        targets_step,
        pos_step,
        temp_step,
        inference_padded,
        advantages_padded,
        loss_mask_padded,
        teacher_padded,
        sample_ranges,
        loss_scale: float,
        seq_len: int,
    ) -> None:
        """Micro-step that also records turn-resolved statistics.

        Decomposes the fused native step into forward -> Python loss -> backward
        so per-token trainer logprobs become visible. The gradients are intended
        to be identical to ``step_grpo_native``; the only cost is the Python
        round trip on the [1, T] logprob buffer.

        Not directly asserted anywhere. The closest evidence is
        ``tests/grpo/test_native_parity.py::test_the_cuda_kernel_matches_the_python_reference_metrics``
        (needs a GPU), which compares the kernel's *metrics* against the Python
        reference on the same batch -- strong evidence the two implementations
        agree, but not a gradient-level assertion, and not this decomposition.
        """
        logprobs = self.trainer.forward_for_grpo(input_step, targets_step, pos_step, temp_step)

        # forward_for_grpo returns the CE loss buffer negated, so it is in TARGET
        # slot layout: buffer[t] = log p(input_ids[t+1]). The Python loss works in
        # logical token layout (aligned with loss_mask / inference_logprobs), so
        # un-shift within each packed sample. This is the exact inverse of the
        # shift applied to the gradients below, and mirrors how the native kernel
        # reads losses[out_idx] as the logprob of logical token out_idx+1.
        trainer_lp = unshift_to_logical(np.asarray(logprobs[0, :seq_len], dtype=np.float32), sample_ranges)

        loss_mask_bool = loss_mask_padded.astype(bool)
        per_token_grads, metrics = compute_grpo_per_token_grads(
            trainer_logprobs=trainer_lp,
            inference_logprobs=inference_padded,
            advantages=advantages_padded,
            loss_mask=loss_mask_bool,
            loss_config=self.config.loss,
            sample_ranges=sample_ranges,
            teacher_logprobs=teacher_padded,
        )

        # Per-token reverse-KL contribution, k1 estimator: log pi_S - log pi_T.
        #
        # Rollouts are sampled on-policy from pi_S, so E[k1] = KL(pi_S || pi_T)
        # exactly — this is the quantity TurnOPD's per-turn diagnostics are
        # defined on, and the same log-ratio this stack already uses as the OPD
        # reward (teacher_tau * (teacher_lp - trainer_lp)).
        #
        # Do NOT use the k3 estimator exp(r)-r-1 here. It is also unbiased, but
        # its variance explodes: an undertrained student against a much larger
        # teacher produces occasional 10-15 nat gaps, and exp() lets a handful of
        # tokens dominate every per-turn mean (observed: "mean KL" of 2.4e6).
        reference_lp = teacher_padded if teacher_padded is not None else inference_padded
        per_token_kl = trainer_lp - reference_lp

        if turn_ids is not None:
            assert turn_ids.shape == loss_mask_bool.shape, (
                f"turn_ids {turn_ids.shape} must be padded to seq_len like loss_mask {loss_mask_bool.shape}"
            )
            turn_acc.update(
                turn_ids=turn_ids,
                loss_mask=loss_mask_bool,
                per_token_kl=per_token_kl,
                per_token_loss=per_token_grads,
                sample_ranges=sample_ranges,
            )

        # Shift into the target layout the LM-head backward expects: the gradient
        # for logical token t is written at slot t-1 within its own sample.
        shifted = shift_to_target(per_token_grads, sample_ranges).reshape(1, seq_len)
        shifted /= loss_scale

        ngpu = self.config.gpus
        grads_step = np.ascontiguousarray(np.tile(shifted, (ngpu, 1)) if ngpu > 1 else shifted)
        self.trainer.backward_grpo(grads_step)

        self._diag_metrics = metrics

    def _setup_data(self, start_step: int = 0):
        """Set up data loader and optionally packer (master only)."""
        config = self.config

        # Build transport config
        if config.transport_type == "zmq":
            from surogate.core.config.grpo_orch_config import ZMQTransportConfig

            transport_config = ZMQTransportConfig({})
        else:
            from surogate.core.config.grpo_orch_config import FileSystemTransportConfig

            transport_config = FileSystemTransportConfig({})

        # dp_rank = 0 for single-node (all GPUs on same node share data)
        dp_rank = 0
        dp_world_size = 1  # Surogate handles multi-GPU internally

        # Initialize MultiRunManager singleton (required before packer)
        from surogate.grpo.packer import init_multi_run_manager, setup_grpo_packer

        init_multi_run_manager(output_dir=config.output_dir)

        # Setup packer on master (packs TrainingBatch -> MicroBatch)
        tokenizer = config.tokenizer
        self.packer = setup_grpo_packer(
            dp_world_size=dp_world_size,
            seq_len=config.sequence_len,
            pad_to_multiple_of=config.pad_to_multiple_of,
            tokenizer=tokenizer,
            transport_config=transport_config,
            start_step=start_step,
        )
        # chunked GRPO: no packed-doc isolation in chunked training attention
        self.packer.single_sample_bins = bool(getattr(config, 'single_sample_bins', False))
        if self.phase_controller is not None:
            self.packer.check_cancelled = self.phase_controller.check_cancelled

        # Setup data loader (receives packed MicroBatches)
        self.data_loader = GRPODataLoader(
            output_dir=config.output_dir,
            dp_rank=dp_rank,
            start_step=start_step,
            transport_config=transport_config,
        )

    def train(self):
        """Main GRPO training loop."""
        config = self.config
        max_steps = config.max_steps

        # start_step comes from checkpoint resume (next batch to train);
        # it drives the packer (which batch to pack next), the data loader
        # (which batch to read), and the internal step counter (save cadence
        # + LR). All three must agree or a restart re-trains from batch 0.
        self._setup_data(start_step=self.start_step)

        logger.info("Starting GRPO training loop")
        logger.info(f"  Model: {config.model}")
        logger.info(f"  GPUs: {config.gpus}")
        logger.info(f"  Sequence length: {config.sequence_len}")
        logger.info("  Gradient accumulation: dynamic (from packer, no fixed cap)")
        logger.info(f"  Learning rate: {config.learning_rate}")
        logger.info(f"  LoRA: enabled={config.lora}, rank={config.lora_rank}, alpha={config.lora_alpha}")
        logger.info(f"  Recipe: {config.recipe}")
        logger.info(f"  Optimizer: {config.optimizer}")
        logger.info(
            f"  Loss: kl_tau={config.loss.kl_tau}, adv_tau={config.loss.adv_tau}, "
            f"ipo_mask_low={config.loss.ipo_mask_low}, ipo_mask_high={config.loss.ipo_mask_high}"
        )
        logger.info(f"  Doc masking: {config.doc_masking}")
        if config.noise_scheduler and config.noise_scheduler.enabled:
            ns = config.noise_scheduler
            logger.info(
                f"  QeRL noise: sigma_start={ns.sigma_start}, sigma_end={ns.sigma_end}, num_stages={ns.num_stages}"
            )
        if max_steps > 0:
            logger.info(f"  Max steps (orchestrator): {max_steps}")
        else:
            logger.info("  Running indefinitely (waiting for orchestrator)")

        # Internal trainer step (one per grad_accum chunk, for LR schedule +
        # logging). Starts at the resume point so save cadence and metrics
        # continue the same sequence instead of restarting at 0.
        step = self.start_step
        # Trainer-owned batch counter (2026-07-29). mrm.progress[0].step is
        # initialized from the ORCHESTRATOR's checkpoints on run discovery,
        # which runs ahead of a resumed trainer by up to max_async_level —
        # reading it here misnames weight broadcasts after a restart (e.g.
        # ckpt-5 weights emitted as step_9). start_step + packs_done is
        # byte-identical to the old value on fresh runs (0 + N) and correct
        # on resume: the first iteration re-emits the checkpoint weights
        # under the resume step, unblocking an orchestrator already waiting
        # on that broadcast.
        packs_done = 0
        while True:
            if self.phase_controller is not None:
                self.phase_controller.check_cancelled()
            orch_step = self.start_step + packs_done

            # 1. Broadcast weights (after first orchestrator step)
            if orch_step > 0:
                self.broadcast.broadcast(self.trainer, orch_step)
                self.broadcast.cleanup(orch_step)

            # Check if we've reached max steps
            if 0 < max_steps <= orch_step:
                logger.info(f"Reached max steps ({max_steps}), stopping")
                break

            # 2. Pack and wait for batch — packer increments progress[0].step
            self.packer.pack()
            packs_done += 1
            self.data_loader.wait_for_batch()

            # 3. Get micro-batches
            micro_batches = self.data_loader.get_batch()
            if not micro_batches:
                logger.warning("No micro-batches received, retrying...")
                continue

            if self.phase_controller is not None:
                self.phase_controller.begin_training(orch_step)

            # Accumulate ALL micro-batches from one pack into a single optimizer step.
            # No fixed gradient_accumulation_steps — the count is determined dynamically by the packer each step.
            seq_len = config.sequence_len
            n_mb = len(micro_batches)

            # Tell the C++ engine how many micro-steps this optimizer step has.
            self.trainer.set_grad_accumulation(n_mb)

            # Divide total loss by the sum of loss_mask
            # across all micro-batches in this optimizer step.
            loss_tokens = int(sum(int(mb["loss_mask"].sum()) for mb in micro_batches))
            loss_scale = max(loss_tokens, 1)
            if config.loss.variant == "gspo":
                # GSPO weighs sequences, not tokens: its per-token gradients already carry 1 / |y_i|, so the step
                # divides by its trial count (the mean over the G responses of a group, over all of the step's).
                loss_scale = max(_step_trial_count(micro_batches), 1)
            self._check_teacher_rows(micro_batches)

            step_start = time.time()

            # Note: loss_scale normalization is applied explicitly to per-token grads
            # (loss = total_loss / loss_scale).

            turn_acc = TurnAccumulator() if config.turn_diagnostics else None

            lr = self.lr_schedule.get_lr(orch_step)
            opt_config = _surogate.OptimizerConfig(
                optimizer=config.optimizer,
                learning_rate=lr,
                weight_decay=config.weight_decay,
                grad_clip=config.max_grad_norm,
                adamw_beta1=config.adamw_beta1,
                adamw_beta2=config.adamw_beta2,
                adamw_epsilon=config.adamw_epsilon,
            )

            if self._dispatch_pp and not self._r3_warned_pp and any(
                    mb.get("routed_experts") is not None for mb in micro_batches):
                logger.warning("routing replay rows arrived but dispatch-PP does not replay them yet; "
                               "this run trains with the trainer's own MoE routing")
                self._r3_warned_pp = True
            if self._dispatch_pp and any(mb.get("images") for mb in micro_batches):
                raise ValueError("dispatch_pp GRPO does not train on image prompts")
            if self._dispatch_pp:
                # dispatch-PP folds forward+backward+optimizer into one staged pass
                # over all micro-batches, so it replaces both the loop below and the
                # update_with_config call further down.
                expected_loss_scale = loss_scale
                # The batch for orch_step was sampled by the weights broadcast as step_<orch_step>: its policy version.
                result = self._dispatch_pp_step(micro_batches, float(loss_scale), opt_config, step, turn_acc,
                                                version=orch_step)
                step_metrics = dict(self._diag_metrics or {})
                step_time = time.time() - step_start
                self._log_step(
                    step=step,
                    orch_step=orch_step,
                    step_metrics=step_metrics,
                    result=result,
                    lr=lr,
                    n_mb=n_mb,
                    expected_loss_scale=expected_loss_scale,
                    step_time=step_time,
                    turn_acc=turn_acc,
                )
                if config.save_steps > 0 and step > 0 and step % config.save_steps == 0 and config.checkpoint_dir:
                    logger.info(f"Saving checkpoint at step {step}...")
                    self.trainer.save_checkpoint(config.checkpoint_dir, step)
                step += 1
                continue

            # 4. Process each micro-batch (gradients accumulate in C++)
            for mb in micro_batches:
                # Original micro-batch data
                orig_input_ids = mb["input_ids"]  # [1, T_mb]
                orig_position_ids = mb["position_ids"]  # [1, T_mb]
                orig_targets = mb["targets"]  # [1, T_mb]
                advantages_flat = mb["advantages"].flatten()
                inference_lp = mb["inference_logprobs"].flatten()
                loss_mask_flat = mb["loss_mask"].flatten()
                temps_flat = mb["temperatures"].flatten()

                teacher_lp = None
                if mb["teacher_logprobs"] is not None:
                    teacher_lp = mb["teacher_logprobs"].flatten()

                T_actual = orig_input_ids.shape[1]
                ngpu = config.gpus

                # Find sample boundaries for per-sample logprob/gradient shifting
                pos_flat = orig_position_ids.flatten()
                sample_ranges = _find_sample_boundaries(pos_flat)

                # --- Build logprob targets (global next-token shift across packed sequence) ---
                # shift_tensor_left on the packed input.
                logprob_targets = np.full((1, seq_len), -100, dtype=np.int32)
                logprob_targets[0, :T_actual] = orig_targets[0, :T_actual]

                # Pad inputs to seq_len. Always pad position_ids sequentially
                # from the last real position so RoPE resets are preserved.
                input_padded = np.zeros((1, seq_len), dtype=np.int32)
                input_padded[0, :T_actual] = orig_input_ids[0, :T_actual]
                pos_padded = np.zeros((1, seq_len), dtype=np.int32)
                pos_padded[0, :T_actual] = orig_position_ids[0, :T_actual]
                if T_actual < seq_len:
                    last_pos = int(pos_padded[0, T_actual - 1])
                    pos_padded[0, T_actual:] = np.arange(
                        last_pos + 1, last_pos + 1 + seq_len - T_actual, dtype=np.int32
                    )
                temp_padded = np.ones((1, seq_len), dtype=np.float32)
                temp_padded[0, :T_actual] = temps_flat[:T_actual]

                # --- Build backward targets with loss mask applied ---
                # Mask out prompt tokens so CE forward produces 0 (= logprob 0) for them.
                # This target array is used for BOTH forward (logprob extraction) and backward.
                targets_padded = logprob_targets.copy()
                tmask = loss_mask_flat[:T_actual].astype(bool)
                tmask_shifted = np.zeros_like(tmask)
                if T_actual > 1:
                    tmask_shifted[:-1] = tmask[1:]
                targets_padded[0, :T_actual][~tmask_shifted] = -100

                # Tile for multi-GPU before forward (forward_for_grpo uses same layout as step_with_custom_loss)
                input_step = input_padded
                pos_step = pos_padded
                temp_step = temp_padded
                targets_step = targets_padded
                if ngpu > 1:
                    input_step = np.tile(input_padded, (ngpu, 1))
                    pos_step = np.tile(pos_padded, (ngpu, 1))
                    targets_step = np.tile(targets_padded, (ngpu, 1))
                    temp_step = np.tile(temp_padded, (ngpu, 1))

                inference_padded = np.zeros(seq_len, dtype=np.float32)
                inference_padded[:T_actual] = inference_lp[:T_actual]
                advantages_padded = np.zeros(seq_len, dtype=np.float32)
                advantages_padded[:T_actual] = advantages_flat[:T_actual]
                loss_mask_padded = np.zeros(seq_len, dtype=np.uint8)
                loss_mask_padded[:T_actual] = loss_mask_flat[:T_actual].astype(np.uint8)
                # Turn ids must be padded to seq_len like every other per-token
                # array; padding belongs to no turn.
                turn_ids_padded = None
                if mb.get("turn_ids") is not None:
                    turn_ids_padded = np.full(seq_len, -1, dtype=np.int32)
                    turn_ids_flat = mb["turn_ids"].flatten()
                    turn_ids_padded[:T_actual] = turn_ids_flat[:T_actual]
                teacher_padded = None
                if teacher_lp is not None:
                    teacher_padded = np.zeros(seq_len, dtype=np.float32)
                    teacher_padded[:T_actual] = teacher_lp[:T_actual]

                sample_starts = np.asarray([start for start, _ in sample_ranges], dtype=np.int32)
                sample_ends = np.asarray([end for _, end in sample_ranges], dtype=np.int32)

                pos_step = self._set_visual_inputs(mb, input_padded, pos_padded, sample_ranges, ngpu, pos_step)
                self._r3_set_rows(mb, seq_len, ngpu)

                if turn_acc is not None:
                    self._diagnostic_micro_step(
                        turn_acc=turn_acc,
                        turn_ids=turn_ids_padded,
                        input_step=input_step,
                        targets_step=targets_step,
                        pos_step=pos_step,
                        temp_step=temp_step,
                        inference_padded=inference_padded,
                        advantages_padded=advantages_padded,
                        loss_mask_padded=loss_mask_padded,
                        teacher_padded=teacher_padded,
                        sample_ranges=sample_ranges,
                        loss_scale=float(loss_scale),
                        seq_len=seq_len,
                    )
                    self._r3_after_micro_step()
                    continue

                self.trainer.step_grpo_native(
                    input_step,
                    targets_step,
                    inference_padded,
                    advantages_padded,
                    loss_mask_padded,
                    sample_starts,
                    sample_ends,
                    position_ids=pos_step,
                    temperatures=temp_step,
                    teacher_logprobs=teacher_padded,
                    loss_scale=float(loss_scale),
                    ipo_mask_low=float(config.loss.ipo_mask_low),
                    ipo_mask_high=float(config.loss.ipo_mask_high),
                    adv_tau=float(config.loss.adv_tau),
                    teacher_tau=float(config.loss.teacher_tau),
                    kl_tau=float(config.loss.kl_tau),
                    ratio_clip=float(config.loss.ratio_clip),
                )
                self._r3_after_micro_step()

            self._r3_step_summary = self._r3_end_step()

            # 5. Optimizer step — one per orchestrator step (lr/opt_config built above)
            expected_loss_scale = loss_scale

            # A step without a single loss token has nothing to learn from:
            # every per-token gradient is zero, yet AdamW would still move the
            # policy along its momentum. Never apply such a step: flush it
            # through the normal optimizer path at lr=0 so state resets without
            # moving the policy.
            #
            # The key is the step's own loss-token total — the number the
            # gradients are normalized by — and not the engine's
            # ValidTokenCount. This guard used to read that count, which in
            # chunked GRPO is the chunk-0 count of the LAST micro-batch
            # (per-invocation loss-buffer zeroing x reverse chunk order): it is
            # 0 whenever that sample's prompt fills chunk 0, so on agentic data
            # the guard discarded every step (issue #264). The native step no
            # longer scales gradients by that count either.
            if loss_tokens == 0 and n_mb > 0:
                logger.error(
                    f"no loss tokens in {n_mb} micro-batches — nothing to learn from; "
                    f"applying ZERO-LR update to flush gradients without moving the policy")
                opt_config = _surogate.OptimizerConfig(
                    optimizer=config.optimizer,
                    learning_rate=0.0,
                    weight_decay=0.0,
                    grad_clip=config.max_grad_norm,
                    adamw_beta1=config.adamw_beta1,
                    adamw_beta2=config.adamw_beta2,
                    adamw_epsilon=config.adamw_epsilon,
                )

            result = self.trainer.update_with_config(opt_config, step)
            # The diagnostic path computes the loss in Python, so the native
            # accumulator is empty — use the Python metrics from the last
            # micro-batch instead.
            if turn_acc is not None:
                step_metrics = dict(self._diag_metrics or {})
            else:
                step_metrics = dict(self.trainer.get_grpo_native_metrics())

            step_time = time.time() - step_start

            self._log_step(
                step=step, orch_step=orch_step, step_metrics=step_metrics, result=result, lr=lr,
                n_mb=n_mb, expected_loss_scale=expected_loss_scale,
                step_time=step_time, turn_acc=turn_acc,
            )

            # 7. Checkpointing
            if self.phase_controller is not None:
                self.phase_controller.save_checkpoint(self.trainer, orch_step + 1)
            elif config.save_steps > 0 and step > 0 and step % config.save_steps == 0 and config.checkpoint_dir:
                logger.info(f"Saving checkpoint at step {step}...")
                self.trainer.save_checkpoint(config.checkpoint_dir, step)

            step += 1

        # Final weight broadcast
        # Same trainer-owned counter as the loop, so a resumed run does not
        # publish the final weights under an orchestrator step number.
        self.broadcast.broadcast(self.trainer, self.start_step + packs_done)

        # Save final adapter/model
        output_path = Path(config.output_dir)
        if config.lora:
            adapter_dir = output_path / "final_adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            self.trainer.export_adapter(str(adapter_dir))
            logger.info(f"Final LoRA adapter saved to {adapter_dir}")

            if config.merge_adapter:
                from surogate.utils.adapter_merge import merge_adapter

                # merge_adapter creates the directory once the merge succeeds
                merged_dir = output_path / "final_merged"
                try:
                    merge_adapter(
                        base_model_path=config.model_dir,
                        adapter_path=str(adapter_dir),
                        output_path=str(merged_dir),
                        max_shard_size="5GB",
                        cpu_offload=True,
                    )
                    self._copy_tokenizer_files(config.model_dir, str(merged_dir))
                    logger.info(f"Merged model saved to {merged_dir}")
                except Exception as e:
                    logger.error(f"Failed to merge adapter: {e}")
                    import traceback

                    logger.error(f"Traceback:\n{traceback.format_exc()}")
        else:
            model_dir = output_path / "final_model"
            model_dir.mkdir(parents=True, exist_ok=True)
            self.trainer.export_model(str(model_dir))
            self._copy_tokenizer_files(config.model_dir, str(model_dir))
            logger.info(f"Final model saved to {model_dir}")

        logger.info(f"GRPO training complete after {step} steps")

    def close(self):
        if self.metrics_writer is not None:
            self.metrics_writer.close()
            self.metrics_writer = None


def grpo_train(config: GRPOTrainConfig):
    """Entry point for GRPO training."""
    trainer = GRPOTrainer(config)
    try:
        trainer.train()
    finally:
        trainer.close()
