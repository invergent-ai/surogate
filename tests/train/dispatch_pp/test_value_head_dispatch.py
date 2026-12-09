"""Value-head mode (PPO critic) under dispatch-PP matches the one-GPU path.

The critic's values come from the lm-head op of the loss-owning stage, and its per-token gradient dL/dv enters there
as the custom d_loss. Against a one-GPU trainer on the same mini model, LoRA (the critic body) and head: the scored
values, the head's weight gradient and the LoRA gradients of every block agree.
"""

import gc
import json
import re
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sg = pytest.importorskip("surogate._surogate")

from surogate.dsl.ir_builder import build_dsl_ir_for_model
from surogate.utils.hf import get_model_weights_path
from tests.test_onboarding_qwen3 import (
    BATCH,
    NUM_LAYERS,
    SEQ_LEN,
    make_inputs,
    prepare_mini_model,
    resolve_model_path,
)

_NGPU = 2
_MIN_FREE_BYTES = 6 * 1024**3


def _enough_free_gpus():
    if torch.cuda.device_count() < _NGPU:
        return False
    for i in range(_NGPU):
        free, _ = torch.cuda.mem_get_info(i)
        if free < _MIN_FREE_BYTES:
            return False
    return True


pytestmark = [pytest.mark.gpu, pytest.mark.slow, pytest.mark.skipif(
    not _enough_free_gpus(), reason=f"needs {_NGPU} GPUs each with >= {_MIN_FREE_BYTES // 1024**3} GiB free"
)]


def _model_dir():
    snapshot = resolve_model_path()
    if snapshot is None:
        pytest.skip("Qwen3 weights not found. Set QWEN3_MODEL_PATH or cache Qwen/Qwen3-0.6B.")
    return prepare_mini_model(snapshot)


def _build_trainer(model_dir, ngpu):
    cfg = sg.PretrainedConfig.from_pretrained(str(model_dir), "bf16")
    opts = sg.RuntimeOptions(
        offload_residual=False,
        use_cuda_graphs=False,
        offload_master=False,
        offload_grads=False,
        offload_optimizer=False,
        shard_gradients=False,
        use_zero_copy=False,
    )
    opts.dsl_ir_json = build_dsl_ir_for_model(str(model_dir))
    trainer = sg.SurogateTrainer(
        ngpu=ngpu,
        config=cfg,
        options=opts,
        batch_size=BATCH,
        seq_len=SEQ_LEN,
        grad_accum=1,
        memcpy_all_gather=True,
        memcpy_send_recv=True,
        lora_config=sg.LoRAAdapterConfig(rank=8, alpha=16, dropout=0, dtype="fp32", target_modules=["all"]),
        qlora_config=None,
    )
    trainer.import_weights(get_model_weights_path(str(model_dir)))
    return trainer


def _block_grads(trainer, stages):
    """LoRA gradients of the transformer blocks, each from the GPU whose stage [lo, hi] holds its layer (a fresh
    adapter has B = 0, so only the B matrices carry gradient)."""
    out = {}
    for gpu, (lo, hi) in stages.items():
        for name, t in trainer.get_lora_gradients(gpu).items():
            m = re.search(r"layers\.(\d+)\.", name)
            if m and lo <= int(m.group(1)) <= hi:
                out[name] = torch.from_dlpack(t).double().cpu().numpy().ravel().copy()
    return out


def _rel(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64)) / np.linalg.norm(b))


def test_value_head_under_dispatch_pp_matches_one_gpu():
    model_dir = _model_dir()
    config = json.loads((Path(model_dir) / "config.json").read_text())
    hidden = config["hidden_size"]
    b = make_inputs(config["vocab_size"])
    x, y = b["inputs"], b["targets"]
    valid = y != -100
    rng = np.random.default_rng(20261209)
    w = (rng.standard_normal(hidden) * 0.05).astype(np.float32)
    g = np.zeros((BATCH, SEQ_LEN), np.float32)
    g[valid] = (rng.standard_normal(int(valid.sum())) / valid.sum()).astype(np.float32)

    # One GPU: values from the scoring path, the head gradient and the LoRA gradients of L = sum_t g_t v_t.
    tr = _build_trainer(model_dir, 1)
    tr.set_value_head(w)
    v_one = np.asarray(tr.compute_logprobs(x, y, use_lora=True))
    tr.step_with_custom_loss(x, y, g)
    dw_one = np.asarray(tr.take_value_head_grad(hidden))
    blocks_one = _block_grads(tr, {0: (0, NUM_LAYERS - 1)})
    del tr
    gc.collect()
    torch.cuda.empty_cache()

    # Dispatch-PP on 2 GPUs (2 stages): the same quantities.
    tr = _build_trainer(model_dir, _NGPU)
    cut = NUM_LAYERS // 2 - 1
    los, his = [0, cut + 1], [cut, NUM_LAYERS - 1]
    tr.set_value_head(w)
    v_pp = np.asarray(tr.dispatch_pp_forward_logprobs_multigpu(x, y, los, his, 1))
    opt = sg.OptimizerConfig.adamw(lr=0.0, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, grad_clip=1.0)
    tr.dispatch_pp_train_step_multigpu(x, y, los, his, opt, 0, False, 1, g, apply_update=False)
    dw_pp = np.asarray(tr.take_value_head_grad(hidden))
    blocks_pp = _block_grads(tr, {gpu: (lo, hi) for gpu, (lo, hi) in enumerate(zip(los, his))})
    del tr
    gc.collect()

    assert np.abs(v_one[valid]).mean() > 0.05, "the head reads no signal; the test cannot discriminate"
    assert _rel(v_pp[valid], v_one[valid]) <= 1e-2, (v_pp[valid][:4], v_one[valid][:4])
    assert _rel(dw_pp, dw_one) <= 2e-2
    assert set(blocks_pp) == set(blocks_one), sorted(set(blocks_pp) ^ set(blocks_one))[:4]
    names = sorted(blocks_one)
    a = np.concatenate([blocks_pp[n] for n in names])
    b = np.concatenate([blocks_one[n] for n in names])
    assert np.linalg.norm(b) > 0.0
    assert _rel(a, b) <= 2e-2, _rel(a, b)
