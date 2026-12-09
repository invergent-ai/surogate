"""PPO seeds move the trainer the right way: one real step on a tiny random Qwen3.5-MoE (the chunked-gradient
fixture), a fresh LoRA on every target.

* Actor (cross-entropy mode): `ppo_policy_loss(...).dloss` with a positive advantage on a set of tokens raises their
  log-probs, a negative advantage lowers them. Passing `.grad` (dL/dlogp) instead does the opposite: the check can
  tell the two apart.
* Critic (value-head mode): `value_loss(...).dloss` with returns above the current values raises those values.
"""

from __future__ import annotations

import numpy as np
import pytest

from surogate.grpo.ppo import ppo_policy_loss, value_loss

torch = pytest.importorskip("torch")
sg = pytest.importorskip("surogate._surogate", reason="needs the built extension")

pytestmark = [pytest.mark.gpu]

TOKENS = 64  # trained positions
LR = 1e-2


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from tests.train import test_sequence_chunks_gradients as chunks

    with pytest.MonkeyPatch.context() as env:
        env.setenv("SUROGATE_ROPE_MAX_SEQ", str(chunks.SEQ))
        model_dir = chunks._fixture(tmp_path_factory.mktemp("ppo_sign"))
        rng = np.random.default_rng(5)
        x = rng.integers(3, chunks.VOCAB - 12, size=(1, chunks.SEQ), dtype=np.int32)
        y = np.concatenate([x[:, 1:], np.full((1, 1), -100, np.int32)], axis=1).astype(np.int32)
        pos = np.sort(rng.choice(chunks.SEQ - 1, size=TOKENS, replace=False))
        yield chunks, model_dir, x, y, pos


def _step(chunks, model_dir, x, y, seed_fn, head=None):
    """Scores, seeds one step with seed_fn(scores), applies it, scores again: (before, after) on the trained tokens."""
    tr = chunks._trainer(sg, model_dir, chunks=1)
    if head is not None:
        tr.set_value_head(head)
    before = np.asarray(tr.compute_logprobs(x, y, use_lora=True), dtype=np.float64)[0]
    seed = np.ascontiguousarray(seed_fn(before)[None, :], dtype=np.float32)
    tr.step_with_custom_loss(x, y, seed)
    opt = sg.OptimizerConfig(optimizer="adamw", learning_rate=LR, weight_decay=0.0, grad_clip=0.0)
    tr.update_with_config(opt, 1)
    after = np.asarray(tr.compute_logprobs(x, y, use_lora=True), dtype=np.float64)[0]
    del tr
    return before, after


def _policy_seed(pos, advantage, use_grad=False):
    def seed(logp):
        adv = np.zeros_like(logp)
        adv[pos] = advantage
        w = np.zeros_like(logp)
        w[pos] = 1.0 / len(pos)
        res = ppo_policy_loss(logp, logp, adv, w, 0.2, 0.2)
        return res.grad if use_grad else res.dloss

    return seed


def test_actor_seed_raises_logp_for_positive_advantage(setup):
    chunks, model_dir, x, y, pos = setup
    b, a = _step(chunks, model_dir, x, y, _policy_seed(pos, +1.0))
    up = float((a[pos] - b[pos]).mean())
    b, a = _step(chunks, model_dir, x, y, _policy_seed(pos, -1.0))
    down = float((a[pos] - b[pos]).mean())
    b, a = _step(chunks, model_dir, x, y, _policy_seed(pos, +1.0, use_grad=True))
    wrong = float((a[pos] - b[pos]).mean())
    print({"positive": up, "negative": down, "positive_with_grad": wrong})
    assert up > 0 and down < 0, (up, down)
    assert wrong < 0, wrong  # dL/dlogp is the opposite seed


def test_critic_seed_raises_values_below_their_returns(setup):
    chunks, model_dir, x, y, pos = setup
    head = (np.random.default_rng(7).standard_normal(chunks.C) * 0.05).astype(np.float32)

    def seed(v):
        ret = v.copy()
        ret[pos] += 1.0
        w = np.zeros_like(v)
        w[pos] = 1.0 / len(pos)
        return value_loss(v, v, ret, w, 10.0).dloss

    b, a = _step(chunks, model_dir, x, y, seed, head=head)
    rise = float((a[pos] - b[pos]).mean())
    print({"value_rise": rise})
    assert np.abs(b[pos]).mean() > 1e-3, "the head reads no signal"
    assert rise > 0, rise
