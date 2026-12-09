"""PPO actor-critic host pieces (surogate/grpo/ppo.py): reduction weights, turn-based GAE, the clipped losses'
per-token gradients against finite differences, and the value head's AdamW against torch."""

from __future__ import annotations

import numpy as np
import pytest

from surogate.grpo.ppo import (
    ValueHead,
    explained_variance,
    ppo_policy_loss,
    tb_gae,
    token_weights,
    value_loss,
)


def test_token_weights_mean_per_group_then_over_groups():
    masks = [np.array([1, 1, 0, 1]), np.array([0, 1]), np.array([1, 1, 1, 1, 1])]
    groups = [7, 7, 3]  # group 7 = one trajectory split into two samples (3 + 1 tokens), group 3 = 5 tokens
    w = token_weights(masks, groups)
    np.testing.assert_allclose(w[0], [1 / 8, 1 / 8, 0, 1 / 8])
    np.testing.assert_allclose(w[1], [0, 1 / 8])
    np.testing.assert_allclose(w[2], [1 / 10] * 5)
    assert sum(x.sum() for x in w) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        token_weights(masks, groups[:2])
    # a fully masked group (a removed sample) still counts in the mean over groups, as the reference's step does
    w = token_weights(masks + [np.zeros(3)], groups + [9])
    np.testing.assert_allclose(w[2], [1 / 15] * 5)
    assert not w[3].any()
    assert sum(x.sum() for x in w) == pytest.approx(2 / 3)


def _episode(seed=0, n=12):
    rng = np.random.default_rng(seed)
    action = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1])[:n]
    turn_end = np.zeros(n, dtype=int)
    turn_end[[4, 8, 11]] = 1
    done = np.zeros(n, dtype=int)
    done[11] = 1
    rewards = np.zeros(n)
    rewards[[4, 8, 11]] = rng.normal(size=3)
    values = rng.normal(size=n)
    return values, rewards, action, turn_end, done


def test_tb_gae_gamma_lambda_one_is_reward_to_go_minus_value():
    values, rewards, action, turn_end, done = _episode()
    adv, ret = tb_gae(values, rewards, action, turn_end, done, 1.0, 1.0)
    idx = np.nonzero(action)[0]
    to_go = np.cumsum(rewards[idx][::-1])[::-1]
    np.testing.assert_allclose(adv[idx], to_go - values[idx], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ret[idx], to_go, rtol=0, atol=1e-12)
    assert np.all(adv[action == 0] == 0) and np.all(ret[action == 0] == 0)


def _gae_reference(values, rewards, action, turn_end, done, gamma, lam):
    """Explicit sums: A_j = sum_k (prod of g*l over the crossings between j and k) delta_k, over action tokens only."""
    idx = np.nonzero(action)[0]
    v, r, te, dn = values[idx], rewards[idx], turn_end[idx], done[idx]
    n = len(idx)
    g = np.where(te[:-1] == 1, gamma, 1.0).tolist() + [1.0]
    lm = np.where(te[:-1] == 1, lam, 1.0).tolist() + [1.0]
    delta = [r[j] + (g[j] * v[j + 1] if (j + 1 < n and not dn[j]) else 0.0) - v[j] for j in range(n)]
    a = np.zeros(n)
    for j in range(n):
        coef, total = 1.0, 0.0
        for k in range(j, n):
            total += coef * delta[k]
            if dn[k]:
                break
            coef *= g[k] * lm[k]
        a[j] = total
    out = np.zeros_like(values)
    out[idx] = a
    return out


@pytest.mark.parametrize("gamma,lam", [(1.0, 1.0), (0.9, 0.95), (0.5, 0.3)])
def test_tb_gae_matches_explicit_sums(gamma, lam):
    values, rewards, action, turn_end, done = _episode(seed=3)
    adv, ret = tb_gae(values, rewards, action, turn_end, done, gamma, lam)
    ref = _gae_reference(values, rewards, action, turn_end, done, gamma, lam)
    np.testing.assert_allclose(adv, ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ret[action == 1], (ref + values)[action == 1], rtol=0, atol=1e-12)


def test_tb_gae_nonterminal_tail_needs_bootstrap():
    values, rewards, action, turn_end, done = _episode()
    done[:] = 0
    with pytest.raises(ValueError, match="bootstrap"):
        tb_gae(values, rewards, action, turn_end, done)
    adv, _ = tb_gae(values, rewards, action, turn_end, done, 1.0, 1.0, bootstrap_value=0.5,
                    continuation_advantage=0.25)
    idx = np.nonzero(action)[0]
    to_go = np.cumsum(rewards[idx][::-1])[::-1] + 0.5 + 0.25
    np.testing.assert_allclose(adv[idx], to_go - values[idx], rtol=0, atol=1e-12)


def test_tb_gae_rejects_bad_masks():
    values, rewards, action, turn_end, done = _episode()
    bad = rewards.copy()
    bad[0] = 1.0  # reward on an observation token
    with pytest.raises(ValueError, match="action tokens"):
        tb_gae(values, bad, action, turn_end, done)
    te = turn_end.copy()
    te[0] = 1  # turn end on an observation token
    with pytest.raises(ValueError):
        tb_gae(values, rewards, action, te, done)
    with pytest.raises(ValueError):
        tb_gae(values, rewards, action, turn_end, done, gamma_turn=0.0)


def _fd(f, x, h=1e-6):
    out = np.zeros_like(x)
    for i in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        out[i] = (f(xp) - f(xm)) / (2 * h)
    return out


def test_policy_loss_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    n = 64
    old = rng.normal(size=n)
    logp = old + rng.normal(scale=0.5, size=n)  # ratios from ~0.2 to ~5: all clip regions
    adv = rng.normal(size=n)
    w = rng.uniform(0.1, 1.0, size=n)
    # keep away from the kinks so the finite difference is defined
    ratio = np.exp(logp - old)
    keep = (np.abs(ratio - 0.7) > 1e-3) & (np.abs(ratio - 6.0) > 1e-3)
    logp, old, adv, w = logp[keep], old[keep], adv[keep], w[keep]
    res = ppo_policy_loss(logp, old, adv, w, 0.3, 5.0)
    fd = _fd(lambda x: ppo_policy_loss(x, old, adv, w, 0.3, 5.0).loss, logp.copy())
    np.testing.assert_allclose(res.grad, fd, rtol=1e-4, atol=1e-7)
    assert 0 < res.clipfrac < w.sum()


def test_policy_loss_clip_regions_and_tie():
    old = np.zeros(4)
    logp = np.log(np.array([0.5, 7.0, 0.5, 1.0]))
    adv = np.array([-1.0, 1.0, 1.0, 2.0])
    res = ppo_policy_loss(logp, old, adv, np.ones(4), 0.3, 5.0)
    # ratio 0.5 < 0.7 with A < 0 and ratio 7 > 6 with A > 0: the clipped term wins, no gradient
    assert res.grad[0] == 0 and res.grad[1] == 0
    # ratio 0.5 with A > 0: the unclipped term wins (pessimistic max), gradient -ratio * A
    assert res.grad[2] == pytest.approx(-0.5)
    # ratio 1 (inside): both terms equal, gradient -ratio * A
    assert res.grad[3] == pytest.approx(-2.0)
    assert res.clipfrac == pytest.approx(2.0)


def test_value_loss_gradient_and_clip():
    rng = np.random.default_rng(2)
    n = 64
    old = rng.normal(size=n)
    v = old + rng.normal(scale=4.0, size=n)
    ret = rng.normal(size=n)
    w = rng.uniform(0.1, 1.0, size=n)
    keep = np.abs(np.abs(v - old) - 4.0) > 1e-3
    v, old, ret, w = v[keep], old[keep], ret[keep], w[keep]
    res = value_loss(v, old, ret, w, 4.0)
    fd = _fd(lambda x: value_loss(x, old, ret, w, 4.0).loss, v.copy())
    np.testing.assert_allclose(res.grad, fd, rtol=1e-4, atol=1e-6)
    direct = np.maximum((old + np.clip(v - old, -4, 4) - ret) ** 2, (v - ret) ** 2)
    assert res.loss == pytest.approx(float((w * direct).sum()))
    # inside the clip both terms are the same square: plain 2 (v - R) w, no 1/2 factor
    r = value_loss(np.array([1.0]), np.array([0.5]), np.array([0.0]), np.array([1.0]), 4.0)
    assert r.grad[0] == pytest.approx(2.0) and r.loss == pytest.approx(1.0)


def test_policy_dloss_is_the_cross_entropy_seed():
    # The trainer's custom_dloss in cross-entropy mode is the gradient with respect to each token's loss, -log p
    # (surogate/grpo/loss.py seeds the same way). A positive advantage must give a positive seed (the step then raises
    # the token's log-prob), a negative advantage a negative one; dloss is -grad everywhere, clipped tokens 0.
    old = np.zeros(5)
    logp = np.log(np.array([1.0, 1.0, 0.5, 7.0, 1.2]))
    adv = np.array([1.5, -2.0, -1.0, 1.0, 0.5])
    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    res = ppo_policy_loss(logp, old, adv, w, 0.3, 5.0)
    np.testing.assert_array_equal(res.dloss, -res.grad)
    assert res.dloss[0] > 0 and res.dloss[4] > 0  # A > 0, inside the clip range
    assert res.dloss[1] < 0  # A < 0, inside
    assert res.dloss[2] == 0 and res.dloss[3] == 0  # clipped: no gradient
    # at ratio 1 the seed is the GRPO seed of the unclipped surrogate: weight * advantage
    assert res.dloss[0] == pytest.approx(0.2 * 1.5)


def test_value_dloss_is_dL_dv():
    # Value-head mode seeds dL/dv directly: a value below its return gets a negative seed (the step raises it).
    res = value_loss(np.array([0.0, 2.0]), np.array([0.0, 2.0]), np.array([1.0, 1.0]), np.array([0.5, 0.5]), 4.0)
    np.testing.assert_array_equal(res.dloss, res.grad)
    assert res.dloss[0] == pytest.approx(-1.0) and res.dloss[1] == pytest.approx(1.0)


def test_explained_variance():
    r = np.array([1.0, 2.0, 3.0, 4.0])
    assert explained_variance(r, r, np.ones(4)) == pytest.approx(1.0)
    assert explained_variance(np.zeros(4), r, np.ones(4)) == pytest.approx(0.0)
    assert np.isnan(explained_variance(r, np.ones(4), np.ones(4)))


def test_value_head_adamw_matches_torch(tmp_path):
    torch = pytest.importorskip("torch")
    hidden = 16
    head = ValueHead(hidden=hidden, seed=5)
    assert head.weight.std() == pytest.approx(0.02, rel=0.5) and head.bias == 0.0
    w = torch.nn.Parameter(torch.tensor(head.weight, dtype=torch.float64))
    b = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    opt = torch.optim.AdamW([{"params": [w], "weight_decay": 0.1}, {"params": [b], "weight_decay": 0.0}],
                            lr=1e-2, betas=(0.9, 0.98), eps=1e-8)
    rng = np.random.default_rng(0)
    for _ in range(5):
        gw, gb = rng.normal(size=hidden), float(rng.normal())
        head.update(gw, gb, lr=1e-2, clip_scale=0.5)
        w.grad = torch.tensor(gw * 0.5, dtype=torch.float64)
        b.grad = torch.tensor(gb * 0.5, dtype=torch.float64)
        opt.step()
    np.testing.assert_allclose(head.weight, w.detach().numpy(), rtol=1e-6, atol=1e-7)
    assert head.bias == pytest.approx(float(b.detach()), rel=1e-9, abs=1e-12)
    head.save(str(tmp_path / "head.npz"))
    back = ValueHead.load(str(tmp_path / "head.npz"))
    assert back.step == 5 and np.array_equal(back.weight, head.weight) and np.array_equal(back.v_w, head.v_w)
    fresh = ValueHead.load(str(tmp_path / "head.npz"), weights_only=True)
    assert fresh.step == 0 and np.array_equal(fresh.weight, head.weight) and not fresh.m_w.any()
    with pytest.raises(ValueError):
        head.update(np.full(hidden, np.nan), 0.0, lr=1e-2)
