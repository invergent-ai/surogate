"""PPO actor-critic pieces for the native trainer: turn-based GAE, the clipped policy and value losses as per-token
gradients, the per-rollout token-mean reduction, and the scalar value head's own optimizer.

The trainer computes log-probs (actor) or values (critic, `set_value_head`) per token and takes per-token gradients
of the loss back through `custom_dloss`. Everything here is host-side numpy on those per-token arrays.

What `custom_dloss` takes differs by mode, and `TokenLoss.dloss` is always that array:
  * actor (cross-entropy mode): the gradient with respect to each token's loss, -log p. A loss written in log-probs
    passes dloss = -dL/dlogp, so a positive advantage gives a positive dloss and the step raises that token's log-prob.
  * critic (value-head mode): the gradient with respect to each token's value, dloss = dL/dv.
`TokenLoss.grad` is the plain derivative of the reduced loss with respect to the function's input (dL/dlogp for
`ppo_policy_loss`, dL/dv for `value_loss`); pass `dloss`, not `grad`, to the trainer.

Conventions:
  * Arrays are per sample, aligned with the trainer's targets: position t holds the log-prob / value of the token
    that target[t] names (the value of a token is the critic's output on the hidden state that predicts it).
  * `mask` marks the trained (action) tokens; everything else carries no loss and no gradient.
  * Losses are reduced as one token mean per rollout group, then a mean over the groups of the step:
    weight[t] = mask[t] / (tokens of the sample's group) / (groups in the step). `token_weights` builds it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------------------------------------- reduction


def token_weights(masks: list[np.ndarray], group_ids: list[int]) -> list[np.ndarray]:
    """Per-token loss weights: token mean within each rollout group, then mean over the groups.

    A group's denominator is the sum of the trained tokens of all its samples (a trajectory split into several
    samples is still one mean). Samples of an empty group get zero weight, but the group still counts in the mean
    over groups, as in the reference trainer (its step divides by the number of groups in the step, removed or
    fully masked samples included)."""
    if len(masks) != len(group_ids):
        raise ValueError("masks and group_ids must have the same length")
    totals: dict[int, float] = {}
    for m, g in zip(masks, group_ids, strict=True):
        totals[g] = totals.get(g, 0.0) + float(np.asarray(m, dtype=np.float64).sum())
    n_groups = len(totals)
    out = []
    for m, g in zip(masks, group_ids, strict=True):
        m = np.asarray(m, dtype=np.float64)
        denom = max(totals[g], 1.0) * max(n_groups, 1)
        out.append(m / denom)
    return out


# ------------------------------------------------------------------------------------------------------------ TB-GAE


def _check_discount(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f"{name} must be finite and in (0, 1]")


def tb_gae(
    values: np.ndarray,
    rewards: np.ndarray,
    action_mask: np.ndarray,
    turn_end_mask: np.ndarray,
    is_real_done: np.ndarray,
    gamma_turn: float = 1.0,
    lambda_turn: float = 1.0,
    bootstrap_value: float | None = None,
    continuation_advantage: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn-based GAE over one sample's tokens -> (advantages, returns), both zero off the action tokens.

    The recursion runs over the action tokens only (observation tokens are not nodes). Inside a turn the discount
    and lambda are 1; at a turn end (turn_end_mask) they are (gamma_turn, lambda_turn). A real episode end
    (is_real_done) cuts the recursion. If the last action token does not end the episode, bootstrap_value (V of the
    next state) and continuation_advantage (the advantage carried in from the continuation) are required.

      delta_j = r_j + g_j * (1 - done_j) * V_{j+1} - V_j
      A_j     = delta_j + g_j * l_j * (1 - done_j) * A_{j+1}
      R_j     = A_j + V_j
    with g_j, l_j = (gamma_turn, lambda_turn) where token j crosses a turn boundary, else 1. Rewards must sit on
    action tokens; done <= turn_end <= action."""
    _check_discount(gamma_turn, "gamma_turn")
    _check_discount(lambda_turn, "lambda_turn")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("values must be 1-D (one sample)")
    arrays = {"rewards": rewards, "action_mask": action_mask, "turn_end_mask": turn_end_mask, "is_real_done": is_real_done}
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    for name, a in arrays.items():
        if a.shape != values.shape:
            raise ValueError(f"{name} shape must match values")
    for name in ("action_mask", "turn_end_mask", "is_real_done"):
        if not np.all((arrays[name] == 0) | (arrays[name] == 1)):
            raise ValueError(f"{name} must contain 0/1 values")
    action = arrays["action_mask"].astype(bool)
    te_full = arrays["turn_end_mask"].astype(bool)
    dn_full = arrays["is_real_done"].astype(bool)
    rewards = arrays["rewards"].astype(np.float64)
    if np.any(te_full & ~action) or np.any(dn_full & ~te_full):
        raise ValueError("is_real_done <= turn_end_mask <= action_mask is required")
    if np.any(rewards[~action] != 0):
        raise ValueError("rewards must be placed on action tokens")
    if not np.isfinite(values).all() or not np.isfinite(rewards).all():
        raise ValueError("values / rewards must be finite")
    adv = np.zeros_like(values)
    ret = np.zeros_like(values)
    idx = np.nonzero(action)[0]
    if idx.size == 0:
        return adv, ret
    v, r, te, done = values[idx], rewards[idx], te_full[idx], dn_full[idx]
    terminal = bool(done[-1])
    if not terminal and (bootstrap_value is None or continuation_advantage is None):
        raise ValueError("a nonterminal tail needs bootstrap_value and continuation_advantage")
    for name, b in (("bootstrap_value", bootstrap_value), ("continuation_advantage", continuation_advantage)):
        if b is not None and not np.isfinite(b):
            raise ValueError(f"{name} must be finite")
    next_v = np.concatenate([v[1:], [0.0]])
    if not terminal:
        next_v[-1] = float(bootstrap_value)
    crossing = te.copy()
    crossing[-1] = (not terminal) and bool(te[-1])
    g = np.where(crossing, gamma_turn, 1.0)
    lam = np.where(crossing, lambda_turn, 1.0)
    nonterm = (~done).astype(np.float64)
    delta = r + g * nonterm * next_v - v
    weight = g * lam * nonterm
    if not terminal:
        delta[-1] += weight[-1] * float(continuation_advantage)
    a = np.zeros_like(v)
    carry = 0.0
    for j in range(v.size - 1, -1, -1):
        carry = delta[j] + (weight[j] * carry if j < v.size - 1 else 0.0)
        a[j] = carry
    adv[idx] = a
    ret[idx] = a + v
    return adv, ret


# ------------------------------------------------------------------------------------------------------------ losses


@dataclass
class TokenLoss:
    """A reduced loss, its per-token derivative with respect to the function's input (`grad`: dL/dlogp or dL/dv), the
    trainer's per-token seed (`dloss`: what `custom_dloss` takes, see the module notes) and a clip fraction (weighted
    like the loss)."""

    loss: float
    grad: np.ndarray
    clipfrac: float
    dloss: np.ndarray


def _max_grad(a: np.ndarray, b: np.ndarray, da: np.ndarray, db: np.ndarray) -> np.ndarray:
    """Gradient of max(a, b) with autograd's tie rule (half to each side)."""
    return np.where(a > b, da, np.where(b > a, db, 0.5 * (da + db)))


def ppo_policy_loss(
    logp: np.ndarray,
    old_logp: np.ndarray,
    advantages: np.ndarray,
    weights: np.ndarray,
    eps_clip: float,
    eps_clip_high: float,
) -> TokenLoss:
    """Clipped surrogate, asymmetric clip, no dual clip:
        ratio = exp(logp - old_logp)
        l = max(-ratio * A, -clamp(ratio, 1 - eps_clip, 1 + eps_clip_high) * A)
    reduced as sum(weights * l). grad = dL/dlogp per token (clamp passes its gradient inside the closed range);
    dloss = -grad, the cross-entropy-mode seed (the trainer differentiates the token loss -logp)."""
    logp = np.asarray(logp, dtype=np.float64)
    old = np.asarray(old_logp, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ratio = np.exp(logp - old)
    lo, hi = 1.0 - eps_clip, 1.0 + eps_clip_high
    clipped = np.clip(ratio, lo, hi)
    l1 = -ratio * adv
    l2 = -clipped * adv
    inside = (ratio >= lo) & (ratio <= hi)
    d1 = -ratio * adv  # d(-ratio A)/dlogp
    d2 = np.where(inside, -ratio * adv, 0.0)
    loss = np.maximum(l1, l2)
    g = _max_grad(l1, l2, d1, d2)
    clipfrac = (l2 > l1).astype(np.float64)
    grad = (w * g).astype(np.float32)
    return TokenLoss(float((w * loss).sum()), grad, float((w * clipfrac).sum()), dloss=-grad)


def value_loss(
    values: np.ndarray,
    old_values: np.ndarray,
    returns: np.ndarray,
    weights: np.ndarray,
    value_clip: float,
) -> TokenLoss:
    """Clipped value loss, no 1/2 factor:
        v_c = old + clamp(v - old, -value_clip, value_clip)
        l = max((v_c - R)^2, (v - R)^2)
    reduced as sum(weights * l). grad = dL/dv per token, and dloss = grad (value-head mode seeds dL/dv); clipfrac
    counts |v - old| > value_clip."""
    v = np.asarray(values, dtype=np.float64)
    old = np.asarray(old_values, dtype=np.float64)
    ret = np.asarray(returns, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    diff = v - old
    vc = old + np.clip(diff, -value_clip, value_clip)
    s1 = (vc - ret) ** 2
    s2 = (v - ret) ** 2
    inside = (diff >= -value_clip) & (diff <= value_clip)
    d1 = np.where(inside, 2.0 * (vc - ret), 0.0)
    d2 = 2.0 * (v - ret)
    loss = np.maximum(s1, s2)
    g = _max_grad(s1, s2, d1, d2)
    clipfrac = (np.abs(diff) > value_clip).astype(np.float64)
    grad = (w * g).astype(np.float32)
    return TokenLoss(float((w * loss).sum()), grad, float((w * clipfrac).sum()), dloss=grad)


def explained_variance(values: np.ndarray, returns: np.ndarray, mask: np.ndarray) -> float:
    """1 - Var(R - V) / Var(R) over the masked tokens (nan when Var(R) = 0)."""
    m = np.asarray(mask).astype(bool)
    v = np.asarray(values, dtype=np.float64)[m]
    r = np.asarray(returns, dtype=np.float64)[m]
    if r.size == 0 or np.var(r) == 0:
        return float("nan")
    return float(1.0 - np.var(r - v) / np.var(r))


# -------------------------------------------------------------------------------------------------------- value head


@dataclass
class ValueHead:
    """Linear(hidden, 1, bias=True) on the final-norm hidden state, FP32, with its own Adam(W).

    Init as a fresh output layer: weight ~ N(0, init_std^2), bias 0. Weight decay applies to the weight only (not
    to the bias, as for 1-D parameters). `clip_scale` multiplies the gradients first (a gradient clip)."""

    hidden: int
    init_std: float = 0.02
    seed: int = 0
    weight: np.ndarray = field(init=False)
    bias: float = field(init=False, default=0.0)
    m_w: np.ndarray = field(init=False)
    v_w: np.ndarray = field(init=False)
    m_b: float = field(init=False, default=0.0)
    v_b: float = field(init=False, default=0.0)
    step: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.weight = (rng.standard_normal(self.hidden) * self.init_std).astype(np.float32)
        self.m_w = np.zeros(self.hidden, dtype=np.float64)
        self.v_w = np.zeros(self.hidden, dtype=np.float64)

    def update(self, grad_w: np.ndarray, grad_b: float, lr: float, betas=(0.9, 0.98), eps=1e-8,
               weight_decay: float = 0.1, clip_scale: float = 1.0) -> None:
        """One AdamW step (decoupled weight decay on the weight), gradients scaled by clip_scale first."""
        gw = np.asarray(grad_w, dtype=np.float64) * clip_scale
        gb = float(grad_b) * clip_scale
        if not (np.isfinite(gw).all() and np.isfinite(gb)):
            raise ValueError("value head gradient is not finite")
        b1, b2 = betas
        self.step += 1
        self.m_w = b1 * self.m_w + (1 - b1) * gw
        self.v_w = b2 * self.v_w + (1 - b2) * gw * gw
        self.m_b = b1 * self.m_b + (1 - b1) * gb
        self.v_b = b2 * self.v_b + (1 - b2) * gb * gb
        c1, c2 = 1 - b1 ** self.step, 1 - b2 ** self.step
        w = self.weight.astype(np.float64)
        w = w - lr * weight_decay * w
        w = w - lr * (self.m_w / c1) / (np.sqrt(self.v_w / c2) + eps)
        self.weight = w.astype(np.float32)
        self.bias = float(self.bias - lr * (self.m_b / c1) / (np.sqrt(self.v_b / c2) + eps))

    def state_dict(self) -> dict:
        return {"weight": self.weight.copy(), "bias": np.float64(self.bias), "m_w": self.m_w.copy(),
                "v_w": self.v_w.copy(), "m_b": np.float64(self.m_b), "v_b": np.float64(self.v_b),
                "step": np.int64(self.step), "hidden": np.int64(self.hidden)}

    def save(self, path: str) -> None:
        np.savez(path, **self.state_dict())

    @classmethod
    def load(cls, path: str, weights_only: bool = False) -> "ValueHead":
        """weights_only: weight and bias only, a fresh optimizer (a transfer between phases)."""
        d = np.load(path)
        head = cls(hidden=int(d["hidden"]))
        head.weight = d["weight"].astype(np.float32)
        head.bias = float(d["bias"])
        if not weights_only:
            head.m_w, head.v_w = d["m_w"].astype(np.float64), d["v_w"].astype(np.float64)
            head.m_b, head.v_b, head.step = float(d["m_b"]), float(d["v_b"]), int(d["step"])
        return head
