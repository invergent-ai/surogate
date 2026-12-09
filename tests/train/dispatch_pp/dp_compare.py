"""Compare dispatch-PP data-parallel pipelines (dp_worker.py --size N) with one pipeline over the same rows.

    python dp_compare.py SHADOW_WORK REF_WORK DP_WORK_0 DP_WORK_1 [...] [--reorder REORDER_WORK]

SHADOW_WORK is ``dp_worker.py --shadow DP_WORK_0``: the one-pipeline gradient and loss of every step, taken at the
adapter the pipelines started that step from. The step-by-step lines compare against it: the pipelines must compute
the one-pipeline step exactly, up to fp32 summation order.

REF_WORK (``--size 1``) is a whole one-pipeline run. Its trajectory is reported, not judged: the model computes in
BF16 and routes tokens to experts, so a difference in the last fp32 bits of the adapter (the summation order) can
round an activation or flip a routing choice the other way, and the runs drift apart from there. ``--reorder``
(one pipeline, each step's rows in the calls the pipelines make) shows the same drift without data parallelism.

Prints one JSON report; ``verdict(report)`` applies the lines.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# fp32 summation-order noise of one step: the pipelines add their rows' gradients in another order than one pipeline.
GRAD_REL = 1e-5
LOSS_REL = 1e-5
# Step 1 starts from the same adapter in both runs, so the update itself is compared there: the grad norm (normalized
# by the global valid tokens, as the clip sees it) and the adapter after the step (relative to its move from theta0;
# measured ~6e-7 on this model, 12-09).
NORM_REL = 1e-5
STEP1_ADAPTER_REL = 1e-4
# F3: the other pipeline's apply fails this fast once one pipeline has failed alone (dp_worker.F3_LIMIT_S; its
# timeout is far longer).
F3_LIMIT_S = 120.0
# F5 (dp_worker.F5_*): pipeline 0 times out after 20 s (+ its own step, a few s); pipeline 1 fails within F3_LIMIT_S.
F5_TIMEOUT_S = 20.0
# dp_worker.GRAD_CLIP: every step's grad norm must exceed it (the clip is active), so the norm's bits reach the update.
GRAD_CLIP = 1e-3


def _load(work: Path, step: int, prefix: str = ""):
    z = np.load(work / f"{prefix}step_{step:02d}.npz")
    g = {k[2:]: z[k].astype(np.float64) for k in z.files if k.startswith("g/")}
    a = {k[2:]: z[k] for k in z.files if k.startswith("a/")}
    return g, a


def _rel(x: dict, y: dict) -> float:
    """|x| / |y| (L2 over every tensor); x is a difference, y the reference it is measured against."""
    assert set(x) == set(y), (sorted(set(x) ^ set(y)))[:4]
    num = sum(float(np.sum(x[k].astype(np.float64) ** 2)) for k in x)
    den = sum(float(np.sum(y[k].astype(np.float64) ** 2)) for k in y)
    return float(np.sqrt(num / max(den, 1e-300)))


def _diff(x: dict, y: dict) -> dict:
    return {k: x[k].astype(np.float64) - y[k].astype(np.float64) for k in y}


def _same(x: dict, y: dict) -> bool:
    return set(x) == set(y) and all(np.array_equal(x[k], y[k]) for k in x)


def compare(shadow: Path, ref: Path, dps: list[Path], reorder: Path | None = None) -> dict:
    rs = json.loads((shadow / "result.json").read_text())
    rr = json.loads((ref / "result.json").read_text())
    rd = [json.loads((d / "result.json").read_text()) for d in dps]
    from safetensors.numpy import load_file

    theta0 = load_file(str(ref / "theta0" / "adapter_model.safetensors"))
    rep = {"steps": {}, "pipelines": len(dps)}
    for s in sorted(int(k) for k in rr["steps"]):
        g_ref, a_ref = _load(ref, s)
        g_sh, _ = _load(shadow, s, "shadow_")
        per = [_load(d, s) for d in dps]
        drift = _diff(a_ref, theta0)
        loss_sh = rs["steps"][str(s)]["step_loss"]
        loss_ref = rr["steps"][str(s)]["step_loss"]
        loss_dp = [r["steps"][str(s)]["step_loss"] for r in rd]
        row = {
            "mode": rr["steps"][str(s)]["mode"],
            "rows": [r["steps"][str(s)]["rows"] for r in rd],
            "calls": [r["steps"][str(s)]["calls"] for r in rd],
            # Step by step: the pipelines against one pipeline at the same starting state.
            "grad_rel_same_state": _rel(_diff(per[0][0], g_sh), g_sh),
            # The line above is vacuous without gradients: count them and their norm.
            "grad_tensors": [len(g_sh)] + [len(p[0]) for p in per],
            "grad_norm_shadow": float(np.sqrt(sum(float(np.sum(v ** 2)) for v in g_sh.values()))),
            "loss_rel_same_state": max(abs(l - loss_sh) / max(abs(loss_sh), 1e-30) for l in loss_dp),
            "pipelines_bitwise": all(_same(p[0], per[0][0]) and _same(p[1], per[0][1]) for p in per[1:]),
            "digests_equal": len({tuple(r["steps"][str(s)].get("digests", [])) for r in rd}) == 1,
            # Trajectory (reported): the pipelines' run against a whole one-pipeline run.
            "traj_loss_rel": max(abs(l - loss_ref) / max(abs(loss_ref), 1e-30) for l in loss_dp),
            "traj_grad_rel": _rel(_diff(per[0][0], g_ref), g_ref),
            "traj_adapter_rel_to_drift": _rel(_diff(per[0][1], a_ref), drift),
            "grad_norm_ref": rr["steps"][str(s)]["grad_norm"],
            "grad_norm_dp": [r["steps"][str(s)]["grad_norm"] for r in rd],
            "dp_timing": [r["steps"][str(s)].get("dp_timing") for r in rd],
        }
        if reorder is not None:
            row["reorder_traj_adapter_rel_to_drift"] = _rel(_diff(_load(reorder, s)[1], a_ref), drift)
        rep["steps"][s] = row
    replay = {}
    for s in sorted(int(k) for k in rr["replay"]):
        _, a_ref1 = _load(ref, s)
        _, a_ref2 = _load(ref, s, "replay_")
        first = [_load(d, s)[1] for d in dps]
        again = [_load(d, s, "replay_")[1] for d in dps]
        replay[s] = {"ref_bitwise": _same(a_ref1, a_ref2),
                     "dp_bitwise": [_same(a, b) for a, b in zip(first, again)],
                     "pipelines_bitwise": all(_same(b, again[0]) for b in again[1:])}
    rep["replay"] = replay
    rep["replay_bitwise_equal"] = {"ref": rr["replay_bitwise_equal"], "dp": [r["replay_bitwise_equal"] for r in rd]}
    rep["ckpt_sha"] = {"ref": rr.get("ckpt_sha"), "dp": [r.get("ckpt_sha") for r in rd]}
    rep["digests_after_load_equal"] = len({tuple(r.get("digests_after_load", [])) for r in rd}) == 1
    rep["planted_fault_caught"] = [r.get("planted_fault_caught") for r in rd]
    rep["step_mismatch_refused"] = [r.get("step_mismatch_refused") for r in rd]
    rep["head_mismatch_refused"] = [r.get("head_mismatch_refused") for r in rd]
    rep["dp_active_after_refusal"] = [r.get("dp_active_after_refusal") for r in rd]
    rep["digests_after_refusal_equal"] = len({tuple(r.get("digests_after_refusal", [])) for r in rd}) == 1
    rep["extra_digest"] = [(r.get("extra_digest_mismatch_caught"), r.get("extra_digest_equal_accepted")) for r in rd]
    rep["f3"] = [{k[3:]: r.get(k) for k in ("f3_raised", "f3_seconds", "f3_dp_active_after", "f3_expected_error",
                                           "f3_trainer_alive", "f3_error")} for r in rd]
    rep["close_ok"] = [r.get("close_ok") for r in rd]
    rep["f6"] = [(r.get("f6_setup"), r.get("f6_refused"), r.get("f6_dp_active_after")) for r in rd]
    rep["f3_setup"] = [r.get("f3_setup") for r in rd]
    rep["f7"] = [{k[3:]: r.get(k) for k in ("f7_setup", "f7_raised", "f7_dp_active_after", "f7_adapter_unchanged",
                                           "f7_expected_error", "f7_error")} for r in rd]
    rep["f5"] = [{k[3:]: r.get(k) for k in ("f5_setup", "f5_raised", "f5_seconds", "f5_dp_active_after",
                                           "f5_adapter_unchanged", "f5_expected_error", "f5_error")} for r in rd]
    rep["setup_s"] = [r.get("setup_s") for r in rd]
    return rep


def verdict(rep: dict) -> dict:
    steps = rep["steps"]
    lines = {
        "E1_grad_same_state": all(v["grad_rel_same_state"] <= GRAD_REL and min(v["grad_tensors"]) > 0
                                  and v["grad_tensors"][0] == max(v["grad_tensors"]) and v["grad_norm_shadow"] > 0
                                  for v in steps.values()),
        "E2_loss_same_state": all(v["loss_rel_same_state"] <= LOSS_REL for v in steps.values()),
        "E4_step1_update": 1 in steps
        and all(abs(n - steps[1]["grad_norm_ref"]) <= NORM_REL * abs(steps[1]["grad_norm_ref"])
                for n in steps[1]["grad_norm_dp"])
        and steps[1]["grad_norm_ref"] > 0 and steps[1]["traj_adapter_rel_to_drift"] <= STEP1_ADAPTER_REL,
        "S1_pipelines_bitwise": all(v["pipelines_bitwise"] and v["digests_equal"] for v in steps.values()),
        # The clip norm is the same bits on every pipeline, and the clip is active at every step.
        "S1b_clip_norm_bitwise": all(len(set(v["grad_norm_dp"])) == 1 and min(v["grad_norm_dp"]) > GRAD_CLIP
                                     for v in steps.values()),
        # The replay after the checkpoint load gives the same bits as the first pass, on every pipeline.
        "S2_resume": all(all(r["dp_bitwise"]) and r["pipelines_bitwise"] for r in rep["replay"].values())
        and all(rep["replay_bitwise_equal"]["dp"]) and rep["digests_after_load_equal"],
        "F1_planted_fault": all(rep["planted_fault_caught"]),
        "F2_step_mismatch_refused": all(rep["step_mismatch_refused"]) and all(rep["head_mismatch_refused"])
        and all(rep["dp_active_after_refusal"]) and rep["digests_after_refusal_equal"],
        # A stalled peer: a clear timeout on pipeline 0 (not before its timeout), a prompt failure on pipeline 1, no
        # update on either, data parallelism down on both.
        "F5_stalled_peer": all(f["setup"] and f["raised"] and f["expected_error"] and f["adapter_unchanged"]
                               and f["dp_active_after"] is False and f["seconds"] is not None for f in rep["f5"])
        and len(rep["f5"]) >= 2 and F5_TIMEOUT_S <= rep["f5"][0]["seconds"] <= F5_TIMEOUT_S + F3_LIMIT_S
        and all(f["seconds"] <= F3_LIMIT_S for f in rep["f5"][1:]),
        "C1_close": all(c is True for c in rep["close_ok"]),
        "F6_out_of_step": all(s is True and r is True and a is False for s, r, a in rep["f6"]),
        # A pipeline fails between its gradient sums and the commit: both raise, neither applies the update.
        "F7_no_one_sided_update": len(rep["f7"]) >= 2 and all(
            f["setup"] and f["raised"] and f["expected_error"] and f["adapter_unchanged"]
            and f["dp_active_after"] is False for f in rep["f7"]),
        "F4_extra_digest": all(a is True and b is True for a, b in rep["extra_digest"]),
        # One pipeline fails alone: both raise, the other one well inside its timeout, both end without data
        # parallelism and stay usable.
        "F3_one_sided_failure": all(s is True for s in rep["f3_setup"]) and all(f["raised"] and f["expected_error"] and f["dp_active_after"] is False
                                    and f["trainer_alive"] and f["seconds"] is not None
                                    and f["seconds"] <= F3_LIMIT_S for f in rep["f3"]),
    }
    lines["PASS"] = all(lines.values())
    return lines


if __name__ == "__main__":
    argv = sys.argv[1:]
    reorder_dir = None
    if "--reorder" in argv:
        i = argv.index("--reorder")
        reorder_dir = Path(argv[i + 1])
        del argv[i:i + 2]
    shadow_dir, ref_dir, *dp_dirs = (Path(p) for p in argv)
    report = compare(shadow_dir, ref_dir, dp_dirs, reorder_dir)
    report["verdict"] = verdict(report)
    print(json.dumps(report, indent=1, default=str))
