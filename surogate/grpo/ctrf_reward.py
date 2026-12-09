"""Progress rewards from a Harbor trial's CTRF test report (`<trial>/verifier/ctrf.json`).

Two trajectory rewards over the report's passed-check count P, with a per-family divisor D (the task's family id
from `<task>/tests/private/manifest.json`, else a default):

  * test_count_reward (divided progress):  P / D when the report is a valid CTRF with checks, else the terminal
    reward (a solved task without a report is not scored 0).
  * success_smoothed_reward:  1{terminal >= 1} + P / (P + D'). Every success scores >= 1 and every failure < 1;
    P is 0 when there is no valid report.

Stdlib only. The report's check total is passed + failed + other + pending, or tests - skipped when those are all 0.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Progress:
    """source: "ctrf" (a valid report with checks), "missing_trial", "missing_ctrf", "invalid_ctrf" or "empty_ctrf"."""

    source: str
    passed: int | None = None
    total: int | None = None

    @property
    def score(self) -> float:
        """passed / total in [0, 1] for a valid report, else 0."""
        if self.source != "ctrf" or not self.total:
            return 0.0
        return min(max((self.passed or 0) / self.total, 0.0), 1.0)


def _int_field(mapping: dict[str, Any], key: str) -> int:
    # OverflowError: json accepts Infinity, and int(inf) raises it (the reference code would crash on such a report;
    # here it reads as 0 like any other invalid count).
    try:
        return max(0, int(mapping.get(key, 0)))
    except (TypeError, ValueError, OverflowError):
        return 0


def _effective_total(summary: dict[str, Any], passed: int) -> int:
    total = passed + _int_field(summary, "failed") + _int_field(summary, "other") + _int_field(summary, "pending")
    if total > 0:
        return total
    return max(0, _int_field(summary, "tests") - _int_field(summary, "skipped"))


def read_progress(trial_dir: str | Path | None) -> Progress:
    """The CTRF summary of one trial directory."""
    if not trial_dir:
        return Progress("missing_trial")
    path = Path(trial_dir) / "verifier" / "ctrf.json"
    if not path.is_file():
        return Progress("missing_ctrf")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return Progress("invalid_ctrf")
    results = payload.get("results") if isinstance(payload, dict) else None
    summary = (results.get("summary") or {}) if isinstance(results, dict) else {}
    if not isinstance(summary, dict):
        summary = {}
    passed = _int_field(summary, "passed")
    total = _effective_total(summary, passed)
    if total <= 0:
        return Progress("empty_ctrf", passed=passed, total=total)
    return Progress("ctrf", passed=passed, total=total)


def family_id(task_dir: str | Path | None) -> str | None:
    """`family_id` from the task's tests/private/manifest.json, or None."""
    if not task_dir:
        return None
    path = Path(task_dir) / "tests" / "private" / "manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(payload, dict) and payload.get("family_id"):
        return str(payload["family_id"])
    return None


def clean_divisors(table: dict[str, Any] | None) -> dict[str, float]:
    """A family -> divisor table with every non-positive or non-finite entry dropped."""
    out: dict[str, float] = {}
    for key, value in (table or {}).items():
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and v > 0:
            out[str(key)] = v
    return out


def divisor_for(family: str | None, table: dict[str, float], default: float) -> float:
    """The family's divisor if the table has it, else the default (which must be positive and finite)."""
    if not (math.isfinite(default) and default > 0):
        raise ValueError("the default divisor must be positive and finite")
    if family is not None and family in table:
        return table[family]
    return default


def test_count_reward(terminal_reward: float, progress: Progress, divisor: float) -> float:
    """P / D for a valid report; otherwise the terminal reward. Never negative."""
    if progress.source == "ctrf":
        shaped = (progress.passed or 0) / divisor if divisor > 0 else 0.0
    else:
        shaped = float(terminal_reward)
    return max(shaped, 0.0)


def success_smoothed_reward(terminal_reward: float, progress: Progress, divisor: float) -> float:
    """1{terminal >= 1} + P / (P + D'); P = 0 without a report."""
    passed = progress.passed or 0
    bonus = 1.0 if float(terminal_reward) >= 1.0 else 0.0
    denom = passed + divisor
    smoothed = passed / denom if denom > 0 else 0.0
    return bonus + max(smoothed, 0.0)


test_count_reward.__test__ = False  # not a pytest test despite the name
