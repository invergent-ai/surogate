"""CTRF progress rewards (surogate/grpo/ctrf_reward.py) on hand-built trial / task directories."""

from __future__ import annotations

import json

import pytest

from surogate.grpo.ctrf_reward import (
    Progress,
    clean_divisors,
    divisor_for,
    family_id,
    read_progress,
    success_smoothed_reward,
    test_count_reward,
)


def _trial(tmp_path, name, payload):
    d = tmp_path / name
    (d / "verifier").mkdir(parents=True)
    if payload is not None:
        text = payload if isinstance(payload, str) else json.dumps(payload)
        (d / "verifier" / "ctrf.json").write_text(text)
    return d


def _summary(**kw):
    return {"results": {"summary": kw}}


def test_read_progress_sources(tmp_path):
    assert read_progress(None).source == "missing_trial"
    assert read_progress(_trial(tmp_path, "none", None)).source == "missing_ctrf"
    assert read_progress(_trial(tmp_path, "bad", "{not json")).source == "invalid_ctrf"
    # json reads Infinity; an infinite count reads as 0 instead of raising OverflowError
    inf = read_progress(_trial(tmp_path, "inf", '{"results": {"summary": {"tests": 3, "passed": Infinity}}}'))
    assert inf.passed == 0
    assert read_progress(_trial(tmp_path, "results_list", '{"results": [1, 2]}')).source == "empty_ctrf"
    p = read_progress(_trial(tmp_path, "ok", _summary(tests=10, passed=6, failed=3, skipped=1)))
    assert (p.source, p.passed, p.total) == ("ctrf", 6, 9)
    assert p.score == pytest.approx(6 / 9)
    # pending / other count; skipped does not
    p = read_progress(_trial(tmp_path, "pend", _summary(passed=2, failed=1, other=1, pending=1, skipped=5)))
    assert (p.passed, p.total) == (2, 5)
    # only `tests` given: tests - skipped
    p = read_progress(_trial(tmp_path, "tests", _summary(tests=8, skipped=3)))
    assert (p.source, p.passed, p.total) == ("ctrf", 0, 5)
    assert read_progress(_trial(tmp_path, "empty", _summary(tests=2, skipped=2))).source == "empty_ctrf"
    # junk counts read as 0
    p = read_progress(_trial(tmp_path, "junk", _summary(passed="x", failed=-4, tests=3)))
    assert (p.source, p.passed, p.total) == ("ctrf", 0, 3)
    assert read_progress(_trial(tmp_path, "list", [1, 2])).source == "empty_ctrf"


def test_family_and_divisors(tmp_path):
    task = tmp_path / "task"
    (task / "tests" / "private").mkdir(parents=True)
    assert family_id(task) is None
    (task / "tests" / "private" / "manifest.json").write_text(json.dumps({"family_id": "kicad_pcb"}))
    assert family_id(task) == "kicad_pcb"
    (task / "tests" / "private" / "manifest.json").write_text("{bad")
    assert family_id(task) is None
    table = clean_divisors({"a": 10, "b": 0, "c": -1, "d": "nan", "e": "7.5", "f": None})
    assert table == {"a": 10.0, "e": 7.5}
    assert divisor_for("a", table, 82.0) == 10.0
    assert divisor_for("zzz", table, 82.0) == 82.0
    assert divisor_for(None, table, 82.0) == 82.0
    with pytest.raises(ValueError):
        divisor_for("a", table, 0.0)


def test_rewards():
    ok = Progress("ctrf", passed=28, total=28)
    # divided progress: P / D (not capped at 1), the terminal reward without a valid report
    assert test_count_reward(0.0, ok, 70.0) == pytest.approx(0.4)
    assert test_count_reward(1.0, ok, 20.0) == pytest.approx(1.4)
    assert test_count_reward(1.0, Progress("missing_ctrf"), 70.0) == 1.0
    assert test_count_reward(0.0, Progress("empty_ctrf", 0, 0), 70.0) == 0.0
    assert test_count_reward(-1.0, Progress("invalid_ctrf"), 70.0) == 0.0
    # success-smoothed: 1{solved} + P / (P + D'); every success >= 1, every failure < 1
    assert success_smoothed_reward(0.0, ok, 70.0) == pytest.approx(28 / 98)
    assert success_smoothed_reward(1.0, ok, 70.0) == pytest.approx(1 + 28 / 98)
    assert success_smoothed_reward(1.0, Progress("missing_ctrf"), 70.0) == 1.0
    assert success_smoothed_reward(0.0, Progress("missing_ctrf"), 70.0) == 0.0
