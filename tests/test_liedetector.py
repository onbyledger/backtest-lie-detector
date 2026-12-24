import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import three_strategies  # noqa: E402

import liedetector as ld  # noqa: E402


@pytest.mark.parametrize("side,kind,level,bar,expected", [
    (1, "market", 0, (100, 105, 95), (100, "ok")),
    (1, "stop", 102, (100, 105, 95), (102, "ok")),
    (1, "stop", 98, (100, 105, 95), (100, "gap")),
    (-1, "stop", 98, (100, 105, 95), (98, "ok")),
    (-1, "stop", 102, (100, 105, 95), (100, "gap")),
    (1, "limit", 97, (100, 105, 95), (97, "ok")),
    (1, "limit", 95, (100, 105, 95), (95, "queue")),
    (1, "limit", 101, (100, 105, 95), (100, "ok")),
    (-1, "limit", 105, (100, 105, 95), (105, "queue")),
])
def test_honest_fill(side, kind, level, bar, expected):
    assert ld.honest_fill(side, kind, level, *bar) == expected


def test_orders_never_reached_are_not_filled():
    assert ld.honest_fill(1, "stop", 110, 100, 105, 95)[1] == "missed"
    assert ld.honest_fill(1, "limit", 90, 100, 105, 95)[1] == "missed"


def test_fills_catch_a_stop_booked_at_its_level_through_a_gap():
    order = dict(side=1, kind="stop", level=100.0, booked=100.0, open=102.0, high=103.0, low=101.0)
    r = ld.check_fills([order] * 20, [0.01] * 20)
    assert not r.passed and r.values["after"] == pytest.approx(-0.01)
    assert ld.check_fills([dict(order, open=99.0, low=98.0)] * 20, [0.01] * 20).passed


def test_missing_events_can_flip_the_sign():
    assert ld.check_missing([0.05] * 90, universe=90, worst=-1).passed
    assert not ld.check_missing([0.05] * 90, universe=100, worst=-1).passed
    assert ld.check_missing([0.05] * 90, universe=100, worst=0).passed


def test_direction():
    rng = np.random.default_rng(1)
    assert ld.check_direction(rng.normal(0.003, 0.01, 500)).passed
    assert not ld.check_direction(rng.normal(0, 0.01, 500)).passed
    assert not ld.check_direction(rng.normal(0.003, 0.01, 500), cost=0.01).passed


def test_more_trials_make_the_same_result_less_credible():
    x = np.random.default_rng(3).normal(0.0012, 0.01, 750)
    p = [ld.check_luck(x, t).values["probability"] for t in (1, 10, 1000)]
    assert p[0] > p[1] > p[2]


def test_losing_or_empty_backtests_never_pass():
    bad = np.random.default_rng(2).normal(-0.002, 0.01, 400)
    assert not ld.check_path(bad).passed and not ld.check_luck(bad, 1).passed and not ld.check_lag(lambda k: bad).passed
    assert not ld.check_missing(bad, len(bad), 0).passed
    for r in (ld.check_fills([], []), ld.check_missing([], 0, -1), ld.check_direction([]), ld.check_luck([], 1), ld.check_path([])):
        assert not r.passed
    assert math.isnan(ld.sharpe([0.01] * 10))


def test_report_has_no_silent_holes():
    r = ld.Report("x")
    r.add(ld.Result("lag", True, ""))
    assert r.verdict == "INCOMPLETE"
    with pytest.raises(ValueError):
        r.waive("fills", "too short")
    for c in ld.REQUIRED:
        if c != "lag":
            r.waive(c, "a reason long enough to be read later")
    assert r.verdict == "PASSED"
    r.add(ld.Result("luck", False, ""))
    assert r.verdict == "REJECTED"
    with pytest.raises(ValueError):
        r.waive("luck", "I would rather not look at this one")


def test_holdout_opens_for_one_rule_only(tmp_path):
    log = ld.HoldoutLog(tmp_path / "log.jsonl")
    with pytest.raises(ld.HoldoutBurned):
        log.open("a", "rule")
    log.reserve("a", date(2024, 1, 1), date(2024, 12, 31))
    assert log.open("a", "rule") == log.open("a", " rule ") == (date(2024, 1, 1), date(2024, 12, 31))
    with pytest.raises(ld.HoldoutBurned):
        log.open("a", "rule with a better stop")
    with pytest.raises(ld.HoldoutBurned):
        log.reserve("a", date(2025, 1, 1), date(2025, 12, 31))
    with pytest.raises(ld.HoldoutBurned):
        log.reserve("b", date(2024, 6, 1), date(2025, 6, 1))
    log.reserve("b", date(2025, 1, 1), date(2025, 6, 1))


def test_the_example_tells_the_truth():
    assert [r.verdict for r in three_strategies.main()] == ["REJECTED", "REJECTED", "PASSED"]
