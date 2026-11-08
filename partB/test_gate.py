"""
test_gate.py -- unit tests for the pure decide() function (Part B2), synthetic numbers only.
    pytest -q partB/test_gate.py
Defaults: min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05 (relative).
"""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eta_mlflow import decide  # noqa: E402

PROD = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 3.0}


def cand(**kw):
    """A candidate that passes everything comfortably, with overrides."""
    return {**{"mae": 8.0, "mae_rush": 10.0, "mae_rain": 9.0, "p95_ms": 4.0}, **kw}


def test_clear_improvement_is_promoted():
    r = decide(PROD, cand())
    assert r["promote"] is True
    assert set(r["criteria"]) == {"mae_rel_gain", "p95_latency", "rush_slice", "rain_slice"}
    assert all(r["criteria"].values())


# ---------------------------------------------------------------- overall MAE gain (relative to prod)
@pytest.mark.parametrize("cand_mae,ok", [(9.70, True),      # gain exactly 3.0 %  -> "at least" -> pass
                                         (9.69, True),      # 3.1 %  just inside
                                         (9.71, False),     # 2.9 %  just outside
                                         (10.0, False),     # no gain
                                         (10.5, False)])    # worse
def test_overall_gain_boundary(cand_mae, ok):
    r = decide(PROD, cand(mae=cand_mae))
    assert r["criteria"]["mae_rel_gain"] is ok
    assert r["promote"] is ok


def test_gain_is_relative_not_absolute():
    small = {**PROD, "mae": 1.0}
    assert decide(small, cand(mae=0.96))["criteria"]["mae_rel_gain"] is True    # 4 % of 1.0 -> pass
    assert decide(small, cand(mae=0.98))["criteria"]["mae_rel_gain"] is False   # 2 % of 1.0 -> fail


# ---------------------------------------------------------------- latency
@pytest.mark.parametrize("p95,ok", [(9.99, True), (10.0, True), (10.01, False), (55.0, False)])
def test_latency_boundary(p95, ok):
    r = decide(PROD, cand(p95_ms=p95))
    assert r["criteria"]["p95_latency"] is ok
    assert r["promote"] is ok


# ---------------------------------------------------------------- slices (rush hour, rain)
@pytest.mark.parametrize("rush,ok", [(12.59, True),    # +4.9 %  just inside
                                     (12.60, True),    # +5.0 %  at the limit
                                     (12.61, False)])  # +5.1 %  just outside
def test_rush_slice_boundary(rush, ok):
    r = decide(PROD, cand(mae_rush=rush))
    assert r["criteria"]["rush_slice"] is ok
    assert r["promote"] is ok


@pytest.mark.parametrize("rain,ok", [(11.54, True), (11.55, True), (11.56, False)])
def test_rain_slice_boundary(rain, ok):
    r = decide(PROD, cand(mae_rain=rain))
    assert r["criteria"]["rain_slice"] is ok
    assert r["promote"] is ok


def test_better_overall_but_slice_regresses_is_blocked():
    # 20 % better on average, but 10 % worse on rainy deliveries -> must NOT promote
    r = decide(PROD, cand(mae=8.0, mae_rain=12.1))
    assert r["criteria"]["mae_rel_gain"] is True
    assert r["criteria"]["rain_slice"] is False
    assert r["promote"] is False


def test_every_failure_is_reported_not_just_the_first():
    r = decide(PROD, cand(mae=11.0, p95_ms=20.0, mae_rush=20.0, mae_rain=20.0))
    assert r["promote"] is False
    assert not any(r["criteria"].values())


# ---------------------------------------------------------------- custom thresholds
def test_custom_thresholds_are_respected():
    c = cand(mae=8.0)                                             # 20 % gain
    assert decide(PROD, c)["promote"] is True
    assert decide(PROD, c, min_rel_gain=0.60)["promote"] is False
    assert decide(PROD, c, min_rel_gain=0.20)["promote"] is True
    assert decide(PROD, cand(p95_ms=4.0), max_p95_ms=3.5)["promote"] is False
    assert decide(PROD, cand(mae_rush=12.9), max_slice_regression=0.10)["promote"] is True


# ---------------------------------------------------------------- purity
def test_decide_is_pure_and_deterministic():
    p, c = copy.deepcopy(PROD), cand()
    first = decide(p, c)
    assert p == PROD and c == cand()                              # inputs not mutated
    assert decide(p, c) == first                                  # same input -> same output


def test_missing_metric_raises():
    with pytest.raises(KeyError):
        decide(PROD, {"mae": 8.0, "mae_rush": 10.0, "p95_ms": 4.0})
