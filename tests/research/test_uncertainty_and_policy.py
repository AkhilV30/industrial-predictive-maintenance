from __future__ import annotations

import numpy as np
import pytest

from pdm.decision.policy import (
    EngineTrace,
    age_rule,
    build_traces,
    evaluate_policy,
    fleet_cost,
    oracle_result,
    run_to_failure_result,
    simulate_engine,
    threshold_rule,
    tune_threshold,
)
from pdm.uncertainty.conformal import (
    ConformalCalibrator,
    conformal_quantile,
    gaussian_interval,
    interval_metrics,
)
from pdm.uncertainty.ensemble import ensemble_stats


def _heteroscedastic(n: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    mu = rng.uniform(0, 120, n)
    sigma = rng.uniform(1, 15, n)
    y = mu + sigma * rng.standard_normal(n)
    return y, mu, sigma


def test_conformal_quantile_is_conservative() -> None:
    scores = np.arange(1, 10, dtype=float)  # n = 9
    assert conformal_quantile(scores, 0.1) == 9.0  # ceil(10 * 0.9) / 9 = 1 -> max
    assert conformal_quantile(scores, 0.5) == 5.0


@pytest.mark.parametrize("score", ["absolute", "normalized"])
def test_split_conformal_reaches_nominal_coverage(score: str) -> None:
    rng = np.random.default_rng(0)
    y_c, mu_c, sd_c = _heteroscedastic(2000, rng)
    y_t, mu_t, sd_t = _heteroscedastic(5000, rng)
    cal = ConformalCalibrator.fit(y_c, mu_c, sd_c, score)  # type: ignore[arg-type]
    lo, hi = cal.interval(mu_t, sd_t, 0.1, lower_bound=-np.inf)
    cov = interval_metrics(y_t, lo, hi, 0.1)["coverage"]
    assert 0.88 <= cov <= 0.93
    lower = cal.lower(mu_t, sd_t, 0.1, floor=-np.inf)
    assert 0.88 <= np.mean(y_t >= lower) <= 0.93


def test_normalized_intervals_adapt_to_spread() -> None:
    rng = np.random.default_rng(1)
    y, mu, sd = _heteroscedastic(3000, rng)
    norm_cal = ConformalCalibrator.fit(y, mu, sd, "normalized")
    abs_cal = ConformalCalibrator.fit(y, mu, sd, "absolute")
    y_t, mu_t, sd_t = _heteroscedastic(3000, rng)
    for cal in (norm_cal, abs_cal):
        lo, hi = cal.interval(mu_t, sd_t, 0.1, lower_bound=-np.inf)
        cal_metrics = interval_metrics(y_t, lo, hi, 0.1)
        assert cal_metrics["coverage"] > 0.87
    n_lo, n_hi = norm_cal.interval(mu_t, sd_t, 0.1, lower_bound=-np.inf)
    a_lo, a_hi = abs_cal.interval(mu_t, sd_t, 0.1, lower_bound=-np.inf)
    assert (
        interval_metrics(y_t, n_lo, n_hi, 0.1)["interval_score"]
        < interval_metrics(y_t, a_lo, a_hi, 0.1)["interval_score"]
    )


def test_cdf_is_monotone_and_bounded() -> None:
    rng = np.random.default_rng(2)
    y, mu, sd = _heteroscedastic(500, rng)
    cal = ConformalCalibrator.fit(y, mu, sd)
    probs = [cal.cdf(h, np.array([50.0]), np.array([5.0]))[0] for h in (0, 30, 50, 70, 200)]
    assert all(0 < p <= 1 for p in probs)
    assert probs == sorted(probs)
    restored = ConformalCalibrator.from_state_dict(cal.state_dict())
    assert restored.cdf(40.0, np.array([50.0]), np.array([5.0]))[0] == pytest.approx(
        cal.cdf(40.0, np.array([50.0]), np.array([5.0]))[0]
    )


def test_gaussian_interval_and_ensemble_stats() -> None:
    mu, sd = ensemble_stats(np.array([[1.0, 10.0], [3.0, 10.0]]))
    np.testing.assert_allclose(mu, [2.0, 10.0])
    np.testing.assert_allclose(sd, [np.sqrt(2), 0.0])
    _, hi = gaussian_interval(np.array([10.0]), np.array([1.0]), 0.05, floor=0)
    assert hi[0] - 10 == pytest.approx(1.959964, rel=1e-4)
    with pytest.raises(ValueError):
        ensemble_stats(np.ones((1, 3)))


def _trace(failure: int, rul_pred: np.ndarray) -> EngineTrace:
    cycles = np.arange(1, failure + 1)
    return EngineTrace(1, cycles, failure, {"point": rul_pred})


def test_simulate_engine_planned_vs_failed() -> None:
    t = _trace(100, np.maximum(100 - np.arange(1, 101), 0).astype(float))
    planned = simulate_engine(t, t.stats["point"] <= 20, lead_time=10)
    assert not planned.failed and planned.life_used == 90 and planned.wasted_life == 10
    late = simulate_engine(t, t.stats["point"] <= 5, lead_time=10)
    assert late.failed and late.life_used == 100
    never = simulate_engine(t, np.zeros(100, bool), lead_time=10)
    assert never.failed


def test_fleet_cost_rate_and_baselines() -> None:
    t = _trace(100, np.zeros(100))
    res = fleet_cost([simulate_engine(t, np.ones(100, bool), 0)], failure_cost=10)
    assert res.cost_rate == pytest.approx(1 / 1)  # replaced at cycle 1
    assert oracle_result([t], 10, 10).cost_rate == pytest.approx(1 / 99)
    assert run_to_failure_result([t], 10).cost_rate == pytest.approx(10 / 100)


def test_tuning_finds_cost_minimizing_threshold() -> None:
    traces = [_trace(f, (f - np.arange(1, f + 1)).astype(float)) for f in (120, 150, 200)]
    rule = threshold_rule("point")
    tau = tune_threshold(traces, rule, np.arange(0, 60, 1.0), lead_time=10, failure_cost=10)
    # a perfect predictor should trigger just early enough to beat the lead time
    assert 10 < tau <= 12
    res = evaluate_policy(traces, rule, tau, 10, 10)
    assert res.failure_rate == 0
    age = evaluate_policy(traces, age_rule, 100, 10, 10)
    assert age.failure_rate == 0 and age.mean_wasted_life > res.mean_wasted_life


def test_build_traces_recovers_failure_cycle() -> None:
    unit = np.array([7, 7, 7, 9, 9])
    cycle = np.array([3, 1, 2, 5, 6])
    y_true = np.array([7, 9, 8, 11, 10])
    traces = build_traces(unit, cycle, y_true, {"point": np.arange(5, dtype=float)})
    assert [t.failure_cycle for t in traces] == [10, 16]
    np.testing.assert_array_equal(traces[0].cycles, [1, 2, 3])
    np.testing.assert_array_equal(traces[0].stats["point"], [1.0, 2.0, 0.0])
