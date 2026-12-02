"""Maintenance policies evaluated by simulation on held-out run-to-failure engines.

Setup (classic age-replacement with condition monitoring):

* An engine is monitored once per cycle. At cycle ``t`` a policy looks at a
  statistic (age, predicted RUL, or a lower confidence bound on RUL) and decides
  whether to order a replacement.
* A replacement takes ``lead_time`` cycles to happen. If the engine fails before
  then, the event is an unplanned failure costing ``failure_cost``; otherwise it
  is a planned replacement costing ``planned_cost`` (normalized to 1).
* The figure of merit is the long-run **cost per operating cycle**
  (renewal-reward theorem): total cost divided by total cycles of use. It
  rewards using engines long and punishes failures, so it captures the
  trade-off between wasted life and unplanned downtime in one number.

Each policy has one threshold, tuned on a separate set of engines to minimize
cost; it is then evaluated on engines it has never seen.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

# Defaults shared by the experiments and the serving bundle.
LEAD_TIME = 10  # cycles between ordering a replacement and doing it
HEADLINE_RATIO = 10.0  # unplanned failure cost / planned replacement cost
POLICY_ALPHA = 0.1  # one-sided miscoverage of the RUL lower bound used to decide


@dataclass(frozen=True)
class EngineTrace:
    """Predictions along one engine's life.

    Attributes:
        unit: Engine id.
        cycles: Monitoring cycles, increasing.
        failure_cycle: Cycle at which the engine fails (last recorded cycle).
        stats: Policy statistic name -> value at each monitoring cycle.
    """

    unit: int
    cycles: np.ndarray
    failure_cycle: int
    stats: dict[str, np.ndarray]


@dataclass(frozen=True)
class Outcome:
    failed: bool
    life_used: float
    wasted_life: float


@dataclass(frozen=True)
class FleetResult:
    cost_rate: float
    failure_rate: float
    mean_wasted_life: float
    n_engines: int


def simulate_engine(trace: EngineTrace, trigger: np.ndarray, lead_time: int) -> Outcome:
    """Simulate one engine given a boolean trigger per monitoring cycle."""
    hits = np.flatnonzero(trigger)
    if len(hits) == 0:
        return Outcome(failed=True, life_used=float(trace.failure_cycle), wasted_life=0.0)
    replace_at = float(trace.cycles[hits[0]] + lead_time)
    if replace_at >= trace.failure_cycle:
        return Outcome(failed=True, life_used=float(trace.failure_cycle), wasted_life=0.0)
    return Outcome(
        failed=False, life_used=replace_at, wasted_life=float(trace.failure_cycle - replace_at)
    )


def fleet_cost(
    outcomes: Sequence[Outcome], failure_cost: float, planned_cost: float = 1.0
) -> FleetResult:
    """Aggregate per-engine outcomes into the long-run cost rate."""
    failed = np.array([o.failed for o in outcomes], dtype=bool)
    life = np.array([o.life_used for o in outcomes], dtype=float)
    cost = np.where(failed, failure_cost, planned_cost).astype(float)
    return FleetResult(
        cost_rate=float(cost.sum()) / float(life.sum()),
        failure_rate=float(failed.mean()),
        mean_wasted_life=float(np.mean([o.wasted_life for o in outcomes])),
        n_engines=len(outcomes),
    )


TriggerRule = Callable[[EngineTrace, float], np.ndarray]


def threshold_rule(stat: str) -> TriggerRule:
    """Trigger when ``stats[stat] <= threshold`` (RUL-like statistics)."""

    def rule(trace: EngineTrace, threshold: float) -> np.ndarray:
        return np.asarray(trace.stats[stat] <= threshold)

    return rule


def age_rule(trace: EngineTrace, threshold: float) -> np.ndarray:
    """Time-based maintenance: trigger once the engine's age reaches ``threshold``."""
    return np.asarray(trace.cycles >= threshold)


def evaluate_policy(
    traces: Sequence[EngineTrace],
    rule: TriggerRule,
    threshold: float,
    lead_time: int,
    failure_cost: float,
) -> FleetResult:
    outcomes = [simulate_engine(t, rule(t, threshold), lead_time) for t in traces]
    return fleet_cost(outcomes, failure_cost)


def tune_threshold(
    traces: Sequence[EngineTrace],
    rule: TriggerRule,
    grid: np.ndarray,
    lead_time: int,
    failure_cost: float,
) -> float:
    """Threshold on ``grid`` with the lowest cost rate on ``traces``."""
    costs = [
        evaluate_policy(traces, rule, float(g), lead_time, failure_cost).cost_rate for g in grid
    ]
    return float(grid[int(np.argmin(costs))])


def oracle_result(
    traces: Sequence[EngineTrace], lead_time: int, failure_cost: float
) -> FleetResult:
    """Perfect foresight: replace exactly one cycle before failure."""
    outcomes = [Outcome(False, float(t.failure_cycle - 1), 1.0) for t in traces]
    del lead_time
    return fleet_cost(outcomes, failure_cost)


def run_to_failure_result(traces: Sequence[EngineTrace], failure_cost: float) -> FleetResult:
    outcomes = [Outcome(True, float(t.failure_cycle), 0.0) for t in traces]
    return fleet_cost(outcomes, failure_cost)


def build_traces(
    unit: np.ndarray, cycle: np.ndarray, y_true: np.ndarray, stats: dict[str, np.ndarray]
) -> list[EngineTrace]:
    """Group per-window statistics into one trace per engine (failure = last cycle + RUL)."""
    traces = []
    for u in np.unique(unit):
        m = unit == u
        order = np.argsort(cycle[m])
        cycles = cycle[m][order]
        failure = int(cycles[-1] + y_true[m][order][-1])
        traces.append(
            EngineTrace(int(u), cycles, failure, {k: v[m][order] for k, v in stats.items()})
        )
    return traces
