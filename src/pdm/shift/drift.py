"""Detecting when incoming engines no longer look like the training fleet.

Two complementary detectors, both built around one fact: rows and windows from
the same engine are strongly correlated, so the unit of evidence is the
*engine*, not the row. Treating thousands of rows as independent makes every
test fire on a fleet that has not changed at all.

* **Healthy-baseline KS test.** For every engine, average each sensor over its
  first ``k`` cycles (when all engines are healthy), then compare the
  distributions of those per-engine averages between the reference and the
  incoming fleet. Early cycles only, so engines observed for different lengths
  of time remain comparable. Bonferroni-corrected across sensors.
* **Domain classifier.** Train a classifier to tell reference windows from
  incoming windows (summary features) with cross-validation *grouped by engine*,
  so it cannot score well by recognizing individual engines. With a few dozen
  engines per fleet the AUC of two identical fleets still varies widely (roughly
  0.35 to 0.7 for FD001 halves), so a fixed AUC cutoff is unreliable; the
  p-value comes from a permutation test that reshuffles which *engines* belong
  to which fleet. This detector also sees shifts in how engines degrade, which
  the healthy baseline cannot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pdm.data.windows import WindowSet
from pdm.models.classical import window_features


@dataclass(frozen=True)
class DriftReport:
    ks_statistics: dict[str, float]
    ks_pvalues: dict[str, float]
    n_drifted_sensors: int
    domain_auc: float
    domain_pvalue: float
    drift_detected: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "ks_max_statistic": max(self.ks_statistics.values()),
            "n_drifted_sensors": self.n_drifted_sensors,
            "domain_auc": self.domain_auc,
            "domain_pvalue": self.domain_pvalue,
            "drift_detected": self.drift_detected,
        }


def healthy_baseline(frame: pd.DataFrame, sensors: list[str], first_cycles: int) -> pd.DataFrame:
    """Per-engine mean of each sensor over the engine's first ``first_cycles`` cycles."""
    early = frame[frame.groupby("unit")["cycle"].rank(method="first") <= first_cycles]
    return early.groupby("unit")[sensors].mean()


def ks_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    sensors: list[str],
    alpha: float = 0.01,
    min_effect: float = 0.1,
) -> tuple[dict[str, float], dict[str, float], int]:
    """Per-sensor two-sample KS test.

    Inputs should hold one row per engine (see :func:`healthy_baseline`). A
    sensor counts as drifted when it is significant after Bonferroni correction
    *and* the KS statistic exceeds ``min_effect``.
    """
    stats, pvals = {}, {}
    for s in sensors:
        res = ks_2samp(reference[s].to_numpy(), current[s].to_numpy())
        stats[s], pvals[s] = float(res.statistic), float(res.pvalue)
    threshold = alpha / len(sensors)
    drifted = sum(1 for s in sensors if pvals[s] < threshold and stats[s] > min_effect)
    return stats, pvals, drifted


def _features_by_engine(
    w: WindowSet, per_engine: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Window features for at most ``per_engine`` random windows of each engine."""
    idx = np.concatenate(
        [
            rng.choice(rows, size=min(len(rows), per_engine), replace=False)
            for rows in (np.flatnonzero(w.unit == u) for u in np.unique(w.unit))
        ]
    )
    return window_features(w.x[idx]), w.unit[idx]


def _grouped_auc(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int) -> float:
    """Mean cross-validated AUC with folds grouped by engine and stratified by fleet.

    Plain group folds can put only one fleet's engines in a test fold, where AUC
    is undefined (``nan``), and a ``nan`` observed AUC would make the
    permutation test report drift. Stratifying keeps both fleets in every fold;
    the fold count is capped by the number of engines in the smaller fleet.
    """
    engines_per_class = min(len(np.unique(groups[y == c])) for c in (0, 1))
    if engines_per_class < 2:
        raise ValueError("each fleet needs at least two engines")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedGroupKFold(n_splits=min(folds, engines_per_class))
    return float(np.mean(cross_val_score(clf, x, y, groups=groups, cv=cv, scoring="roc_auc")))


def domain_classifier_test(
    reference: WindowSet,
    current: WindowSet,
    n_permutations: int = 99,
    per_engine: int = 10,
    folds: int = 5,
    seed: int = 0,
) -> tuple[float, float]:
    """Engine-grouped cross-validated AUC and its permutation p-value.

    Args:
        reference: Windows of the reference fleet.
        current: Windows of the incoming fleet.
        n_permutations: Engine-level label permutations for the null
            distribution; ``0`` skips the test (p-value ``nan``).
        per_engine: Windows sampled per engine (windows of one engine are
            near-duplicates, so more add cost, not evidence).
        folds: Cross-validation folds, grouped by engine.
        seed: Random state for sampling and permutations.
    """
    rng = np.random.default_rng(seed)
    xa, ua = _features_by_engine(reference, per_engine, rng)
    xb, ub = _features_by_engine(current, per_engine, rng)
    x = np.concatenate([xa, xb])
    groups = np.concatenate([[f"r{u}" for u in ua], [f"c{u}" for u in ub]])
    engines, engine_of_row = np.unique(groups, return_inverse=True)
    is_current = np.array([g.startswith("c") for g in engines])
    observed = _grouped_auc(x, is_current[engine_of_row].astype(int), groups, folds)
    if n_permutations == 0:
        return observed, float("nan")
    null = [
        _grouped_auc(x, rng.permutation(is_current)[engine_of_row].astype(int), groups, folds)
        for _ in range(n_permutations)
    ]
    p_value = (1 + sum(a >= observed for a in null)) / (1 + n_permutations)
    return observed, float(p_value)


def detect_drift(
    reference_frame: pd.DataFrame,
    current_frame: pd.DataFrame,
    reference_windows: WindowSet,
    current_windows: WindowSet,
    sensors: list[str],
    first_cycles: int = 30,
    alpha: float = 0.01,
    n_permutations: int = 99,
) -> DriftReport:
    """Run both detectors on normalized frames and windows.

    Drift is flagged when any sensor drifts in the healthy-baseline test (each
    sensor at ``0.01 / n_sensors``), or the domain classifier's permutation
    p-value is at most ``alpha``. Strict levels keep the combined false-alarm
    rate low, since a false alarm triggers a full retraining.
    """
    stats, pvals, n_drifted = ks_drift(
        healthy_baseline(reference_frame, sensors, first_cycles),
        healthy_baseline(current_frame, sensors, first_cycles),
        sensors,
    )
    auc, p_auc = domain_classifier_test(reference_windows, current_windows, n_permutations)
    return DriftReport(
        stats,
        pvals,
        n_drifted,
        auc,
        p_auc,
        drift_detected=n_drifted > 0 or bool(p_auc <= alpha),
    )
