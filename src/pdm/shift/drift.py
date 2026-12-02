"""Detecting when incoming engines no longer look like the training fleet.

Two complementary detectors:

* **Healthy-baseline KS test.** Compare each sensor's distribution over the first
  ``k`` cycles of every engine (when all engines are healthy) between the
  reference fleet and the incoming fleet. Using early cycles only avoids a false
  alarm from the fact that test engines are cut off earlier in life than
  training engines. Bonferroni-corrected across sensors.
* **Domain classifier.** Train a classifier to tell reference windows from
  incoming windows (summary features, cross-validated). An AUC near 0.5 means the
  two are indistinguishable; values near 1 mean strong shift. This also sees
  shifts in how engines degrade, which the healthy baseline cannot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pdm.models.classical import window_features


@dataclass(frozen=True)
class DriftReport:
    ks_statistics: dict[str, float]
    ks_pvalues: dict[str, float]
    n_drifted_sensors: int
    domain_auc: float
    drift_detected: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "ks_max_statistic": max(self.ks_statistics.values()),
            "n_drifted_sensors": self.n_drifted_sensors,
            "domain_auc": self.domain_auc,
            "drift_detected": self.drift_detected,
        }


def healthy_baseline(frame: pd.DataFrame, sensors: list[str], first_cycles: int) -> pd.DataFrame:
    """Rows from each engine's first ``first_cycles`` cycles."""
    return frame[frame.groupby("unit")["cycle"].rank(method="first") <= first_cycles][sensors]


def ks_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    sensors: list[str],
    alpha: float = 0.01,
    min_effect: float = 0.1,
) -> tuple[dict[str, float], dict[str, float], int]:
    """Per-sensor two-sample KS test.

    A sensor counts as drifted when it is significant after Bonferroni
    correction *and* the KS statistic exceeds ``min_effect``; with thousands of
    rows, tiny irrelevant differences are otherwise always significant.
    """
    stats, pvals = {}, {}
    for s in sensors:
        res = ks_2samp(reference[s].to_numpy(), current[s].to_numpy())
        stats[s], pvals[s] = float(res.statistic), float(res.pvalue)
    threshold = alpha / len(sensors)
    drifted = sum(1 for s in sensors if pvals[s] < threshold and stats[s] > min_effect)
    return stats, pvals, drifted


def domain_classifier_auc(
    reference_windows: np.ndarray,
    current_windows: np.ndarray,
    max_per_class: int = 3000,
    seed: int = 0,
) -> float:
    """Cross-validated AUC of a classifier separating reference from current windows."""
    rng = np.random.default_rng(seed)

    def sample(x: np.ndarray) -> np.ndarray:
        idx = rng.choice(len(x), size=min(len(x), max_per_class), replace=False)
        return window_features(x[idx])

    a, b = sample(reference_windows), sample(current_windows)
    x = np.concatenate([a, b])
    y = np.concatenate([np.zeros(len(a)), np.ones(len(b))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return float(np.mean(cross_val_score(clf, x, y, cv=5, scoring="roc_auc")))


def detect_drift(
    reference_frame: pd.DataFrame,
    current_frame: pd.DataFrame,
    reference_windows: np.ndarray,
    current_windows: np.ndarray,
    sensors: list[str],
    first_cycles: int = 30,
    auc_threshold: float = 0.75,
) -> DriftReport:
    """Run both detectors on normalized frames and windows."""
    stats, pvals, n_drifted = ks_drift(
        healthy_baseline(reference_frame, sensors, first_cycles),
        healthy_baseline(current_frame, sensors, first_cycles),
        sensors,
    )
    auc = domain_classifier_auc(reference_windows, current_windows)
    return DriftReport(
        stats, pvals, n_drifted, auc, drift_detected=n_drifted > 0 or auc > auc_threshold
    )
