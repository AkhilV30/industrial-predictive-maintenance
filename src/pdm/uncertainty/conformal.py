"""Split conformal prediction for RUL.

Split conformal prediction (Vovk et al., 2005; Lei et al., 2018) turns any point
predictor into intervals with a finite-sample coverage guarantee: if calibration
and test points are exchangeable, ``P(y in interval) >= 1 - alpha``. Two
nonconformity scores are used:

* **absolute**: ``|y - mu|``. Every interval has the same width.
* **normalized**: ``|y - mu| / (sigma + delta)`` with ``sigma`` the ensemble
  standard deviation. Intervals widen where the ensemble disagrees, which is
  what a maintenance planner needs: tight when the model is sure, wide when not.

One-sided lower bounds (``y >= L`` with probability ``1 - alpha``) drive the
maintenance policy, since the dangerous error is overestimating remaining life.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

Score = Literal["absolute", "normalized"]

# Floor (cycles) added to the ensemble std in the normalized score, so that a
# near-zero spread cannot produce a near-zero interval.
CONFORMAL_DELTA = 1.0


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ``k``-th smallest calibration score, ``k = ceil((n + 1)(1 - alpha))``.

    If ``k > n`` the exact guarantee needs an infinite interval; with the
    calibration sizes used here (thousands of windows) this does not occur, so
    the largest score is returned instead.
    """
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    if n == 0:
        raise ValueError("need at least one calibration score")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(scores[min(max(k, 1), n) - 1])


@dataclass(frozen=True)
class ConformalCalibrator:
    """Calibrated scale for intervals around a point prediction.

    Attributes:
        score: Nonconformity score type.
        delta: Floor added to ``sigma`` in the normalized score (cycles).
        residuals: Signed calibration residuals ``(y - mu) / scale``, kept so the
            calibrator can also return a full predictive distribution.
    """

    score: Score
    delta: float
    residuals: np.ndarray

    @classmethod
    def fit(
        cls,
        y: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray | None = None,
        score: Score = "normalized",
        delta: float = 1.0,
    ) -> ConformalCalibrator:
        y, mu = np.asarray(y, float), np.asarray(mu, float)
        scale = _scale(score, sigma, delta, len(mu))
        return cls(score=score, delta=delta, residuals=(y - mu) / scale)

    def interval(
        self, mu: np.ndarray, sigma: np.ndarray | None, alpha: float, lower_bound: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Two-sided ``1 - alpha`` interval."""
        q = conformal_quantile(np.abs(self.residuals), alpha)
        half = q * _scale(self.score, sigma, self.delta, len(mu))
        return np.maximum(mu - half, lower_bound), mu + half

    def lower(
        self, mu: np.ndarray, sigma: np.ndarray | None, alpha: float, floor: float = 0.0
    ) -> np.ndarray:
        """One-sided lower bound ``L`` with ``P(y >= L) >= 1 - alpha``."""
        q = conformal_quantile(-self.residuals, alpha)
        return np.maximum(mu - q * _scale(self.score, sigma, self.delta, len(mu)), floor)

    def cdf(
        self, threshold: float | np.ndarray, mu: np.ndarray, sigma: np.ndarray | None
    ) -> np.ndarray:
        """Conformal predictive probability ``P(y <= threshold)`` per prediction.

        Used as the failure-risk score: with ``threshold = h`` it estimates the
        probability that the engine fails within ``h`` cycles.
        """
        scale = _scale(self.score, sigma, self.delta, len(mu))
        z = (np.asarray(threshold, float) - np.asarray(mu, float)) / scale
        sorted_res = np.sort(self.residuals)
        counts = np.searchsorted(sorted_res, z, side="right")
        return np.asarray((counts + 1) / (len(sorted_res) + 1), dtype=float)

    def state_dict(self) -> dict[str, object]:
        return {"score": self.score, "delta": self.delta, "residuals": self.residuals.tolist()}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> ConformalCalibrator:
        score = state["score"]
        if score not in ("absolute", "normalized"):
            raise ValueError(f"unknown conformal score {score!r}")
        return cls(
            score=score,
            delta=float(state["delta"]),
            residuals=np.asarray(state["residuals"], dtype=float),
        )


def _scale(score: Score, sigma: np.ndarray | None, delta: float, n: int) -> np.ndarray:
    if score == "absolute":
        return np.ones(n)
    if sigma is None:
        raise ValueError("normalized score needs sigma")
    return np.asarray(sigma, float) + delta


def gaussian_interval(
    mu: np.ndarray, sigma: np.ndarray, alpha: float, floor: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Uncalibrated ``mu +/- z * sigma`` interval, the usual ensemble or MC-dropout output."""
    from scipy.stats import norm

    z = float(norm.ppf(1 - alpha / 2))
    return np.maximum(mu - z * sigma, floor), mu + z * sigma


def interval_metrics(
    y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float
) -> dict[str, float]:
    """Coverage, mean width and the interval (Winkler) score; lower score is better."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    width = hi - lo
    penalty = (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return {
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "width": float(np.mean(width)),
        "interval_score": float(np.mean(width + penalty)),
    }
