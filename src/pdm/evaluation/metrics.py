"""RUL accuracy metrics.

The PHM08 score (Saxena et al., 2008) is the standard C-MAPSS metric next to
RMSE. It is asymmetric: predicting failure too late (overestimating RUL) costs
more than predicting it too early, because a late call means an unplanned
failure.
"""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def phm08_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Sum over engines of ``exp(-d/13) - 1`` if early, ``exp(d/10) - 1`` if late.

    ``d = y_pred - y_true``. Lower is better; a perfect model scores 0.
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def regression_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, PHM08 score and the share of late predictions."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "phm08": phm08_score(y_true, y_pred),
        "late_fraction": float(np.mean(d > 0)),
        "n": float(len(d)),
    }
