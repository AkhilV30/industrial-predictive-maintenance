"""Combining per-seed predictions into an ensemble mean and spread."""

from __future__ import annotations

import numpy as np


def ensemble_stats(preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and (sample) standard deviation across members.

    Args:
        preds: Array of shape ``(n_members, n_points)``.
    """
    preds = np.asarray(preds, dtype=float)
    if preds.ndim != 2 or preds.shape[0] < 2:
        raise ValueError("need predictions of shape (n_members >= 2, n_points)")
    return preds.mean(axis=0), preds.std(axis=0, ddof=1)
