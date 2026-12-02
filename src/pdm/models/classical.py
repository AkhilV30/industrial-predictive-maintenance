"""Classical baselines on hand-crafted window statistics.

A strong reviewer question for any deep RUL model is "how much better is it
than gradient boosting on simple features?". These baselines answer it.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


class Regressor(Protocol):
    def fit(self, x: np.ndarray, y: np.ndarray) -> object: ...
    def predict(self, x: np.ndarray) -> np.ndarray: ...


def window_features(x: np.ndarray) -> np.ndarray:
    """Summarize each window by last value, mean, standard deviation and linear slope.

    Args:
        x: Windows of shape ``(n, window, n_features)``.

    Returns:
        Array of shape ``(n, 4 * n_features)``.
    """
    n, w, _ = x.shape
    t = np.arange(w, dtype=np.float32)
    t_centered = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
    slope = np.einsum("t,ntf->nf", t_centered, x - x.mean(axis=1, keepdims=True))
    return np.concatenate([x[:, -1], x.mean(axis=1), x.std(axis=1), slope], axis=1).reshape(n, -1)


def build_classical_model(name: str, seed: int, **params: object) -> Regressor:
    """Instantiate a classical baseline by name (``ridge`` or ``lightgbm``)."""
    if name == "ridge":
        alpha = float(params.get("alpha", 1.0))  # type: ignore[arg-type]
        model: Pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        return model
    if name == "lightgbm":
        defaults: dict[str, object] = {
            "n_estimators": 600,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "min_child_samples": 40,
            "verbose": -1,
            "n_jobs": 1,
        }
        defaults.update(params)
        return LGBMRegressor(random_state=seed, **defaults)  # type: ignore[arg-type]
    raise ValueError(f"Unknown classical model {name!r}; expected 'ridge' or 'lightgbm'")


CLASSICAL_MODELS: tuple[str, ...] = ("ridge", "lightgbm")
