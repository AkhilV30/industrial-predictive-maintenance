"""Operating-condition-aware normalization.

FD002 and FD004 mix six flight regimes (altitude, Mach, throttle). Raw sensor
values jump between regimes far more than they drift with wear, so sensors are
standardized *within* each regime. Regimes are recovered by k-means on the three
operational settings. For single-regime subsets this reduces to plain
standardization. All statistics are fit on training engines only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from pdm.data.cmapss import INFORMATIVE_SENSORS, SETTING_COLS

_EPS = 1e-8


@dataclass
class ConditionNormalizer:
    """Per-operating-condition z-scoring of sensor channels.

    Attributes:
        n_conditions: Number of operating regimes to cluster.
        sensors: Sensor columns to normalize and keep.
        seed: Random state for k-means.
    """

    n_conditions: int = 1
    sensors: list[str] = field(default_factory=lambda: list(INFORMATIVE_SENSORS))
    seed: int = 0
    _centers: np.ndarray | None = field(default=None, init=False, repr=False)
    _mean: np.ndarray | None = field(default=None, init=False, repr=False)
    _std: np.ndarray | None = field(default=None, init=False, repr=False)

    def _conditions(self, frame: pd.DataFrame) -> np.ndarray:
        if self.n_conditions == 1:
            return np.zeros(len(frame), dtype=int)
        if self._centers is None:
            raise RuntimeError("ConditionNormalizer is not fitted")
        settings = frame[SETTING_COLS].to_numpy(dtype=float)
        dist = ((settings[:, None, :] - self._centers[None, :, :]) ** 2).sum(axis=2)
        return np.asarray(dist.argmin(axis=1), dtype=int)

    def fit(self, frame: pd.DataFrame) -> ConditionNormalizer:
        """Fit regime clusters and per-regime statistics on training rows."""
        if self.n_conditions > 1:
            settings = frame[SETTING_COLS].to_numpy(dtype=float)
            kmeans = KMeans(n_clusters=self.n_conditions, n_init=10, random_state=self.seed)
            kmeans.fit(settings)
            self._centers = np.asarray(kmeans.cluster_centers_, dtype=float)
        cond = self._conditions(frame)
        values = frame[self.sensors].to_numpy(dtype=float)
        n_sensors = len(self.sensors)
        self._mean = np.zeros((self.n_conditions, n_sensors))
        self._std = np.ones((self.n_conditions, n_sensors))
        for c in range(self.n_conditions):
            rows = values[cond == c]
            if len(rows) == 0:
                continue
            self._mean[c] = rows.mean(axis=0)
            self._std[c] = rows.std(axis=0) + _EPS
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with normalized sensor columns and a ``condition`` column."""
        if self._mean is None or self._std is None:
            raise RuntimeError("ConditionNormalizer is not fitted")
        cond = self._conditions(frame)
        values = frame[self.sensors].to_numpy(dtype=float)
        normalized = (values - self._mean[cond]) / self._std[cond]
        out = frame[["unit", "cycle"]].copy()
        if "rul" in frame.columns:
            out["rul"] = frame["rul"].to_numpy()
        out["condition"] = cond
        out[self.sensors] = normalized
        return out

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)

    def state_dict(self) -> dict[str, Any]:
        """Serializable state for model bundles."""
        if self._mean is None or self._std is None:
            raise RuntimeError("ConditionNormalizer is not fitted")
        state: dict[str, Any] = {
            "n_conditions": self.n_conditions,
            "sensors": list(self.sensors),
            "mean": self._mean.tolist(),
            "std": self._std.tolist(),
        }
        if self._centers is not None:
            state["centers"] = self._centers.tolist()
        return state

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> ConditionNormalizer:
        norm = cls(n_conditions=int(state["n_conditions"]), sensors=list(state["sensors"]))
        norm._mean = np.asarray(state["mean"], dtype=float)
        norm._std = np.asarray(state["std"], dtype=float)
        if "centers" in state:
            norm._centers = np.asarray(state["centers"], dtype=float)
        return norm
