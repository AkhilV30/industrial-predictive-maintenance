"""Sliding windows over engine trajectories and engine-level splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowSet:
    """Model-ready windows.

    Attributes:
        x: Array of shape ``(n_windows, window, n_features)``.
        y: Capped RUL at the last cycle of each window, shape ``(n_windows,)``.
        y_true: Uncapped RUL at the last cycle of each window.
        unit: Engine id of each window.
        cycle: Last cycle of each window.
    """

    x: np.ndarray
    y: np.ndarray
    y_true: np.ndarray
    unit: np.ndarray
    cycle: np.ndarray

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> WindowSet:
        return WindowSet(
            self.x[mask], self.y[mask], self.y_true[mask], self.unit[mask], self.cycle[mask]
        )


def _pad_front(values: np.ndarray, window: int) -> np.ndarray:
    """Repeat the first row so trajectories shorter than ``window`` still yield a window."""
    if len(values) >= window:
        return values
    pad = np.repeat(values[:1], window - len(values), axis=0)
    return np.concatenate([pad, values], axis=0)


def make_windows(
    frame: pd.DataFrame,
    features: list[str],
    window: int,
    rul_cap: float,
    last_only: bool = False,
    stride: int = 1,
) -> WindowSet:
    """Cut each engine trajectory into fixed-length windows.

    Args:
        frame: Normalized frame with ``unit``, ``cycle``, ``rul`` and feature columns.
        features: Feature columns, in model order.
        window: Window length in cycles.
        rul_cap: Piecewise-linear cap on the training target (Heimes, 2008).
        last_only: Keep only the window ending at each engine's last cycle, as in
            the official test protocol.
        stride: Step between consecutive windows.
    """
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    units: list[np.ndarray] = []
    cycles: list[np.ndarray] = []
    for unit, group in frame.sort_values(["unit", "cycle"]).groupby("unit", sort=True):
        values = _pad_front(group[features].to_numpy(dtype=np.float32), window)
        rul = _pad_front(group["rul"].to_numpy(dtype=np.float32)[:, None], window)[:, 0]
        cyc = _pad_front(group["cycle"].to_numpy()[:, None], window)[:, 0]
        ends = np.array([len(values)]) if last_only else np.arange(window, len(values) + 1, stride)
        idx = ends[:, None] - window + np.arange(window)[None, :]
        xs.append(values[idx])
        ys.append(rul[ends - 1])
        units.append(np.full(len(ends), unit))
        cycles.append(cyc[ends - 1])
    y_true = np.concatenate(ys).astype(np.float32)
    return WindowSet(
        x=np.concatenate(xs).astype(np.float32),
        y=np.minimum(y_true, rul_cap).astype(np.float32),
        y_true=y_true,
        unit=np.concatenate(units),
        cycle=np.concatenate(cycles),
    )


def split_units(units: np.ndarray, fractions: dict[str, float], seed: int) -> dict[str, np.ndarray]:
    """Partition engine ids into named groups (no engine appears in two groups).

    Args:
        units: Engine ids.
        fractions: Group name to fraction; must sum to 1.
        seed: Shuffle seed. Splits are a function of the seed only.
    """
    total = sum(fractions.values())
    if not np.isclose(total, 1.0):
        raise ValueError(f"fractions must sum to 1, got {total}")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(np.unique(units))
    n = len(shuffled)
    out: dict[str, np.ndarray] = {}
    start = 0
    names = list(fractions)
    for i, name in enumerate(names):
        stop = n if i == len(names) - 1 else start + round(fractions[name] * n)
        out[name] = np.sort(shuffled[start:stop])
        start = stop
    return out
