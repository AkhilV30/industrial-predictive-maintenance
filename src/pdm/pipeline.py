"""Turning a raw C-MAPSS subset into model-ready window sets.

Two engine-level split regimes are used:

* ``benchmark``: 90% of training engines fit the model, 10% early-stop it.
  This matches how published C-MAPSS results use the training file.
* ``uq``: 65% fit, 10% early-stop, 25% held out. The held-out engines are
  complete run-to-failure trajectories, used to calibrate prediction intervals
  and to simulate maintenance policies. They never touch training.

In both regimes the official test set is scored on the last window of each
test engine against ``RUL_FD00x.txt``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from pdm.config import ExperimentConfig
from pdm.data.cmapss import INFORMATIVE_SENSORS, N_CONDITIONS, load_subset
from pdm.data.preprocess import ConditionNormalizer
from pdm.data.windows import WindowSet, make_windows, split_units

Regime = Literal["benchmark", "uq"]

SPLITS: dict[str, dict[str, float]] = {
    "benchmark": {"fit": 0.9, "val": 0.1},
    "uq": {"fit": 0.65, "val": 0.10, "holdout": 0.25},
}


@dataclass(frozen=True)
class PreparedSubset:
    """Normalized windows for one subset under one split regime."""

    subset: str
    regime: str
    normalizer: ConditionNormalizer
    features: list[str]
    fit: WindowSet
    val: WindowSet
    test: WindowSet
    holdout: WindowSet | None


def prepare_subset(
    subset: str,
    cfg: ExperimentConfig,
    regime: Regime = "benchmark",
    data_dir: str | None = None,
    normalizer: ConditionNormalizer | None = None,
) -> PreparedSubset:
    """Load, split by engine, normalize (fit on ``fit`` engines only) and window a subset.

    Args:
        subset: ``FD001`` .. ``FD004``.
        cfg: Experiment configuration.
        regime: Engine split regime, see module docstring.
        data_dir: Optional dataset directory.
        normalizer: A pre-fitted normalizer to reuse (used by the shift study to
            apply one subset's preprocessing to another subset).
    """
    raw = load_subset(subset, data_dir)
    groups = split_units(raw.train["unit"].to_numpy(), SPLITS[regime], seed=cfg.split_seed)
    fit_rows = raw.train[raw.train["unit"].isin(groups["fit"])]
    if normalizer is None:
        normalizer = ConditionNormalizer(n_conditions=N_CONDITIONS[subset], seed=cfg.split_seed)
        normalizer.fit(fit_rows)
    features = list(INFORMATIVE_SENSORS)
    train_norm = normalizer.transform(raw.train)
    test_norm = normalizer.transform(raw.test)
    w, cap = cfg.data.window, cfg.data.rul_cap

    def windows(units: np.ndarray, stride: int) -> WindowSet:
        rows = train_norm[train_norm["unit"].isin(units)]
        return make_windows(rows, features, w, cap, stride=stride)

    return PreparedSubset(
        subset=subset,
        regime=regime,
        normalizer=normalizer,
        features=features,
        fit=windows(groups["fit"], cfg.data.stride),
        val=windows(groups["val"], 1),
        test=make_windows(test_norm, features, w, cap, last_only=True),
        holdout=windows(groups["holdout"], 1) if "holdout" in groups else None,
    )
