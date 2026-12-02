"""A portable serving bundle: ensemble + preprocessing + conformal calibration + policy.

Layout of a bundle directory::

    manifest.json          window, cap, features, policy threshold, metrics, provenance
    normalizer.json        operating-condition normalizer state
    calibrator.json        conformal residuals (ensemble-normalized score)
    members/seed<k>.pt     ensemble members

``RULPredictor`` loads a bundle and turns raw sensor history for an engine into
a RUL estimate, a calibrated interval, a failure probability and a maintenance
recommendation that follows the policy evaluated in the experiments.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pdm.config import ExperimentConfig
from pdm.data.cmapss import COLUMNS, SENSOR_COLS, SETTING_COLS
from pdm.data.preprocess import ConditionNormalizer
from pdm.data.windows import make_windows
from pdm.decision.policy import (
    HEADLINE_RATIO,
    LEAD_TIME,
    POLICY_ALPHA,
    build_traces,
    threshold_rule,
    tune_threshold,
)
from pdm.experiments.store import Paths, load_uq
from pdm.pipeline import prepare_subset
from pdm.training.trainer import FittedModel
from pdm.uncertainty.conformal import CONFORMAL_DELTA, ConformalCalibrator
from pdm.uncertainty.ensemble import ensemble_stats

BUNDLE_VERSION = 1


def export_bundle(
    cfg: ExperimentConfig, subset: str, out_dir: str | Path, data_dir: str | None = None
) -> Path:
    """Package the uncertainty-study ensemble for ``subset`` into a serving bundle.

    The replacement threshold is tuned on all held-out engines at the headline
    failure-cost ratio, exactly as the policy experiment does per fold.
    """
    out = Path(out_dir) / subset
    model_dir = Path(cfg.artifact_dir) / "uq" / "default" / subset / cfg.uq_model
    member_files = sorted(model_dir.glob("seed*"))
    uq = load_uq(Paths(Path(cfg.output_dir)), subset)
    if len(member_files) < 2 or uq is None:
        raise FileNotFoundError(f"No uncertainty-study runs for {subset}; run `pdm uq` first")

    prepared = prepare_subset(subset, cfg, "uq", data_dir)
    mu, sd = uq.hold_stats
    calibrator = ConformalCalibrator.fit(uq.hold_y, mu, sd, "normalized", CONFORMAL_DELTA)
    lower = calibrator.lower(mu, sd, POLICY_ALPHA)
    traces = build_traces(uq.hold_unit, uq.hold_cycle, uq.hold_y_true, {"conformal_lower": lower})
    threshold = tune_threshold(
        traces, threshold_rule("conformal_lower"), np.arange(0, 121, 2.0), LEAD_TIME, HEADLINE_RATIO
    )

    policy = {
        "statistic": "conformal_lower",
        "alpha": POLICY_ALPHA,
        "replace_threshold": threshold,
        "lead_time": LEAD_TIME,
        "failure_cost_ratio": HEADLINE_RATIO,
    }
    return write_bundle(
        out,
        [FittedModel.load(f) for f in member_files],
        prepared.normalizer,
        calibrator,
        {
            "subset": subset,
            "model": cfg.uq_model,
            "window": cfg.data.window,
            "rul_cap": cfg.data.rul_cap,
            "features": prepared.features,
            "policy": policy,
        },
    )


def write_bundle(
    out: Path,
    members: list[FittedModel],
    normalizer: ConditionNormalizer,
    calibrator: ConformalCalibrator,
    manifest: dict[str, Any],
) -> Path:
    """Write a bundle directory, replacing any previous contents.

    ``manifest`` must hold ``subset``, ``model``, ``window``, ``rul_cap``,
    ``features`` and ``policy``; ``revision`` (default 0) counts retrainings.
    """
    required = {"subset", "model", "window", "rul_cap", "features", "policy"}
    missing = required - manifest.keys()
    if missing:
        raise ValueError(f"manifest is missing {sorted(missing)}")
    if len(members) < 2:
        raise ValueError("a bundle needs at least two ensemble members")
    if out.exists():
        shutil.rmtree(out)
    (out / "members").mkdir(parents=True)
    for i, member in enumerate(members):
        member.save(out / "members" / f"seed{i}{member.file_suffix}")
    (out / "normalizer.json").write_text(json.dumps(normalizer.state_dict()))
    (out / "calibrator.json").write_text(json.dumps(calibrator.state_dict()))
    full = {
        "bundle_version": BUNDLE_VERSION,
        "revision": 0,
        **manifest,
        "n_members": len(members),
    }
    (out / "manifest.json").write_text(json.dumps(full, indent=2))
    return out


@dataclass(frozen=True)
class RULPrediction:
    """Everything a maintenance planner needs about one engine at one moment."""

    rul: float
    rul_std: float
    interval_low: float
    interval_high: float
    interval_level: float
    rul_lower_bound: float
    failure_probability: float
    risk_horizon: int
    maintenance_recommended: bool
    replace_threshold: float
    cycles_observed: int

    def as_dict(self) -> dict[str, Any]:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


class RULPredictor:
    """Load a bundle once, then predict for any engine's raw sensor history."""

    def __init__(self, bundle_dir: str | Path) -> None:
        root = Path(bundle_dir)
        self.manifest: dict[str, Any] = json.loads((root / "manifest.json").read_text())
        if self.manifest.get("bundle_version") != BUNDLE_VERSION:
            raise ValueError(f"Unsupported bundle version in {root}")
        self.normalizer = ConditionNormalizer.from_state_dict(
            json.loads((root / "normalizer.json").read_text())
        )
        self.calibrator = ConformalCalibrator.from_state_dict(
            json.loads((root / "calibrator.json").read_text())
        )
        self.members = [FittedModel.load(f) for f in sorted((root / "members").glob("seed*"))]
        self.window = int(self.manifest["window"])
        self.cap = float(self.manifest["rul_cap"])
        self.features: list[str] = list(self.manifest["features"])
        self.policy: dict[str, Any] = self.manifest["policy"]

    @property
    def info(self) -> dict[str, Any]:
        return {k: v for k, v in self.manifest.items() if k != "features"}

    def _windows(self, history: pd.DataFrame, last_only: bool = True) -> np.ndarray:
        missing = [c for c in ("cycle", *SETTING_COLS, *self.features) if c not in history]
        if missing:
            raise ValueError(f"history is missing columns: {missing}")
        frame = history.copy()
        for col in SENSOR_COLS:
            if col not in frame:
                frame[col] = 0.0  # unused sensors; dropped by the normalizer
        frame["unit"] = 0
        frame["rul"] = 0.0
        norm = self.normalizer.transform(frame[[*COLUMNS, "rul"]].sort_values("cycle"))
        return make_windows(norm, self.features, self.window, self.cap, last_only=last_only).x

    def predict(
        self, history: pd.DataFrame, level: float = 0.9, risk_horizon: int | None = None
    ) -> RULPrediction:
        """Predict from one engine's history (one row per cycle, oldest first).

        Args:
            history: Columns ``cycle``, ``setting_1..3`` and the model's sensors.
            level: Two-sided interval level, e.g. 0.9.
            risk_horizon: Horizon in cycles for the failure probability; defaults to
                the policy's lead time (the time needed to act).
        """
        if not 0.5 <= level < 1.0:
            raise ValueError("level must be in [0.5, 1)")
        horizon = int(risk_horizon if risk_horizon is not None else self.policy["lead_time"])
        x = self._windows(history)
        mu_arr, sd_arr = ensemble_stats(np.stack([m.predict(x) for m in self.members]))
        lo, hi = self.calibrator.interval(mu_arr, sd_arr, 1 - level)
        lower = self.calibrator.lower(mu_arr, sd_arr, float(self.policy["alpha"]))
        risk = self.calibrator.cdf(float(horizon), mu_arr, sd_arr)
        threshold = float(self.policy["replace_threshold"])
        return RULPrediction(
            rul=float(mu_arr[0]),
            rul_std=float(sd_arr[0]),
            interval_low=float(lo[0]),
            interval_high=float(hi[0]),
            interval_level=level,
            rul_lower_bound=float(lower[0]),
            failure_probability=float(risk[0]),
            risk_horizon=horizon,
            maintenance_recommended=bool(lower[0] <= threshold),
            replace_threshold=threshold,
            cycles_observed=len(history),
        )

    def trajectory(self, history: pd.DataFrame, level: float = 0.9) -> pd.DataFrame:
        """Predictions at every cycle from the first full window to the end of ``history``.

        Returns one row per cycle with ``rul``, ``interval_low``, ``interval_high``,
        ``rul_lower_bound``, ``failure_probability`` and ``maintenance_recommended``.
        """
        history = history.sort_values("cycle").reset_index(drop=True)
        x = self._windows(history, last_only=False)
        cycles = history["cycle"].to_numpy()[-len(x) :]
        mu, sd = ensemble_stats(np.stack([m.predict(x) for m in self.members]))
        lo, hi = self.calibrator.interval(mu, sd, 1 - level)
        lower = self.calibrator.lower(mu, sd, float(self.policy["alpha"]))
        risk = self.calibrator.cdf(float(self.policy["lead_time"]), mu, sd)
        return pd.DataFrame(
            {
                "cycle": cycles,
                "rul": mu,
                "interval_low": lo,
                "interval_high": hi,
                "rul_lower_bound": lower,
                "failure_probability": risk,
                "maintenance_recommended": lower <= float(self.policy["replace_threshold"]),
            }
        )
