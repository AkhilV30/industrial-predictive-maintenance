"""Drift-triggered retraining with a champion/challenger gate.

The loop a production fleet needs when engines start to look different from the
ones the model was trained on:

1. **Detect.** Normalize the reference fleet and the incoming fleet with the
   champion's own preprocessing and run both drift detectors
   (:func:`pdm.shift.drift.detect_drift`).
2. **Retrain.** If drift is found (or retraining is forced), split the incoming
   run-to-failure engines by engine into *adapt* (train + early-stop),
   *calibrate* and *evaluate* groups. Refit the operating-condition normalizer
   on reference + adapt engines (the number of regimes is estimated from the
   settings, since a new fleet can fly new regimes), train a fresh ensemble, and
   recalibrate the conformal intervals and the replacement threshold on the
   calibration engines.
3. **Compare.** Score champion (as deployed, no changes) and challenger on the
   evaluation engines, which neither has seen: RMSE, interval coverage and
   width, and the maintenance cost rate of each model's own policy.
4. **Promote.** Only if the challenger has lower RMSE *and* its intervals still
   cover at least ``min_coverage``. A promoted challenger is written as a new
   bundle revision with the comparison recorded in its manifest.

Everything is decided on engines the deciding model never trained on, so the
gate cannot be gamed by overfitting the adaptation data.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from pdm.config import ExperimentConfig
from pdm.data.cmapss import COLUMNS, SETTING_COLS, load_subset
from pdm.data.preprocess import ConditionNormalizer
from pdm.data.windows import WindowSet, make_windows, split_units
from pdm.decision.policy import (
    build_traces,
    evaluate_policy,
    oracle_result,
    threshold_rule,
    tune_threshold,
)
from pdm.evaluation.metrics import rmse
from pdm.experiments.store import Paths, write_table
from pdm.serving.bundle import RULPredictor, write_bundle
from pdm.shift.drift import DriftReport, detect_drift
from pdm.training.trainer import FittedModel, fit_model
from pdm.uncertainty.conformal import CONFORMAL_DELTA, ConformalCalibrator, interval_metrics
from pdm.uncertainty.ensemble import ensemble_stats

logger = logging.getLogger(__name__)

# Engine-level split of the incoming fleet.
NEW_FLEET_SPLIT = {"adapt_fit": 0.4, "adapt_val": 0.1, "calibrate": 0.2, "evaluate": 0.3}
EVAL_LEVEL = 0.9
THRESHOLD_GRID = np.arange(0, 121, 2.0)
# Tolerance (raw setting units, mostly altitude in kft) for regime estimation.
REGIME_TOLERANCE = 1.0


@dataclass(frozen=True)
class ModelScore:
    """How one model does on the evaluation engines."""

    rmse: float
    coverage: float
    width: float
    cost_vs_oracle: float
    failure_rate: float

    def as_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in self.__dict__.items()}


@dataclass(frozen=True)
class RetrainDecision:
    """Outcome of one detect -> retrain -> compare -> promote cycle."""

    drift: DriftReport
    retrained: bool
    promoted: bool
    reason: str
    champion: ModelScore | None = None
    challenger: ModelScore | None = None
    bundle_dir: str | None = None
    engines: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "drift": self.drift.as_dict(),
            "retrained": self.retrained,
            "promoted": self.promoted,
            "reason": self.reason,
            "champion": self.champion.as_dict() if self.champion else None,
            "challenger": self.challenger.as_dict() if self.challenger else None,
            "bundle_dir": self.bundle_dir,
            "engines": self.engines,
        }


def estimate_n_conditions(
    frame: pd.DataFrame, max_k: int = 8, tol: float = REGIME_TOLERANCE
) -> int:
    """Smallest number of k-means regimes whose clusters are all tighter than ``tol``.

    Settings within one C-MAPSS regime vary by sensor noise only (far below 1
    unit), while regimes are separated by thousands of feet of altitude, so an
    absolute tolerance on the RMS distance to the cluster center is robust.
    """
    settings = frame[SETTING_COLS].to_numpy(dtype=float)
    sample = settings[np.random.default_rng(0).choice(len(settings), min(len(settings), 20000))]
    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(sample)
        if np.sqrt(km.inertia_ / len(sample)) < tol:
            return k
    return max_k


def _windows(
    frame: pd.DataFrame,
    normalizer: ConditionNormalizer,
    features: list[str],
    cfg: ExperimentConfig,
    stride: int = 1,
) -> WindowSet:
    norm = normalizer.transform(frame)
    return make_windows(norm, features, cfg.data.window, cfg.data.rul_cap, stride=stride)


def _rows(frame: pd.DataFrame, units: np.ndarray) -> pd.DataFrame:
    return frame[frame["unit"].isin(units)]


def _predict(members: list[FittedModel], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return ensemble_stats(np.stack([m.predict(x) for m in members]))


def _tune_policy(
    calibrator: ConformalCalibrator,
    windows: WindowSet,
    mu: np.ndarray,
    sd: np.ndarray,
    alpha: float,
    lead_time: int,
    ratio: float,
) -> float:
    lower = calibrator.lower(mu, sd, alpha)
    traces = build_traces(windows.unit, windows.cycle, windows.y_true, {"lower": lower})
    return tune_threshold(traces, threshold_rule("lower"), THRESHOLD_GRID, lead_time, ratio)


def _score(
    members: list[FittedModel],
    normalizer: ConditionNormalizer,
    calibrator: ConformalCalibrator,
    policy: dict[str, Any],
    eval_rows: pd.DataFrame,
    features: list[str],
    cfg: ExperimentConfig,
) -> ModelScore:
    w = _windows(eval_rows, normalizer, features, cfg)
    mu, sd = _predict(members, w.x)
    lo, hi = calibrator.interval(mu, sd, 1 - EVAL_LEVEL)
    im = interval_metrics(w.y, lo, hi, 1 - EVAL_LEVEL)
    lower = calibrator.lower(mu, sd, float(policy["alpha"]))
    traces = build_traces(w.unit, w.cycle, w.y_true, {"lower": lower})
    lead, ratio = int(policy["lead_time"]), float(policy["failure_cost_ratio"])
    res = evaluate_policy(
        traces, threshold_rule("lower"), float(policy["replace_threshold"]), lead, ratio
    )
    oracle = oracle_result(traces, lead, ratio)
    return ModelScore(
        rmse=rmse(w.y, mu),
        coverage=im["coverage"],
        width=im["width"],
        cost_vs_oracle=res.cost_rate / oracle.cost_rate,
        failure_rate=res.failure_rate,
    )


def retrain_if_drifted(
    champion_dir: str | Path,
    reference: pd.DataFrame,
    new_fleet: pd.DataFrame,
    cfg: ExperimentConfig,
    out_dir: str | Path | None = None,
    force: bool = False,
    min_coverage: float = 0.85,
    seeds: tuple[int, ...] | None = None,
) -> RetrainDecision:
    """Run one detect -> retrain -> compare -> promote cycle.

    Args:
        champion_dir: Bundle currently in service.
        reference: Raw run-to-failure rows the champion was trained on
            (C-MAPSS columns plus ``rul``).
        new_fleet: Raw run-to-failure rows from the incoming fleet.
        cfg: Experiment configuration (window, training settings, seeds).
        out_dir: Where to write the promoted bundle. ``None`` evaluates only.
        force: Retrain even when no drift is detected.
        min_coverage: Lowest acceptable 90% interval coverage for promotion.
        seeds: Ensemble member seeds; defaults to ``cfg.seeds``.
    """
    champ = RULPredictor(champion_dir)
    features = champ.features
    cols = [*COLUMNS, "rul"]
    reference, new_fleet = reference[cols], new_fleet[cols]

    ref_w = _windows(reference, champ.normalizer, features, cfg)
    new_w = _windows(new_fleet, champ.normalizer, features, cfg)
    drift = detect_drift(
        champ.normalizer.transform(reference),
        champ.normalizer.transform(new_fleet),
        ref_w,
        new_w,
        features,
    )
    logger.info("drift report: %s", drift.as_dict())
    if not (drift.drift_detected or force):
        return RetrainDecision(drift, retrained=False, promoted=False, reason="no drift detected")

    groups = split_units(new_fleet["unit"].to_numpy(), NEW_FLEET_SPLIT, seed=cfg.split_seed)
    adapt_rows = _rows(new_fleet, groups["adapt_fit"])
    calib_rows = _rows(new_fleet, groups["calibrate"])
    eval_rows = _rows(new_fleet, groups["evaluate"])
    engines = {k: len(v) for k, v in groups.items()}

    # Challenger preprocessing: refit on everything it may train on.
    train_rows = pd.concat([reference, adapt_rows], ignore_index=True)
    n_cond = estimate_n_conditions(train_rows)
    normalizer = ConditionNormalizer(n_conditions=n_cond, sensors=features, seed=cfg.split_seed)
    normalizer.fit(train_rows)
    logger.info("challenger normalizer: %d operating regimes", n_cond)

    fit_w = _concat(
        _windows(reference, normalizer, features, cfg, cfg.data.stride),
        _windows(adapt_rows, normalizer, features, cfg, cfg.data.stride),
    )
    val_w = _windows(_rows(new_fleet, groups["adapt_val"]), normalizer, features, cfg)
    model = str(champ.manifest["model"])
    members = []
    for seed in seeds or cfg.seeds:
        logger.info("training challenger member %s seed %d", model, seed)
        members.append(
            fit_model(
                model,
                fit_w,
                val_w,
                cfg.data.rul_cap,
                seed,
                cfg.train_config_for(model),
                cfg.model_params.get(model, {}),
            )
        )

    cal_w = _windows(calib_rows, normalizer, features, cfg)
    mu, sd = _predict(members, cal_w.x)
    calibrator = ConformalCalibrator.fit(cal_w.y, mu, sd, "normalized", CONFORMAL_DELTA)
    policy = dict(champ.policy)
    policy["replace_threshold"] = _tune_policy(
        calibrator,
        cal_w,
        mu,
        sd,
        float(policy["alpha"]),
        int(policy["lead_time"]),
        float(policy["failure_cost_ratio"]),
    )

    champion = _score(
        champ.members, champ.normalizer, champ.calibrator, champ.policy, eval_rows, features, cfg
    )
    challenger = _score(members, normalizer, calibrator, policy, eval_rows, features, cfg)
    logger.info("champion %s | challenger %s", champion.as_dict(), challenger.as_dict())

    if challenger.rmse >= champion.rmse:
        reason = "challenger RMSE not better than champion"
    elif challenger.coverage < min_coverage:
        reason = f"challenger coverage {challenger.coverage:.3f} below {min_coverage}"
    else:
        reason = "challenger better on held-out engines"
    promoted = reason == "challenger better on held-out engines"

    bundle_dir = None
    if promoted and out_dir is not None:
        manifest = {
            **{k: v for k, v in champ.manifest.items() if k not in ("bundle_version", "n_members")},
            "revision": int(champ.manifest.get("revision", 0)) + 1,
            "policy": policy,
            "retrain": {
                "parent_revision": int(champ.manifest.get("revision", 0)),
                "n_conditions": n_cond,
                "engines": engines,
                "drift": drift.as_dict(),
                "champion": champion.as_dict(),
                "challenger": challenger.as_dict(),
            },
        }
        bundle_dir = str(write_bundle(Path(out_dir), members, normalizer, calibrator, manifest))
    return RetrainDecision(drift, True, promoted, reason, champion, challenger, bundle_dir, engines)


def _concat(a: WindowSet, b: WindowSet) -> WindowSet:
    # Engine ids can collide across fleets; offset the second fleet's ids.
    offset = int(a.unit.max()) + 1 if len(a) else 0
    return WindowSet(
        np.concatenate([a.x, b.x]),
        np.concatenate([a.y, b.y]),
        np.concatenate([a.y_true, b.y_true]),
        np.concatenate([a.unit, b.unit + offset]),
        np.concatenate([a.cycle, b.cycle]),
    )


def champion_reference(
    subset: str, cfg: ExperimentConfig, data_dir: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw rows of the engines a ``pdm uq`` champion trained on, and of its held-out engines."""
    from pdm.pipeline import SPLITS

    raw = load_subset(subset, data_dir)
    groups = split_units(raw.train["unit"].to_numpy(), SPLITS["uq"], seed=cfg.split_seed)
    reference = _rows(raw.train, np.concatenate([groups["fit"], groups["val"]]))
    return reference, _rows(raw.train, groups["holdout"])


def load_completed_engines(path: str | Path) -> pd.DataFrame:
    """Read run-to-failure engines from CSV or Parquet and label their RUL.

    The file needs ``unit``, ``cycle``, ``setting_1..3`` and ``s_1..s_21``; each
    engine's last row is taken as its failure, so only engines that have
    actually failed (or been retired at end of life) belong in it.
    """
    path = Path(path)
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in frame]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    frame = frame[COLUMNS].sort_values(["unit", "cycle"]).reset_index(drop=True)
    frame["rul"] = frame.groupby("unit")["cycle"].transform("max") - frame["cycle"]
    return frame


def retrain_study(
    cfg: ExperimentConfig,
    champion_dir: str | Path,
    targets: tuple[str, ...] = ("FD001", "FD003", "FD002"),
    data_dir: str | None = None,
    bundle_root: str | Path = "artifacts/retrained",
    seeds: tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Run the retraining loop from a champion bundle against several incoming fleets.

    The reference fleet is the champion subset's training engines that the
    champion was fit on (the ``uq`` regime's fit + validation engines). Using
    the champion's own subset as a target checks that the gate does *not*
    retrain without drift; the other targets introduce a new fault mode (FD003)
    and new operating conditions (FD002). Writes ``raw/retrain.json`` and
    ``tables/retrain.{md,csv}`` under ``cfg.output_dir``.
    """
    champ_manifest = json.loads((Path(champion_dir) / "manifest.json").read_text())
    source = str(champ_manifest["subset"])
    reference, holdout = champion_reference(source, cfg, data_dir)

    rows = []
    for target in targets:
        # The champion's own held-out engines are the no-drift control.
        new = holdout if target == source else load_subset(target, data_dir).train
        out = Path(bundle_root) / f"{source}_to_{target}"
        decision = retrain_if_drifted(champion_dir, reference, new, cfg, out_dir=out, seeds=seeds)
        rows.append({"source": source, "target": target, **decision.as_dict()})

    paths = Paths(Path(cfg.output_dir))
    paths.raw.mkdir(parents=True, exist_ok=True)
    (paths.raw / "retrain.json").write_text(json.dumps(rows, indent=2))
    _write_table(rows, paths.tables)
    return rows


def _write_table(rows: list[dict[str, Any]], tables: Path) -> None:
    def fmt(score: dict[str, float] | None, key: str, pct: bool = False) -> str:
        if not score:
            return "–"
        return f"{100 * score[key]:.0f}%" if pct else f"{score[key]:.2f}"

    records = []
    for r in rows:
        auc, p_auc = r["drift"]["domain_auc"], r["drift"]["domain_pvalue"]
        records.append(
            {
                "Incoming fleet": f"{r['source']} → {r['target']}",
                "Domain AUC (p)": f"{auc:.2f} ({p_auc:.2f})",
                "Drifted sensors": r["drift"]["n_drifted_sensors"],
                "Retrained": "yes" if r["retrained"] else "no",
                "RMSE champion → challenger": (
                    f"{fmt(r['champion'], 'rmse')} → {fmt(r['challenger'], 'rmse')}"
                    if r["retrained"]
                    else "–"
                ),
                "90% coverage": (
                    f"{fmt(r['champion'], 'coverage', True)} → "
                    f"{fmt(r['challenger'], 'coverage', True)}"
                    if r["retrained"]
                    else "–"
                ),
                "Cost vs oracle": (
                    f"{fmt(r['champion'], 'cost_vs_oracle')}x → "
                    f"{fmt(r['challenger'], 'cost_vs_oracle')}x"
                    if r["retrained"]
                    else "–"
                ),
                "Promoted": "yes" if r["promoted"] else "no",
            }
        )
    write_table(pd.DataFrame(records), tables / "retrain")
