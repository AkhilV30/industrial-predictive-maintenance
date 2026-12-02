"""Drift-triggered retraining gate and the streaming fleet monitor."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from pdm.config import ExperimentConfig
from pdm.data.cmapss import load_subset
from pdm.pipeline import prepare_subset
from pdm.retrain import estimate_n_conditions, retrain_if_drifted
from pdm.serving.bundle import RULPredictor
from pdm.serving.stream import FleetMonitor

from .test_training_serving_drift import _write_bundle

CFG = ExperimentConfig(seeds=(0, 1))


@pytest.fixture(scope="module")
def ridge_bundle(fake_cmapss: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    prepared = prepare_subset("FD001", CFG, "uq", str(fake_cmapss))
    return _write_bundle(prepared, tmp_path_factory.mktemp("champion") / "FD001", model="ridge")


def test_estimate_n_conditions(fake_cmapss: Path) -> None:
    assert estimate_n_conditions(load_subset("FD001", fake_cmapss).train) == 1
    assert estimate_n_conditions(load_subset("FD002", fake_cmapss).train) == 6


def test_no_drift_means_no_retraining(ridge_bundle: Path, fake_cmapss: Path) -> None:
    train = load_subset("FD001", fake_cmapss).train
    decision = retrain_if_drifted(
        ridge_bundle, train[train.unit <= 20], train[train.unit > 20], CFG
    )
    assert not decision.drift.drift_detected
    assert not decision.retrained and not decision.promoted
    assert decision.challenger is None


def test_new_operating_conditions_trigger_promotion(
    ridge_bundle: Path, fake_cmapss: Path, tmp_path: Path
) -> None:
    reference = load_subset("FD001", fake_cmapss).train
    new_fleet = load_subset("FD002", fake_cmapss).train
    out = tmp_path / "FD001_r1"
    decision = retrain_if_drifted(
        ridge_bundle, reference, new_fleet, CFG, out_dir=out, min_coverage=0.5
    )
    assert decision.drift.drift_detected and decision.retrained
    assert decision.champion is not None and decision.challenger is not None
    assert decision.challenger.rmse < decision.champion.rmse
    assert decision.promoted and decision.bundle_dir == str(out)
    assert sum(decision.engines.values()) == new_fleet.unit.nunique()

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["revision"] == 1
    assert manifest["retrain"]["n_conditions"] == 6
    promoted = RULPredictor(out)
    hist = load_subset("FD002", fake_cmapss).test
    pred = promoted.predict(hist[hist.unit == 1].drop(columns=["unit", "rul"]))
    assert pred.interval_low <= pred.rul <= pred.interval_high


def test_promotion_requires_coverage(ridge_bundle: Path, fake_cmapss: Path) -> None:
    decision = retrain_if_drifted(
        ridge_bundle,
        load_subset("FD001", fake_cmapss).train,
        load_subset("FD002", fake_cmapss).train,
        replace(CFG, seeds=(0, 1)),
        min_coverage=1.01,
    )
    assert decision.retrained and not decision.promoted
    assert "coverage" in decision.reason


def _message(unit: int, row) -> dict:  # type: ignore[no-untyped-def]
    return {
        "equipment_id": f"engine-{unit}",
        "time_cycle": int(row.cycle),
        "operating_settings": {f"op_setting_{k}": getattr(row, f"setting_{k}") for k in (1, 2, 3)},
        "sensors": {f"sensor_{k}": getattr(row, f"s_{k}") for k in range(1, 22)},
    }


def test_fleet_monitor_buffers_per_engine(ridge_bundle: Path, fake_cmapss: Path) -> None:
    test = load_subset("FD001", fake_cmapss).test
    predictor = RULPredictor(ridge_bundle)
    monitor = FleetMonitor(predictor)
    rows = {u: list(test[test.unit == u].itertuples()) for u in (1, 2)}
    for i in range(40):
        for u in (1, 2):
            if i < len(rows[u]):
                eid, pred = monitor.update(_message(u, rows[u][i]))
    assert len(monitor) == 2
    assert pred.cycles_observed == predictor.window  # buffer is capped at the window

    # A cycle number going backwards (engine replaced) resets that engine's buffer.
    _, reset = monitor.update(_message(1, rows[1][0]))
    assert reset.cycles_observed == 1

    event = monitor.to_event(eid, pred)
    assert event["model_version"] == "FD001-r0"
    assert event["interval_low"] <= event["rul_cycles"] <= event["interval_high"]
    assert isinstance(event["maintenance_recommended"], bool)


def test_service_pipeline_promotes_in_place(
    ridge_bundle: Path, fake_cmapss: Path, tmp_path: Path
) -> None:
    """The streaming stack's scheduler adapter: retrain, gate, swap, keep a rollback copy."""
    import shutil
    import sys

    import yaml

    sys.path.insert(0, str(Path(__file__).parents[2] / "predictive-maintenance" / "ml_pipeline"))
    from retrain.retrain_pipeline import RetrainingPipeline

    champion = tmp_path / "models" / "FD001"
    shutil.copytree(ridge_bundle, champion)
    config = {
        "pipeline": {"auto_deploy": True, "require_approval": False, "min_coverage": 0.5},
        "bundles": {
            "champion": str(champion),
            "candidates_dir": str(tmp_path / "candidates"),
            # Nothing listens here: a failed reload call must not fail the promotion.
            "reload_urls": ["http://127.0.0.1:9/v2/model/reload"],
        },
        "data_dir": str(fake_cmapss),
        "reference": {"subset": "FD001"},
        "incoming": {"source": "subset", "subset": "FD002"},
        "mlflow": {"enabled": False},
    }
    path = tmp_path / "retrain.yaml"
    path.write_text(yaml.safe_dump(config))
    pipeline = RetrainingPipeline(path)
    pipeline.exp_cfg = CFG

    result = pipeline.run_scheduled_check()
    assert result["status"] == "success", result
    assert result["drift_detected"] and result["promoted"] and result["deployed"]
    assert json.loads((champion / "manifest.json").read_text())["revision"] == 1
    previous = champion.with_name("FD001.previous")
    assert json.loads((previous / "manifest.json").read_text())["revision"] == 0
