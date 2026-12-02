from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from pdm.config import ExperimentConfig, TrainConfig
from pdm.data.cmapss import COLUMNS, load_subset
from pdm.data.windows import WindowSet
from pdm.pipeline import prepare_subset
from pdm.serving.bundle import RULPredictor, write_bundle
from pdm.shift.drift import detect_drift, domain_classifier_test, healthy_baseline, ks_drift
from pdm.training.trainer import FittedModel, fit_model
from pdm.uncertainty.conformal import ConformalCalibrator
from pdm.uncertainty.ensemble import ensemble_stats

FAST = TrainConfig(max_epochs=2, patience=2, batch_size=128, num_threads=1)


@pytest.fixture(scope="module")
def prepared(fake_cmapss: Path):  # type: ignore[no-untyped-def]
    return prepare_subset("FD001", ExperimentConfig(), "uq", str(fake_cmapss))


@pytest.mark.parametrize("name", ["ridge", "lightgbm", "cnn", "lstm"])
def test_fit_predict_save_load_roundtrip(name: str, prepared, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    params = {"n_estimators": 20} if name == "lightgbm" else {}
    model = fit_model(name, prepared.fit, prepared.val, 125.0, seed=0, cfg=FAST, params=params)
    pred = model.predict(prepared.test.x)
    assert pred.shape == (len(prepared.test),)
    assert pred.min() >= 0 and pred.max() <= 125
    path = tmp_path / f"m{model.file_suffix}"
    model.save(path)
    np.testing.assert_allclose(FittedModel.load(path).predict(prepared.test.x), pred, rtol=1e-5)


def test_same_seed_same_model(prepared) -> None:  # type: ignore[no-untyped-def]
    a = fit_model("cnn", prepared.fit, prepared.val, 125.0, 3, FAST).predict(prepared.test.x)
    b = fit_model("cnn", prepared.fit, prepared.val, 125.0, 3, FAST).predict(prepared.test.x)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-4)


def test_mc_dropout_gives_spread(prepared) -> None:  # type: ignore[no-untyped-def]
    model = fit_model("cnn", prepared.fit, prepared.val, 125.0, 0, FAST)
    samples = model.predict_mc_dropout(prepared.test.x, samples=8)
    assert samples.shape == (8, len(prepared.test))
    assert samples.std(axis=0).mean() > 0
    # dropout is switched off again afterwards
    np.testing.assert_allclose(model.predict(prepared.test.x), model.predict(prepared.test.x))


def test_drift_detectors(fake_cmapss: Path, prepared) -> None:  # type: ignore[no-untyped-def]
    raw = load_subset("FD001", fake_cmapss)
    frame = prepared.normalizer.transform(raw.train)
    sensors = prepared.features
    early = healthy_baseline(frame, sensors, 30)
    assert len(early) == frame.unit.nunique()  # one row per engine
    _, _, n_same = ks_drift(early[early.index <= 20], early[early.index > 20], sensors)
    assert n_same == 0
    shifted = frame.copy()
    shifted[sensors] += 2.0
    moved = WindowSet(
        prepared.fit.x + 2.0,
        prepared.fit.y,
        prepared.fit.y_true,
        prepared.fit.unit,
        prepared.fit.cycle,
    )
    report = detect_drift(frame, shifted, prepared.fit, moved, sensors, n_permutations=9)
    assert report.drift_detected and report.n_drifted_sensors == len(sensors)
    assert report.domain_auc > 0.95 and report.domain_pvalue == pytest.approx(0.1)


def test_domain_classifier_null_is_not_flagged(prepared) -> None:  # type: ignore[no-untyped-def]
    fit = prepared.fit
    units = np.unique(fit.unit)
    half = np.isin(fit.unit, units[: len(units) // 2])
    auc, p = domain_classifier_test(fit.subset(half), fit.subset(~half), n_permutations=19)
    assert p > 0.05, (auc, p)


def _write_bundle(prepared, root: Path, model: str = "cnn") -> Path:  # type: ignore[no-untyped-def]
    members = [fit_model(model, prepared.fit, prepared.val, 125.0, s, FAST) for s in (0, 1)]
    mu, sd = ensemble_stats(np.stack([m.predict(prepared.holdout.x) for m in members]))
    cal = ConformalCalibrator.fit(prepared.holdout.y, mu, sd)
    manifest = {
        "subset": "FD001",
        "model": model,
        "window": 30,
        "rul_cap": 125.0,
        "features": prepared.features,
        "policy": {
            "statistic": "conformal_lower",
            "alpha": 0.1,
            "replace_threshold": 20.0,
            "lead_time": 10,
            "failure_cost_ratio": 10.0,
        },
    }
    return write_bundle(root, members, prepared.normalizer, cal, manifest)


@pytest.fixture(scope="module")
def bundle(prepared, tmp_path_factory: pytest.TempPathFactory) -> Path:  # type: ignore[no-untyped-def]
    return _write_bundle(prepared, tmp_path_factory.mktemp("bundle") / "FD001")


def _history(fake_cmapss: Path, unit: int = 1) -> pd.DataFrame:
    test = load_subset("FD001", fake_cmapss).test
    return test[test.unit == unit][COLUMNS[1:]].reset_index(drop=True)


def test_predictor_outputs_are_consistent(bundle: Path, fake_cmapss: Path) -> None:
    pred = RULPredictor(bundle).predict(_history(fake_cmapss))
    assert pred.interval_low <= pred.rul <= pred.interval_high
    assert pred.rul_lower_bound <= pred.rul
    assert 0 < pred.failure_probability <= 1
    assert pred.maintenance_recommended == (pred.rul_lower_bound <= 20.0)


def test_predictor_rejects_missing_columns(bundle: Path, fake_cmapss: Path) -> None:
    with pytest.raises(ValueError, match="missing"):
        RULPredictor(bundle).predict(_history(fake_cmapss).drop(columns=["s_2"]))


def test_api_end_to_end(bundle: Path, fake_cmapss: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PDM_BUNDLE", str(bundle))
    from pdm.serving import api

    api.get_predictor.cache_clear()
    client = TestClient(api.create_app())
    hist = _history(fake_cmapss)
    payload = {
        "equipment_id": "engine-1",
        "history": [
            {
                "cycle": int(r.cycle),
                "setting_1": r.setting_1,
                "setting_2": r.setting_2,
                "setting_3": r.setting_3,
                "sensors": {f"s_{i}": getattr(r, f"s_{i}") for i in range(1, 22)},
            }
            for r in hist.itertuples()
        ],
    }
    res = client.post("/v2/rul", json=payload)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["equipment_id"] == "engine-1"
    assert body["interval_low"] <= body["rul"] <= body["interval_high"]
    assert client.get("/v2/model").json()["n_members"] == 2
    assert client.get("/health").json() == {"status": "ok"}
    payload["history"] = payload["history"][::-1]
    assert client.post("/v2/rul", json=payload).status_code == 422
    api.get_predictor.cache_clear()
    os.environ.pop("PDM_BUNDLE", None)


def test_trajectory_matches_pointwise_prediction(bundle: Path, fake_cmapss: Path) -> None:
    predictor = RULPredictor(bundle)
    hist = _history(fake_cmapss)
    traj = predictor.trajectory(hist)
    assert len(traj) == len(hist) - predictor.window + 1
    last = predictor.predict(hist)
    assert traj["rul"].iloc[-1] == pytest.approx(last.rul)
    assert traj["interval_low"].iloc[-1] == pytest.approx(last.interval_low)
    assert (traj["interval_low"] <= traj["rul"]).all()


def test_domain_classifier_folds_always_hold_both_fleets(prepared) -> None:  # type: ignore[no-untyped-def]
    """Unbalanced fleets (many reference engines, few incoming) must not yield nan AUCs."""
    fit = prepared.fit
    units = np.unique(fit.unit)
    few = np.isin(fit.unit, units[:3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # sklearn warns when a fold has one class
        auc, p = domain_classifier_test(fit.subset(~few), fit.subset(few), n_permutations=9)
    assert np.isfinite(auc) and 0 < p <= 1
