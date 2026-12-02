"""Hot-reloading a promoted bundle into the running API."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pdm.config import ExperimentConfig
from pdm.pipeline import prepare_subset

from .test_training_serving_drift import _write_bundle


@pytest.fixture(scope="module")
def bundle(fake_cmapss: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    prepared = prepare_subset("FD001", ExperimentConfig(), "uq", str(fake_cmapss))
    return _write_bundle(prepared, tmp_path_factory.mktemp("bundle") / "FD001", model="ridge")


def test_api_reloads_a_promoted_bundle(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pdm.serving import api

    live = tmp_path / "FD001"
    shutil.copytree(bundle, live)
    monkeypatch.setenv("PDM_BUNDLE", str(live))
    monkeypatch.setenv("PDM_ADMIN_TOKEN", "s3cret")
    api.get_predictor.cache_clear()
    client = TestClient(api.create_app())
    assert client.get("/v2/model").json()["revision"] == 0

    # Retraining promotes a new revision in place.
    manifest = json.loads((live / "manifest.json").read_text())
    (live / "manifest.json").write_text(json.dumps({**manifest, "revision": 1}))
    assert client.post("/v2/model/reload").status_code == 401
    headers = {"X-Admin-Token": "s3cret"}
    res = client.post("/v2/model/reload", headers=headers)
    assert res.status_code == 200 and res.json()["revision"] == 1
    assert client.get("/v2/model").json()["revision"] == 1

    # A broken bundle is rejected and the service keeps the model it had.
    (live / "manifest.json").unlink()
    assert client.post("/v2/model/reload", headers=headers).status_code == 503
    assert client.get("/v2/model").json()["revision"] == 1
    api.get_predictor.cache_clear()
