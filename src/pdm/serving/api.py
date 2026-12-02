"""FastAPI router for uncertainty-aware RUL predictions.

Mounted by the legacy inference service (``/v2``) and runnable on its own::

    PDM_BUNDLE=models/FD001 uvicorn pdm.serving.api:app --port 8000
"""

from __future__ import annotations

import hmac
import itertools
import os
import time
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, model_validator

from pdm.serving.bundle import RULPredictor


class CycleReading(BaseModel):
    """One operating cycle of raw sensor data."""

    cycle: int = Field(ge=1)
    setting_1: float
    setting_2: float
    setting_3: float
    sensors: dict[str, float] = Field(
        description="Sensor readings keyed s_1..s_21; the model uses 14 of them"
    )


class RULRequest(BaseModel):
    equipment_id: str = Field(min_length=1, max_length=64)
    history: list[CycleReading] = Field(min_length=1, max_length=5000)
    interval_level: float = Field(default=0.9, ge=0.5, lt=1.0)
    risk_horizon: int | None = Field(default=None, ge=1, le=200)

    @model_validator(mode="after")
    def cycles_increase(self) -> RULRequest:
        cycles = [r.cycle for r in self.history]
        if any(b <= a for a, b in itertools.pairwise(cycles)):
            raise ValueError("history cycles must be strictly increasing")
        return self


class RULResponse(BaseModel):
    equipment_id: str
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
    model: str
    latency_ms: float


def bundle_path() -> str:
    return os.environ.get("PDM_BUNDLE", "models/FD001")


@lru_cache(maxsize=1)
def get_predictor() -> RULPredictor:
    return RULPredictor(bundle_path())


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    """If ``PDM_ADMIN_TOKEN`` is set, admin endpoints need it in ``X-Admin-Token``."""
    expected = os.environ.get("PDM_ADMIN_TOKEN")
    if expected and not (x_admin_token and hmac.compare_digest(x_admin_token, expected)):
        raise HTTPException(status_code=401, detail="invalid or missing admin token")


router = APIRouter(prefix="/v2", tags=["rul-v2"])


@router.get("/model")
def model_info(predictor: RULPredictor = Depends(get_predictor)) -> dict[str, Any]:
    """Bundle metadata: model family, ensemble size, window and policy threshold."""
    return predictor.info


@router.post("/model/reload", dependencies=[Depends(require_admin)])
def reload_model() -> dict[str, Any]:
    """Load the bundle at ``$PDM_BUNDLE`` again, e.g. after retraining promoted a challenger.

    The new bundle is loaded and validated before the cached one is replaced, so
    a missing or broken bundle leaves the service on the model it was serving.
    """
    try:
        fresh = RULPredictor(bundle_path())
    except (OSError, ValueError, KeyError) as err:
        raise HTTPException(
            status_code=503, detail=f"bundle not reloaded, still serving the previous one: {err}"
        ) from err
    get_predictor.cache_clear()
    get_predictor()
    return fresh.info


@router.post("/rul", response_model=RULResponse)
def predict_rul(req: RULRequest, predictor: RULPredictor = Depends(get_predictor)) -> RULResponse:
    """RUL with a calibrated interval, failure probability and a replace/monitor decision."""
    start = time.perf_counter()
    rows = [
        {
            "cycle": r.cycle,
            "setting_1": r.setting_1,
            "setting_2": r.setting_2,
            "setting_3": r.setting_3,
            **r.sensors,
        }
        for r in req.history
    ]
    try:
        pred = predictor.predict(pd.DataFrame(rows), req.interval_level, req.risk_horizon)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    return RULResponse(
        equipment_id=req.equipment_id,
        **pred.as_dict(),
        model=f"{predictor.manifest['model']}-ensemble-{predictor.manifest['n_members']}",
        latency_ms=round(1000 * (time.perf_counter() - start), 2),
    )


def create_app() -> FastAPI:
    app = FastAPI(
        title="RUL service",
        version="2.0.0",
        description="Uncertainty-aware remaining-useful-life predictions",
    )
    app.include_router(router)

    @app.get("/health")
    def health() -> dict[str, str]:
        get_predictor()
        return {"status": "ok"}

    return app


app = create_app()
