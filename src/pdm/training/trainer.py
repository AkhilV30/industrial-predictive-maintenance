"""Fitting deep and classical RUL models behind one interface."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pdm.config import TrainConfig
from pdm.data.windows import WindowSet
from pdm.models.classical import CLASSICAL_MODELS, Regressor, build_classical_model, window_features
from pdm.models.deep import DEEP_MODELS, build_deep_model
from pdm.training.seed import seed_everything

logger = logging.getLogger(__name__)


@dataclass
class FittedModel:
    """A trained RUL model that predicts in cycles (not in normalized units).

    Attributes:
        name: Model family name, e.g. ``cnn`` or ``lightgbm``.
        rul_cap: Target cap used during training; predictions are clipped to ``[0, cap]``.
        estimator: The underlying ``nn.Module`` or scikit-learn style regressor.
        history: Per-epoch validation RMSE for deep models.
        params: Hyper-parameters the model was built with.
    """

    name: str
    rul_cap: float
    window: int
    n_features: int
    estimator: Any
    history: list[float] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    train_seconds: float = 0.0

    @property
    def is_deep(self) -> bool:
        return self.name in DEEP_MODELS

    def predict(self, x: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        """Point prediction in cycles for windows ``x`` of shape ``(n, window, features)``."""
        if not self.is_deep:
            pred = np.asarray(self.estimator.predict(window_features(x)), dtype=float)
            return np.clip(pred, 0.0, self.rul_cap)
        self.estimator.eval()
        return self._predict_deep(x, batch_size)

    def predict_mc_dropout(self, x: np.ndarray, samples: int, seed: int = 0) -> np.ndarray:
        """Monte Carlo dropout: ``samples`` stochastic forward passes, shape ``(samples, n)``."""
        if not self.is_deep:
            raise ValueError("MC dropout needs a deep model")
        torch.manual_seed(seed)
        self.estimator.train()  # keep dropout active
        try:
            return np.stack([self._predict_deep(x, 4096) for _ in range(samples)])
        finally:
            self.estimator.eval()

    def _predict_deep(self, x: np.ndarray, batch_size: int) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(x[start : start + batch_size]))
                outs.append(self.estimator(batch).numpy())
        pred = np.concatenate(outs).astype(float) * self.rul_cap
        return np.clip(pred, 0.0, self.rul_cap)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": self.name,
            "rul_cap": self.rul_cap,
            "window": self.window,
            "n_features": self.n_features,
            "params": self.params,
            "history": self.history,
            "train_seconds": self.train_seconds,
        }
        if self.is_deep:
            torch.save({"meta": meta, "state_dict": self.estimator.state_dict()}, path)
        else:
            joblib.dump({"meta": meta, "estimator": self.estimator}, path)

    @classmethod
    def load(cls, path: Path) -> FittedModel:
        if path.suffix == ".pt":
            blob = torch.load(path, map_location="cpu", weights_only=False)
            meta = blob["meta"]
            module = build_deep_model(
                meta["name"], meta["n_features"], meta["window"], **meta["params"]
            )
            module.load_state_dict(blob["state_dict"])
            module.eval()
            estimator: Any = module
        else:
            blob = joblib.load(path)
            meta, estimator = blob["meta"], blob["estimator"]
        return cls(estimator=estimator, **meta)

    @property
    def file_suffix(self) -> str:
        return ".pt" if self.is_deep else ".joblib"


def _fit_deep(
    name: str,
    fit: WindowSet,
    val: WindowSet,
    rul_cap: float,
    seed: int,
    cfg: TrainConfig,
    params: dict[str, Any],
) -> FittedModel:
    seed_everything(seed, cfg.num_threads)
    n_features, window = fit.x.shape[2], fit.x.shape[1]
    model = build_deep_model(name, n_features, window, **params)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(fit.x), torch.from_numpy(fit.y / rul_cap)),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    loss_fn = nn.MSELoss()
    wrapper = FittedModel(
        name=name,
        rul_cap=rul_cap,
        window=window,
        n_features=n_features,
        estimator=model,
        params=params,
    )
    best_rmse, best_state, stale = float("inf"), copy.deepcopy(model.state_dict()), 0
    start = time.perf_counter()
    for epoch in range(cfg.max_epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb.float())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val_rmse = float(np.sqrt(np.mean((wrapper.predict(val.x) - val.y) ** 2)))
        wrapper.history.append(val_rmse)
        scheduler.step(val_rmse)
        if val_rmse < best_rmse - 1e-3:
            best_rmse, best_state, stale = val_rmse, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= cfg.patience:
                logger.debug("%s early stop at epoch %d (val RMSE %.2f)", name, epoch, best_rmse)
                break
    model.load_state_dict(best_state)
    model.eval()
    wrapper.train_seconds = time.perf_counter() - start
    return wrapper


def _fit_classical(
    name: str, fit: WindowSet, rul_cap: float, seed: int, params: dict[str, Any]
) -> FittedModel:
    start = time.perf_counter()
    estimator: Regressor = build_classical_model(name, seed, **params)
    estimator.fit(window_features(fit.x), fit.y)
    return FittedModel(
        name=name,
        rul_cap=rul_cap,
        window=fit.x.shape[1],
        n_features=fit.x.shape[2],
        estimator=estimator,
        params=params,
        train_seconds=time.perf_counter() - start,
    )


def fit_model(
    name: str,
    fit: WindowSet,
    val: WindowSet,
    rul_cap: float,
    seed: int,
    cfg: TrainConfig,
    params: dict[str, Any] | None = None,
) -> FittedModel:
    """Train one model. Deep models early-stop on validation RMSE of held-out engines."""
    params = dict(params or {})
    if name in DEEP_MODELS:
        return _fit_deep(name, fit, val, rul_cap, seed, cfg, params)
    if name in CLASSICAL_MODELS:
        return _fit_classical(name, fit, rul_cap, seed, params)
    raise ValueError(f"Unknown model {name!r}")
