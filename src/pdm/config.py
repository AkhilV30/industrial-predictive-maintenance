"""Experiment configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    window: int = 30
    rul_cap: float = 125.0
    stride: int = 1


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 80
    patience: int = 10
    num_threads: int = 1


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration shared by all experiments."""

    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    subsets: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")
    models: tuple[str, ...] = ("ridge", "lightgbm", "lstm", "attn_lstm", "cnn", "transformer")
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    split_seed: int = 0
    model_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    train_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    uq_model: str = "cnn"
    coverage_levels: tuple[float, ...] = (0.8, 0.9, 0.95)
    mc_dropout_samples: int = 30
    output_dir: str = "results"
    artifact_dir: str = "artifacts"
    track_mlflow: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
        data = DataConfig(**raw.pop("data", {}))
        train = TrainConfig(**raw.pop("train", {}))
        for key in ("subsets", "models", "seeds", "coverage_levels"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(data=data, train=train, **raw)

    def train_config_for(self, model: str) -> TrainConfig:
        """Training settings for one model family (global settings plus overrides)."""
        overrides = self.train_overrides.get(model, {})
        return replace(self.train, **overrides) if overrides else self.train
