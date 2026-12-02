"""Full experiment loop on synthetic data: train, analyze, export, serve."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from pdm.config import DataConfig, ExperimentConfig, TrainConfig
from pdm.experiments.analyze import analyze_all
from pdm.experiments.runs import benchmark_jobs, run_jobs, uq_jobs
from pdm.serving.bundle import RULPredictor, export_bundle


@pytest.mark.slow
def test_experiment_loop(fake_cmapss: Path, tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        data=DataConfig(window=30, rul_cap=125, stride=4),
        train=TrainConfig(max_epochs=2, patience=2, num_threads=1),
        subsets=("FD001", "FD003"),
        models=("ridge", "cnn"),
        seeds=(0, 1),
        uq_model="cnn",
        mc_dropout_samples=4,
        output_dir=str(tmp_path / "results"),
        artifact_dir=str(tmp_path / "artifacts"),
    )
    run_jobs(benchmark_jobs(cfg) + uq_jobs(cfg), cfg, workers=1, data_dir=str(fake_cmapss))
    # second call is a no-op: every job is already on disk
    assert run_jobs(benchmark_jobs(cfg), cfg, workers=1, data_dir=str(fake_cmapss)) == []
    summary = analyze_all(replace(cfg), str(fake_cmapss))
    for name in ("benchmark_rmse", "uncertainty", "policies"):
        assert (tmp_path / "results" / "tables" / f"{name}.md").exists()
    assert set(summary["benchmark"]["best_by_subset"]) == {"FD001", "FD003"}
    bundle = export_bundle(cfg, "FD001", tmp_path / "serving", str(fake_cmapss))
    assert RULPredictor(bundle).manifest["n_members"] == 2
