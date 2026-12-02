"""Training jobs for the benchmark, ablation and uncertainty experiments.

A job is one (experiment, variant, subset, model, seed) tuple. Each job writes:

* the fitted model to ``<artifact_dir>/<experiment>/<variant>/<subset>/<model>/seed<k>``;
* predictions and metrics to
  ``<output_dir>/raw/<experiment>/<variant>/<subset>_<model>_seed<k>.npz``.

Jobs whose output exists are skipped, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from pdm.config import DataConfig, ExperimentConfig
from pdm.data.cmapss import load_subset
from pdm.data.preprocess import ConditionNormalizer
from pdm.data.windows import split_units
from pdm.evaluation.metrics import regression_report
from pdm.pipeline import SPLITS, PreparedSubset, Regime, prepare_subset
from pdm.training.trainer import fit_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Variant:
    """A named configuration change used for ablations."""

    name: str
    window: int | None = None
    condition_norm: bool = True


VARIANTS: dict[str, Variant] = {
    "default": Variant("default"),
    "window50": Variant("window50", window=50),
    "no_condition_norm": Variant("no_condition_norm", condition_norm=False),
}


@dataclass(frozen=True)
class Job:
    experiment: str  # "benchmark" or "uq"
    variant: str
    subset: str
    model: str
    seed: int

    @property
    def regime(self) -> Regime:
        return "uq" if self.experiment == "uq" else "benchmark"

    def stem(self) -> str:
        return f"{self.subset}_{self.model}_seed{self.seed}"

    def output_path(self, cfg: ExperimentConfig) -> Path:
        return Path(cfg.output_dir) / "raw" / self.experiment / self.variant / f"{self.stem()}.npz"

    def artifact_stem(self, cfg: ExperimentConfig) -> Path:
        return (
            Path(cfg.artifact_dir)
            / self.experiment
            / self.variant
            / self.subset
            / self.model
            / f"seed{self.seed}"
        )


def variant_config(cfg: ExperimentConfig, variant: Variant) -> ExperimentConfig:
    if variant.window is None:
        return cfg
    return replace(
        cfg,
        data=DataConfig(window=variant.window, rul_cap=cfg.data.rul_cap, stride=cfg.data.stride),
    )


@lru_cache(maxsize=8)
def _prepared_cached(
    subset: str,
    regime: Regime,
    variant_name: str,
    data_cfg: DataConfig,
    split_seed: int,
    data_dir: str | None,
) -> PreparedSubset:
    variant = VARIANTS[variant_name]
    cfg = ExperimentConfig(data=data_cfg, split_seed=split_seed)
    cfg = variant_config(cfg, variant)
    normalizer = None
    if not variant.condition_norm:
        raw = load_subset(subset, data_dir)
        groups = split_units(raw.train["unit"].to_numpy(), SPLITS[regime], seed=split_seed)
        fit_rows = raw.train[raw.train["unit"].isin(groups["fit"])]
        normalizer = ConditionNormalizer(n_conditions=1).fit(fit_rows)
    return prepare_subset(subset, cfg, regime, data_dir, normalizer=normalizer)


def prepared_for(job: Job, cfg: ExperimentConfig, data_dir: str | None = None) -> PreparedSubset:
    """Preprocessed windows for a job (cached per process)."""
    return _prepared_cached(job.subset, job.regime, job.variant, cfg.data, cfg.split_seed, data_dir)


def run_job(job: Job, cfg: ExperimentConfig, data_dir: str | None = None) -> Path:
    """Train one model and save its predictions on every evaluation split."""
    out = job.output_path(cfg)
    if out.exists():
        return out
    prepared = prepared_for(job, cfg, data_dir)
    params = cfg.model_params.get(job.model, {})
    model = fit_model(
        job.model,
        prepared.fit,
        prepared.val,
        cfg.data.rul_cap,
        job.seed,
        cfg.train_config_for(job.model),
        params,
    )
    model.save(job.artifact_stem(cfg).with_suffix(model.file_suffix))

    arrays: dict[str, np.ndarray] = {
        "test_pred": model.predict(prepared.test.x),
        "test_y": prepared.test.y,
        "test_y_true": prepared.test.y_true,
        "test_unit": prepared.test.unit,
        "val_history": np.asarray(model.history, dtype=float),
    }
    if prepared.holdout is not None:
        arrays.update(
            holdout_pred=model.predict(prepared.holdout.x),
            holdout_y=prepared.holdout.y,
            holdout_y_true=prepared.holdout.y_true,
            holdout_unit=prepared.holdout.unit,
            holdout_cycle=prepared.holdout.cycle,
        )
        if model.is_deep and job.seed == cfg.seeds[0]:
            arrays["holdout_mc"] = model.predict_mc_dropout(
                prepared.holdout.x, cfg.mc_dropout_samples, seed=job.seed
            ).astype(np.float32)
            arrays["test_mc"] = model.predict_mc_dropout(
                prepared.test.x, cfg.mc_dropout_samples, seed=job.seed
            ).astype(np.float32)
    metrics = regression_report(prepared.test.y, arrays["test_pred"])
    metrics_uncapped = regression_report(prepared.test.y_true, arrays["test_pred"])
    meta = {
        "job": job.__dict__,
        "metrics": metrics,
        "metrics_uncapped_target": metrics_uncapped,
        "train_seconds": model.train_seconds,
        "epochs": len(model.history),
        "n_fit_windows": len(prepared.fit),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(out, **arrays)  # type: ignore[arg-type]  # numpy stub limitation
    if cfg.track_mlflow:
        _log_to_mlflow(job, cfg, meta, job.artifact_stem(cfg).with_suffix(model.file_suffix))
    logger.info(
        "%s %s rmse=%.2f phm08=%.1f (%.0fs)",
        job.experiment,
        job.stem(),
        metrics["rmse"],
        metrics["phm08"],
        model.train_seconds,
    )
    return out


def _log_to_mlflow(
    job: Job, cfg: ExperimentConfig, meta: dict[str, object], model_path: Path
) -> None:
    """Record one run in MLflow (local ``./mlruns`` unless MLFLOW_TRACKING_URI is set)."""
    import mlflow

    mlflow.set_experiment(f"pdm-{job.experiment}")
    with mlflow.start_run(run_name=f"{job.variant}-{job.stem()}"):
        mlflow.log_params(
            {
                "subset": job.subset,
                "model": job.model,
                "seed": job.seed,
                "variant": job.variant,
                "window": cfg.data.window,
                "rul_cap": cfg.data.rul_cap,
                **{f"model.{k}": v for k, v in cfg.model_params.get(job.model, {}).items()},
            }
        )
        metrics = dict(meta["metrics"])  # type: ignore[call-overload]
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in metrics.items()})
        mlflow.log_metric("train_seconds", float(meta["train_seconds"]))  # type: ignore[arg-type]
        mlflow.log_artifact(str(model_path))


def _worker(args: tuple[Job, ExperimentConfig, str | None]) -> str:
    job, cfg, data_dir = args
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    return str(run_job(job, cfg, data_dir))


def run_jobs(
    jobs: list[Job], cfg: ExperimentConfig, workers: int = 1, data_dir: str | None = None
) -> list[str]:
    """Run jobs, in parallel processes when ``workers > 1``.

    Jobs are sorted so the same subset lands on the same worker where possible,
    which keeps the per-process preprocessing cache warm.
    """
    pending = [j for j in jobs if not j.output_path(cfg).exists()]
    logger.info("%d jobs, %d already done", len(jobs), len(jobs) - len(pending))
    if workers <= 1:
        return [str(run_job(j, cfg, data_dir)) for j in pending]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, maxtasksperchild=8) as pool:
        return list(pool.imap_unordered(_worker, [(j, cfg, data_dir) for j in pending]))


def benchmark_jobs(cfg: ExperimentConfig) -> list[Job]:
    return [
        Job("benchmark", "default", s, m, seed)
        for s in cfg.subsets
        for m in cfg.models
        for seed in cfg.seeds
    ]


def ablation_jobs(cfg: ExperimentConfig, model: str = "cnn") -> list[Job]:
    jobs = [Job("benchmark", "window50", s, model, seed) for s in cfg.subsets for seed in cfg.seeds]
    jobs += [
        Job("benchmark", "no_condition_norm", s, model, seed)
        for s in ("FD002", "FD004")
        if s in cfg.subsets
        for seed in cfg.seeds
    ]
    return jobs


def uq_jobs(cfg: ExperimentConfig) -> list[Job]:
    return [Job("uq", "default", s, cfg.uq_model, seed) for s in cfg.subsets for seed in cfg.seeds]
