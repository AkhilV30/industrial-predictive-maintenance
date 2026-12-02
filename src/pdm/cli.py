"""Command-line entry point: ``python -m pdm <command>`` or ``pdm <command>``.

Commands:
    train      Train one model on one subset and print its test metrics.
    benchmark  Run the benchmark (all models x subsets x seeds) and ablations.
    uq         Train the uncertainty-study ensembles.
    analyze    Build every table and figure in results/ from the raw outputs.
    export     Export a serving bundle (ensemble + normalizer + conformal calibration).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

from pdm.config import ExperimentConfig


def _config(path: str, mlflow: bool = False) -> ExperimentConfig:
    cfg = ExperimentConfig.from_yaml(path)
    return replace(cfg, track_mlflow=True) if mlflow else cfg


def cmd_train(args: argparse.Namespace) -> None:
    from pdm.evaluation.metrics import regression_report
    from pdm.pipeline import prepare_subset
    from pdm.training.trainer import fit_model

    cfg = _config(args.config)
    prepared = prepare_subset(args.subset, cfg, "benchmark", args.data_dir)
    model = fit_model(
        args.model,
        prepared.fit,
        prepared.val,
        cfg.data.rul_cap,
        args.seed,
        cfg.train_config_for(args.model),
        cfg.model_params.get(args.model, {}),
    )
    report = regression_report(prepared.test.y, model.predict(prepared.test.x))
    print(
        json.dumps(
            {"subset": args.subset, "model": args.model, "seed": args.seed, **report}, indent=2
        )
    )
    if args.save:
        model.save(Path(args.save))


def cmd_benchmark(args: argparse.Namespace) -> None:
    from pdm.experiments.runs import ablation_jobs, benchmark_jobs, run_jobs

    cfg = _config(args.config, args.mlflow)
    jobs = benchmark_jobs(cfg)
    if not args.skip_ablations:
        jobs += ablation_jobs(cfg, cfg.uq_model)
    run_jobs(jobs, cfg, args.workers, args.data_dir)


def cmd_uq(args: argparse.Namespace) -> None:
    from pdm.experiments.runs import run_jobs, uq_jobs

    cfg = _config(args.config, args.mlflow)
    run_jobs(uq_jobs(cfg), cfg, args.workers, args.data_dir)


def cmd_analyze(args: argparse.Namespace) -> None:
    from pdm.experiments.analyze import analyze_all

    analyze_all(_config(args.config), args.data_dir)


def cmd_export(args: argparse.Namespace) -> None:
    from pdm.serving.bundle import export_bundle

    path = export_bundle(_config(args.config), args.subset, args.out, args.data_dir)
    print(f"wrote {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-dir", default=None, help="C-MAPSS directory (or $CMAPSS_DIR)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train one model")
    p.add_argument("--subset", default="FD001")
    p.add_argument("--model", default="cnn")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default=None, help="optional path to save the model")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("benchmark", help="run the benchmark and ablations")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--skip-ablations", action="store_true")
    p.add_argument("--mlflow", action="store_true", help="log every run to MLflow")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("uq", help="train uncertainty-study ensembles")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--mlflow", action="store_true", help="log every run to MLflow")
    p.set_defaults(func=cmd_uq)

    p = sub.add_parser("analyze", help="build tables and figures")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("export", help="export a serving bundle")
    p.add_argument("--subset", default="FD001")
    p.add_argument("--out", default="artifacts/serving")
    p.set_defaults(func=cmd_export)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
