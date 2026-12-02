"""Scheduled and on-demand retraining for the streaming stack.

A thin adapter over :mod:`pdm.retrain`, which does the real work: drift
detection against the champion's training fleet, retraining an ensemble on
reference + newly completed engines, recalibrating its conformal intervals and
maintenance threshold, and a champion/challenger comparison on engines neither
model has seen. This module adds what the service needs around that: reading
the YAML config, choosing where new run-to-failure data comes from, writing the
candidate bundle, optionally promoting it in place (keeping the previous
champion for rollback), and logging the real metrics to MLflow.

Interface kept for the scheduler and the API's ``/train`` endpoint:
``RetrainingPipeline(config_path).run_scheduled_check()`` and
``.trigger_retraining(reason)``.
"""

from __future__ import annotations

import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from pdm.config import ExperimentConfig
from pdm.data.cmapss import load_subset
from pdm.retrain import (
    RetrainDecision,
    champion_reference,
    load_completed_engines,
    retrain_if_drifted,
)

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "retrain_config.yaml"


class RetrainingPipeline:
    """Drift check -> retrain -> champion/challenger gate -> (optional) promotion."""

    def __init__(self, config_path: str | os.PathLike[str] | None = None) -> None:
        path = Path(config_path) if config_path else DEFAULT_CONFIG
        self.config: dict[str, Any] = yaml.safe_load(path.read_text())
        pipeline = self.config.get("pipeline", {})
        self.auto_deploy = bool(pipeline.get("auto_deploy", False))
        self.require_approval = bool(pipeline.get("require_approval", True))
        self.min_coverage = float(pipeline.get("min_coverage", 0.85))
        bundles = self.config["bundles"]
        self.champion_dir = Path(os.environ.get("PDM_BUNDLE", bundles["champion"]))
        self.candidates_dir = Path(bundles["candidates_dir"])
        self.reload_urls: list[str] = list(bundles.get("reload_urls") or [])
        exp_cfg = self.config.get("experiment_config")
        self.exp_cfg = ExperimentConfig.from_yaml(exp_cfg) if exp_cfg else ExperimentConfig()
        self.data_dir: str | None = self.config.get("data_dir")
        logger.info(
            "RetrainingPipeline: champion=%s auto_deploy=%s require_approval=%s",
            self.champion_dir,
            self.auto_deploy,
            self.require_approval,
        )

    # -- public interface --------------------------------------------------------

    def run_scheduled_check(self) -> dict[str, Any]:
        """Check for drift; retrain and gate only if drift is found."""
        return self._run(force=False, reason="scheduled_check")

    def trigger_retraining(
        self, reason: str = "manual", drift_report: Any = None
    ) -> dict[str, Any]:
        """Retrain regardless of drift (the gate still decides on promotion)."""
        del drift_report  # the drift check is re-run on current data
        return self._run(force=True, reason=reason)

    # -- internals ---------------------------------------------------------------

    def _reference(self) -> pd.DataFrame:
        ref = self.config["reference"]
        reference, _ = champion_reference(ref["subset"], self.exp_cfg, self.data_dir)
        return reference

    def _incoming(self) -> pd.DataFrame:
        """Run-to-failure engines that completed since the champion was trained."""
        inc = self.config["incoming"]
        if inc["source"] == "file":
            return load_completed_engines(inc["path"])
        if inc["source"] == "subset":
            return load_subset(inc["subset"], self.data_dir).train
        raise ValueError(f"unknown incoming source {inc['source']!r}")

    def _run(self, force: bool, reason: str) -> dict[str, Any]:
        started = datetime.now(timezone.utc)
        stamp = started.strftime("%Y%m%dT%H%M%SZ")
        candidate = self.candidates_dir / stamp
        try:
            decision = retrain_if_drifted(
                self.champion_dir,
                self._reference(),
                self._incoming(),
                self.exp_cfg,
                out_dir=candidate,
                force=force,
                min_coverage=self.min_coverage,
            )
        except Exception as exc:  # the scheduler must survive a failed cycle
            logger.exception("Retraining cycle failed")
            return {
                "timestamp": started.isoformat(),
                "reason": reason,
                "status": "failed",
                "error": str(exc),
            }

        deployed = False
        if decision.promoted and self.auto_deploy and not self.require_approval:
            self._promote(candidate)
            deployed = True
        elif decision.promoted:
            logger.info("Challenger passed the gate; awaiting approval at %s", candidate)

        self._log_mlflow(decision, reason)
        result = {
            "timestamp": started.isoformat(),
            "reason": reason,
            "status": "success",
            "drift_detected": decision.drift.drift_detected,
            "retraining_triggered": decision.retrained,
            "deployed": deployed,
            "candidate_bundle": decision.bundle_dir,
            **decision.as_dict(),
        }
        logger.info(
            "Retraining cycle: %s",
            {
                k: result[k]
                for k in (
                    "drift_detected",
                    "retraining_triggered",
                    "promoted",
                    "deployed",
                    "reason",
                )
            },
        )
        return result

    def _promote(self, candidate: Path) -> None:
        """Swap the candidate in as champion; keep the old one next to it for rollback."""
        previous = self.champion_dir.with_name(self.champion_dir.name + ".previous")
        staging = self.champion_dir.with_name(self.champion_dir.name + ".staging")
        shutil.rmtree(staging, ignore_errors=True)
        shutil.copytree(candidate, staging)
        shutil.rmtree(previous, ignore_errors=True)
        if self.champion_dir.exists():
            self.champion_dir.rename(previous)
        staging.rename(self.champion_dir)
        logger.info(
            "Promoted %s to %s (previous kept at %s)", candidate, self.champion_dir, previous
        )
        self._notify_reload()

    def _notify_reload(self) -> None:
        """Ask running APIs to load the promoted bundle (``POST /v2/model/reload``).

        A failed call is logged, not raised: the bundle is already promoted on
        disk and the service picks it up on its next restart.
        """
        import urllib.request

        token = os.environ.get("PDM_ADMIN_TOKEN")
        headers = {"X-Admin-Token": token} if token else {}
        for url in self.reload_urls:
            request = urllib.request.Request(url, method="POST", headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=30) as resp:
                    logger.info("Reloaded bundle at %s (HTTP %s)", url, resp.status)
            except OSError:
                logger.exception("Could not reload %s; it loads the bundle on restart", url)

    def _log_mlflow(self, decision: RetrainDecision, reason: str) -> None:
        cfg = self.config.get("mlflow", {})
        if not cfg.get("enabled", False):
            return
        try:
            import mlflow

            mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["tracking_uri"]))
            mlflow.set_experiment(cfg.get("experiment_name", "retraining"))
            with mlflow.start_run(run_name=f"retrain-{reason}"):
                mlflow.log_params({"reason": reason, "champion": str(self.champion_dir)})
                drift = decision.drift.as_dict()
                mlflow.log_metrics(
                    {
                        "domain_auc": float(drift["domain_auc"]),
                        "n_drifted_sensors": float(drift["n_drifted_sensors"]),
                        "promoted": float(decision.promoted),
                    }
                )
                for who, score in (
                    ("champion", decision.champion),
                    ("challenger", decision.challenger),
                ):
                    if score is not None:
                        mlflow.log_metrics({f"{who}_{k}": v for k, v in score.as_dict().items()})
                mlflow.set_tag("decision", decision.reason)
        except Exception:  # tracking must never break retraining
            logger.exception("MLflow logging failed")


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--force", action="store_true", help="retrain even without drift")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pipeline = RetrainingPipeline(args.config)
    result = pipeline.trigger_retraining("manual") if args.force else pipeline.run_scheduled_check()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
