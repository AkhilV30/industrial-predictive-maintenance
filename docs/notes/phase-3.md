# Phase 3: from experiment to running system

## Serving bundle

`pdm export` packages everything a prediction needs into one directory
(`models/<subset>/`): the ensemble members, the operating-condition normalizer,
the conformal residuals and a manifest with the window, features and the
maintenance policy (statistic, `α`, lead time, cost ratio and the replacement
threshold tuned on held-out engines). `RULPredictor` loads a bundle and maps raw
sensor history to a `RULPrediction`: point RUL, ensemble spread, a calibrated
interval at any level, the one-sided lower bound the policy uses, the
probability of failure within a horizon (the conformal predictive distribution)
and the recommendation. The bundle is small enough to commit, so the API and
demo run without retraining.

## API and streaming

- `POST /v2/rul` (FastAPI) validates the request (strictly increasing cycles,
  bounded history length) and returns the full `RULPrediction`; `GET /v2/model`
  returns the bundle manifest. The router mounts into the existing inference
  service and also runs standalone (`make serve`, root `Dockerfile`).
- `FleetMonitor` keeps a rolling window per engine and predicts on every new
  cycle; a cycle number that goes backwards (engine replaced, stream restarted)
  resets that engine. It has no Kafka dependency, so it is unit-tested, and
  `rul_stream_worker.py` wraps it: Kafka `raw_sensor_data` → prediction →
  `failure_predictions` topic and TimescaleDB (now with interval bounds).
- Alert rules act on the policy: `maintenance_recommended` is critical,
  elevated failure probability without a recommendation is a warning.

## Things fixed in the existing stack

- Endpoints decorated with the slowapi rate limiter lacked a `request`
  argument, so the app could not start; fixed.
- The Kafka consumer substituted `rul = 100.0` when a prediction was missing
  and reported a hard-coded `confidence: 0.85`. Both now report `None`, so a
  missing value is visible instead of looking like a healthy engine.
- The retraining service trained on randomly generated data and logged fixed
  metrics (`train_mae = 8.5`, `val_mae = 9.2`). It was replaced (below).
- TensorFlow is no longer a dependency of the inference image.

## Drift-triggered retraining

`pdm.retrain.retrain_if_drifted` runs one detect → retrain → compare → promote
cycle:

1. Normalize the champion's training fleet and the incoming fleet with the
   champion's own preprocessing and run both drift detectors.
2. On drift (or when forced), split the incoming run-to-failure engines by
   engine into adapt (40% train, 10% early-stop), calibrate (20%) and evaluate
   (30%). Refit the normalizer on reference + adapt engines, estimating the
   number of operating regimes from the settings (a new fleet can fly new
   regimes), train a fresh ensemble, and recalibrate the conformal intervals and
   the replacement threshold on the calibration engines.
3. Score champion (as deployed) and challenger on the evaluation engines, which
   neither has seen: RMSE, 90% coverage and width, and the cost rate of each
   model's own policy relative to the oracle.
4. Promote only if the challenger has lower RMSE and still covers at least 85%.
   The promoted bundle carries a revision number and the full comparison in its
   manifest.

The weekly `retrain-scheduler` service is a thin adapter over this function
(config in `predictive-maintenance/ml_pipeline/retrain/config`). A passing
challenger waits in `models/candidates/` for approval by default; with
auto-deploy it replaces the champion in place, keeps the previous one for
rollback, and asks the API to load it through `POST /v2/model/reload` (which
validates the new bundle before swapping, and is token-protected when
`PDM_ADMIN_TOKEN` is set). `pdm retrain-study` runs the loop from the FD001 bundle against FD001
held-out engines (control: should not retrain), FD003 and FD002, and writes
`results/tables/retrain.md`.

## Load test

`scripts/locustfile.py` replays the last 30 cycles of random C-MAPSS test
engines against `/v2/rul`; `make loadtest` reports latency percentiles to
`results/loadtest/`.
