# Drift-triggered retraining

`RetrainingPipeline` is what the `retrain-scheduler` service runs every week and
what the API's `/train` endpoint calls. It is a thin adapter over
[`pdm.retrain`](../../../src/pdm/retrain.py); all modelling decisions live there
and are covered by `tests/research/test_retrain_and_stream.py`.

One cycle:

1. **Detect.** Normalize the champion's training fleet and the newly completed
   engines with the champion's own preprocessing, then run a healthy-baseline
   KS test per sensor and a domain-classifier AUC.
2. **Retrain** (only on drift, unless forced). Split new engines by engine into
   adapt / calibrate / evaluate groups, refit the operating-condition
   normalizer (regime count estimated from the settings), train a fresh
   ensemble, recalibrate conformal intervals and the replacement threshold.
3. **Compare** champion (as deployed) and challenger on the evaluation engines:
   RMSE, 90% interval coverage and width, policy cost relative to an oracle.
4. **Promote** only if the challenger has lower RMSE and coverage of at least
   `min_coverage`. The new bundle is written to `candidates_dir/<timestamp>`
   with the comparison in its manifest. With `auto_deploy: true` and
   `require_approval: false` it replaces the champion in place, keeps the
   previous champion as `<champion>.previous` for rollback, and calls
   `POST /v2/model/reload` on each URL in `bundles.reload_urls` so the API
   serves the new model without a restart (send `X-Admin-Token` when
   `PDM_ADMIN_TOKEN` is set). The streaming worker picks it up on restart.

```bash
# from the repository root, with the FD001 bundle exported to models/FD001
python predictive-maintenance/ml_pipeline/retrain/retrain_pipeline.py \
    --config predictive-maintenance/ml_pipeline/retrain/config/retrain_config.yaml --force
# or the research CLI, which also writes results/tables/retrain.md
python -m pdm retrain-study --champion models/FD001
```

Configuration: [`config/retrain_config.yaml`](config/retrain_config.yaml). The
measured outcome of the loop on FD001 -> FD003 and FD001 -> FD002 is in
[`results/tables/retrain.md`](../../../results/tables/retrain.md).
