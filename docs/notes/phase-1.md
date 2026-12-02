# Phase 1: models and the official benchmark

## Protocol

- **Data**: NASA C-MAPSS FD001–FD004. Fourteen informative sensors (the seven
  constant ones are dropped, as in the literature).
- **Target**: RUL capped at 125 cycles (piecewise-linear degradation, Heimes
  2008). Early in life the true RUL is not identifiable from sensors, so the cap
  is standard; uncapped-target RMSE is also stored for every run.
- **Splits are by engine, never by window.** Windows from one engine are highly
  correlated; splitting windows would leak the test engine into training.
  Benchmark regime: 90% of training engines fit, 10% early-stop. Uncertainty
  regime (Phase 2): 65 / 10 / 25, the last quarter held out as complete
  run-to-failure trajectories.
- **Official test protocol**: one prediction per test engine, from its last
  window, scored against `RUL_FD00x.txt`. Metrics: RMSE, MAE and the PHM08
  score (asymmetric, late predictions cost more).
- **Operating-condition normalization**: FD002/FD004 mix six flight regimes;
  sensors jump between regimes far more than they drift with wear. Regimes are
  recovered by k-means on the three settings (fit on training engines only) and
  sensors are z-scored within each regime.
- **Five seeds per model**, reported as mean ± std. Seeds change weight
  initialization and batch order; the engine split is fixed so that differences
  between models are not confounded with differences between splits.

## Models

Four deep models in PyTorch (LSTM, attention-LSTM, 1D CNN, Transformer encoder)
and two classical baselines on hand-built window features (last value, mean,
standard deviation and slope per sensor): ridge regression and LightGBM. All six
sit behind one `FittedModel` interface with `predict`, `save` and `load`.

## Decisions

- **Hyper-parameters were chosen on FD001 validation engines only**, then frozen
  for all subsets. The test files were never used for a choice. The one change
  this produced: the CNN overfit with the shared settings (validation RMSE
  rising after a few epochs), so it gets a lower learning rate, larger batches,
  a smaller head and more patience (`train_overrides` in
  `configs/default.yaml`).
- **Strong classical baselines are part of the benchmark, not an afterthought.**
  LightGBM on simple window statistics has the lowest RMSE on FD001, FD002 and
  FD003 and ties the attention-LSTM on FD004. That is reported as found. It is a
  useful result on its own: on a small, low-dimensional dataset the inductive
  bias of a sequence model buys less than its reputation suggests, and the deep
  models earn their place in Phase 2 through cheap ensembling and MC dropout.
- **Published numbers are shown for context, not as a leaderboard.** Papers
  differ in cap, window, validation scheme and whether they tune on the test
  set; the table cites Babu 2016, Zheng 2017 and Li 2018 next to ours with that
  caveat.
- **Ablations** isolate two design choices on the uncertainty-study model
  (Transformer): window length (30 vs 50) on every subset, and condition-aware
  normalization on the multi-regime subsets FD002/FD004. Both help on every
  subset tested. The 30-cycle window stays the default because it is the
  common choice in the literature and the shortest FD001 test engine has 31
  cycles; with 50 cycles, short test histories are padded, and the gain shows
  that padding costs less than the extra context is worth. Per-regime
  normalization matters most on FD004 (about 2 cycles of RMSE).

## Engineering

`pdm benchmark --workers N` runs every (subset, model, seed) job in parallel
processes, skips jobs whose output exists (an interrupted run resumes), stores
per-run predictions in `results/raw` and models in `artifacts/`, and can log
every run to MLflow with `--mlflow`.
