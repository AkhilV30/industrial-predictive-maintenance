# Model card: calibrated RUL ensemble (`models/FD00x`)

Following Mitchell et al., *Model Cards for Model Reporting* (2019).

## Model details

- **What it is.** For each C-MAPSS subset, a five-member ensemble of small
  Transformer encoders (2 layers, model width 32, 4 heads; seeds 0–4) that maps
  the last 30 cycles of 14 sensor channels to remaining useful life (RUL) in
  cycles, plus a split-conformal calibrator and a tuned maintenance policy.
- **Outputs.** Point RUL (ensemble mean), ensemble spread, a calibrated
  two-sided interval at any level in [0.5, 1), the one-sided 90% lower bound,
  the probability of failure within the lead time (conformal predictive
  distribution), and a replace / keep-running recommendation.
- **Version.** Bundle format 1, revision 0 (revision increments when the
  retraining gate promotes a challenger). Trained with `configs/default.yaml`.
- **Code.** `src/pdm` in this repository. License: MIT.

## Intended use

- Research and teaching on RUL prediction, uncertainty calibration and
  maintenance decision rules; a reference implementation of a calibrated
  predictive-maintenance service.
- **Out of scope:** any real maintenance or airworthiness decision. The model
  was trained on simulated data and has not been validated on physical engines.

## Training and evaluation data

NASA C-MAPSS (see [DATASHEET.md](DATASHEET.md)). Per subset, training engines
are split by engine: 65% fit, 10% early stopping, 25% held out as complete
run-to-failure trajectories for calibration and policy tuning. Evaluation uses
the official test sets (last window per engine against `RUL_FD00x.txt`).

## Metrics

| Subset | Ensemble RMSE (cycles) | 90% conformal coverage (ensemble-normalized) | Mean interval width (cycles) | Replace threshold on lower bound |
|---|---|---|---|---|
| FD001 | 14.49 | 89% | 51.5 | 0 |
| FD002 | 14.40 | 92% | 54.8 | 0 |
| FD003 | 14.83 | 83% | 44.4 | 6 |
| FD004 | 14.55 | 92% | 54.5 | 2 |

RMSE against true test RUL capped at 125. The replace threshold applies to the
90% lower bound and is tuned on all held-out engines at a 10:1 failure-to-planned
cost ratio with a 10-cycle lead time; a threshold of 0 means "order a
replacement as soon as the lower bound can no longer rule out failure". Policy
costs, MC-dropout and Gaussian-ensemble baselines, and the absolute-score
conformal variant are in [`results/tables`](results/tables).

## Caveats and known failure modes

- **Exchangeability.** Coverage is guaranteed only when deployment engines are
  exchangeable with the calibration engines. Applied to a new fault mode
  (FD003) the FD001 model's RMSE nearly doubles and coverage falls to 86%; on new
  operating conditions (FD002) RMSE triples and intervals become uninformatively
  wide. Use the drift detectors before trusting intervals on a new fleet.
- **Coverage is marginal.** 90% is an average over engines and life stages;
  per-RUL-range coverage is in `results/figures/conditional_coverage.png`.
- **Small calibration sets.** 25 held-out engines (FD001/FD003) give coarse
  quantiles; FD003's ensemble-normalized coverage (83%) is below target.
- **Early life.** With the target capped at 125, the model cannot distinguish
  engines with more than about 125 cycles left; predictions there are near the cap.
- **Not the most accurate point predictor.** LightGBM on window statistics has
  lower RMSE on three subsets; the Transformer ensemble is used because
  ensembles give the spread the normalized conformal score needs.

## Ethical considerations

The data is simulated and contains no personal information. The risk is
misuse: presenting a benchmark model as fit for safety-critical maintenance.
This card, the README and the report state that it is not.
