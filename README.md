# Calibrated remaining-useful-life prediction and maintenance decisions for turbofan engines

[![CI](https://github.com/AkhilV30/industrial-predictive-maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/AkhilV30/industrial-predictive-maintenance/actions/workflows/ci.yml)

A predictive-maintenance system built on NASA C-MAPSS, from benchmarked models to a
streaming service. It predicts how many cycles an engine has left, attaches a
**calibrated** interval to that prediction, turns it into a **cost-aware
replace / keep-running decision**, notices when incoming engines **no longer look
like the training fleet**, and **retrains behind a champion/challenger gate**.

Every number below is produced by `make reproduce` from the code in this
repository; nothing is copied from elsewhere except the literature rows marked as such.

## Results at a glance

**1. Benchmark (official C-MAPSS test protocol, 5 seeds).** Test RMSE in cycles, mean ± std.

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Ridge (window stats) | 14.64 | 16.59 | 15.80 | 18.92 |
| **LightGBM (window stats)** | **12.01 ± 0.13** | **13.70 ± 0.11** | **12.74 ± 0.20** | 14.79 ± 0.11 |
| LSTM | 14.06 ± 0.36 | 15.11 ± 0.63 | 13.28 ± 0.55 | 15.11 ± 0.28 |
| LSTM + attention | 14.42 ± 0.74 | 15.20 ± 0.72 | 13.22 ± 0.73 | **14.77 ± 0.41** |
| 1D CNN | 15.22 ± 0.59 | 15.87 ± 0.23 | 14.40 ± 0.59 | 16.30 ± 0.64 |
| Transformer | 14.30 ± 0.40 | 14.56 ± 0.18 | 14.51 ± 0.49 | 14.93 ± 0.32 |

A gradient-boosted model on simple window statistics is the most accurate point
predictor on three of four subsets. Deep models are kept because they make
cheap, diverse ensembles for uncertainty (below). Hyper-parameters were chosen
on validation engines of FD001 only, never on a test set. Full tables, PHM08
scores, ablations and published numbers for context: [`results/tables`](results/tables).

**2. Uncertainty you can trust.** Coverage of nominal 90% intervals on the official
test sets (5-member Transformer ensemble):

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Deep ensemble, Gaussian | 42% | 44% | 43% | 59% |
| MC dropout, Gaussian | 62% | 51% | 58% | 57% |
| **Split conformal (absolute score)** | **92%** | **95%** | **89%** | **92%** |
| Split conformal (ensemble-normalized) | 89% | 92% | 83% | 92% |

The usual "uncertainty-aware deep learning" intervals cover less than two thirds
of outcomes they claim to cover 90% of. Split conformal prediction, calibrated on
held-out run-to-failure engines, restores coverage with a finite-sample guarantee.

![Calibration curves](results/figures/calibration_curves.png)

**3. Decisions, not just predictions.** Replacing on a calibrated lower bound
instead of the point estimate, simulated on held-out run-to-failure engines
(failure costs 10× a planned replacement, 10-cycle lead time, thresholds tuned and
evaluated on disjoint engines). Cost per operating cycle relative to perfect
foresight; lower is better.

| Policy | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Fixed-age replacement | 2.02× | 1.68× | 2.21× | 1.93× |
| Point RUL estimate | 1.39× | 1.19× | **1.42×** | 1.36× |
| Ensemble lower bound | **1.02×** | 1.19× | 1.77× | 1.23× |
| Conformal lower bound | 1.13× | **1.11×** | 2.15× | **1.22×** |
| Run to failure | 9.95× | 9.95× | 9.96× | 9.96× |

Every RUL-based policy beats time-based maintenance, the best by up to half its
cost. The conformal lower-bound policy is the most robust as failures get more
expensive: its cost stays flat from 2× to 50× on FD001, FD002 and FD004, with no
unplanned failures ([`policy_cost.png`](results/figures/policy_cost.png)), while the
point-estimate policy's cost climbs. FD003 is the exception: with two fault modes and
only 25 held-out engines, thresholds tuned on half of them do not transfer, and the
point estimate does best. Small fleets make policy comparisons noisy; this is reported, not tuned away.

**4. Knowing when the model is out of its depth.** An FD001 model applied to
new fleets, with drift detectors that treat the *engine* (not the row) as the
unit of evidence:

| FD001 model on | Shift | RMSE | RMSE if trained on target | Drift flagged |
|---|---|---|---|---|
| FD001 held-out engines | none (control) | 14.49 | 14.49 | no (AUC 0.53, p = 0.36) |
| FD003 | new fault mode | 26.35 | 14.83 | yes (3 sensors, p = 0.01) |
| FD002 | new operating conditions | 45.20 | 14.40 | yes (14 sensors, p = 0.01) |

**5. Closing the loop.** The drift check gates retraining. A challenger trained on
reference plus new engines is promoted only if it beats the deployed model on new
engines that neither has seen, while keeping at least 85% coverage:

| Incoming fleet | Drift (AUC, p) | Retrained | RMSE champion → challenger | Cost vs oracle | Promoted |
|---|---|---|---|---|---|
| FD001 held-out engines | 0.57, p = 0.11 | no | – | – | – |
| FD003 | 0.71, p = 0.01 | yes | 21.39 → 13.38 | 1.32× → 1.04× | yes |
| FD002 | 1.00, p = 0.01 | yes | 44.66 → 16.66 | 5.02× → 1.09× | yes |

The control fleet does not trigger retraining; both shifted fleets do, and
retraining recovers in-domain accuracy and near-oracle maintenance cost
([`results/tables/retrain.md`](results/tables/retrain.md)).

## What is in the repository

```
src/pdm/              the research core (one installable package)
  data/               C-MAPSS loading, per-regime normalization, windows, engine-level splits
  models/             LSTM, attention-LSTM, 1D CNN, Transformer (PyTorch); ridge, LightGBM
  training/           seeded training with early stopping, MC dropout
  uncertainty/        split conformal prediction, ensembles, interval metrics
  decision/           maintenance-policy simulation (renewal-reward cost)
  shift/              drift detection (engine-level KS, grouped domain classifier + permutation test)
  serving/            portable model bundle, FastAPI /v2/rul, per-engine streaming monitor
  retrain.py          drift -> retrain -> champion/challenger gate -> promote
  experiments/        benchmark/uq runners, analysis, tables and figures
configs/              experiment configuration (every number above comes from default.yaml)
models/               exported serving bundles, one per subset
results/              tables (md/csv/tex), figures, summary.json
predictive-maintenance/  the streaming system: Kafka, TimescaleDB, alerting, dashboard, scheduler
demo/                 Streamlit engine explorer
reports/              technical report (LaTeX)
docs/notes/           design notes: what each part does and why
```

## Quick start

Requires Python 3.12+.

```bash
make install        # pip install -e ".[serving,tracking,demo,dev]"
make data           # download NASA C-MAPSS and verify SHA-256 checksums
make test           # 54 tests on synthetic C-MAPSS-format data (no download needed)
make smoke          # tiny end-to-end run in about a minute
make reproduce      # every table, figure and bundle (several CPU-hours; resumable)
make serve          # uncertainty-aware RUL API on :8000 (docs at /docs)
make demo           # Streamlit engine explorer
```

Predict for one engine from Python:

```python
from pdm.serving.bundle import RULPredictor

p = RULPredictor("models/FD001").predict(history)  # cycle, setting_1..3, s_1..s_21
p.rul, (p.interval_low, p.interval_high), p.failure_probability, p.maintenance_recommended
```

Or over HTTP: `POST /v2/rul` with an engine's recent cycles returns the point RUL,
a calibrated interval at any level, the policy's lower bound, the probability of
failure within the lead time and the recommendation. `GET /v2/model` describes the
served bundle, and `POST /v2/model/reload` swaps in a newly promoted one without a
restart (validated first; token-protected when `PDM_ADMIN_TOKEN` is set).

One request (normalization, 5 forward passes, conformal interval, risk and
policy) takes about 12 ms (p95 17 ms) on CPU; a single worker sustains about 43
requests per second with no failures under 20 concurrent clients
([`results/loadtest`](results/loadtest)).

## The streaming system

The original event-driven stack is kept and now runs the models above.

```
C-MAPSS streamer ──► Kafka raw_sensor_data ──► RUL worker (FleetMonitor + bundle)
                                                 │
                         TimescaleDB ◄───────────┤ predictions with interval bounds
                                                 ▼
                      Kafka failure_predictions ──► alert engine (policy-driven rules)
                                                 ──► dashboard, Grafana
Retraining scheduler (weekly): drift check ──► retrain ──► gate ──► candidate / promotion
```

```bash
make data && make export                     # bundles in models/
cd predictive-maintenance
docker compose -f infra/kafka/docker-compose.yml -f docker-compose.yml \
    --project-directory . up -d --build
```

Services: inference API (`:8000`, legacy endpoints plus `/v2`), streaming RUL worker,
alert engine, Streamlit dashboard (`:8501`), Grafana (`:3000`), MLflow (`:5000`),
retraining scheduler. See [`predictive-maintenance/ml_pipeline/retrain`](predictive-maintenance/ml_pipeline/retrain)
for the retraining loop and [`docs/notes/phase-3.md`](docs/notes/phase-3.md) for the design.

## Method in one paragraph

Fourteen informative sensors are z-scored within operating regimes recovered by
k-means on the flight settings, cut into 30-cycle windows with the target capped
at 125 cycles, and split **by engine** (never by window). Six model families are
trained with five seeds and scored on the official test protocol. A five-member
Transformer ensemble trained on 65% of training engines is calibrated with split
conformal prediction on 25% held-out run-to-failure engines; the one-sided
conformal lower bound drives a replacement policy whose threshold is tuned for
long-run cost per cycle. Details, and what did not work: [`docs/notes`](docs/notes),
the [technical report](reports/technical_report.tex), the [model card](MODEL_CARD.md)
and the [datasheet](DATASHEET.md).

## Limitations

- C-MAPSS is simulated. Nothing here has been validated on a physical fleet.
- Benchmark RMSE uses the true test RUL capped at 125, as many papers do; uncapped
  numbers are stored too. Published results use varied protocols (some tune on the
  test set), so the literature rows in the tables are context, not a ranking.
- Conformal guarantees assume calibration and deployment engines are exchangeable.
  Under the shifts above they do not hold, which is why drift detection gates retraining.
- Policy comparisons rest on 25–65 held-out engines per subset and are noisy at that size.

## References

- Saxena, Goebel, Simon, Eklund. *Damage propagation modeling for aircraft engine run-to-failure simulation.* PHM 2008.
- Heimes. *Recurrent neural networks for remaining useful life estimation.* PHM 2008.
- Vovk, Gammerman, Shafer. *Algorithmic Learning in a Random World.* Springer, 2005.
- Lei, G'Sell, Rinaldo, Tibshirani, Wasserman. *Distribution-free predictive inference for regression.* JASA, 2018.
- Lakshminarayanan, Pritzel, Blundell. *Simple and scalable predictive uncertainty estimation using deep ensembles.* NeurIPS 2017.
- Gal, Ghahramani. *Dropout as a Bayesian approximation.* ICML 2016.
- Babu, Zhao, Li. *Deep convolutional neural network based regression approach for estimation of remaining useful life.* DASFAA 2016.
- Zheng, Ristovski, Farahat, Gupta. *Long short-term memory network for remaining useful life estimation.* ICPHM 2017.
- Li, Ding, Sun. *Remaining useful life estimation in prognostics using deep convolution neural networks.* RESS, 2018.

## License

MIT, see [LICENSE](LICENSE).
