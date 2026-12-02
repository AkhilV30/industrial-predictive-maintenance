# Phase 2: uncertainty a maintenance planner can use

A point estimate of RUL does not tell a planner how much to trust it, and the
cost of being wrong is asymmetric: replacing early wastes some life, failing in
service costs an order of magnitude more. Phase 2 turns the model into a
decision.

## Calibrated intervals

- **Baselines**: deep-ensemble Gaussian intervals (`mean ± z·std` over five
  seeds) and MC-dropout intervals (30 stochastic passes). Both are the usual
  outputs of "uncertainty-aware" deep learning, and both under-cover badly here:
  ensemble members agree with each other more than they agree with the truth.
- **Split conformal prediction** (Vovk et al. 2005; Lei et al. 2018) on the
  held-out engines gives a finite-sample guarantee: if calibration and test
  engines are exchangeable, a `1 - α` interval contains the true RUL with
  probability at least `1 - α`. Two scores:
  - *absolute* `|y - μ|`, one width everywhere;
  - *ensemble-normalized* `|y - μ| / (σ + δ)`, which widens where members
    disagree. `δ = 1` cycle stops a near-zero spread from producing a near-zero
    interval.
- The quantile is the exact `⌈(n+1)(1-α)⌉`-th order statistic (an early version
  used `np.quantile(..., "higher")`, which is off by one rank; fixed and tested).
- Evaluation: coverage, mean width and the interval (Winkler) score, which
  rewards narrow intervals and penalizes misses in proportion to the miss.
  Coverage is also reported conditional on the true RUL range, because marginal
  coverage can hide under-coverage exactly where it matters (near failure).

## From intervals to maintenance decisions

- Simulation on held-out run-to-failure engines: each cycle a policy looks at a
  statistic and may order a replacement, which happens `lead_time = 10` cycles
  later. Failure before that is an unplanned failure.
- **Objective**: long-run cost per operating cycle (renewal-reward theorem),
  with planned replacement cost 1 and failure cost `c` (headline `c = 10`,
  swept from 2 to 50). It captures wasted life and failures in one number and is
  reported relative to an oracle that replaces one cycle before failure.
- **Policies compared**: fixed age replacement (classical time-based
  maintenance), point-estimate threshold, ensemble lower bound, conformal lower
  bound (`α = 0.1`), run-to-failure and the oracle.
- **Fair tuning**: each policy has one threshold. Thresholds (and the conformal
  calibration) are tuned on one half of the held-out engines and evaluated on the
  other half, then the halves swap. No policy sees the engines it is scored on.

## Distribution shift

A model trained on FD001 is applied, unchanged, to FD003 (a second fault mode)
and FD002 (six operating conditions it never saw). This asks two questions: do
the conformal guarantees survive when exchangeability breaks (they should not,
and the size of the failure is the finding), and can drift be detected from
sensor data before labels arrive.

Two detectors, both built on one rule: **the engine is the unit of evidence**.
Rows and windows of one engine are strongly correlated, so treating thousands of
rows as independent samples makes every test fire.

- **Healthy-baseline KS test**: for each engine, average every sensor over its
  first 30 cycles (all engines are healthy then, and engines observed for
  different lengths of time stay comparable); then a two-sample KS test per
  sensor on those per-engine averages, Bonferroni-corrected, with a minimum
  effect size (KS statistic > 0.1).
- **Domain classifier**: logistic regression on window features separating
  reference from incoming windows, cross-validated with folds *grouped by
  engine*. Its significance comes from a permutation test that reshuffles which
  engines belong to which fleet (99 permutations, flag at p ≤ 0.01; strict,
  because a false alarm triggers a full retraining). It also
  sees changes in how engines degrade, which the healthy baseline cannot.

Both compare FD001's fit engines with *complete* run-to-failure engines of the
incoming fleet, and FD001's own held-out engines serve as a no-shift control.

**How this was found.** The first version ran the KS test on all early-life
rows, cross-validated the classifier over shuffled windows and flagged AUC >
0.75. On the control (FD001 held-out engines, the same fleet) it reported two
drifted sensors and an AUC of 0.73: a false alarm. Rows from the same engine
were counted as independent evidence, and the classifier scored well by
recognizing individual engines across folds. Even with grouped folds, the AUC
of two random halves of FD001 ranged from about 0.35 to 0.7 across splits, so
no fixed AUC cutoff is safe with fleets of a few dozen engines; hence the
permutation test.

What the shift study found (see `results/tables/shift.md`): on FD003 the FD001
model's RMSE nearly doubles and 90% coverage slips below target, and both
detectors flag it. On FD002, where every sensor reading sits in operating
regimes the model never saw, RMSE triples, yet coverage reads 100%: the
ensemble members disagree wildly, so the ensemble-normalized intervals become
very wide. That is the normalized score doing its job (wide where the model is
unsure), but intervals that wide carry no information for planning, which is
why drift detection, not interval width, is what should trigger retraining.
