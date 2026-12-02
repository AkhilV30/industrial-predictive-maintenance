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

Two detectors:

- **Healthy-baseline KS test**: per-sensor two-sample KS on the first 30 cycles
  of every engine, Bonferroni-corrected and with a minimum effect size (KS
  statistic > 0.1), since with thousands of rows tiny irrelevant differences are
  always significant. Early cycles only, because test engines are cut off
  earlier in life than training engines and would otherwise look "drifted".
- **Domain classifier AUC**: logistic regression on window features,
  cross-validated, separating reference from incoming windows. Near 0.5 means
  indistinguishable; above 0.75 is flagged. It also sees changes in how engines
  degrade, which the healthy baseline cannot.

Both detectors compare FD001's fit engines with *complete* run-to-failure
engines of the incoming fleet, and FD001's own held-out engines serve as the
no-shift control that any threshold must pass. An early version compared
against the truncated official test engines; those are younger on average, and
the domain classifier separated them from the training fleet even with no
shift at all. That is a false alarm caused by the comparison, not by the data,
and it is the kind of mistake a control row exists to catch.

A notable failure mode surfaced here: under the FD002 shift the ensemble's
outputs saturate at the cap, so the members agree and the ensemble standard
deviation collapses. Ensemble disagreement is not a reliable shift detector on
its own, which is why the input-space detectors exist.
