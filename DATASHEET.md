# Datasheet: NASA C-MAPSS turbofan degradation data, as used here

Following the questions of Gebru et al., *Datasheets for Datasets* (2021),
answered for this project's use of the data. The dataset itself is NASA's; this
project only downloads, verifies and preprocesses it.

## Motivation

- **Purpose.** C-MAPSS was created for the 2008 PHM Society data challenge on
  remaining-useful-life (RUL) prediction and has since become the standard
  benchmark for it (Saxena et al., *Damage propagation modeling for aircraft
  engine run-to-failure simulation*, PHM 2008).
- **Creator.** NASA Ames Prognostics Center of Excellence.
- **Why here.** It is the only widely used public dataset with complete
  run-to-failure trajectories for a realistic multi-sensor asset, which this
  project needs both for training and for simulating maintenance decisions.

## Composition

- **Instances.** Simulated turbofan engines. Each engine is a multivariate time
  series, one row per operating cycle: engine id, cycle, three operational
  settings (altitude, Mach number, throttle resolver angle) and 21 sensor
  channels. Each engine starts with unknown initial wear and manufacturing
  variation, which is treated as normal.
- **Subsets.**

  | Subset | Operating conditions | Fault modes | Train engines | Test engines | Train life (cycles, min / median / max) | Shortest test history |
  |---|---|---|---|---|---|---|
  | FD001 | 1 | 1 (HPC) | 100 | 100 | 128 / 199 / 362 | 31 |
  | FD002 | 6 | 1 (HPC) | 260 | 259 | 128 / 199 / 378 | 21 |
  | FD003 | 1 | 2 (HPC, fan) | 100 | 100 | 145 / 220 / 525 | 38 |
  | FD004 | 6 | 2 (HPC, fan) | 249 | 248 | 128 / 234 / 543 | 19 |

- **Labels.** Training trajectories run to failure, so RUL at every cycle is
  `last cycle - cycle`. Test trajectories stop at some point before failure;
  `RUL_FD00x.txt` gives the true RUL at each test engine's last cycle.
- **What is missing.** No timestamps, maintenance records, fault labels per
  cycle or real-world noise sources (sensor dropouts, recalibration, varying
  sampling). Seven sensors are constant or constant within an operating
  condition and carry no degradation signal; they are dropped.
- **Confidential or personal data.** None. The data is simulated.

## Collection

- Generated with the Commercial Modular Aero-Propulsion System Simulation
  (C-MAPSS), with exponential degradation injected into engine components and
  sensor noise added.
- **Source used here**: the PHM Society mirror (phm-datasets S3 bucket) of the
  NASA Prognostics Data Repository archive
  (`6. Turbofan Engine Degradation Simulation Data Set.zip`), downloaded by
  `scripts/download_cmapss.py`, which verifies the SHA-256 of all twelve data
  files. Any byte difference fails loudly.

## Preprocessing (this project)

All in `src/pdm/data` and `src/pdm/pipeline.py`:

1. Keep 14 informative sensors (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21).
2. Recover operating regimes with k-means on the three settings (6 for
   FD002/FD004, 1 otherwise) and z-score each sensor within its regime. Regime
   centers and statistics are fit on training-split engines only.
3. Cap the training target at 125 cycles (piecewise-linear RUL).
4. Slide 30-cycle windows over each engine (front-padded with the first row for
   engines shorter than the window).
5. Split training engines **by engine** with a fixed seed: 90/10 fit/validation
   for the benchmark; 65/10/25 fit/validation/held-out for uncertainty and
   policy experiments.
6. Score the official test set on each test engine's last window only.

## Uses

- **Appropriate**: benchmarking RUL models, studying calibration and decision
  rules for predictive maintenance, teaching.
- **Not appropriate**: certifying or operating real engines. The data is
  simulated, the fault modes are few, and a model that does well here has not
  been shown to work on any physical fleet.
- **Known pitfalls**: splitting by window instead of by engine leaks test
  engines into training; tuning on the official test set is common in the
  literature and inflates reported numbers; RMSE against capped and uncapped
  test RUL are not comparable.

## Distribution and maintenance

- Public, distributed by NASA. Not redistributed by this repository (`data/`
  is git-ignored); the download script fetches it.
- If NASA moves the archive, update `URL` in `scripts/download_cmapss.py`; the
  checksums guarantee the replacement is identical.
