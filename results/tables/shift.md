| Train on FD001, test on   | Shift                    |   RMSE |   RMSE if trained on target | 90% coverage   |   Mean ensemble std |   Drifted sensors (KS) |   Domain AUC |   AUC p-value | Drift flagged   |
|:--------------------------|:-------------------------|-------:|----------------------------:|:---------------|--------------------:|-----------------------:|-------------:|--------------:|:----------------|
| FD001                     | none (held-out engines)  |  14.49 |                       14.49 | 89%            |                3.96 |                      0 |         0.53 |          0.36 | no              |
| FD003                     | new fault mode           |  26.35 |                       14.83 | 86%            |               11.31 |                      3 |         0.68 |          0.01 | yes             |
| FD002                     | new operating conditions |  45.2  |                       14.4  | 100%           |               44.54 |                     14 |         1    |          0.01 | yes             |

5-member Transformer ensemble trained and calibrated on FD001 only, applied to other subsets' official test sets with FD001 preprocessing. Drift detectors compare FD001 fit engines with complete run-to-failure engines of the target (FD001: its held-out engines, the no-shift control): KS test on each engine's first 30 cycles (Bonferroni, effect > 0.1, on per-engine means) and the engine-grouped cross-validated AUC of a classifier separating the two fleets' windows, with an engine-level permutation p-value (99 permutations; flag at p <= 0.01).

