| Subset   | Policy                 | Cost vs oracle   | Unplanned failures   |   Mean unused life (cycles) |
|:---------|:-----------------------|:-----------------|:---------------------|----------------------------:|
| FD001    | Fixed age (time-based) | 2.02x            | 4%                   |                        64.6 |
| FD001    | Point RUL estimate     | 1.39x            | 4%                   |                         5.6 |
| FD001    | Ensemble lower bound   | 1.02x            | 0%                   |                         5.7 |
| FD001    | Conformal lower bound  | 1.13x            | 0%                   |                        23.7 |
| FD001    | Run to failure         | 9.95x            | 100%                 |                         0   |
| FD001    | Oracle                 | 1.00x            | 0%                   |                         1   |
| FD002    | Fixed age (time-based) | 1.68x            | 2%                   |                        65   |
| FD002    | Point RUL estimate     | 1.19x            | 2%                   |                         9.2 |
| FD002    | Ensemble lower bound   | 1.19x            | 2%                   |                         9.8 |
| FD002    | Conformal lower bound  | 1.11x            | 0%                   |                        21.3 |
| FD002    | Run to failure         | 9.95x            | 100%                 |                         0   |
| FD002    | Oracle                 | 1.00x            | 0%                   |                         1   |
| FD003    | Fixed age (time-based) | 2.21x            | 4%                   |                        97.5 |
| FD003    | Point RUL estimate     | 1.42x            | 4%                   |                        11.1 |
| FD003    | Ensemble lower bound   | 1.77x            | 8%                   |                         8.2 |
| FD003    | Conformal lower bound  | 2.15x            | 12%                  |                         9.6 |
| FD003    | Run to failure         | 9.96x            | 100%                 |                         0   |
| FD003    | Oracle                 | 1.00x            | 0%                   |                         1   |
| FD004    | Fixed age (time-based) | 1.93x            | 3%                   |                        77   |
| FD004    | Point RUL estimate     | 1.36x            | 3%                   |                        13.2 |
| FD004    | Ensemble lower bound   | 1.23x            | 2%                   |                        16.3 |
| FD004    | Conformal lower bound  | 1.22x            | 0%                   |                        42.5 |
| FD004    | Run to failure         | 9.96x            | 100%                 |                         0   |
| FD004    | Oracle                 | 1.00x            | 0%                   |                         1   |

Simulated on held-out run-to-failure engines (FD001: 25, FD002: 65, FD003: 25, FD004: 62); failure cost = 10x planned replacement, 10-cycle lead time. Each policy's threshold is tuned on one half of the engines and evaluated on the other half (two-fold). Cost is long-run cost per operating cycle relative to perfect foresight.

