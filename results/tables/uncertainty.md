| Subset   | Method                         | Coverage (target 90%)   |   Mean width (cycles) |   Interval score |
|:---------|:-------------------------------|:------------------------|----------------------:|-----------------:|
| FD001    | Deep ensemble (Gaussian)       | 42.0%                   |                  13   |            126.1 |
| FD001    | MC dropout (Gaussian)          | 62.0%                   |                  21.9 |             84.5 |
| FD001    | Conformal, absolute score      | 92.0%                   |                  48.5 |             66.2 |
| FD001    | Conformal, ensemble-normalized | 89.0%                   |                  51.5 |             77.1 |
| FD002    | Deep ensemble (Gaussian)       | 43.6%                   |                  12.7 |            121   |
| FD002    | MC dropout (Gaussian)          | 50.6%                   |                  20.2 |             94.7 |
| FD002    | Conformal, absolute score      | 95.0%                   |                  56.1 |             64.4 |
| FD002    | Conformal, ensemble-normalized | 91.9%                   |                  54.8 |             70.1 |
| FD003    | Deep ensemble (Gaussian)       | 43.0%                   |                  14   |            126.2 |
| FD003    | MC dropout (Gaussian)          | 58.0%                   |                  21.7 |             92.7 |
| FD003    | Conformal, absolute score      | 89.0%                   |                  46.1 |             63.5 |
| FD003    | Conformal, ensemble-normalized | 83.0%                   |                  44.4 |             71.1 |
| FD004    | Deep ensemble (Gaussian)       | 58.9%                   |                  15.9 |            102.4 |
| FD004    | MC dropout (Gaussian)          | 56.9%                   |                  18.7 |            103.7 |
| FD004    | Conformal, absolute score      | 91.9%                   |                  53.9 |             69.3 |
| FD004    | Conformal, ensemble-normalized | 92.3%                   |                  54.5 |             73.9 |

90% intervals for a 5-member Transformer ensemble on the official test sets. Conformal methods are calibrated on held-out run-to-failure engines. Interval score = width + (2/alpha) x miss distance; lower is better.

