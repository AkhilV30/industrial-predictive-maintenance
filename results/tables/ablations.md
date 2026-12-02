| Ablation                               | Subset   | Without      | With         |   Change (cycles) |
|:---------------------------------------|:---------|:-------------|:-------------|------------------:|
| Attention pooling                      | FD001    | 14.06 ± 0.36 | 14.42 ± 0.74 |              0.35 |
| Attention pooling                      | FD002    | 15.11 ± 0.63 | 15.20 ± 0.72 |              0.1  |
| Attention pooling                      | FD003    | 13.28 ± 0.55 | 13.22 ± 0.73 |             -0.06 |
| Attention pooling                      | FD004    | 15.11 ± 0.28 | 14.77 ± 0.41 |             -0.34 |
| Window 50 instead of 30 (Transformer)  | FD001    | 14.30 ± 0.40 | 13.74 ± 0.40 |             -0.56 |
| Window 50 instead of 30 (Transformer)  | FD002    | 14.56 ± 0.18 | 13.58 ± 0.24 |             -0.98 |
| Window 50 instead of 30 (Transformer)  | FD003    | 14.51 ± 0.49 | 13.57 ± 0.63 |             -0.93 |
| Window 50 instead of 30 (Transformer)  | FD004    | 14.93 ± 0.32 | 14.44 ± 0.43 |             -0.49 |
| Per-regime normalization (Transformer) | FD002    | 15.21 ± 0.41 | 14.56 ± 0.18 |             -0.66 |
| Per-regime normalization (Transformer) | FD004    | 17.09 ± 0.14 | 14.93 ± 0.32 |             -2.16 |

Test RMSE (cycles), mean ± std over seeds. Negative change = the component helps.

