| Model                                 | FD001        | FD002        | FD003        | FD004        |
|:--------------------------------------|:-------------|:-------------|:-------------|:-------------|
| Ridge (window stats)                  | 14.64 ± 0.00 | 16.59 ± 0.00 | 15.80 ± 0.00 | 18.92 ± 0.00 |
| LightGBM (window stats)               | 12.01 ± 0.13 | 13.70 ± 0.11 | 12.74 ± 0.20 | 14.79 ± 0.11 |
| LSTM                                  | 14.06 ± 0.36 | 15.11 ± 0.63 | 13.28 ± 0.55 | 15.11 ± 0.28 |
| LSTM + attention                      | 14.42 ± 0.74 | 15.20 ± 0.72 | 13.22 ± 0.73 | 14.77 ± 0.41 |
| 1D CNN                                | 15.22 ± 0.59 | 15.87 ± 0.23 | 14.40 ± 0.59 | 16.30 ± 0.64 |
| Transformer                           | 14.30 ± 0.40 | 14.56 ± 0.18 | 14.51 ± 0.49 | 14.93 ± 0.32 |
| *CNN, Babu et al. (2016), reported*   | *18.45*      | *30.29*      | *19.82*      | *29.16*      |
| *LSTM, Zheng et al. (2017), reported* | *16.14*      | *24.49*      | *16.18*      | *28.17*      |
| *DCNN, Li et al. (2018), reported*    | *12.61*      | *22.36*      | *12.64*      | *23.31*      |

RMSE in cycles on the official test sets (last window per engine, true RUL capped at 125); mean ± std over 5 seeds. Italic rows are published numbers under their own protocols.

