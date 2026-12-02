# Serving bundles

One directory per C-MAPSS subset, written by `make export` (`pdm export`) from
the uncertainty-study ensembles. Each bundle is self-contained:

| File | Contents |
|---|---|
| `manifest.json` | subset, model family, window, RUL cap, sensor list, maintenance policy (statistic, α, lead time, cost ratio, tuned replacement threshold), revision |
| `normalizer.json` | operating-condition clusters and per-regime sensor statistics |
| `calibrator.json` | conformal calibration residuals (ensemble-normalized score) |
| `members/seed*.pt` | the five Transformer ensemble members (PyTorch state dicts) |

Load one with:

```python
from pdm.serving.bundle import RULPredictor

predictor = RULPredictor("models/FD001")
prediction = predictor.predict(history)  # DataFrame: cycle, setting_1..3, s_1..s_21
```

The API (`make serve`), the streaming worker, the retraining scheduler and the
demo all read `models/FD001` by default (`PDM_BUNDLE` overrides it).
Retraining writes candidate bundles to `models/candidates/` (not committed).
