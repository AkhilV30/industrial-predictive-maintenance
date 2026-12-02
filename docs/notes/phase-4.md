# Phase 4: reproducible, documented, presentable

## Reproducibility

- `make reproduce` runs everything from raw data to bundles: benchmark and
  ablations (150 runs), the uncertainty study (20 runs), analysis, export and the
  retraining study. Runs are resumable; per-run predictions go to
  `results/raw` (ignored) and models to `artifacts/` (ignored).
- Committed outputs are only what a reader needs: tables as Markdown, CSV and
  LaTeX, figures, `summary.json`, the load-test summary, and the four serving
  bundles (about 3 MB in total), so the API and demo work without retraining.
- The technical report `\input`s the generated LaTeX tables, so no number in it
  is typed by hand. README numbers were copied from the same tables.

## Documentation

- **README** leads with results, states the protocol behind each number and
  lists limitations. Claims the code does not back (anomaly detection, survival
  analysis, Airflow) were removed.
- **Model card** (Mitchell et al. 2019) and **datasheet** (Gebru et al. 2021).
- **Design notes** (this folder), including what went wrong and was fixed: the
  conformal quantile off-by-one, the overfitting CNN, the drift detector's
  false alarm, and the ablation table comparing the wrong models.

## Demo

`demo/app.py` (Streamlit): pick a fleet and a test engine, scrub through its
life, and see the prediction, calibrated interval, policy lower bound, failure
probability and the replace / keep-running decision. A Results tab renders the
committed tables and figures. It downloads and checksums C-MAPSS on first run,
so it deploys to Streamlit Community Cloud or Hugging Face Spaces as is
(app file `demo/app.py`, requirements `demo/requirements.txt`).

## Honest findings worth stating plainly

- Gradient boosting on window statistics is the most accurate point predictor
  on three of four subsets.
- The conformal policy is robust on three subsets and worst-but-one on FD003,
  where small held-out fleets make tuned thresholds unreliable.
- Ensemble-normalized conformal intervals had a worse interval score than the
  simpler absolute score on the official test sets.
