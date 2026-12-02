# One-command workflows. `make reproduce` regenerates every number in results/.
PY ?= python
WORKERS ?= 4
CONFIG ?= configs/default.yaml

.PHONY: help install data test lint typecheck smoke benchmark uq analyze export retrain-study reproduce serve loadtest demo clean

help:  ## show targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install:  ## install the package with dev, serving and demo extras
	$(PY) -m pip install -e ".[dev,serving,demo,tracking]"

data:  ## download and verify NASA C-MAPSS
	$(PY) scripts/download_cmapss.py

test:  ## unit and end-to-end tests (synthetic data, no download needed)
	$(PY) -m pytest tests/research

lint:  ## ruff lint and format check
	ruff check src tests/research scripts demo predictive-maintenance/ml_pipeline/retrain
	ruff format --check src tests/research scripts demo predictive-maintenance/ml_pipeline/retrain

typecheck:  ## mypy (strict defs) on the research core
	mypy

smoke: data  ## tiny end-to-end run on real data (about a minute)
	$(PY) -m pdm --config configs/smoke.yaml benchmark --workers 2
	$(PY) -m pdm --config configs/smoke.yaml uq --workers 2
	$(PY) -m pdm --config configs/smoke.yaml analyze

benchmark: data  ## 6 models x 4 subsets x 5 seeds + ablations
	$(PY) -m pdm --config $(CONFIG) benchmark --workers $(WORKERS)

uq: data  ## 5-member ensembles per subset for the uncertainty study
	$(PY) -m pdm --config $(CONFIG) uq --workers $(WORKERS)

analyze:  ## build tables, figures and results/summary.json
	$(PY) -m pdm --config $(CONFIG) analyze

export:  ## export serving bundles for every subset
	for s in FD001 FD002 FD003 FD004; do $(PY) -m pdm --config $(CONFIG) export --subset $$s; done

retrain-study:  ## drift -> retrain -> champion/challenger gate, from the FD001 bundle
	$(PY) -m pdm --config $(CONFIG) retrain-study --champion models/FD001

reproduce: benchmark uq analyze export retrain-study  ## everything, raw data to bundles

serve:  ## run the uncertainty-aware RUL API on :8000
	PDM_BUNDLE=models/FD001 uvicorn pdm.serving.api:app --host 0.0.0.0 --port 8000

loadtest:  ## 60 s Locust load test against a running `make serve`
	locust -f scripts/locustfile.py --headless -u 20 -r 5 -t 60s --host http://localhost:8000 \
		--csv results/loadtest/locust --only-summary

demo:  ## interactive Streamlit demo on the C-MAPSS test engines
	streamlit run demo/app.py

clean:  ## remove smoke-test outputs
	rm -rf results_smoke artifacts_smoke
