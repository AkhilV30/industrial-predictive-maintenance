# Phase 0: a repository someone else can run

## Starting point

The original repository described a complete system (Kafka, TimescaleDB,
FastAPI, MLflow, retraining) but no model had ever been trained from it: the
MLflow database had zero runs, the training entry point was missing, the
official C-MAPSS test protocol was unused, and the README claimed components
that did not exist. There was a stray `=4.1.0` file (the result of an unquoted
`pip install x>=4.1.0`), a committed `mlflow.db` and `.DS_Store`, and a 159-line
unpinned `requirements.txt` mixing TensorFlow, PyTorch and service packages.

## Decisions

- **One installable package (`src/pdm`) with a `pyproject.toml`.** The research
  code, the serving code and the tests all import the same modules, so a number
  in a table and a prediction from the API come from the same code path.
  Optional extras (`serving`, `tracking`, `demo`, `dev`) keep the core small.
- **A lock file for the exact environment** (`requirements-lock.txt`) and loose
  lower bounds in `pyproject.toml`. Python 3.12+ because the lock pins versions
  that need it.
- **Data is downloaded, never committed.** `scripts/download_cmapss.py` fetches
  the NASA archive and checks the SHA-256 of all twelve files, so everyone runs on
  byte-identical data. `--from` accepts a local copy for offline machines.
- **CI that tests what matters.** Two jobs: the research core (ruff, mypy with
  `disallow_untyped_defs`, pytest on synthetic C-MAPSS-format fixtures, so CI
  needs no download) and the legacy streaming-stack unit tests. The old
  workflows under `predictive-maintenance/.github` never ran (GitHub only reads
  the root `.github`) and were removed.
- **A Makefile as the single entry point**: `make install data test lint
  typecheck smoke reproduce serve loadtest demo`.

## Left alone on purpose

The streaming stack (Kafka, TimescaleDB, alerting, dashboard) was kept. It is
the part of the project that made it stand out originally, and Phase 3 wires the
new models into it rather than replacing it.
