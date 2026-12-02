# Technical report

`technical_report.tex` inputs every table from `../results/tables/*.tex` and
every figure from `../results/figures/`, so it always matches the committed
results. To build:

- **Locally:** `cd reports && pdflatex technical_report.tex && pdflatex technical_report.tex`
- **Overleaf:** upload `reports/` and `results/` keeping the same folder layout,
  set the main file to `reports/technical_report.tex`, and compile.
