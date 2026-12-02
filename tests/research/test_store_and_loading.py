"""Results tables for the report, and loading completed engines for retraining."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pdm.data.cmapss import COLUMNS, load_subset
from pdm.experiments.store import latex_table, write_table
from pdm.retrain import load_completed_engines


def test_latex_table_escapes_each_character_once() -> None:
    df = pd.DataFrame(
        {"Model": ["attn_lstm", "a & b", "50% {x} $y"], "RMSE": ["12.0 ± 0.3", "–", "≥ 1"]}
    )
    tex = latex_table(df)
    assert tex.startswith(r"\begin{tabular}{lr}")
    assert r"attn\_lstm & 12.0 $\pm$ 0.3 \\" in tex
    assert r"a \& b & -- \\" in tex
    # Braces and dollars in the data are escaped, but not those the escapes insert.
    assert r"50\% \{x\} \$y & $\geq$ 1 \\" in tex
    assert tex.rstrip().endswith(r"\end{tabular}")


def test_latex_table_formats_numbers_and_missing_values() -> None:
    tex = latex_table(pd.DataFrame({"a": ["x"], "b": [1.23456], "c": [np.nan]}))
    assert r"x & 1.23 & -- \\" in tex


def test_write_table_writes_all_formats(tmp_path: Path) -> None:
    df = pd.DataFrame({"Model": ["ridge"], "RMSE": [14.64]})
    write_table(df, tmp_path / "tables" / "bench", note="Mean over seeds.")
    md = (tmp_path / "tables" / "bench.md").read_text()
    assert "| ridge" in md and md.rstrip().endswith("Mean over seeds.")
    assert pd.read_csv(tmp_path / "tables" / "bench.csv").equals(df)
    assert (tmp_path / "tables" / "bench.tex").read_text().startswith(r"\begin{tabular}")


def test_load_completed_engines_labels_rul(fake_cmapss: Path, tmp_path: Path) -> None:
    train = load_subset("FD001", fake_cmapss).train
    shuffled = train[COLUMNS].sample(frac=1.0, random_state=0)  # order must not matter
    path = tmp_path / "completed.csv"
    shuffled.to_csv(path, index=False)

    frame = load_completed_engines(path)
    assert list(frame.columns) == [*COLUMNS, "rul"]
    expected = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    assert np.array_equal(frame["rul"].to_numpy(), expected["rul"].to_numpy())
    assert (frame.groupby("unit")["rul"].min() == 0).all()


def test_load_completed_engines_rejects_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    pd.DataFrame({"unit": [1], "cycle": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_completed_engines(path)
