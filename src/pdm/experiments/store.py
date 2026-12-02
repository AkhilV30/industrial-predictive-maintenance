"""Reading raw run outputs written by :mod:`pdm.experiments.runs`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pdm.uncertainty.ensemble import ensemble_stats


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def figures(self) -> Path:
        return self.root / "figures"


def load_runs(paths: Paths, experiment: str, variant: str = "default") -> list[dict[str, Any]]:
    runs = []
    for f in sorted((paths.raw / experiment / variant).glob("*.npz")):
        with np.load(f) as z:
            run = {k: z[k] for k in z.files if k != "meta"}
            run["meta"] = json.loads(str(z["meta"]))
        runs.append(run)
    return runs


@dataclass(frozen=True)
class UQData:
    subset: str
    hold_members: np.ndarray
    test_members: np.ndarray
    hold_y: np.ndarray
    hold_y_true: np.ndarray
    hold_unit: np.ndarray
    hold_cycle: np.ndarray
    test_y: np.ndarray
    test_unit: np.ndarray
    hold_mc: np.ndarray | None
    test_mc: np.ndarray | None

    @property
    def hold_stats(self) -> tuple[np.ndarray, np.ndarray]:
        return ensemble_stats(self.hold_members)

    @property
    def test_stats(self) -> tuple[np.ndarray, np.ndarray]:
        return ensemble_stats(self.test_members)


def load_uq(paths: Paths, subset: str) -> UQData | None:
    runs = [r for r in load_runs(paths, "uq") if r["meta"]["job"]["subset"] == subset]
    if len(runs) < 2:
        return None
    runs.sort(key=lambda r: r["meta"]["job"]["seed"])
    first = runs[0]
    mc_run = next((r for r in runs if "holdout_mc" in r), None)
    return UQData(
        subset=subset,
        hold_members=np.stack([r["holdout_pred"] for r in runs]),
        test_members=np.stack([r["test_pred"] for r in runs]),
        hold_y=first["holdout_y"],
        hold_y_true=first["holdout_y_true"],
        hold_unit=first["holdout_unit"],
        hold_cycle=first["holdout_cycle"],
        test_y=first["test_y"],
        test_unit=first["test_unit"],
        hold_mc=mc_run["holdout_mc"] if mc_run else None,
        test_mc=mc_run["test_mc"] if mc_run else None,
    )


def write_table(df: pd.DataFrame, path: Path, note: str = "") -> None:
    """Write ``path`` as .md (with optional note), .csv and .tex (booktabs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    text = df.to_markdown(index=False)
    if note:
        text += f"\n\n{note}\n"
    path.with_suffix(".md").write_text(text + "\n")
    path.with_suffix(".tex").write_text(latex_table(df))


# Applied character by character, so a replacement is never escaped again.
_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "±": r"$\pm$",
    "≥": r"$\geq$",
    "→": r"$\to$",
    "–": "--",
}


def _latex_cell(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "--"
    text = f"{value:.2f}" if isinstance(value, float) else str(value)
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)


def latex_table(df: pd.DataFrame) -> str:
    """A booktabs ``tabular`` for the technical report (``\\input`` from reports/)."""
    lines = [
        r"\begin{tabular}{l" + "r" * (df.shape[1] - 1) + "}",
        r"\toprule",
        " & ".join(_latex_cell(c) for c in df.columns) + r" \\",
        r"\midrule",
    ]
    lines += [
        " & ".join(_latex_cell(v) for v in row) + r" \\" for row in df.itertuples(index=False)
    ]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)
