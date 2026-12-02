"""Loading the NASA C-MAPSS turbofan degradation dataset.

Reference: A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling
for Aircraft Engine Run-to-Failure Simulation", PHM 2008.

Each subset (FD001-FD004) ships as three whitespace-separated files:

* ``train_FD00x.txt``: complete run-to-failure trajectories.
* ``test_FD00x.txt``: trajectories truncated at an unknown point before failure.
* ``RUL_FD00x.txt``: the true remaining useful life after the last test cycle.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SUBSETS: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")

SETTING_COLS: list[str] = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS: list[str] = [f"s_{i}" for i in range(1, 22)]
COLUMNS: list[str] = ["unit", "cycle", *SETTING_COLS, *SENSOR_COLS]

# Sensors that carry degradation signal in all four subsets. The remaining seven
# (1, 5, 6, 10, 16, 18, 19) are constant, or constant within an operating
# condition, and are dropped throughout the literature.
INFORMATIVE_SENSORS: list[str] = [
    f"s_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)
]

# Number of distinct operating conditions per subset (from the dataset readme).
N_CONDITIONS: dict[str, int] = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}

DEFAULT_DATA_DIR = Path("data/raw/CMAPSS")


def resolve_data_dir(data_dir: str | os.PathLike[str] | None = None) -> Path:
    """Return the dataset directory: explicit argument, ``$CMAPSS_DIR``, or the default."""
    if data_dir is not None:
        return Path(data_dir)
    env = os.environ.get("CMAPSS_DIR")
    return Path(env) if env else DEFAULT_DATA_DIR


@dataclass(frozen=True)
class CMAPSSSplit:
    """One C-MAPSS subset with RUL labels attached.

    ``train`` has a ``rul`` column for every row (cycles until failure).
    ``test`` has a ``rul`` column for every row computed from the official
    ``RUL_FD00x.txt`` file, so the last row of each unit carries the target.
    """

    subset: str
    train: pd.DataFrame
    test: pd.DataFrame


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_cmapss.py` or set CMAPSS_DIR."
        )
    frame = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    frame = frame.iloc[:, : len(COLUMNS)]
    frame.columns = COLUMNS
    frame[["unit", "cycle"]] = frame[["unit", "cycle"]].astype(int)
    return frame


def _add_train_rul(frame: pd.DataFrame) -> pd.DataFrame:
    last_cycle = frame.groupby("unit")["cycle"].transform("max")
    out = frame.copy()
    out["rul"] = (last_cycle - out["cycle"]).astype(int)
    return out


def _add_test_rul(frame: pd.DataFrame, final_rul: np.ndarray) -> pd.DataFrame:
    units = np.sort(frame["unit"].unique())
    if len(units) != len(final_rul):
        raise ValueError(f"{len(units)} test units but {len(final_rul)} RUL values")
    rul_at_end = pd.Series(final_rul, index=units)
    last_cycle = frame.groupby("unit")["cycle"].transform("max")
    out = frame.copy()
    out["rul"] = (out["unit"].map(rul_at_end) + last_cycle - out["cycle"]).astype(int)
    return out


def load_subset(subset: str, data_dir: str | os.PathLike[str] | None = None) -> CMAPSSSplit:
    """Load one C-MAPSS subset with RUL labels.

    Args:
        subset: One of ``FD001`` .. ``FD004``.
        data_dir: Directory holding the raw text files.
    """
    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset {subset!r}; expected one of {SUBSETS}")
    root = resolve_data_dir(data_dir)
    train = _add_train_rul(_read_table(root / f"train_{subset}.txt"))
    test_raw = _read_table(root / f"test_{subset}.txt")
    final_rul = np.loadtxt(root / f"RUL_{subset}.txt", dtype=int).reshape(-1)
    test = _add_test_rul(test_raw, final_rul)
    return CMAPSSSplit(subset=subset, train=train, test=test)
