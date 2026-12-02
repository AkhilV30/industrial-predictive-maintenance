"""Fixtures: a small synthetic dataset in the exact C-MAPSS file format.

Tests never need the real dataset, so CI runs without downloading anything.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pdm.data.cmapss import COLUMNS


def _engine(rng: np.random.Generator, unit: int, life: int, n_conditions: int) -> np.ndarray:
    cycles = np.arange(1, life + 1)
    wear = (cycles / life) ** 2
    if n_conditions == 1:
        settings = rng.normal(0, 0.002, size=(life, 3)) + np.array([0.0, 0.0, 100.0])
        offset = np.zeros(life)
    else:
        regime = rng.integers(0, n_conditions, size=life)
        centers = np.array(
            [
                [0, 0, 100],
                [10, 0.25, 100],
                [20, 0.7, 100],
                [25, 0.62, 60],
                [35, 0.84, 100],
                [42, 0.84, 100],
            ],
            float,
        )
        settings = centers[regime % len(centers)] + rng.normal(0, 0.001, size=(life, 3))
        offset = regime * 5.0
    sensors = np.empty((life, 21))
    for s in range(21):
        slope = (s % 5 + 1) * (1 if s % 2 else -1)
        sensors[:, s] = 100 + s + offset + slope * wear + rng.normal(0, 0.3, size=life)
    return np.column_stack([np.full(life, unit), cycles, settings, sensors])


def write_fake_subset(
    root: Path,
    subset: str,
    n_train: int = 40,
    n_test: int = 20,
    n_conditions: int = 1,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    train = [
        _engine(rng, u, int(rng.integers(130, 220)), n_conditions) for u in range(1, n_train + 1)
    ]
    test, rul = [], []
    for u in range(1, n_test + 1):
        life = int(rng.integers(130, 220))
        cut = int(rng.integers(35, life - 5))
        test.append(_engine(rng, u, life, n_conditions)[:cut])
        rul.append(life - cut)
    fmt = ["%d", "%d"] + ["%.4f"] * (len(COLUMNS) - 2)
    np.savetxt(root / f"train_{subset}.txt", np.vstack(train), fmt=fmt)
    np.savetxt(root / f"test_{subset}.txt", np.vstack(test), fmt=fmt)
    np.savetxt(root / f"RUL_{subset}.txt", np.array(rul), fmt="%d")


@pytest.fixture(scope="session")
def fake_cmapss(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("cmapss")
    write_fake_subset(root, "FD001", seed=1)
    write_fake_subset(root, "FD002", n_conditions=6, seed=2)
    write_fake_subset(root, "FD003", seed=3)
    return root
