from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pdm.config import ExperimentConfig
from pdm.data.cmapss import INFORMATIVE_SENSORS, load_subset
from pdm.data.preprocess import ConditionNormalizer
from pdm.data.windows import make_windows, split_units
from pdm.pipeline import prepare_subset


def test_train_rul_counts_down_to_zero(fake_cmapss: Path) -> None:
    train = load_subset("FD001", fake_cmapss).train
    for _, g in train.groupby("unit"):
        assert g["rul"].iloc[-1] == 0
        assert np.all(np.diff(g["rul"].to_numpy()) == -1)


def test_test_rul_matches_official_file(fake_cmapss: Path) -> None:
    test = load_subset("FD001", fake_cmapss).test
    final = np.loadtxt(fake_cmapss / "RUL_FD001.txt", dtype=int)
    last = test.groupby("unit")["rul"].last().to_numpy()
    np.testing.assert_array_equal(last, final)


def test_unknown_subset_rejected(fake_cmapss: Path) -> None:
    with pytest.raises(ValueError):
        load_subset("FD009", fake_cmapss)


def test_missing_files_give_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_cmapss"):
        load_subset("FD001", tmp_path)


def _toy_frame() -> pd.DataFrame:
    rows = []
    for unit, life in ((1, 10), (2, 4)):
        for c in range(1, life + 1):
            rows.append({"unit": unit, "cycle": c, "rul": life - c, "f": float(c)})
    return pd.DataFrame(rows)


def test_windows_shapes_cap_and_padding() -> None:
    w = make_windows(_toy_frame(), ["f"], window=5, rul_cap=3)
    # unit 1: ends at cycles 5..10 -> 6 windows; unit 2 is padded to 5 rows -> 1 window
    assert w.x.shape == (7, 5, 1)
    assert w.y_true.max() == 5  # RUL at cycle 5 of unit 1
    assert w.y.max() == 3  # capped target
    np.testing.assert_array_equal(w.x[0, :, 0], [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(w.x[-1, :, 0], [1, 1, 2, 3, 4])  # front-padded


def test_last_only_takes_final_window() -> None:
    w = make_windows(_toy_frame(), ["f"], window=3, rul_cap=100, last_only=True)
    assert len(w) == 2
    np.testing.assert_array_equal(w.y_true, [0, 0])
    np.testing.assert_array_equal(w.x[0, :, 0], [8, 9, 10])


def test_split_units_is_disjoint_complete_and_deterministic() -> None:
    units = np.arange(1, 101)
    a = split_units(units, {"fit": 0.65, "val": 0.1, "holdout": 0.25}, seed=3)
    b = split_units(units, {"fit": 0.65, "val": 0.1, "holdout": 0.25}, seed=3)
    allu = np.concatenate(list(a.values()))
    assert len(allu) == 100 and len(np.unique(allu)) == 100
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert len(a["val"]) == 10


def test_split_fractions_must_sum_to_one() -> None:
    with pytest.raises(ValueError):
        split_units(np.arange(10), {"a": 0.5, "b": 0.4}, seed=0)


def test_condition_normalizer_standardizes_each_regime(fake_cmapss: Path) -> None:
    train = load_subset("FD002", fake_cmapss).train
    norm = ConditionNormalizer(n_conditions=6).fit(train)
    out = norm.transform(train)
    per_regime = out.groupby("condition")[INFORMATIVE_SENSORS].mean().abs()
    assert per_regime.to_numpy().max() < 1e-6
    restored = ConditionNormalizer.from_state_dict(norm.state_dict())
    pd.testing.assert_frame_equal(restored.transform(train), out)


def test_prepare_subset_never_mixes_engines(fake_cmapss: Path) -> None:
    cfg = ExperimentConfig()
    p = prepare_subset("FD001", cfg, "uq", str(fake_cmapss))
    assert p.holdout is not None
    fit, val, hold = (set(np.unique(w.unit)) for w in (p.fit, p.val, p.holdout))
    assert not fit & val and not fit & hold and not val & hold
    assert len(p.test) == 20
