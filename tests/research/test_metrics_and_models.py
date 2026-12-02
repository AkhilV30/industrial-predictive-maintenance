from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from pdm.evaluation.metrics import phm08_score, regression_report, rmse
from pdm.models.classical import build_classical_model, window_features
from pdm.models.deep import DEEP_MODELS, build_deep_model


def test_phm08_penalizes_late_more_than_early() -> None:
    late = phm08_score(np.array([50.0]), np.array([60.0]))
    early = phm08_score(np.array([50.0]), np.array([40.0]))
    assert late == pytest.approx(math.e - 1)
    assert early == pytest.approx(math.exp(10 / 13) - 1)
    assert late > early
    assert phm08_score(np.ones(3), np.ones(3)) == 0


def test_regression_report() -> None:
    r = regression_report(np.array([0.0, 10.0]), np.array([3.0, 6.0]))
    assert r["rmse"] == pytest.approx(rmse(np.array([0.0, 10.0]), np.array([3.0, 6.0])))
    assert r["mae"] == pytest.approx(3.5)
    assert r["late_fraction"] == pytest.approx(0.5)


@pytest.mark.parametrize("name", sorted(DEEP_MODELS))
def test_deep_models_map_windows_to_scalars(name: str) -> None:
    model = build_deep_model(name, n_features=14, window=30)
    out = model(torch.randn(8, 30, 14))
    assert out.shape == (8,)


def test_unknown_model_names_raise() -> None:
    with pytest.raises(ValueError):
        build_deep_model("gru", 14, 30)
    with pytest.raises(ValueError):
        build_classical_model("svm", seed=0)


def test_window_features_slope_is_exact_for_lines() -> None:
    t = np.arange(10, dtype=np.float32)
    x = np.stack([2 * t + 1, -0.5 * t], axis=1)[None]  # (1, 10, 2)
    f = window_features(x)
    assert f.shape == (1, 8)
    np.testing.assert_allclose(f[0, 6:], [2.0, -0.5], rtol=1e-5)
    np.testing.assert_allclose(f[0, :2], [19.0, -4.5])  # last values
