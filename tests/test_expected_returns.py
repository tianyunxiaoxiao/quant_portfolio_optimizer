"""MVO mean side: expected-return estimators, objective wiring, engine gating."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qpo.data.loader import DataBundle
from qpo.objectives.mean_variance import MeanVarianceObjective
from qpo.risk.expected_returns import (
    apply_mean_fallback,
    expected_factor_returns,
    factor_model_expected_returns,
    historical_expected_returns,
)

DATES = pd.date_range("2024-01-01", periods=6, freq="B")


def _returns_frame() -> pd.DataFrame:
    data = {
        # A: 6 obs, mean = 0.001 -> annualized 0.252
        "A": [0.001] * 6,
        # B: 4 obs (2 NaN), mean = 0.002 -> 0.504
        "B": [0.002, np.nan, 0.002, np.nan, 0.002, 0.002],
        # C: 2 obs -> below min_obs -> NaN
        "C": [np.nan, np.nan, np.nan, np.nan, 0.01, -0.01],
    }
    return pd.DataFrame(data, index=DATES)


def test_historical_expected_returns_annualizes_and_applies_min_obs():
    mu = historical_expected_returns(_returns_frame(), min_obs=3)
    assert mu["A"] == pytest.approx(0.001 * 252)
    assert mu["B"] == pytest.approx(0.002 * 252)
    assert np.isnan(mu["C"])
    assert mu.name == "expected_return"


def test_historical_expected_returns_min_obs_boundary():
    mu = historical_expected_returns(_returns_frame(), min_obs=2)
    assert mu["C"] == pytest.approx(0.0 * 252)  # mean of [0.01, -0.01]


def test_expected_factor_returns_and_min_obs_guard():
    fr = pd.DataFrame({"f1": [0.001] * 30, "f2": [-0.0005] * 30},
                      index=pd.date_range("2024-01-01", periods=30, freq="B"))
    f = expected_factor_returns(fr, min_obs=20)
    assert f["f1"] == pytest.approx(0.252)
    assert f["f2"] == pytest.approx(-0.126)
    with pytest.raises(ValueError, match="observations"):
        expected_factor_returns(fr.head(5), min_obs=20)


def test_factor_model_expected_returns_matches_reference_dot():
    exposures = pd.DataFrame(
        {"f1": [1.0, -0.5], "f2": [0.5, 1.0]},
        index=["A.SZ", "B.SZ"],
    )
    f = pd.Series({"f1": 0.1, "f2": -0.2})
    mu = factor_model_expected_returns(exposures, f)
    # reference semantics: mu = X f (dot over the intersection, ordered)
    assert mu["A.SZ"] == pytest.approx(1.0 * 0.1 + 0.5 * -0.2)
    assert mu["B.SZ"] == pytest.approx(-0.5 * 0.1 + 1.0 * -0.2)
    with pytest.raises(ValueError, match="missing factors"):
        factor_model_expected_returns(exposures, pd.Series({"f1": 0.1}))


def test_apply_mean_fallback_median_and_zero():
    s = pd.Series({"A": 0.1, "B": 0.3, "C": np.nan})
    assert apply_mean_fallback(s, "median")["C"] == pytest.approx(0.2)
    assert apply_mean_fallback(s, "zero")["C"] == 0.0
    all_nan = pd.Series({"A": np.nan})
    assert apply_mean_fallback(all_nan, "median")["A"] == 0.0
    with pytest.raises(ValueError):
        apply_mean_fallback(s, "wat")


def _bundle(expected: pd.Series | None) -> DataBundle:
    assets = ["A.SZ", "B.SZ", "C.SZ"]
    return DataBundle(
        date=pd.Timestamp("2024-01-31"),
        universe=assets,
        alpha=pd.Series([1.0, 2.0, 3.0], index=assets),
        expected_returns=expected,
    )


def test_objective_mean_vector_alpha_is_unchanged_default():
    obj = MeanVarianceObjective(risk_aversion=1.0)
    bundle = _bundle(None)
    np.testing.assert_allclose(obj._mean_vector(bundle), [1.0, 2.0, 3.0])


def test_objective_mean_vector_uses_expected_returns_with_fallback():
    obj = MeanVarianceObjective(risk_aversion=1.0, mean_source="historical")
    expected = pd.Series({"A.SZ": 0.10, "B.SZ": 0.30})  # C.SZ missing -> NaN
    mu = obj._mean_vector(_bundle(expected))
    assert mu[0] == pytest.approx(0.10)
    assert mu[1] == pytest.approx(0.30)
    assert mu[2] == pytest.approx(0.20)  # cross-sectional median fallback
    # Without expected_returns attached the objective must fail loudly.
    with pytest.raises(ValueError, match="expected_returns"):
        obj._mean_vector(_bundle(None))


def test_objective_rejects_unknown_mean_source():
    with pytest.raises(ValueError, match="mean_source"):
        MeanVarianceObjective(mean_source="crystal_ball")


def test_engine_validates_mean_source_configuration():
    from qpo.backtest.engine import BacktestConfig, BacktestEngine
    from qpo.core.optimizer import Optimizer

    class _Loader:  # minimal stand-in; __init__ must fail before using it
        calendar = None
        barra = None

    config = BacktestConfig(
        start_date=pd.Timestamp("2024-01-01"),
        end_date=pd.Timestamp("2024-02-01"),
        mean_source="factor_model",
    )
    optimizer = Optimizer(objective=MeanVarianceObjective(mean_source="factor_model"))
    with pytest.raises(ValueError, match="factor_model.*Barra"):
        BacktestEngine(_Loader(), optimizer, config)
