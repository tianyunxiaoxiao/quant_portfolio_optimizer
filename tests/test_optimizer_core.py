import numpy as np
import pandas as pd
import pytest

from qpo.constraints.bounds import BoundsConstraint
from qpo.constraints.budget import BudgetConstraint
from qpo.core.benchmark import Benchmark
from qpo.core.optimizer import Optimizer
from qpo.core.result import OptimizationResult
from qpo.data.loader import DataBundle
from qpo.objectives.max_alpha import MaxAlphaObjective
from qpo.objectives.mean_variance import MeanVarianceObjective
from qpo.objectives.min_tracking_error import MinTrackingErrorObjective


def bundle(*, covariance=None, benchmark_weights=None):
    return DataBundle(
        date=pd.Timestamp("2024-01-02"),
        universe=["A", "B"],
        alpha=pd.Series({"A": 2.0, "B": 1.0}),
        covariance_matrix=covariance,
        benchmark_weights=benchmark_weights,
    )


def test_non_unit_budget_is_not_renormalized_or_made_infeasible_after_solve():
    result = Optimizer(
        MaxAlphaObjective(),
        constraints=[
            BudgetConstraint(target=0.8),
            BoundsConstraint({"*": (0.0, 0.45)}),
        ],
    ).optimize(bundle())

    assert result.weights.sum() == pytest.approx(0.8, abs=1e-7)
    assert result.weights.max() <= 0.45 + 1e-7


def test_optimization_result_preserves_solver_weight_scale():
    result = OptimizationResult(
        date=pd.Timestamp("2024-01-02"),
        weights=pd.Series({"A": 0.4, "B": 0.4}),
        status="optimal",
    )
    assert result.weights.sum() == pytest.approx(0.8)


def test_optimization_result_rejects_non_finite_weights():
    with pytest.raises(ValueError, match="finite"):
        OptimizationResult(
            date=pd.Timestamp("2024-01-02"),
            weights=pd.Series({"A": np.nan}),
            status="optimal",
        )


class StaticBenchmark(Benchmark):
    def __init__(self, weights):
        self.weights = pd.Series(weights, dtype=float)

    def get_weights(self, date, asset_ids=None):
        if asset_ids is None:
            return self.weights.copy()
        return self.weights.reindex(asset_ids)

    def get_expected_returns(self, date, window=252):
        return pd.Series(dtype=float)


def test_optimizer_benchmark_is_used_when_bundle_has_no_benchmark():
    covariance = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.09]], index=["A", "B"], columns=["A", "B"]
    )
    benchmark = StaticBenchmark({"A": 0.4, "B": 0.6})

    result = Optimizer(
        MinTrackingErrorObjective(), benchmark=benchmark
    ).optimize(bundle(covariance=covariance))

    assert result.weights["A"] == pytest.approx(0.4, abs=1e-5)
    assert result.weights["B"] == pytest.approx(0.6, abs=1e-5)


def test_optimizer_rejects_invalid_benchmark_weights():
    covariance = pd.DataFrame(
        np.eye(2), index=["A", "B"], columns=["A", "B"]
    )
    benchmark = StaticBenchmark({"A": 0.2, "B": 0.2})
    with pytest.raises(ValueError, match="must sum to 1"):
        Optimizer(MinTrackingErrorObjective(), benchmark=benchmark).optimize(
            bundle(covariance=covariance)
        )


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_mean_variance_rejects_invalid_risk_aversion(value):
    with pytest.raises(ValueError, match="risk_aversion"):
        MeanVarianceObjective(risk_aversion=value)

