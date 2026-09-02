import numpy as np
import pandas as pd
import pytest

from qpo.constraints.risk_budget import RiskBudgetConstraint
from qpo.constraints.tracking_error import TrackingErrorConstraint
from qpo.core.optimizer import Optimizer
from qpo.data.loader import DataBundle
from qpo.objectives.max_alpha import MaxAlphaObjective
from qpo.objectives.mean_variance import MeanVarianceObjective
from qpo.objectives.min_tracking_error import MinTrackingErrorObjective
from qpo.objectives.min_variance import MinVarianceObjective
from qpo.risk.covariance import align_and_validate_covariance


def make_bundle(covariance):
    return DataBundle(
        date=pd.Timestamp("2024-01-02"),
        universe=["A", "B"],
        alpha=pd.Series({"A": 1.0, "B": 0.0}),
        covariance_matrix=covariance,
        benchmark_weights=pd.Series({"A": 0.5, "B": 0.5}),
    )


def incomplete_covariance():
    return pd.DataFrame([[0.04]], index=["A"], columns=["A"])


@pytest.mark.parametrize(
    "objective,constraints",
    [
        (MinVarianceObjective(), []),
        (MeanVarianceObjective(), []),
        (MinTrackingErrorObjective(), []),
        (MaxAlphaObjective(), [RiskBudgetConstraint(0.3)]),
        (MaxAlphaObjective(), [TrackingErrorConstraint(0.1)]),
    ],
)
def test_every_dense_risk_path_rejects_missing_assets(objective, constraints):
    with pytest.raises(ValueError, match="does not cover universe assets.*B"):
        Optimizer(objective, constraints=constraints).optimize(
            make_bundle(incomplete_covariance())
        )


def test_covariance_rejects_non_finite_values():
    covariance = pd.DataFrame(
        [[0.04, np.nan], [np.nan, 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )
    with pytest.raises(ValueError, match="non-finite"):
        align_and_validate_covariance(covariance, ["A", "B"])


def test_valid_covariance_remains_usable():
    covariance = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )
    result = Optimizer(MinVarianceObjective()).optimize(make_bundle(covariance))
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-7)
    assert (result.weights >= -1e-8).all()

