import pandas as pd
import pytest

from qpo.constraints.bounds import BoundsConstraint
from qpo.constraints.index_component import IndexComponentConstraint
from qpo.constraints.industry import IndustryConstraint
from qpo.constraints.style import StyleConstraint
from qpo.core.optimizer import Optimizer
from qpo.core.problem import Problem
from qpo.data.loader import DataBundle
from qpo.objectives.max_alpha import MaxAlphaObjective


def make_bundle(*, industry=None, style=None):
    return DataBundle(
        date=pd.Timestamp("2024-01-02"),
        universe=["A", "B"],
        alpha=pd.Series({"A": 2.0, "B": 1.0}),
        industry=industry,
        style=style,
    )


def test_stock_pool_constraint_rejects_empty_overlap():
    constraint = IndexComponentConstraint(stock_list=["X"], lower_limit=0.5)
    problem = Problem(2)
    with pytest.raises(ValueError, match="no members"):
        constraint.build(make_bundle(), problem.w, problem)


def test_explicit_missing_industry_is_not_silently_ignored():
    data = make_bundle(industry=pd.Series({"A": "银行", "B": "银行"}))
    constraint = IndustryConstraint(industries="医药", lower_limit=0.2)
    problem = Problem(2)
    with pytest.raises(ValueError, match="not present"):
        constraint.build(data, problem.w, problem)


def test_explicit_missing_style_is_not_silently_ignored():
    data = make_bundle(style=pd.DataFrame({"size": [0.1, -0.1]}, index=["A", "B"]))
    constraint = StyleConstraint(styles="beta", lower_limit=-0.1, upper_limit=0.1)
    problem = Problem(2)
    with pytest.raises(ValueError, match="not present"):
        constraint.build(data, problem.w, problem)


def test_missing_style_exposure_is_rejected_instead_of_filled_with_zero():
    data = make_bundle(style=pd.DataFrame({"size": [0.1, None]}, index=["A", "B"]))
    constraint = StyleConstraint(styles="size", lower_limit=-0.1, upper_limit=0.1)
    problem = Problem(2)
    with pytest.raises(ValueError, match="missing exposures.*B"):
        constraint.build(data, problem.w, problem)


def test_soft_constraint_is_removed_and_problem_is_reoptimized():
    soft_pool = IndexComponentConstraint(
        stock_list=["A"], lower_limit=0.8, hard=False
    )
    result = Optimizer(
        MaxAlphaObjective(),
        constraints=[BoundsConstraint({"*": (0.0, 0.5)}), soft_pool],
    ).optimize(make_bundle())

    assert result.weights["A"] == pytest.approx(0.5, abs=1e-6)
    assert result.weights["B"] == pytest.approx(0.5, abs=1e-6)
    assert result.diagnostics["dropped_soft_constraints"] == ["index_component"]


def test_hard_constraint_remains_infeasible():
    hard_pool = IndexComponentConstraint(
        stock_list=["A"], lower_limit=0.8, hard=True
    )
    with pytest.raises(ValueError, match="Optimization failed"):
        Optimizer(
            MaxAlphaObjective(),
            constraints=[BoundsConstraint({"*": (0.0, 0.5)}), hard_pool],
        ).optimize(make_bundle())
