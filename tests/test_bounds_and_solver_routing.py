"""Vectorized bounds + LP/QP solver auto-routing regression tests."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest

from qpo.constraints.bounds import BoundsConstraint
from qpo.constraints.budget import BudgetConstraint
from qpo.core.problem import Problem
from qpo.data.loader import DataBundle


def _bundle(n=4) -> DataBundle:
    assets = [f"A{i}.SZ" for i in range(n)]
    return DataBundle(
        date=pd.Timestamp("2024-01-31"),
        universe=assets,
        alpha=pd.Series(np.arange(n, dtype=float), index=assets),
    )


def test_bounds_build_returns_at_most_two_vector_rows():
    bundle = _bundle()
    problem = Problem(n_assets=4)
    built = BoundsConstraint({"*": (0.0, 0.5)}).build(bundle, problem.w, problem)
    assert len(built) <= 2
    # lower bound 0.0 is redundant with the nonneg variable: only the cap row remains
    assert len(built) == 1


def test_bounds_per_asset_and_positive_lower_are_enforced():
    bundle = _bundle()
    problem = Problem(n_assets=4)
    constraint = BoundsConstraint({"*": (0.05, 0.4), "A0.SZ": (0.0, 0.1)})
    for built in constraint.build(bundle, problem.w, problem):
        problem.add_constraint("bounds", built)
    for built in BudgetConstraint().build(bundle, problem.w, problem):
        problem.add_constraint("budget", built)
    problem.set_objective("max", problem.w @ bundle.alpha.to_numpy())
    info = problem.solve()
    assert info["status"] in {"optimal", "optimal_inaccurate"}
    w = problem.get_weights(bundle.universe)
    # A0.SZ per-asset bound (0.0, 0.1) fully replaces the wildcard (0.05, 0.4)
    assert w["A0.SZ"] <= 0.1 + 1e-6
    assert w["A0.SZ"] >= -1e-9
    assert (w.drop("A0.SZ") >= 0.05 - 1e-6).all()
    assert (w <= 0.4 + 1e-6).all()
    assert w.sum() == pytest.approx(1.0, abs=1e-6)


def test_auto_solver_routes_lp_to_highs_and_qp_to_default():
    bundle = _bundle()
    lp = Problem(n_assets=4)
    lp.set_objective("max", lp.w @ bundle.alpha.to_numpy())
    lp.add_constraint("budget", cp.sum(lp.w) == 1.0)
    lp_prob = lp.build()
    if "HIGHS" in cp.installed_solvers():
        assert lp._auto_solver(lp_prob) == "HIGHS"
        info = lp.solve()
        assert info["status"] in {"optimal", "optimal_inaccurate"}

    qp = Problem(n_assets=4)
    qp.set_objective("max", qp.w @ bundle.alpha.to_numpy() - cp.sum_squares(qp.w))
    qp.add_constraint("budget", cp.sum(qp.w) == 1.0)
    qp_prob = qp.build()
    assert qp._auto_solver(qp_prob) is None  # curvature: keep cvxpy default
