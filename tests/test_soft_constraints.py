"""Regression tests for the hard/soft constraint retry mechanism.

Covers the three gaps fixed in the soft-constraint implementation:
1. Non-certificate solver statuses (OSQP "user_limit", "solver_error") must
   also trigger the soft-constraint retry, not just "infeasible".
2. A soft constraint whose build() raises (empty overlap, missing data) must
   be dropped and recorded instead of crashing optimize().
3. The retry loop must terminate and raise when soft constraints are
   exhausted on a genuinely infeasible problem.
"""

import pandas as pd
import pytest

from qpo.constraints.bounds import BoundsConstraint
from qpo.constraints.index_component import IndexComponentConstraint
from qpo.core.optimizer import Optimizer
from qpo.core.problem import Problem
from qpo.data.loader import DataBundle
from qpo.objectives.max_alpha import MaxAlphaObjective


def make_bundle():
    return DataBundle(
        date=pd.Timestamp("2024-01-02"),
        universe=["A", "B"],
        alpha=pd.Series({"A": 2.0, "B": 1.0}),
    )


def test_non_certificate_solver_status_triggers_soft_retry(monkeypatch):
    """OSQP reports "user_limit" (iteration exhaustion) instead of an
    infeasibility certificate on infeasible problems; the soft constraint
    must still be dropped and the problem re-solved."""
    original_solve = Problem.solve
    calls = {"n": 0}

    def fake_solve(self, solver=None, solver_options=None, diagnose=True):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "status": "user_limit",
                "objective_value": None,
                "solve_time": None,
                "solver_name": "OSQP",
                "constraint_violations": {},
                "diagnostics": {"n_constraints": 3},
            }
        return original_solve(
            self, solver=solver, solver_options=solver_options, diagnose=diagnose
        )

    monkeypatch.setattr(Problem, "solve", fake_solve)

    soft_pool = IndexComponentConstraint(
        stock_list=["A"], lower_limit=0.8, hard=False
    )
    result = Optimizer(
        MaxAlphaObjective(),
        constraints=[BoundsConstraint({"*": (0.0, 0.5)}), soft_pool],
    ).optimize(make_bundle())

    assert calls["n"] == 2
    assert result.is_optimal
    assert result.diagnostics["dropped_soft_constraints"] == ["index_component"]


def test_soft_constraint_build_failure_is_dropped_and_recorded():
    """A soft constraint that cannot even build (no members in the universe)
    is dropped instead of crashing the optimization."""
    soft_pool = IndexComponentConstraint(
        stock_list=["X"], lower_limit=0.8, hard=False
    )
    result = Optimizer(
        MaxAlphaObjective(),
        constraints=[BoundsConstraint({"*": (0.0, 0.5)}), soft_pool],
    ).optimize(make_bundle())

    assert result.is_optimal
    assert result.diagnostics["dropped_soft_constraints"] == ["index_component"]
    assert result.weights["A"] == pytest.approx(0.5, abs=1e-6)
    assert result.weights["B"] == pytest.approx(0.5, abs=1e-6)


def test_hard_constraint_build_failure_still_raises():
    hard_pool = IndexComponentConstraint(
        stock_list=["X"], lower_limit=0.8, hard=True
    )
    with pytest.raises(ValueError, match="no members"):
        Optimizer(
            MaxAlphaObjective(),
            constraints=[BoundsConstraint({"*": (0.0, 0.5)}), hard_pool],
        ).optimize(make_bundle())


def test_soft_constraints_exhausted_on_infeasible_problem_still_raises():
    """When hard constraints alone are infeasible, the loop drops every soft
    constraint, then terminates with the original ValueError."""
    # Bounds cap both assets at 0.4 -> max total weight 0.8 < budget 1.
    soft_pool = IndexComponentConstraint(
        stock_list=["A"], lower_limit=0.9, hard=False
    )
    with pytest.raises(ValueError, match="Optimization failed"):
        Optimizer(
            MaxAlphaObjective(),
            constraints=[BoundsConstraint({"*": (0.0, 0.4)}), soft_pool],
        ).optimize(make_bundle())


def test_retry_attempts_skip_infeasibility_diagnostics(monkeypatch):
    """Attempts that may still be retried must not pay for the
    minimum-violation auxiliary problem."""
    seen_diagnose = []
    original_solve = Problem.solve

    def fake_solve(self, solver=None, solver_options=None, diagnose=True):
        seen_diagnose.append(diagnose)
        return original_solve(
            self, solver=solver, solver_options=solver_options, diagnose=diagnose
        )

    monkeypatch.setattr(Problem, "solve", fake_solve)

    soft_pool = IndexComponentConstraint(
        stock_list=["A"], lower_limit=0.8, hard=False
    )
    result = Optimizer(
        MaxAlphaObjective(),
        constraints=[BoundsConstraint({"*": (0.0, 0.5)}), soft_pool],
    ).optimize(make_bundle())

    # First attempt: infeasible but a soft retry may follow -> no diagnostics.
    # After dropping, the retry succeeds -> optimal, diagnostics irrelevant.
    assert seen_diagnose[0] is False
    assert result.is_optimal
    assert result.diagnostics["dropped_soft_constraints"] == ["index_component"]
