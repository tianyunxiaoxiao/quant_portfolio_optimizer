"""CVXPY problem builder."""

from __future__ import annotations

from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd


class Problem:
    """Wrapper around a CVXPY problem with named constraints for diagnostics."""

    def __init__(self, n_assets: int):
        self.w = cp.Variable(n_assets, nonneg=True)
        self._constraints: list[tuple[str, cp.Constraint]] = []
        self._objective_expr: cp.Expression | None = None
        self._sense: str = "max"
        self._problem: cp.Problem | None = None

    @property
    def n_assets(self) -> int:
        return self.w.shape[0]

    def add_constraint(self, name: str, constraint: cp.Constraint) -> None:
        self._constraints.append((name, constraint))

    def set_objective(self, sense: str, expr: cp.Expression) -> None:
        if sense not in {"max", "min"}:
            raise ValueError(f"Objective sense must be 'max' or 'min', got {sense}")
        self._sense = sense
        self._objective_expr = expr

    def build(self) -> cp.Problem:
        if self._objective_expr is None:
            raise ValueError("Objective expression not set")
        obj = cp.Maximize(self._objective_expr) if self._sense == "max" else cp.Minimize(self._objective_expr)
        self._problem = cp.Problem(obj, [c for _, c in self._constraints])
        return self._problem

    def solve(
        self,
        solver: str | None = None,
        solver_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        problem = self.build()
        options = solver_options or {}
        try:
            result = problem.solve(solver=solver, **options)
        except cp.SolverError as exc:
            return {
                "status": "solver_error",
                "objective_value": None,
                "solve_time": None,
                "solver_name": solver,
                "constraint_violations": {},
                "diagnostics": {"error": str(exc)},
            }

        status = problem.status
        violations = {}
        if status not in {"optimal", "optimal_inaccurate"}:
            violations = self._diagnose_infeasibility()

        return {
            "status": status,
            "objective_value": None if result is None else float(result),
            "solve_time": problem.solver_stats.solve_time if problem.solver_stats else None,
            "solver_name": problem.solver_stats.solver_name if problem.solver_stats else solver,
            "constraint_violations": violations,
            "diagnostics": {"n_constraints": len(self._constraints)},
        }

    def _diagnose_infeasibility(self) -> dict[str, float]:
        """Check each named constraint individually to identify violators."""
        violations: dict[str, float] = {}
        w_val = self.w.value
        if w_val is None:
            return {"no_solution": np.inf}

        for name, constraint in self._constraints:
            try:
                residual = constraint.residual
                if residual is not None and float(residual) > 1e-6:
                    violations[name] = float(residual)
            except Exception:
                continue
        return violations

    def get_weights(self, asset_ids: list[str]) -> pd.Series:
        if self.w.value is None:
            raise ValueError("Problem has not been solved or solution is unavailable")
        return pd.Series(self.w.value, index=asset_ids).fillna(0.0)
