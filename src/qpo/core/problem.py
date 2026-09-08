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
        diagnose: bool = True,
    ) -> dict[str, Any]:
        """Solve the problem.

        Args:
            solver / solver_options: Passed through to cvxpy.
            diagnose: When True (default) a non-optimal status triggers the
                minimum-violation auxiliary problem to attribute blame by
                constraint name. Callers that plan to retry after relaxing a
                soft constraint pass False to skip that cost.
        """
        problem = self.build()
        options = solver_options or {}
        auto = solver is None
        if auto:
            solver = self._auto_solver(problem)
        try:
            result = problem.solve(solver=solver, **options)
        except (cp.SolverError, cp.DCPError) as first_exc:
            if auto and solver is not None:
                # The auto-picked fast solver could not handle this exact
                # formulation; fall back to cvxpy's default choice once
                # instead of degrading the run.
                try:
                    result = problem.solve(**options)
                    solver = None
                except (cp.SolverError, cp.DCPError) as exc:
                    return self._solver_error_info(solver, exc)
            else:
                return self._solver_error_info(solver, first_exc)

        status = problem.status
        violations = {}
        if diagnose and status not in {"optimal", "optimal_inaccurate"}:
            violations = self._diagnose_infeasibility(
                solver=solver, solver_options=options
            )

        return {
            "status": status,
            "objective_value": None if result is None else float(result),
            "solve_time": problem.solver_stats.solve_time if problem.solver_stats else None,
            "solver_name": problem.solver_stats.solver_name if problem.solver_stats else solver,
            "constraint_violations": violations,
            "diagnostics": {"n_constraints": len(self._constraints)},
        }

    @staticmethod
    def _solver_error_info(solver: str | None, exc: Exception | None) -> dict[str, Any]:
        return {
            "status": "solver_error",
            "objective_value": None,
            "solve_time": None,
            "solver_name": solver,
            "constraint_violations": {},
            "diagnostics": {"error": str(exc) if exc is not None else "unknown"},
        }

    def _auto_solver(self, problem: cp.Problem) -> str | None:
        """Pick a fast solver for the problem class when the caller did not.

        Pure LPs (affine objective + affine constraints, e.g. max_alpha with
        linear constraints) go to HiGHS simplex, which is an order of
        magnitude faster than conic solvers at thousands of variables.
        Anything with curvature keeps cvxpy's default (CLARABEL here).
        """
        try:
            affine = self._objective_expr is not None and self._objective_expr.is_affine()
            if affine:
                affine = all(c.expr.is_affine() for _, c in self._constraints)
            if affine and "HIGHS" in cp.installed_solvers():
                return "HIGHS"
        except Exception:  # pragma: no cover - curvature probes are defensive
            pass
        return None

    def _diagnose_infeasibility(
        self,
        solver: str | None = None,
        solver_options: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        """Find a minimum-total-violation point and report residuals by name."""
        penalties: list[cp.Expression] = []
        for _, constraint in self._constraints:
            if isinstance(constraint, cp.constraints.zero.Equality):
                penalties.append(cp.norm1(constraint.expr))
            elif isinstance(constraint, cp.constraints.nonpos.Inequality):
                penalties.append(cp.sum(cp.pos(constraint.expr)))

        if not penalties:
            return {"no_diagnosable_constraints": np.inf}

        relaxation = cp.Problem(cp.Minimize(cp.sum(cp.hstack(penalties))))
        try:
            relaxation.solve(solver=solver, **(solver_options or {}))
        except (cp.SolverError, cp.DCPError):
            return {"diagnostic_solver_failed": np.inf}

        violations: dict[str, float] = {}
        if self.w.value is None:
            return {"no_solution": np.inf}

        for name, constraint in self._constraints:
            try:
                violation = constraint.violation()
                if violation is None:
                    continue
                magnitude = float(np.max(np.asarray(violation, dtype=float)))
                if magnitude > 1e-6:
                    violations[name] = max(violations.get(name, 0.0), magnitude)
            except Exception:
                continue
        return violations

    def get_weights(self, asset_ids: list[str]) -> pd.Series:
        if self.w.value is None:
            raise ValueError("Problem has not been solved or solution is unavailable")
        return pd.Series(self.w.value, index=asset_ids).fillna(0.0)
