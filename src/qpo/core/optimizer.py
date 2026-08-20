"""Main optimizer entry point."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from qpo.constraints.base import Constraint
from qpo.constraints.budget import BudgetConstraint
from qpo.core.benchmark import Benchmark
from qpo.core.problem import Problem
from qpo.core.result import OptimizationResult
from qpo.data.loader import DataBundle
from qpo.objectives.base import Objective


class Optimizer:
    """Factor-driven portfolio optimizer with configurable constraints."""

    def __init__(
        self,
        objective: Objective,
        constraints: list[Constraint] | None = None,
        benchmark: Benchmark | None = None,
        solver: str | None = None,
        solver_options: dict[str, Any] | None = None,
    ):
        self.objective = objective
        self.constraints = constraints or []
        self.benchmark = benchmark
        self.solver = solver
        self.solver_options = solver_options or {}

    def optimize(
        self,
        data_bundle: DataBundle,
    ) -> OptimizationResult:
        """Solve for optimal portfolio weights for a single period."""
        universe = data_bundle.universe
        n = len(universe)

        # Ensure budget constraint is always present.
        has_budget = any(isinstance(c, BudgetConstraint) for c in self.constraints)
        constraints = list(self.constraints)
        if not has_budget:
            constraints.insert(0, BudgetConstraint())

        problem = Problem(n_assets=n)

        # Build objective.
        obj_expr = self.objective.build(data_bundle, problem.w)
        problem.set_objective(self.objective.sense(), obj_expr)

        # Build user constraints.
        for constraint in constraints:
            built = constraint.build(data_bundle, problem.w, problem)
            for c in built:
                problem.add_constraint(constraint.name, c)

        # Solve.
        solve_info = problem.solve(solver=self.solver, solver_options=self.solver_options)

        if solve_info["status"] not in {"optimal", "optimal_inaccurate"}:
            diag = solve_info.get("diagnostics", {})
            violations = solve_info.get("constraint_violations", {})
            raise ValueError(
                f"Optimization failed with status '{solve_info['status']}'. "
                f"Solver: {solve_info.get('solver_name')}. "
                f"Violations: {violations}. Error: {diag.get('error', 'none')}"
            )

        weights = problem.get_weights(universe)
        # Normalize to handle tiny numerical deviations.
        weights = weights.clip(lower=0.0)
        total = weights.sum()
        if total > 0:
            weights = weights / total
        else:
            weights = pd.Series(np.zeros(n), index=universe)

        return OptimizationResult(
            date=data_bundle.date,
            weights=weights,
            status=solve_info["status"],
            objective_value=solve_info["objective_value"],
            solve_time=solve_info["solve_time"],
            solver_name=solve_info["solver_name"],
            constraint_violations=solve_info["constraint_violations"],
            diagnostics=solve_info["diagnostics"],
        )

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Optimizer(objective={self.objective.name}, "
            f"constraints={[c.name for c in self.constraints]}, "
            f"solver={self.solver})"
        )
