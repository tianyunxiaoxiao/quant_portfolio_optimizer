"""Main optimizer entry point."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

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
        data_bundle = self._attach_benchmark(data_bundle)
        universe = data_bundle.universe
        n = len(universe)

        # Ensure budget constraint is always present.
        has_budget = any(isinstance(c, BudgetConstraint) for c in self.constraints)
        constraints = list(self.constraints)
        if not has_budget:
            constraints.insert(0, BudgetConstraint())

        active_constraints = list(constraints)
        soft_constraints = [c for c in active_constraints if not c.hard]
        dropped_soft: list[str] = []

        while True:
            problem = self._build_problem(data_bundle, n, active_constraints)
            solve_info = problem.solve(
                solver=self.solver, solver_options=self.solver_options
            )
            if solve_info["status"] in {"optimal", "optimal_inaccurate"}:
                break
            if (
                solve_info["status"] in {"infeasible", "infeasible_inaccurate"}
                and soft_constraints
            ):
                dropped = soft_constraints.pop(0)
                active_constraints.remove(dropped)
                dropped_soft.append(dropped.name)
                continue

            diag = solve_info.get("diagnostics", {})
            violations = solve_info.get("constraint_violations", {})
            raise ValueError(
                f"Optimization failed with status '{solve_info['status']}'. "
                f"Solver: {solve_info.get('solver_name')}. "
                f"Violations: {violations}. Error: {diag.get('error', 'none')}"
            )

        weights = problem.get_weights(universe)
        diagnostics = dict(solve_info["diagnostics"])
        diagnostics["dropped_soft_constraints"] = dropped_soft

        return OptimizationResult(
            date=data_bundle.date,
            weights=weights,
            status=solve_info["status"],
            objective_value=solve_info["objective_value"],
            solve_time=solve_info["solve_time"],
            solver_name=solve_info["solver_name"],
            constraint_violations=solve_info["constraint_violations"],
            diagnostics=diagnostics,
        )

    def _build_problem(
        self,
        data_bundle: DataBundle,
        n_assets: int,
        constraints: list[Constraint],
    ) -> Problem:
        problem = Problem(n_assets=n_assets)
        obj_expr = self.objective.build(data_bundle, problem.w)
        problem.set_objective(self.objective.sense(), obj_expr)
        for constraint in constraints:
            for built in constraint.build(data_bundle, problem.w, problem):
                problem.add_constraint(constraint.name, built)
        return problem

    def _attach_benchmark(self, data_bundle: DataBundle) -> DataBundle:
        if self.benchmark is None or data_bundle.benchmark_weights is not None:
            return data_bundle

        weights = self.benchmark.get_weights(
            data_bundle.date, asset_ids=data_bundle.universe
        ).reindex(data_bundle.universe)
        values = weights.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Benchmark returned missing or non-finite weights")
        if (values < 0).any():
            raise ValueError("Benchmark weights must be non-negative")
        if not np.isclose(values.sum(), 1.0, atol=1e-6):
            raise ValueError(
                "Benchmark weights over the optimization universe must sum to 1"
            )
        return replace(data_bundle, benchmark_weights=weights.astype(float))

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Optimizer(objective={self.objective.name}, "
            f"constraints={[c.name for c in self.constraints]}, "
            f"solver={self.solver})"
        )
