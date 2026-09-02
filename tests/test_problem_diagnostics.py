import cvxpy as cp

from qpo.core.problem import Problem


def test_infeasible_problem_reports_named_constraint_violations():
    problem = Problem(n_assets=2)
    problem.set_objective("max", problem.w[0])
    problem.add_constraint("budget", cp.sum(problem.w) == 1.0)
    problem.add_constraint("bounds", problem.w[0] <= 0.4)
    problem.add_constraint("bounds", problem.w[1] <= 0.4)

    result = problem.solve()

    assert result["status"] in {"infeasible", "infeasible_inaccurate"}
    assert result["constraint_violations"]
    assert "no_solution" not in result["constraint_violations"]
    assert set(result["constraint_violations"]).issubset({"budget", "bounds"})

