"""Portfolio volatility (risk budget) constraint."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp

from qpo.constraints.base import Constraint
from qpo.risk.barra_risk import barra_variance_expression, clip_psd
from qpo.risk.covariance import align_and_validate_covariance

if TYPE_CHECKING:
    from qpo.core.problem import Problem
    from qpo.data.loader import DataBundle


class RiskBudgetConstraint(Constraint):
    """Cap annualized portfolio volatility: ``w' V w <= max_volatility^2``.

    When the bundle carries a Barra structured risk model the quadratic form
    is evaluated in factor form ``(X'w)' F (X'w) + sum_i d_i w_i^2``, which
    keeps the constraint cheap for large universes.  Otherwise it falls back
    to the dense covariance matrix.
    """

    name = "risk_budget"

    def __init__(self, max_volatility: float, hard: bool = True):
        """Args:
            max_volatility: annualized volatility cap (e.g. 0.20 for 20%).
        """
        if max_volatility is None or max_volatility <= 0:
            raise ValueError("max_volatility must be a positive number")
        self.max_volatility = float(max_volatility)
        self.hard = hard

    def build(
        self,
        data_bundle: DataBundle,
        w: cp.Variable,
        problem: Problem,
    ) -> list[cp.Constraint]:
        variance = self._variance_expression(data_bundle, w)
        return [variance <= self.max_volatility**2]

    def _variance_expression(
        self,
        data_bundle: DataBundle,
        w: cp.Variable,
    ) -> cp.Expression:
        if data_bundle.barra_risk is not None:
            # Factor form: (X'w)' F (X'w) + sum(d_i w_i^2) — no n x n matrix.
            return barra_variance_expression(data_bundle.barra_risk, data_bundle.universe, w)

        if data_bundle.covariance_matrix is not None:
            cov = align_and_validate_covariance(
                data_bundle.covariance_matrix, data_bundle.universe
            )
            sigma = clip_psd(cov.to_numpy())
            return cp.quad_form(w, sigma)

        raise ValueError(
            "RiskBudgetConstraint requires barra_risk or covariance_matrix in DataBundle"
        )
