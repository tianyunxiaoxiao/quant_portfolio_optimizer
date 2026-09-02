"""Minimize portfolio variance objective."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp

from qpo.objectives.base import Objective
from qpo.risk.barra_risk import barra_variance_expression, clip_psd
from qpo.risk.covariance import align_and_validate_covariance

if TYPE_CHECKING:
    from qpo.data.loader import DataBundle


class MinVarianceObjective(Objective):
    """Minimize w^T Sigma w.

    When the bundle carries a Barra structured risk model the variance is
    written in factor form (cheap for large universes); otherwise the dense
    covariance matrix is used.
    """

    name = "min_variance"

    def build(self, data_bundle: DataBundle, w: cp.Variable) -> cp.Expression:
        universe = data_bundle.universe

        if data_bundle.barra_risk is not None:
            return barra_variance_expression(data_bundle.barra_risk, universe, w)

        if data_bundle.covariance_matrix is None:
            raise ValueError("MinVarianceObjective requires covariance_matrix in DataBundle")
        cov = align_and_validate_covariance(data_bundle.covariance_matrix, universe)
        Sigma_pd = clip_psd(cov.to_numpy())
        return cp.quad_form(w, Sigma_pd)

    def sense(self) -> str:
        return "min"
