"""Mean-variance objective."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.objectives.base import Objective
from qpo.risk.barra_risk import barra_variance_expression, clip_psd
from qpo.risk.covariance import align_and_validate_covariance

if TYPE_CHECKING:
    from qpo.data.loader import DataBundle


class MeanVarianceObjective(Objective):
    """Maximize w^T alpha - lambda * w^T Sigma w.

    When the bundle carries a Barra structured risk model the variance is
    written in factor form (cheap for large universes); otherwise the dense
    covariance matrix is used.
    """

    name = "mean_variance"

    def __init__(self, risk_aversion: float = 1.0):
        if not np.isfinite(risk_aversion) or risk_aversion < 0:
            raise ValueError("risk_aversion must be a finite non-negative number")
        self.risk_aversion = float(risk_aversion)

    def build(self, data_bundle: DataBundle, w: cp.Variable) -> cp.Expression:
        universe = data_bundle.universe
        alpha = data_bundle.alpha.reindex(universe).fillna(0.0).to_numpy()

        if data_bundle.barra_risk is not None:
            variance = barra_variance_expression(data_bundle.barra_risk, universe, w)
            return w @ alpha - self.risk_aversion * variance

        if data_bundle.covariance_matrix is None:
            raise ValueError("MeanVarianceObjective requires covariance_matrix in DataBundle")
        cov = align_and_validate_covariance(data_bundle.covariance_matrix, universe)
        Sigma_pd = clip_psd(cov.to_numpy())

        return w @ alpha - self.risk_aversion * cp.quad_form(w, Sigma_pd)

    def sense(self) -> str:
        return "max"
