"""Mean-variance objective."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.objectives.base import Objective

if TYPE_CHECKING:
    from qpo.data.loader import DataBundle


class MeanVarianceObjective(Objective):
    """Maximize w^T alpha - lambda * w^T Sigma w."""

    name = "mean_variance"

    def __init__(self, risk_aversion: float = 1.0):
        self.risk_aversion = risk_aversion

    def build(self, data_bundle: DataBundle, w: cp.Variable) -> cp.Expression:
        if data_bundle.covariance_matrix is None:
            raise ValueError("MeanVarianceObjective requires covariance_matrix in DataBundle")
        universe = data_bundle.universe
        alpha = data_bundle.alpha.reindex(universe).fillna(0.0).to_numpy()

        cov = data_bundle.covariance_matrix.reindex(index=universe, columns=universe).fillna(0.0)
        Sigma = cov.to_numpy()
        eigvals, eigvecs = np.linalg.eigh(Sigma)
        eigvals = np.maximum(eigvals, 1e-8)
        Sigma_pd = eigvecs @ np.diag(eigvals) @ eigvecs.T

        return w @ alpha - self.risk_aversion * cp.quad_form(w, Sigma_pd)

    def sense(self) -> str:
        return "max"
