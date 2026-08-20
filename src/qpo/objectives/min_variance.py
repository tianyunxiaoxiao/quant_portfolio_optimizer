"""Minimize portfolio variance objective."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.objectives.base import Objective

if TYPE_CHECKING:
    from qpo.data.loader import DataBundle


class MinVarianceObjective(Objective):
    """Minimize w^T Sigma w."""

    name = "min_variance"

    def build(self, data_bundle: DataBundle, w: cp.Variable) -> cp.Expression:
        if data_bundle.covariance_matrix is None:
            raise ValueError("MinVarianceObjective requires covariance_matrix in DataBundle")
        universe = data_bundle.universe
        cov = data_bundle.covariance_matrix.reindex(index=universe, columns=universe).fillna(0.0)
        Sigma = cov.to_numpy()
        eigvals, eigvecs = np.linalg.eigh(Sigma)
        eigvals = np.maximum(eigvals, 1e-8)
        Sigma_pd = eigvecs @ np.diag(eigvals) @ eigvecs.T
        return cp.quad_form(w, Sigma_pd)

    def sense(self) -> str:
        return "min"
