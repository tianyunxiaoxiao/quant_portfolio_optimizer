"""Tracking error constraint."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.constraints.base import Constraint

if TYPE_CHECKING:
    from qpo.core.problem import Problem
    from qpo.data.loader import DataBundle


class TrackingErrorConstraint(Constraint):
    """Limit annualized tracking error relative to benchmark."""

    name = "tracking_error"

    def __init__(self, upper_limit: float, hard: bool = True):
        """Args:
            upper_limit: Annualized tracking error limit (e.g., 0.05 for 5%).
        """
        self.upper_limit = upper_limit
        self.hard = hard

    def build(
        self,
        data_bundle: DataBundle,
        w: cp.Variable,
        problem: Problem,
    ) -> list[cp.Constraint]:
        if data_bundle.covariance_matrix is None:
            raise ValueError("TrackingErrorConstraint requires covariance_matrix in DataBundle")
        if data_bundle.benchmark_weights is None:
            raise ValueError("TrackingErrorConstraint requires benchmark_weights in DataBundle")

        universe = data_bundle.universe
        cov = data_bundle.covariance_matrix.reindex(index=universe, columns=universe)
        cov = cov.fillna(0.0)
        Sigma = cov.to_numpy()

        bm = data_bundle.benchmark_weights.reindex(universe).fillna(0.0).to_numpy()

        # Ensure Sigma is positive definite for numerical stability.
        eigvals, eigvecs = np.linalg.eigh(Sigma)
        eigvals = np.maximum(eigvals, 1e-8)
        Sigma_pd = eigvecs @ np.diag(eigvals) @ eigvecs.T

        active_diff = w - bm
        te_sq = cp.quad_form(active_diff, Sigma_pd)
        return [te_sq <= self.upper_limit**2]
