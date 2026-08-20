"""Covariance matrix estimators."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


class CovarianceEstimator:
    """Estimate annualized covariance matrix from historical returns."""

    def __init__(
        self,
        method: Literal["sample", "ledoit_wolf", "diagonal"] = "ledoit_wolf",
        trading_days_per_year: int = 252,
        min_observations: int = 30,
    ):
        self.method = method
        self.trading_days_per_year = trading_days_per_year
        self.min_observations = min_observations

    def estimate(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Return an annualized, positive-definite covariance matrix."""
        if returns.shape[0] < self.min_observations:
            raise ValueError(
                f"Need at least {self.min_observations} return observations, got {returns.shape[0]}"
            )

        # Drop columns that are entirely NaN.
        returns = returns.dropna(axis=1, how="all")
        # Fill remaining NaNs with 0 (e.g., suspension days).
        returns = returns.fillna(0.0)

        if self.method == "sample":
            cov = returns.cov().to_numpy()
        elif self.method == "ledoit_wolf":
            lw = LedoitWolf()
            lw.fit(returns.to_numpy())
            cov = lw.covariance_
        elif self.method == "diagonal":
            variances = returns.var().to_numpy()
            cov = np.diag(variances)
        else:
            raise ValueError(f"Unknown covariance method: {self.method}")

        cov = cov * self.trading_days_per_year
        if self.method != "diagonal":
            cov = self._ensure_positive_definite(cov)

        return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)

    def _ensure_positive_definite(self, cov: np.ndarray) -> np.ndarray:
        """Clip negative eigenvalues to a small positive value."""
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-8)
        return eigvecs @ np.diag(eigvals) @ eigvecs.T
