"""Covariance matrix estimators."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def align_and_validate_covariance(
    covariance: pd.DataFrame,
    universe: list[str],
    *,
    name: str = "covariance_matrix",
) -> pd.DataFrame:
    """Return a finite covariance matrix covering every asset in ``universe``.

    Missing risk must never be interpreted as zero risk.  Optimizers otherwise
    concentrate in assets whose rows or columns were absent from the estimate.
    """
    if not isinstance(covariance, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    if covariance.index.has_duplicates or covariance.columns.has_duplicates:
        raise ValueError(f"{name} contains duplicate asset labels")

    missing_rows = [asset for asset in universe if asset not in covariance.index]
    missing_cols = [asset for asset in universe if asset not in covariance.columns]
    if missing_rows or missing_cols:
        missing = list(dict.fromkeys(missing_rows + missing_cols))
        raise ValueError(f"{name} does not cover universe assets: {missing[:10]}")

    aligned = covariance.reindex(index=universe, columns=universe)
    aligned = aligned.apply(pd.to_numeric, errors="coerce")
    values = aligned.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad = np.argwhere(~np.isfinite(values))[0]
        raise ValueError(
            f"{name} contains a non-finite value at "
            f"({universe[int(bad[0])]}, {universe[int(bad[1])]})"
        )
    return pd.DataFrame((values + values.T) / 2.0, index=universe, columns=universe)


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
