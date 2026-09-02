"""Barra structured risk model: ``V = X F X' + D``.

The model is kept in *factor form* on purpose.  Portfolio variance is

    w' V w = (X'w)' F (X'w) + sum_i d_i * w_i^2

which needs only a k-by-k factor covariance (k ~ 48) and a diagonal
specific-variance vector, so risk constraints stay tractable for universes of
thousands of stocks.  The dense ``n x n`` matrix is never materialized except
through :meth:`BarraRiskModelResult.to_dense_covariance` for diagnostics.

The two modelling rules from the reference implementation are followed:

1. portfolio/benchmark exposures are weighted *sums* (never row means);
2. specific risk is a *diagonal* matrix of stock-specific variances.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import cvxpy as cp


def weighted_exposure(
    exposures: pd.DataFrame,
    weights: pd.Series,
) -> pd.Series:
    """Return a portfolio's factor exposure as ``sum_i(w_i * X_i)``.

    Weights are aligned to the exposure rows and normalized to sum to one, so
    percentage and decimal weights are handled consistently.
    """
    if not isinstance(weights, pd.Series):
        weights = pd.Series(weights, index=exposures.index, dtype=float)
    weights = pd.to_numeric(weights, errors="coerce").reindex(exposures.index)
    if weights.isna().any():
        missing = weights.index[weights.isna()].tolist()[:10]
        raise ValueError(f"weights are missing for assets: {missing}")
    total = float(weights.sum())
    if abs(total) < 1e-12:
        raise ValueError("weights sum to zero")
    weights = weights / total
    return exposures.mul(weights, axis=0).sum(axis=0)


def active_exposure(
    exposures: pd.DataFrame,
    weights: pd.Series,
    benchmark_weights: pd.Series,
) -> pd.Series:
    """Return portfolio factor exposure minus benchmark factor exposure."""
    common = exposures.columns
    portfolio = weighted_exposure(exposures[common], weights)
    benchmark = weighted_exposure(exposures[common], benchmark_weights)
    return portfolio - benchmark


@dataclass(frozen=True)
class BarraRiskModelResult:
    """Structured covariance components, all annualized."""

    exposures: pd.DataFrame  # n x k, current snapshot (missing rows filled 0)
    factor_covariance: pd.DataFrame  # k x k, annualized
    specific_variance: pd.Series  # n, annualized
    factor_obs: int  # observations used for factor covariance
    specific_obs: pd.Series  # observations used per asset
    covered_assets: pd.Index  # assets with a real exposure row
    trading_days_per_year: int = 252

    # ------------------------------------------------------------- accessors

    @property
    def factor_names(self) -> pd.Index:
        return self.exposures.columns

    @property
    def assets(self) -> pd.Index:
        return self.exposures.index

    def factor_exposure(self, weights: pd.Series) -> pd.Series:
        """Return ``X'w`` for portfolio ``weights`` aligned to the assets."""
        w = pd.to_numeric(weights, errors="coerce").reindex(self.assets).fillna(0.0)
        return self.exposures.T @ w

    def portfolio_variance(self, weights: pd.Series) -> float:
        """Annualized portfolio variance in factor form (no dense matrix)."""
        w = pd.to_numeric(weights, errors="coerce").reindex(self.assets).fillna(0.0)
        e = self.factor_exposure(w).to_numpy(dtype=float)
        f = self.factor_covariance.to_numpy(dtype=float)
        common = float(e @ f @ e)
        specific = float(np.dot(self.specific_variance.to_numpy(dtype=float), w.to_numpy() ** 2))
        return common + specific

    def to_dense_covariance(self) -> pd.DataFrame:
        """Materialize ``X F X' + D`` (diagnostics/tests only)."""
        x = self.exposures.to_numpy(dtype=float)
        f = self.factor_covariance.to_numpy(dtype=float)
        d = self.specific_variance.to_numpy(dtype=float)
        dense = x @ f @ x.T
        dense[np.diag_indices_from(dense)] += d
        dense = (dense + dense.T) / 2.0
        return pd.DataFrame(dense, index=self.assets, columns=self.assets)


def clip_psd(matrix: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Symmetrize and clip eigenvalues so quad_form sees a PSD matrix."""
    matrix = (matrix + matrix.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(matrix)
    if eigvals.min() < floor:
        eigvals = np.maximum(eigvals, floor)
        matrix = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return matrix


def barra_variance_expression(
    risk: BarraRiskModelResult,
    universe: list[str],
    w: "cp.Variable",
) -> "cp.Expression":
    """CVXPY expression for annualized portfolio variance in factor form.

    ``(X'w)' F (X'w) + sum_i d_i w_i^2`` — shared by the risk-budget
    constraint and the mean-variance / min-variance objectives so the Barra
    quadratic is written exactly once.
    """
    import cvxpy as cp

    missing_exposures = [asset for asset in universe if asset not in risk.exposures.index]
    missing_specific = [asset for asset in universe if asset not in risk.specific_variance.index]
    if missing_exposures or missing_specific:
        missing = list(dict.fromkeys(missing_exposures + missing_specific))
        raise ValueError(f"Barra risk does not cover universe assets: {missing[:10]}")

    exposures = risk.exposures.reindex(universe)
    exposures = exposures[risk.factor_covariance.columns]
    x = exposures.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Barra risk exposures contain non-finite values")
    f = clip_psd(risk.factor_covariance.to_numpy(dtype=float))
    d = risk.specific_variance.reindex(universe).to_numpy(dtype=float)
    if not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Barra specific variance must be finite and non-negative")
    e = x.T @ w
    return cp.quad_form(e, f) + cp.sum(cp.multiply(d, cp.square(w)))


class BarraRiskModel:
    """Estimate a Barra structured covariance from RQData v2 data.

    Factor covariance comes from the vendor's daily factor returns; specific
    variance is estimated from the residual ``eps_t = r_t - X_t f_t`` using the
    historical per-date exposures, streamed date by date so the full exposure
    window is never materialized.
    """

    def __init__(
        self,
        barra_loader,  # qpo.data.barra.BarraLoader (typed loosely to avoid cycle)
        returns_getter: Callable[[list[str], pd.Timestamp], pd.DataFrame],
        window: int = 240,
        min_factor_obs: int = 60,
        min_specific_obs: int = 60,
        specific_variance_floor: float = 1e-8,
        psd_eigenvalue_floor: float = 1e-10,
        trading_days_per_year: int = 252,
    ):
        self.barra_loader = barra_loader
        self.returns_getter = returns_getter
        self.window = int(window)
        self.min_factor_obs = int(min_factor_obs)
        self.min_specific_obs = int(min_specific_obs)
        self.specific_variance_floor = float(specific_variance_floor)
        self.psd_eigenvalue_floor = float(psd_eigenvalue_floor)
        self.trading_days_per_year = int(trading_days_per_year)

    def estimate(
        self,
        asset_ids: list[str],
        date: pd.Timestamp,
        lag: int = 0,
    ) -> BarraRiskModelResult:
        """Build the structured covariance for ``asset_ids`` as of ``date``."""
        snapshot = self.barra_loader.get_exposures(date, asset_ids=asset_ids, lag=lag)
        if snapshot.empty:
            raise ValueError(f"No Barra exposures cover the universe at {pd.Timestamp(date).date()}")
        covered = snapshot.index
        # Current exposures reindexed to the requested universe; assets without
        # coverage are zeroed (they carry only specific risk).
        exposures = snapshot.reindex(index=asset_ids).fillna(0.0).astype(float)

        factor_returns = self.barra_loader.get_factor_returns(date, self.window)
        if len(factor_returns) < self.min_factor_obs:
            raise ValueError(
                f"Barra risk needs >= {self.min_factor_obs} factor-return observations, "
                f"got {len(factor_returns)}"
            )

        stock_returns = self.returns_getter(list(covered), date)
        aligned = factor_returns.index.intersection(stock_returns.index)
        if len(aligned) < self.min_factor_obs:
            raise ValueError(
                f"Barra risk needs >= {self.min_factor_obs} aligned return observations, "
                f"got {len(aligned)}"
            )
        factor_returns = factor_returns.loc[aligned]
        stock_returns = stock_returns.loc[aligned]

        factor_covariance = self._factor_cov(factor_returns)
        specific_variance, specific_obs = self._specific_variance(
            stock_returns, factor_returns, asset_ids
        )
        return BarraRiskModelResult(
            exposures=exposures,
            factor_covariance=factor_covariance,
            specific_variance=specific_variance,
            factor_obs=len(aligned),
            specific_obs=specific_obs,
            covered_assets=covered,
            trading_days_per_year=self.trading_days_per_year,
        )

    # ------------------------------------------------------------ internals

    def _factor_cov(self, factor_returns: pd.DataFrame) -> pd.DataFrame:
        """Annualized factor covariance, eigenvalue-clipped for PSD safety."""
        factors = [c for c in self.barra_loader.factor_columns if c in factor_returns.columns]
        fr = factor_returns[factors].astype(float)
        cov = fr.cov().to_numpy(dtype=float) * self.trading_days_per_year
        cov = (cov + cov.T) / 2.0
        eigvals, eigvecs = np.linalg.eigh(cov)
        if eigvals.min() < self.psd_eigenvalue_floor:
            eigvals = np.maximum(eigvals, self.psd_eigenvalue_floor)
            cov = eigvecs @ np.diag(eigvals) @ eigvecs.T
        return pd.DataFrame(cov, index=factors, columns=factors)

    def _specific_variance(
        self,
        stock_returns: pd.DataFrame,
        factor_returns: pd.DataFrame,
        asset_ids: list[str],
    ) -> tuple[pd.Series, pd.Series]:
        """Stream residuals ``eps_t = r_t - X_t f_t`` and accumulate variance."""
        n = len(asset_ids)
        count = np.zeros(n)
        ssum = np.zeros(n)
        ssum_sq = np.zeros(n)

        factor_names = factor_returns.columns

        panels: Iterator[tuple[pd.Timestamp, pd.DataFrame]] = (
            self.barra_loader.iter_exposure_panels(stock_returns.index, asset_ids)
        )
        for date, panel in panels:
            if date not in factor_returns.index:
                continue
            f = factor_returns.loc[date].to_numpy(dtype=float)
            r = stock_returns.loc[date]
            # Panels are reindexed to asset_ids; assets without exposures (or
            # without a return that day) yield NaN residuals, excluded below.
            if panel.empty:
                continue
            x = panel[factor_names].to_numpy(dtype=float)
            eps = r.reindex(panel.index).to_numpy(dtype=float) - x @ f
            eps = eps.astype(float)
            valid = ~np.isnan(eps)
            count += valid
            clean = np.where(valid, eps, 0.0)
            ssum += clean
            ssum_sq += clean**2

        with np.errstate(invalid="ignore", divide="ignore"):
            variance = np.where(
                count > 1,
                (ssum_sq - ssum**2 / np.maximum(count, 1)) / np.maximum(count - 1, 1),
                np.nan,
            )
        variance = variance * self.trading_days_per_year
        variance = np.clip(variance, self.specific_variance_floor, None)

        var_series = pd.Series(variance, index=asset_ids)
        obs_series = pd.Series(count, index=asset_ids)
        # Assets with too few residual observations fall back to the
        # cross-sectional median of well-observed assets.
        enough = obs_series >= self.min_specific_obs
        if not enough.any():
            raise ValueError("no asset has enough specific-risk observations")
        median_var = float(var_series[enough].median())
        var_series = var_series.where(enough, median_var)
        return var_series, obs_series
