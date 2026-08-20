"""Performance metrics calculation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PerformanceMetrics:
    """Key strategy performance metrics."""

    annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    total_return: float
    benchmark_annual_return: float
    excess_annual_return: float
    information_ratio: float
    tracking_error: float
    calmar_ratio: float
    sortino_ratio: float
    win_rate: float
    avg_turnover: float | None
    total_cost: float
    cost_erosion: float
    avg_holding_count: float


def compute_metrics(
    daily_records: pd.DataFrame,
    trade_records: pd.DataFrame,
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.0,
) -> PerformanceMetrics:
    """Compute performance metrics from daily NAV records."""
    df = daily_records.copy()
    df = df.sort_values("date").reset_index(drop=True)
    df["strategy_return"] = df["nav"].pct_change()
    df["cum_nav"] = df["nav"] / df["nav"].iloc[0]
    df["cummax"] = df["cum_nav"].cummax()
    df["drawdown"] = (df["cum_nav"] - df["cummax"]) / df["cummax"]

    strategy_returns = df["strategy_return"].dropna()
    total_return = df["cum_nav"].iloc[-1] - 1.0

    n_days = len(strategy_returns)
    if n_days == 0:
        raise ValueError("No daily returns available for metric calculation")

    annual_return = (1 + total_return) ** (252 / n_days) - 1
    annual_vol = strategy_returns.std() * np.sqrt(252)
    sharpe = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else np.nan

    max_dd = df["drawdown"].min()
    calmar = annual_return / abs(max_dd) if max_dd < 0 else np.nan

    downside_returns = strategy_returns[strategy_returns < 0]
    downside_vol = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0.0
    sortino = (annual_return - risk_free_rate) / downside_vol if downside_vol > 0 else np.nan

    win_rate = (strategy_returns > 0).mean()

    # Benchmark metrics.
    bm_returns = benchmark_returns.reindex(df["date"]).fillna(0.0)
    bm_returns.index = df.index  # align with strategy_returns index
    bm_total = (1 + bm_returns).prod() - 1.0
    bm_annual = (1 + bm_total) ** (252 / n_days) - 1.0
    excess_annual = annual_return - bm_annual

    active_returns = strategy_returns - bm_returns
    active_returns = active_returns.dropna()
    tracking_error_annual = active_returns.std() * np.sqrt(252)
    information_ratio = excess_annual / tracking_error_annual if tracking_error_annual > 0 else np.nan

    # Cost metrics.
    total_cost = 0.0
    if not trade_records.empty and "total_cost" in trade_records.columns:
        total_cost = trade_records["total_cost"].sum()
    cost_erosion = total_cost / df["nav"].iloc[0]

    # Turnover.
    avg_turnover = None
    if not trade_records.empty and "amount" in trade_records.columns:
        # Approximate turnover as total traded amount / average NAV per rebalance period.
        avg_nav = df["nav"].mean()
        total_amount = trade_records["amount"].sum()
        avg_turnover = total_amount / avg_nav / trade_records["rebalance_date"].nunique()

    # Average holding count.
    avg_holding_count = df["holding_count"].mean() if "holding_count" in df.columns else np.nan

    return PerformanceMetrics(
        annual_return=annual_return,
        annual_volatility=annual_vol,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        total_return=total_return,
        benchmark_annual_return=bm_annual,
        excess_annual_return=excess_annual,
        information_ratio=information_ratio,
        tracking_error=tracking_error_annual,
        calmar_ratio=calmar,
        sortino_ratio=sortino,
        win_rate=win_rate,
        avg_turnover=avg_turnover,
        total_cost=total_cost,
        cost_erosion=cost_erosion,
        avg_holding_count=avg_holding_count,
    )


def format_metrics(metrics: PerformanceMetrics) -> dict[str, str]:
    """Return human-readable metric strings."""
    return {
        "Total Return": f"{metrics.total_return:.2%}",
        "Annual Return": f"{metrics.annual_return:.2%}",
        "Annual Volatility": f"{metrics.annual_volatility:.2%}",
        "Sharpe Ratio": f"{metrics.sharpe_ratio:.3f}",
        "Max Drawdown": f"{metrics.max_drawdown:.2%}",
        "Benchmark Annual Return": f"{metrics.benchmark_annual_return:.2%}",
        "Excess Annual Return": f"{metrics.excess_annual_return:.2%}",
        "Information Ratio": f"{metrics.information_ratio:.3f}",
        "Tracking Error": f"{metrics.tracking_error:.2%}",
        "Calmar Ratio": f"{metrics.calmar_ratio:.3f}",
        "Sortino Ratio": f"{metrics.sortino_ratio:.3f}",
        "Win Rate": f"{metrics.win_rate:.2%}",
        "Avg Turnover": f"{metrics.avg_turnover:.2%}" if metrics.avg_turnover is not None else "N/A",
        "Total Cost": f"{metrics.total_cost:,.2f}",
        "Cost Erosion": f"{metrics.cost_erosion:.2%}",
    }
