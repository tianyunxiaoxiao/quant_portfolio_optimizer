"""Command-line interface for qpo."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer

from qpo.backtest.costs import CostConfig
from qpo.backtest.engine import BacktestConfig, BacktestEngine
from qpo.constraints.barra_exposure import BarraExposureConstraint
from qpo.constraints.bounds import BoundsConstraint
from qpo.constraints.industry import IndustryConstraint
from qpo.constraints.risk_budget import RiskBudgetConstraint
from qpo.constraints.style import StyleConstraint
from qpo.constraints.turnover import TurnoverConstraint
from qpo.core.optimizer import Optimizer
from qpo.data.calendar import TradingCalendar
from qpo.data.factor_values import load_factor_values
from qpo.data.loader import DataLoader
from qpo.data.prices import PriceLoader
from qpo.metrics.performance import format_metrics
from qpo.objectives.max_alpha import MaxAlphaObjective
from qpo.objectives.mean_variance import MeanVarianceObjective
from qpo.objectives.min_tracking_error import MinTrackingErrorObjective
from qpo.objectives.min_variance import MinVarianceObjective

app = typer.Typer(help="quant_portfolio_optimizer CLI")


def _parse_bounds(bounds_str: str | None) -> dict[str, tuple[float | None, float | None]]:
    if not bounds_str:
        return {}
    result: dict[str, tuple[float | None, float | None]] = {}
    for part in bounds_str.split(";"):
        part = part.strip()
        if not part:
            continue
        asset, range_str = part.split(":")
        asset = asset.strip()
        lo_str, hi_str = range_str.strip("()").split(",")
        lo = float(lo_str) if lo_str.strip() else None
        hi = float(hi_str) if hi_str.strip() else None
        result[asset] = (lo, hi)
    return result


@app.command()
def optimize(
    factor_values: Annotated[Path, typer.Option(..., help="Path to factor values parquet")],
    factor_direction: Annotated[int, typer.Option(..., help="+1 or -1")] = 1,
    prices: Annotated[Path, typer.Option(..., help="Path to daily prices directory or parquet")] = Path("warehouse/daily_prices"),
    calendar: Annotated[Path, typer.Option(..., help="Path to trading calendar parquet")] = Path("warehouse/trading_calendar.parquet"),
    start_date: Annotated[str, typer.Option(..., help="Start date YYYY-MM-DD")] = "2019-01-02",
    end_date: Annotated[str, typer.Option(..., help="End date YYYY-MM-DD")] = "2024-04-09",
    rebalance_frequency: Annotated[str, typer.Option(help="daily/weekly/monthly/quarterly")] = "monthly",
    objective: Annotated[str, typer.Option(help="max_alpha/min_variance/mean_variance/min_tracking_error")] = "max_alpha",
    alpha_transform: Annotated[str, typer.Option(help="none/rank/zscore/minmax")] = "rank",
    bounds: Annotated[Optional[str], typer.Option(help="Bounds e.g. '*:(0,0.05);000001.SZ:(0,0.1)'")] = None,
    industry_constraint: Annotated[Optional[str], typer.Option(help="SWS lower,upper e.g. '-0.01,0.01'")] = None,
    style_constraint: Annotated[Optional[str], typer.Option(help="Style lower,upper e.g. '-0.3,0.3'")] = None,
    turnover_limit: Annotated[Optional[float], typer.Option(help="Turnover limit per period")] = None,
    benchmark: Annotated[Optional[str], typer.Option(help="Benchmark index code, e.g. 000300.SH")] = None,
    benchmark_path: Annotated[Optional[Path], typer.Option(help="Path to index membership directory")] = None,
    initial_cash: Annotated[float, typer.Option(help="Initial cash")] = 100_000_000.0,
    commission_rate: Annotated[float, typer.Option(help="Commission rate")] = 0.0003,
    slippage_bps: Annotated[float, typer.Option(help="Slippage in basis points")] = 0.0,
    covariance_method: Annotated[str, typer.Option(help="Covariance method: sample/ledoit_wolf/diagonal/barra")] = "ledoit_wolf",
    covariance_lookback: Annotated[int, typer.Option(help="Covariance lookback days")] = 252,
    barra_dir: Annotated[Optional[Path], typer.Option(help="Path to Barra v2 directory (manifest.json + exposures/ + factor returns)")] = None,
    barra_exposure_lag: Annotated[int, typer.Option(help="Extra lag in trading days for Barra exposures (0 = T-close snapshot for T+1 execution)")] = 0,
    barra_window: Annotated[int, typer.Option(help="Barra factor-covariance lookback days")] = 240,
    barra_min_obs: Annotated[int, typer.Option(help="Minimum aligned observations for Barra risk estimation")] = 60,
    barra_industry_neutral: Annotated[bool, typer.Option("--barra-industry-neutral/--no-barra-industry-neutral", help="Constrain all Barra industry exposures to benchmark-relative zero")] = False,
    barra_neutral_styles: Annotated[Optional[str], typer.Option(help="Comma-separated Barra style factors to neutralize, e.g. 'size,beta'")] = None,
    barra_tolerance: Annotated[float, typer.Option(help="Absolute tolerance for Barra neutrality constraints (exposure units)")] = 0.0,
    max_volatility: Annotated[Optional[float], typer.Option(help="Annualized volatility cap (risk budget), e.g. 0.30")] = None,
    risk_aversion: Annotated[float, typer.Option(help="Mean-variance risk aversion lambda")] = 1.0,
    mean_source: Annotated[str, typer.Option(help="MVO mean: alpha/historical/factor_model")] = "alpha",
    mean_fallback: Annotated[str, typer.Option(help="Fallback for assets without expected-return observations: median/zero")] = "median",
    mean_window: Annotated[int, typer.Option(help="Expected-return lookback days (historical/factor_model)")] = 240,
    mean_min_obs: Annotated[int, typer.Option(help="Minimum observations per asset for historical expected returns")] = 60,
    output: Annotated[Optional[Path], typer.Option(help="Output directory")] = None,
) -> None:
    """Run a factor-driven portfolio optimization backtest."""
    import pandas as pd

    fv = load_factor_values(factor_values, direction=factor_direction)
    cal = TradingCalendar.from_parquet(calendar)
    price_loader = PriceLoader.from_parquet(prices, calendar=cal)

    barra = None
    if barra_dir is not None:
        from qpo.data.barra import BarraLoader

        barra = BarraLoader.from_directory(barra_dir)

    from qpo.risk.expected_returns import MEAN_SOURCES

    if mean_source not in MEAN_SOURCES:
        raise typer.BadParameter(f"--mean-source must be one of {MEAN_SOURCES}")
    if mean_source != "alpha":
        if objective != "mean_variance":
            raise typer.BadParameter(
                f'--mean-source "{mean_source}" only applies to --objective mean_variance'
            )
        if mean_source == "factor_model" and barra is None:
            raise typer.BadParameter('--mean-source "factor_model" requires --barra-dir')

    uses_barra_constraints = barra_industry_neutral or barra_neutral_styles
    if covariance_method == "barra" and barra is None:
        raise typer.BadParameter('covariance-method "barra" requires --barra-dir')
    if uses_barra_constraints and barra is None:
        raise typer.BadParameter("--barra-dir is required for Barra neutrality constraints")
    if uses_barra_constraints and benchmark is None:
        raise typer.BadParameter("Barra neutrality is benchmark-relative: --benchmark is required")
    if max_volatility is not None and barra is None and covariance_method != "barra":
        # Allowed: the risk budget then falls back to the dense covariance path.
        typer.echo("Note: --max-volatility without --barra-dir uses the dense covariance estimate")

    data_loader = DataLoader(
        factor_values=fv,
        prices=price_loader,
        calendar=cal,
        benchmark=benchmark,
        benchmark_path=benchmark_path,
        barra=barra,
        barra_exposure_lag=barra_exposure_lag,
    )

    # Objective.
    if objective == "max_alpha":
        obj = MaxAlphaObjective(transform=alpha_transform)
    elif objective == "min_variance":
        obj = MinVarianceObjective()
    elif objective == "mean_variance":
        obj = MeanVarianceObjective(
            risk_aversion=risk_aversion,
            mean_source=mean_source,
            mean_fallback=mean_fallback,
        )
    elif objective == "min_tracking_error":
        obj = MinTrackingErrorObjective()
    else:
        raise typer.BadParameter(f"Unknown objective: {objective}")

    # Constraints.
    constraints: list = []
    if bounds:
        constraints.append(BoundsConstraint(bounds=_parse_bounds(bounds)))
    if industry_constraint:
        lo, hi = map(float, industry_constraint.split(","))
        constraints.append(IndustryConstraint(lower_limit=lo, upper_limit=hi, relative=bool(benchmark)))
    if style_constraint:
        lo, hi = map(float, style_constraint.split(","))
        constraints.append(StyleConstraint(lower_limit=lo, upper_limit=hi, relative=bool(benchmark)))
    if turnover_limit is not None:
        constraints.append(TurnoverConstraint(upper_limit=turnover_limit))
    if barra_industry_neutral:
        constraints.append(
            BarraExposureConstraint.industry_neutral(tolerance=barra_tolerance)
        )
    if barra_neutral_styles:
        styles = [s.strip() for s in barra_neutral_styles.split(",") if s.strip()]
        if not styles:
            raise typer.BadParameter("--barra-neutral-styles got no factor names")
        constraints.append(
            BarraExposureConstraint.neutral_styles(styles, tolerance=barra_tolerance)
        )
    if max_volatility is not None:
        if max_volatility <= 0:
            raise typer.BadParameter("--max-volatility must be positive")
        constraints.append(RiskBudgetConstraint(max_volatility=max_volatility))

    optimizer = Optimizer(objective=obj, constraints=constraints)

    cost_config = CostConfig(commission_rate=commission_rate, slippage_bps=slippage_bps)
    config = BacktestConfig(
        start_date=pd.Timestamp(start_date),
        end_date=pd.Timestamp(end_date),
        rebalance_frequency=rebalance_frequency,
        initial_cash=initial_cash,
        cost_config=cost_config,
        covariance_method=covariance_method,
        covariance_lookback=covariance_lookback,
        barra_window=barra_window,
        barra_min_obs=barra_min_obs,
        mean_source=mean_source,
        mean_window=mean_window,
        mean_min_obs=mean_min_obs,
    )

    engine = BacktestEngine(data_loader, optimizer, config)
    result = engine.run()

    metrics = result.metrics(data_loader)
    typer.echo("\nPerformance Metrics:")
    for k, v in format_metrics(metrics).items():
        typer.echo(f"  {k}: {v}")

    if output:
        result.save(output)
        typer.echo(f"\nResults saved to {output}")


@app.command()
def version() -> None:
    """Show version."""
    from qpo import __version__
    typer.echo(f"qpo {__version__}")


if __name__ == "__main__":
    app()
