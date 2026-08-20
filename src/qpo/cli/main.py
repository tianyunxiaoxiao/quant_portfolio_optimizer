"""Command-line interface for qpo."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer

from qpo.backtest.costs import CostConfig
from qpo.backtest.engine import BacktestConfig, BacktestEngine
from qpo.constraints.bounds import BoundsConstraint
from qpo.constraints.industry import IndustryConstraint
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
    covariance_method: Annotated[str, typer.Option(help="Covariance method: sample/ledoit_wolf/diagonal")] = "ledoit_wolf",
    covariance_lookback: Annotated[int, typer.Option(help="Covariance lookback days")] = 252,
    output: Annotated[Optional[Path], typer.Option(help="Output directory")] = None,
) -> None:
    """Run a factor-driven portfolio optimization backtest."""
    import pandas as pd

    fv = load_factor_values(factor_values, direction=factor_direction)
    cal = TradingCalendar.from_parquet(calendar)
    price_loader = PriceLoader.from_parquet(prices, calendar=cal)

    data_loader = DataLoader(
        factor_values=fv,
        prices=price_loader,
        calendar=cal,
        benchmark=benchmark,
        benchmark_path=benchmark_path,
    )

    # Objective.
    if objective == "max_alpha":
        obj = MaxAlphaObjective(transform=alpha_transform)
    elif objective == "min_variance":
        obj = MinVarianceObjective()
    elif objective == "mean_variance":
        obj = MeanVarianceObjective()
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
