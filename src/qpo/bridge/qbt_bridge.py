"""Optimizer → qbt Backtester bridge (direct target weights).

Pipeline contract (verified against qbt ``main-ok20260901``):

1. **qpo output**: ``BacktestResult.weight_records`` — one row per rebalance
   with ``rebalance_date`` (signal date, T close), ``trade_date`` (T+1) and
   one column per asset (Wind-style id) carrying the long-only target weight.
2. **Bridge frame**: wide ``signal_date x asset`` float frame — NaN→0,
   non-negative, row sums <= 1 (residual is cash).  This is exactly the
   format qbt's ``load_target_weights`` accepts.
3. **qbt consumption**: ``BacktesterConfig(direct_target_weights=frame)`` —
   qbt bypasses selection/weighting, ffills the schedule between signals and
   applies its own clock (``order_lag_days=1`` → T+1 VWAP execution), cost
   model, constraint monitoring and metrics (return / volatility / drawdown /
   alpha-beta / style exposure).

Signal-date semantics match on both sides: qpo optimizes on T-close data and
executes T+1; qbt treats the frame index as the signal date and executes with
its own T+1 lag — so ``rebalance_date`` (not ``trade_date``) is the index.

The qbt package is imported lazily via ``sys.path`` injection so qpo keeps no
hard dependency on it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

#: qbt checkout to import the backtester from — set ``QPO_QBT_ROOT`` (or pass
#: ``qbt_root=``).  A published library must not hardcode a machine path, so
#: the default is None and ``run_qbt_backtest`` raises with instructions.
DEFAULT_QBT_ROOT = Path(p) if (p := os.environ.get("QPO_QBT_ROOT")) else None
#: Real market data warehouse (the qbt checkout's own warehouse/ holds stubs)
#: — set ``QPO_WAREHOUSE`` or pass ``warehouse_dir=``.
DEFAULT_WAREHOUSE = Path(p) if (p := os.environ.get("QPO_WAREHOUSE")) else None

_META_COLUMNS = ("rebalance_date", "trade_date")


def weight_records_to_target_frame(weight_records: pd.DataFrame) -> pd.DataFrame:
    """Convert qpo ``weight_records`` to a qbt signal-date x asset frame.

    Validates the qbt direct-target contract before handing anything over:
    non-negative finite values, row sums <= 1 (+1e-8), unique sorted signal
    dates.  NaN becomes 0 (qbt: ``nan_is_zero_target``); near-zero weights are
    snapped to exactly 0 like ``load_target_weights`` does.
    """
    if weight_records is None or weight_records.empty:
        raise ValueError("weight_records is empty — nothing to bridge")
    if "rebalance_date" not in weight_records.columns:
        raise ValueError("weight_records must contain a 'rebalance_date' column")

    frame = weight_records.drop(
        columns=[c for c in _META_COLUMNS if c in weight_records.columns]
    ).copy()
    frame.index = pd.DatetimeIndex(
        pd.to_datetime(weight_records["rebalance_date"])
    ).normalize()
    # DatetimeIndex infers a frequency when the signal dates happen to be
    # regular (monthly rebalances land on month-end trading days -> BM).
    # The freq is an accident of the schedule, not part of the contract, and
    # a parquet round-trip drops it anyway — so in-memory frames must not
    # carry it either (#32: freq would leak into downstream asfreq/shift
    # semantics and made the two hand-off paths inconsistent).
    frame.index.freq = None
    frame.index.name = "date"
    if frame.index.has_duplicates:
        dup = frame.index[frame.index.duplicated()].unique()[:3]
        raise ValueError(f"weight_records has duplicate rebalance dates: {[str(d) for d in dup]}")
    frame = frame.sort_index()

    values = np.asarray(frame, dtype=np.float64)
    if not np.isfinite(np.nan_to_num(values, nan=0.0)).all():
        raise ValueError("target weights contain Inf values")
    frame = frame.fillna(0.0)
    if (frame.to_numpy() < 0.0).any():
        row, col = np.argwhere(frame.to_numpy() < 0.0)[0]
        raise ValueError(
            f"target weights must be non-negative: "
            f"{frame.index[row].date()} {frame.columns[col]}"
        )
    row_sums = frame.sum(axis=1)
    # CVXPY budget equality carries ~1e-8 solver tolerance (sums like
    # 1.0000000100000002 fail qbt's strict > 1+1e-8 guard on representation
    # alone).  Rows within 1e-6 of fully invested are renormalized to exactly
    # 1 — a <=1e-8 relative weight change, far below any economic threshold.
    tolerance = 1e-6
    overflow = row_sums > 1.0 + tolerance
    if overflow.any():
        day = row_sums.index[overflow][0]
        raise ValueError(f"{day.date()} target weights sum to {row_sums.loc[day]:.8f} > 1")
    scale = row_sums.where(row_sums > 1.0, 1.0)
    frame = frame.div(scale, axis=0)
    return frame.mask(frame.abs() < 1e-15, 0.0)


def export_target_weights(
    weight_records: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Write the bridged target-weight frame to parquet (qbt import format)."""
    frame = weight_records_to_target_frame(
        weight_records if isinstance(weight_records, pd.DataFrame) else weight_records
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return path


def _import_qbt(qbt_root: Path):
    src = str(Path(qbt_root) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import qbt  # noqa: PLC0415
    from qbt.factors.values import load_target_weights  # noqa: PLC0415

    return qbt, load_target_weights


def run_qbt_backtest(
    target_weights: pd.DataFrame,
    *,
    qbt_root: str | Path = DEFAULT_QBT_ROOT,
    warehouse_dir: str | Path = DEFAULT_WAREHOUSE,
    index_source_dir: str | Path | None = None,
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
    index_id: str | None = None,
    initial_capital: float = 100_000_000.0,
    commission_rate: float = 0.0003,
    min_commission: float = 5.0,
    slippage_bps: float = 0.0,
    fill_price_field: str = "adj_vwap",
    rebalance_frequency: str = "monthly",
    portfolio_id: str = "qpo_optimizer",
    run_id: str | None = None,
    timing_sink: dict[str, float] | None = None,
) -> Any:
    """Run the qbt backtester on optimizer-produced target weights.

    ``target_weights`` is either qpo ``weight_records`` (has a
    ``rebalance_date`` column) or an already-bridged signal-date x asset
    frame.  Config mirrors the qbt web runner's direct-target mode:
    ``selection_fraction=1.0``, ``weighting_method="equal_weight"`` and
    ``max_single_weight=1.0`` (all inert — weights bypass selection and
    weighting), qbt's official time-varying stamp-duty/transfer-fee schedules
    are kept, and ``index_id=None`` resolves to qbt's ALL_A_EQ research
    universe.

    Returns the qbt ``LongOnlyFactorBacktestResult``.
    """
    if qbt_root is None:
        raise ValueError(
            "qbt_root not configured — pass qbt_root=<qbt checkout> or set "
            "the QPO_QBT_ROOT environment variable"
        )
    if warehouse_dir is None:
        raise ValueError(
            "warehouse_dir not configured — pass warehouse_dir=<market data "
            "warehouse> or set the QPO_WAREHOUSE environment variable"
        )
    qbt_root = Path(qbt_root)
    if index_source_dir is None:
        index_source_dir = qbt_root / "data" / "index_membership_source"

    if isinstance(target_weights, pd.DataFrame) and "rebalance_date" in target_weights.columns:
        frame = weight_records_to_target_frame(target_weights)
    else:
        frame = target_weights  # trust pre-validated frames (load_target_weights re-checks)

    qbt, load_target_weights = _import_qbt(qbt_root)

    start = pd.Timestamp(start_date) if start_date is not None else frame.index.min()
    end = pd.Timestamp(end_date) if end_date is not None else frame.index.max()

    factor = load_target_weights(
        frame,
        portfolio_id=portfolio_id,
        description="qpo optimizer target weights (direct mode)",
        data_version="qpo-bridge",
        code_version="qpo",
        metadata={
            "source": "qpo.bridge.qbt_bridge",
            "n_signal_dates": int(frame.shape[0]),
            "n_assets": int(frame.shape[1]),
        },
    )

    portal = qbt.PortfolioDataPortal(
        qbt.PortalConfig(
            warehouse_dir=Path(warehouse_dir),
            index_source_dir=Path(index_source_dir),
            style_warmup_days=300,
        )
    )
    config = qbt.LongOnlyFactorBacktestConfig(
        start_date=start.date(),
        end_date=end.date(),
        rebalance_frequency=rebalance_frequency,
        initial_capital=initial_capital,
        selection_fraction=1.0,
        weighting_method="equal_weight",
        constraints=qbt.ConstraintConfig(
            max_single_weight=1.0,
            force_sell_index_exits=True,
        ),
        costs=qbt.CostConfig(
            commission_rate=commission_rate,
            min_commission=min_commission,
            slippage_bps=slippage_bps,
        ),
        execution=qbt.ExecutionConfig(fill_price_field=fill_price_field),
    )
    request = qbt.LongOnlyFactorBacktestRequest(
        factor=factor, index_id=index_id, config=config
    )
    backtester = qbt.LongOnlyFactorBacktester(
        portal,
        backtester_config=qbt.BacktesterConfig(
            repo_root=qbt_root,
            run_id=run_id,
            direct_target_weights=factor.values,
            timing_sink=timing_sink,
        ),
    )
    return backtester.run(request)


def summarize_qbt_result(result: Any) -> dict[str, Any]:
    """Extract the headline full-sample performance numbers from a qbt result."""
    stats = result.performance.full_sample
    return {
        "total_return": stats.total_return,
        "annual_return": stats.annual_return,
        "annual_volatility": stats.annual_volatility,
        "sharpe": stats.sharpe,
        "max_drawdown": stats.max_drawdown,
        "calmar": stats.calmar,
        "benchmark_total_return": stats.benchmark_total_return,
        "excess_annual_return_geometric": stats.excess_annual_return_geometric,
        "information_ratio": stats.information_ratio,
        "tracking_error": stats.tracking_error,
        "n_days": stats.n_days,
        "n_fills": len(result.fills),
    }
