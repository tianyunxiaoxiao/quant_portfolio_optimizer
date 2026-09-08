# quant_portfolio_optimizer (qpo)

A factor-driven portfolio optimizer with configurable constraints, inspired by [RiceQuant RQOptimizer](https://www.ricequant.com/doc/rqoptimize/doc/index-rqoptimize).

## Core Idea

Given pre-computed factor scores and market data (prices, calendar, optional industry / style / benchmark), solve for portfolio weights that **maximize exposure to the factor** while satisfying user-defined constraints:

$$
\max_{w} \; w^{\top} \alpha
\quad \text{s.t.} \quad
\mathbf{1}^{\top} w = 1, \; w \ge 0, \; \text{user constraints}
$$

Problems are modeled uniformly in [CVXPY](https://www.cvxpy.org/) (LP / QP / SOCP), so linear objectives/constraints compose freely with quadratic ones such as tracking-error limits and mean-variance.

## Features

- **Objectives**: `MaxAlpha` (default), `MinVariance`, `MeanVariance`, `MinTrackingError`
- **Constraints**:
  - Budget (`sum(w) = 1`, always on) and long-only (`w >= 0`)
  - Per-asset bounds with `*` wildcard
  - Industry / style exposure limits, absolute or relative to benchmark
  - Turnover limit (linearized with auxiliary variables)
  - Annualized tracking-error limit (SOC constraint)
  - Index / custom stock pool weight limits
  - Barra v2 constraints: industry neutrality, style neutrality (e.g. size), annualized volatility cap (risk budget)
- **Risk models**: sample, Ledoit-Wolf shrinkage (default), diagonal covariance, Barra v2 structured factor model (`V = X F X' + D`, never materializes the dense n×n matrix)
- **Expected returns (MVO mean side)**: `alpha` (factor scores, default), `historical` (mean past daily stock returns × 252), `factor_model` (`mu = X · f̄` from the vendor's daily Barra factor returns) — selected via `mean_source`
- **Backtest engine**: T+1 execution at `adj_vwap`, A-share 100-share lot rounding, sells-first execution, cash-constrained buy scaling, daily NAV recording, full liquidation of holdings that exit the universe, skipped rebalances annotated with a reason on the day's record
- **Cost model**: commission with minimum, official time-varying stamp duty (0.1% → 0.05% on 2023-08-28) and transfer fee (0.002% → 0.001% on 2022-04-29), directional slippage in bps (buys marked up, sells marked down — charged once, inside the execution price)
- **Metrics**: annual return / volatility, Sharpe, max drawdown, information ratio, tracking error, Calmar, Sortino, win rate, turnover, cost erosion
- **qbt bridge**: convert `weight_records` to the upstream qbt Backtester's direct-target-weights format and re-run the same schedule under qbt's own cost model and metrics (qbt imported lazily — no hard dependency)
- **Determinism**: identical inputs produce bit-identical NAV and weights, in-process and across processes (CLI ≡ library)
- **CLI**: `qpo optimize` with parquet outputs (daily records, trade records, weight records)

## Installation

```bash
pip install -e .
# or with the optional FastAPI web layer
pip install -e ".[web]"
```

Requires Python >= 3.10.

## Data Format

| Input | Format | Notes |
|---|---|---|
| Factor values | Parquet wide table | Rows = trade dates (`DatetimeIndex`), columns = `asset_id`, values = factor scores, `NaN` preserved. Direction (`+1`/`-1`) applied on load. |
| Daily prices | Parquet long table | Columns `asset_id, date, adj_open, adj_high, adj_low, adj_close, adj_prev_close, adj_vwap, ...`. One file per year or a single directory. |
| Trading calendar | Parquet | Column `date` with all trading days. |
| Benchmark | Parquet long table | Columns `snapshot_date, asset_id, weight` per index code; weights normalized to 1 internally. |
| Industry (optional) | Parquet long table | Columns `date, asset_id, industry_name`; point-in-time forward fill. |
| Style (optional) | Parquet long table | Columns `date, asset_id, factor_name, value`. |
| Barra v2 (optional) | Directory | `manifest.json` + `exposures/year=YYYY/month=MM/*.parquet` (columns `date, order_book_id,` 48 factor columns; RQData `XSHE/XSHG/XBEI` codes mapped to Wind `.SZ/.SH/.BJ` automatically) + factor returns parquet (`date` + factor columns). |

## Quick Start

```bash
qpo optimize \
  --factor-values data/factor_values/u5_factor.parquet \
  --factor-direction +1 \
  --prices /path/to/daily_prices/ \
  --calendar /path/to/trading_calendar.parquet \
  --start-date 2024-01-01 \
  --end-date 2024-04-09 \
  --rebalance-frequency monthly \
  --objective max_alpha \
  --alpha-transform rank \
  --bounds "*:(0,0.05)" \
  --turnover-limit 0.3 \
  --benchmark 000300.SH \
  --benchmark-path /path/to/index_membership/ \
  --initial-cash 100000000 \
  --output artifacts/run_001/
```

Key options:

- `--objective`: `max_alpha` | `min_variance` | `mean_variance` | `min_tracking_error`
- `--alpha-transform`: `none` | `rank` | `zscore` | `minmax` (recommended: `rank`)
- `--bounds`: semicolon-separated `asset:(lo,hi)` entries, `*` supported
- `--turnover-limit`, `--industry-constraint lo,hi`, `--style-constraint lo,hi`
- `--covariance-method`: `ledoit_wolf` (default) | `sample` | `diagonal` | `barra`
- `--covariance-lookback`: lookback window in trading days (default 252)
- `--barra-dir`: path to a Barra v2 directory; enables all Barra options below
- `--barra-industry-neutral`, `--barra-neutral-styles "size,beta"`, `--barra-tolerance`: benchmark-relative neutrality constraints
- `--max-volatility`: annualized portfolio volatility cap (uses the Barra factor-form variance when available)
- `--barra-window` / `--barra-min-obs` / `--barra-exposure-lag`: risk-estimation window (240), minimum aligned observations (60), extra PIT lag (0)

## Library Usage

```python
import pandas as pd
from qpo.constraints.bounds import BoundsConstraint
from qpo.core.optimizer import Optimizer
from qpo.data.calendar import TradingCalendar
from qpo.data.factor_values import load_factor_values
from qpo.data.loader import DataLoader
from qpo.data.prices import PriceLoader
from qpo.objectives.max_alpha import MaxAlphaObjective

fv = load_factor_values("data/factor_values/u5_factor.parquet", direction=+1)
cal = TradingCalendar.from_parquet("warehouse/trading_calendar.parquet")
prices = PriceLoader.from_parquet("warehouse/daily_prices", calendar=cal)
loader = DataLoader(
    factor_values=fv,
    prices=prices,
    calendar=cal,
    benchmark="000300.SH",
    benchmark_path="warehouse/index_membership",
)

bundle = loader.load(pd.Timestamp("2024-01-31"))
optimizer = Optimizer(
    objective=MaxAlphaObjective(transform="rank"),
    constraints=[BoundsConstraint(bounds={"*": (0.0, 0.05)})],
)
result = optimizer.optimize(bundle)
print(result)          # date, status, active assets, objective value
print(result.weights)  # pd.Series indexed by asset_id, sums to 1
```

With Barra constraints (industry neutral, size neutral, 30% volatility cap):

```python
from qpo.constraints.barra_exposure import BarraExposureConstraint
from qpo.constraints.risk_budget import RiskBudgetConstraint
from qpo.data.barra import BarraLoader

barra = BarraLoader.from_directory("path/to/rqdata_barra_v2")
loader = DataLoader(..., barra=barra)  # adds exposures + benchmark exposures + risk to each bundle

optimizer = Optimizer(
    objective=MaxAlphaObjective(transform="rank"),
    constraints=[
        BoundsConstraint(bounds={"*": (0.0, 0.05)}),
        BarraExposureConstraint.industry_neutral(),
        BarraExposureConstraint.neutral_styles(["size"]),
        RiskBudgetConstraint(max_volatility=0.30),
    ],
)
```

## Project Structure

```
src/qpo/
├── core/          # Optimizer entry point, CVXPY problem builder, results, benchmark
├── objectives/    # MaxAlpha / MinVariance / MeanVariance / MinTrackingError
├── constraints/   # Budget, bounds, industry, style, turnover, tracking error, index component, Barra exposure / risk budget
├── data/          # Factor values, prices, calendar, benchmark, Barra v2 loading
├── risk/          # Covariance estimators (sample / Ledoit-Wolf / diagonal), Barra structured risk model, expected returns
├── backtest/      # Engine, portfolio account, cost model, rebalance scheduler (true period anchors)
├── bridge/        # qbt Backtester bridge (direct target weights)
├── metrics/       # Performance metrics
└── cli/           # `qpo` command-line interface
```

## Notes

- Rebalance signals are computed on the close of day *t* and executed at day *t+1* `adj_vwap` (T+1 convention).
- Covariance-based objectives on universes larger than ~1000 assets are slow with `ledoit_wolf` / `sample`; prefer `diagonal` or the Barra factor form (`--covariance-method barra --barra-dir ...`), which scales to 5000+ assets.
- Barra exposures are point-in-time: the day-*t* close snapshot is used for a *t+1* execution, so the default `--barra-exposure-lag 0` is already look-ahead safe.
- Untradable assets on the execution date are skipped and held as cash until the next rebalance.
- The qbt bridge carries no hardcoded paths: set `QPO_QBT_ROOT` (qbt checkout) and `QPO_WAREHOUSE` (market data warehouse) or pass `qbt_root=` / `warehouse_dir=` explicitly to `run_qbt_backtest`.

## License

MIT — see [LICENSE](LICENSE).
