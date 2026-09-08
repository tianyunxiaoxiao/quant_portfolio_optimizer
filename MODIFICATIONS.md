# QPO Modification Record

Updated: 2026-09-08  
Repository: `quant_portfolio_optimizer`  
Baseline commit: `37afb14 feat: Barra v2 structured risk model with industry/style neutrality and volatility budget`

## Current Status

The changes below document the optimizer correctness and test-coverage work applied
after the baseline commit. The multi-period backtest issues listed at the end are
known but not yet fixed.

## Implemented Changes

1. Preserve solver weights without post-solve normalization.
   - Non-unit budget targets such as `BudgetConstraint(target=0.8)` remain valid.
   - `OptimizationResult` rejects NaN and infinite weights.

2. Reject incomplete covariance and risk inputs.
   - Added shared covariance alignment and finite-value validation.
   - Applied it to minimum variance, mean-variance, minimum tracking error,
     tracking-error constraints, and risk-budget constraints.
   - Missing assets are no longer interpreted as zero risk.

3. Strengthen Barra risk and exposure validation.
   - Missing asset exposures, specific variances, NaN, and infinite values now
     produce explicit errors instead of being filled with zero.

4. Prevent constraints from silently disappearing.
   - Empty index-component overlap now raises an error.
   - Missing requested industries or style factors now raise errors.
   - Missing per-asset style exposure is rejected.

5. Activate `Optimizer(benchmark=...)`.
   - The optimizer supplies benchmark weights when the `DataBundle` has none.
   - Benchmark weights must be finite, non-negative, and sum to one over the
     optimization universe.

6. Validate mean-variance risk aversion.
   - Negative, NaN, and infinite values are rejected before CVXPY is called.

7. Improve infeasibility diagnostics.
   - A minimum-total-violation auxiliary problem reports violations by constraint
     name.
   - Solver and DCP errors are converted into structured solve failures.

8. Add basic `hard=False` behavior.
   - If the problem is infeasible, soft constraints are removed one at a time and
     the problem is solved again.
   - Removed constraints are recorded in `dropped_soft_constraints`.
   - This is not yet a penalty/slack-variable implementation of soft constraints.

9. Add test support and regression coverage.
   - Added `pytest` to development dependencies.
   - Added tests for constraints, covariance validation, optimizer behavior, and
     infeasibility diagnostics.

## Verification

```bash
PYTHONPATH=src pytest -q -p no:cacheprovider
```

Result: `22 passed`.

## Known Issues Not Yet Fixed

1. ~~Holdings that leave the new optimization universe are not sold by the backtest
   engine.~~ Fixed 2026-09-08 — see item 18 (universe exits are now fully sold at
   the T+1 price; suspension keeps them held for the next rebalance).
2. The T-day optimizer uses T+1 price availability to filter the universe, creating
   look-ahead bias.
3. The next optimization receives target weights rather than actual post-trade
   weights, so turnover calculations ignore lot rounding, unavailable trades, and
   cash scaling.
4. ~~Non-zero slippage is applied in the execution price and charged again as a cost;
   sell-side price direction is also incorrect.~~ Fixed 2026-09-08 — see item 18
   (directional slippage lives in the execution price only, never as a fee).
5. ~~A skipped rebalance can append a second daily record for the same date.~~
   Fixed 2026-09-08 — see item 18 (the day's existing NAV row is annotated).
6. The current maximum-active-Sharpe runner divides rank-based alpha scores by risk;
   its reported ratio is not a financial Sharpe ratio based on expected returns.
7. Backtest output lacks daily actual weights and complete run provenance.

## Files Outside This Git Change

The CSI 1000 daily-weight dataset, the standalone download/run scripts, and generated
backtest artifacts are not part of the tracked modifications described above.

## Additions 2026-09-02 (upstream factor adaptation + soft-constraint hardening)

Baseline for this section: `6c1ca73 fix: harden optimizer constraints and risk validation`.

10. Align the factor value import contract with the upstream qbt system
    (`factors/values.py::_coerce_wide_matrix`). The index is converted to
    dates, normalized to calendar days (upstream exports commonly carry
    `datetime64[us]` timestamps whose time component would break
    `get_scores(trade_date)` lookups) and sorted ascending — unsorted
    exports are now accepted instead of rejected. Column names are
    `str().strip()`-ed. Duplicate detection for both axes runs AFTER
    normalization/stripping so same-day timestamps or `"A "`/`"A"` still
    collide. Object-dtype columns must be fully numeric-convertible;
    non-numeric columns raise an explicit error naming the offenders
    instead of being silently coerced to NaN.
11. Retry soft constraints on any non-optimal solver status. Solvers do not
    always return a clean infeasibility certificate — OSQP reports
    `user_limit` on iteration exhaustion at large scale and cvxpy wraps
    solver crashes as `solver_error`. The retry loop now relaxes the next
    `hard=False` constraint for those statuses too (previously they aborted
    immediately, making soft constraints unusable with those solvers).
12. Drop soft constraints whose `build()` fails. A soft constraint that
    cannot build (empty index-component overlap, turnover without
    `previous_weights` on the first rebalance) is removed and recorded in
    `dropped_soft_constraints` instead of aborting `optimize()`. Hard
    constraints keep raising as before. Retriable attempts skip the
    minimum-violation diagnostics; only the final failing solve pays for
    them (`Problem.solve` gained a `diagnose` flag).

Verification: `PYTHONPATH=src pytest -q` → **37 passed** (22 previous + 5
soft-constraint cases in `tests/test_soft_constraints.py` + 10 factor import
cases in `tests/test_factor_values.py`). Real-data checks: the u5/u2 qbt
export packages load unchanged (content hashes preserved); a deliberately
dirty export (unsorted, timestamped index, padded column names, object
column, Inf) round-trips through parquet; a 58-day u2 backtest with Barra
industry/size neutrality + volatility budget runs end-to-end (+8.89% total
return, TE 10.22%, 30.1 s / 9.4 GB peak); an engine-level soft-turnover
backtest exercises the build-failure drop on the first rebalance and
enforces the limit (0.6000008 vs 0.6 cap) on later ones.

Solver note: OSQP at ~4700 assets does not converge within its default
4000-iteration limit even on feasible problems — pass
`solver_options={"max_iter": 200000}` or use the default CLARABEL.

## Additions 2026-09-08 (performance rework, MVO mean sources, qbt bridge, deep-verification fixes)

Baseline for this section: `9913cbc fix: harden soft-constraint retry and align
factor import with qbt contract`.

13. Performance: daily prices are held as a float32 wide panel with column
    pruning and O(1) per-day slicing (the long table was re-read per lookup).
    58-day full run: 22.4 s / 9.4 GB peak -> 6.5 s / 2.7 GB; results bit-identical
    to the pre-optimization baseline.
14. Performance: wildcard bounds are canonicalized once per rebalance instead of
    once per asset (~4.5 s -> <0.3 s at ~4800 assets).
15. Performance: Barra specific-risk residual estimation is vectorized per month
    partition with a persistent cross-rebalance cache (2.1 s per rebalance ->
    0.14 s warm). Reductions normalize their input to C layout first, so results
    are bit-reproducible regardless of the pandas block layout the cache
    happens to carry.
16. MVO mean sources: new `qpo.risk.expected_returns` module wired through
    `BacktestConfig(mean_source=...)` and the CLI — `historical` (mean of past
    daily stock returns x 252, window/min-obs configurable) and `factor_model`
    (`mu = X @ f_bar`, annualized mean of the vendor's daily Barra factor
    returns on the point-in-time exposure snapshot). `alpha` (factor scores)
    remains the default.
17. New `qpo.bridge.qbt_bridge`: converts `BacktestResult.weight_records` into
    the upstream qbt Backtester's direct-target-weights format (contract
    validation, near-1 row-sum renormalization for solver tolerance, parquet
    export, in-process qbt run, headline summary). No hardcoded machine paths:
    configure via `QPO_QBT_ROOT` / `QPO_WAREHOUSE` environment variables or
    explicit arguments; qbt is imported lazily so qpo keeps no dependency on it.
18. Backtest engine correctness fixes (found by a line-by-line re-audit against
    the design document; each with a remove-the-fix -> test fails regression):
    - a skipped rebalance annotates the day's existing NAV row with
      `skip_reason` instead of appending a duplicate date row (former known
      issue 5);
    - slippage is directional — buys at mid x (1 + bps), sells at
      mid x (1 - bps) — and lives only in the execution price; the cost model
      no longer charges it a second time as a fee (former known issue 4);
    - holdings that left the optimization universe are fully sold at the T+1
      execution price; names without a price (suspended) stay held for the next
      rebalance (former known issue 1 — in the inspected 1-year run one stale
      position had lingered for 9 months);
    - a rebalance scheduled on the calendar's final day is recorded with an
      explicit "no next trading day" skip reason instead of being dropped
      silently.
19. Rebalancer anchors are the calendar's true last (or first, `anchor="begin"`)
    trading day of each period: a trailing partial period whose true period end
    lies beyond the window produces no anchor instead of an off-schedule one.
    An empty schedule raises an explicit error instead of a silently empty run.
20. Deterministic baselines (identical inputs -> bit-identical NAV and weights,
    including across processes): 58-day 7.136428% / 11.3157% / Sharpe 2.8577;
    1-year 2023-04-03 -> 2024-04-09 -16.350634%, 12 rebalances, 818 trades,
    final NAV 83,649,366.49627349. CLI runs reproduce the library path
    bit-for-bit for both `max_alpha` and `mean_variance` objectives.
21. Tests 37 -> 80: engine record contract, rebalancer anchoring, qbt bridge,
    residual-cache layout independence, price panel, bounds routing, expected
    returns. `PYTHONPATH=src pytest -q` -> **80 passed**.

The component-verification scripts (comp_a..comp_f) and perf-profiling scripts
that produced these numbers are machine-local (absolute data-warehouse paths)
and are intentionally not tracked in this repository.
