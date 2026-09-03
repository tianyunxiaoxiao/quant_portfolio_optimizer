# QPO Modification Record

Updated: 2026-09-02  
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

1. Holdings that leave the new optimization universe are not sold by the backtest
   engine. In the inspected run, 96 stale positions represented about 13.45% of NAV.
2. The T-day optimizer uses T+1 price availability to filter the universe, creating
   look-ahead bias.
3. The next optimization receives target weights rather than actual post-trade
   weights, so turnover calculations ignore lot rounding, unavailable trades, and
   cash scaling.
4. Non-zero slippage is applied in the execution price and charged again as a cost;
   sell-side price direction is also incorrect.
5. A skipped rebalance can append a second daily record for the same date.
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
