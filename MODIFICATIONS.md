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
