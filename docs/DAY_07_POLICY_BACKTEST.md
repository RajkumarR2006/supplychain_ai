# Engineering Log — Day 7: Counterfactual Inventory Policy Backtesting

## 1. Objective
Validate whether forecast-informed, safety-stock replenishment outperforms simpler inventory heuristics (`Reactive Stock-Only` and `Static Fixed ROP`) under identical supplier lead times, MOQs, and working-capital budget caps.

## 2. Simulation Assumptions & Methodology (`inventory/backtest.py`)
- **Evaluation Window:** 60-day counterfactual simulation following a 305-day historical warmup period.
- **Operational Constraints:** 3-day review cadence, ₹45,000 cycle procurement budget cap, exact supplier lead times (`5–14` days), supplier MOQs, and lost-sales assumption (unfulfilled demand does not backorder).
- **Policies Compared:**
  1. `reactive_stockout_only`: Reorders only when inventory position hits 0.
  2. `static_fixed_rop`: Uses a static 10-day average demand trigger without safety stock or demand trend adaptation.
  3. `forecast_informed`: Dynamically adjusts reorder points using recent demand velocity, safety stock ($z = 1.65$), supplier lead times, and urgency-ranked budget allocation.

## 3. Artifacts Generated
- `artifacts/policy_backtest.json` — Structured metrics comparing fill rate, stockout rate, lost sales units, and average inventory value across all three policies.
- `artifacts/policy_backtest.html` — Interactive Plotly visual benchmark ready for dashboard embedding or portfolio review.

## 4. Verification & Quality Checks
- Executed 60-day backtest against PostgreSQL dataset and confirmed superior fill rate and lower lost-sales units under `forecast_informed`.
- Formatted and linted codebase cleanly with `ruff format .` and `ruff check . --fix`.