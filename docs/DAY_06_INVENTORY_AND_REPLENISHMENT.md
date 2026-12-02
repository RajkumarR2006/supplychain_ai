# Engineering Log — Day 6: Deterministic Inventory Risk & Budget-Aware Replenishment Engine

## 1. Objective
Convert probabilistic demand forecasts into actionable, budget-constrained procurement recommendations using transparent inventory control rules rather than opaque black-box solvers.

## 2. Key Architectural Decisions
- **Lead-Time Stockout Risk (`inventory/stock_risk.py`):** Evaluated each SKU's `current_stock` against `avg_daily_forecast * supplier.lead_time_days` to classify SKUs into `CRITICAL`, `LOW`, and `HEALTHY` tiers with explicit days-of-cover explanations.
- **Working-Capital Protection (`inventory/slow_movers.py`):** Flagged slow-moving stock using three operational signals: recency (`days_since_last_sale >= 45`), excess cover (`>= 90 days`), and low 30-day sell-through (`< 12%`). Flagged SKUs are automatically blocked from replenishment orders.
- **Operations-Research Replenishment Math (`inventory/replenishment.py`):**
  - $\text{Safety Stock} = z \times \sigma_{\text{daily}} \times \sqrt{\text{Lead Time}}$ (default $z = 1.65$ for ~95% cycle service level).
  - $\text{Reorder Point (ROP)} = (\text{Avg Daily Forecast} \times \text{Lead Time}) + \text{Safety Stock}$.
  - Enforced supplier Minimum Order Quantities (`MOQ`) and ranked candidates by urgency (`CRITICAL` first, then lowest days of cover).
  - Applied a transparent greedy budget allocator supporting `FUNDED`, `PARTIAL_BUDGET` (down to supplier MOQ), and `DEFERRED_BUDGET` states.

## 3. Verification & Quality Checks
- Verified stock risk classification, slow-mover filtering (`SKU-111`, `SKU-112`), and ₹1,00,000 budget allocation against PostgreSQL data.
- Formatted and linted codebase cleanly with `ruff format .` and `ruff check . --fix`.