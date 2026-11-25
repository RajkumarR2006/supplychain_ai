# Engineering Log — Day 4: Time-Series Feature Engineering & Seasonal Naive Baseline

## 1. Objective
Construct a leak-free feature engineering pipeline and establish an objective Seasonal Naive benchmark using chronological validation before training gradient-boosted forecasting models.

## 2. Key Architectural Decisions
- **Zero-Leakage Feature Construction (`forecasting/features.py`):** All rolling statistics (`rolling_mean_7`, `rolling_std_7`, `rolling_mean_14`, `rolling_mean_28`) apply `.shift(1)` inside `groupby("product_id")` so target demand from day $t$ never leaks into features for day $t$.
- **Retail-Specific Feature Set:** Combined autoregressive lags (`1, 7, 14, 28` days), calendar seasonality (`day_of_week`, `is_weekend`, `month`), Indian festival flags (`is_festival`), and relative price ratio (`selling_price / median_sku_price`).
- **Chronological Validation (`forecasting/evaluate.py`):** Enforced a strict date-based cutoff (`test_days=28`) rather than random K-fold splitting to mirror production forecasting and eliminate look-ahead bias.
- **Metric Selection:** Adopted `WAPE` (Weighted Absolute Percentage Error) and `Forecast Bias` alongside `MAE` and `RMSE` because standard `MAPE` breaks on intermittent zero-sale days common in high-ticket silk sarees.
- **Seasonal Naive Benchmark:** Implemented a 7-day seasonal lag baseline (`lag_7`) to serve as the minimum performance bar that LightGBM must beat on Day 5.

## 3. Verification & Quality Checks
- Verified feature generation across all 12 SKUs (4,044 post-warmup rows after `lag_28` window).
- Evaluated Seasonal Naive baseline on the 28-day chronological holdout split.
- Formatted and linted with `ruff check .` and `ruff format .`.