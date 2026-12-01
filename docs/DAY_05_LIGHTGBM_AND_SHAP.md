# Engineering Log — Day 5: LightGBM Demand Forecasting, Multi-Step Inference & SHAP Explainability

## 1. Objective
Train a LightGBM regression model on leak-free retail time-series features, verify outperformance over the Seasonal Naive benchmark on a chronological holdout set, and build recursive multi-step forecasting with SHAP explanations.

## 2. Benchmark Results (28-Day Chronological Holdout: 3,708 Train / 336 Test Rows)
| Model | MAE | RMSE | WAPE | Forecast Bias |
| :--- | :---: | :---: | :---: | :---: |
| **Seasonal Naive (7-day lag)** | 1.7292 | 2.4023 | 0.7077 | +0.0305 |
| **LightGBM Regressor** | **1.1950** | **1.6844** | **0.4891** | **-0.0186** |

- **Relative WAPE Reduction:** **30.89%** improvement over the Seasonal Naive baseline.
- **Top Global SHAP Drivers:** `selling_price` (`0.5269`), `is_festival` (`0.5054`), `rolling_mean_28` (`0.4930`), `rolling_mean_14` (`0.4122`), and `day_of_week` (`0.3013`).

## 3. Key Architectural Decisions
- **Benchmark-Driven Training (`forecasting/train.py`):** Evaluated both models on an identical 28-day chronological cutoff and persisted metrics to `artifacts/forecast_metrics.json`.
- **Recursive Multi-Step Inference (`forecasting/predict.py`):** Rolled predictions forward day-by-day across the forecast horizon while injecting upcoming festival calendar flags and computing per-SKU SHAP feature attributions.

## 4. Verification & Quality Checks
- Verified `SKU-101` 14-day recursive forecast (`19.93` units vs. `8` units in stock) and local SHAP attributions.
- Formatted and linted with `ruff format .` and `ruff check . --fix`.