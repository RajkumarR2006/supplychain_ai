import json
import pickle
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import shap

from database.repository import InventoryRepository
from forecasting.evaluate import (
    chronological_split,
    compute_forecast_metrics,
    evaluate_seasonal_naive,
)
from forecasting.features import FEATURE_COLUMNS, build_time_series_features

MODEL_PATH = Path("models/lgbm_demand.pkl")
METRICS_PATH = Path("artifacts/forecast_metrics.json")


def train_and_evaluate_forecaster(
    repo: InventoryRepository,
    test_days: int = 28,
    random_state: int = 42,
) -> dict:
    """Train LightGBM on chronological split, benchmark against Seasonal Naive, and save artifacts."""
    sales_df = repo.get_sales_dataframe()
    if sales_df.empty:
        raise ValueError("Cannot train forecaster: no sales records found in database.")

    feature_df = build_time_series_features(sales_df)
    train_df, test_df = chronological_split(feature_df, test_days=test_days)

    if len(train_df) < 50 or test_df.empty:
        raise ValueError("Insufficient historical rows after lag warmup for chronological split.")

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["quantity_sold"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["quantity_sold"]

    model = lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=5000,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=random_state,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    # Evaluate both models on identical holdout window
    lgbm_preds = np.maximum(0.0, model.predict(X_test))
    lgbm_metrics = compute_forecast_metrics(y_test, lgbm_preds)
    baseline_metrics = evaluate_seasonal_naive(test_df)

    # Compute SHAP global feature importance on holdout set
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = sorted(
        [
            {"feature": feat, "mean_abs_shap": round(float(val), 4)}
            for feat, val in zip(FEATURE_COLUMNS, mean_abs_shap, strict=True)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    category_mapping = dict(enumerate(feature_df["category"].astype("category").cat.categories))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(
            {
                "model": model,
                "feature_columns": FEATURE_COLUMNS,
                "category_mapping": category_mapping,
                "trained_at": datetime.now(UTC).isoformat(),
            },
            f,
        )

    report = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_days": test_days,
        "seasonal_naive_metrics": baseline_metrics,
        "lightgbm_metrics": lgbm_metrics,
        "wape_improvement_pct": round(
            (
                (baseline_metrics["wape"] - lgbm_metrics["wape"])
                / max(baseline_metrics["wape"], 1e-6)
            )
            * 100,
            2,
        ),
        "top_shap_features": shap_importance[:8],
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
