import pickle
from datetime import timedelta

import numpy as np
import pandas as pd
import shap

from config import settings
from data.simulator import DEFAULT_FESTIVALS, _get_festival_info
from database.repository import InventoryRepository
from forecasting.features import FEATURE_COLUMNS, build_time_series_features
from forecasting.train import MODEL_PATH, train_and_evaluate_forecaster


def _load_model_bundle(repo: InventoryRepository) -> dict:
    if not MODEL_PATH.exists():
        train_and_evaluate_forecaster(repo)
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def generate_demand_forecasts(
    repo: InventoryRepository,
    horizon_days: int | None = None,
    product_id: str | None = None,
) -> list[dict]:
    """Generate recursive multi-step demand forecasts + SHAP drivers per SKU."""
    horizon = horizon_days or settings.forecast_horizon_days
    bundle = _load_model_bundle(repo)
    model = bundle["model"]
    explainer = shap.TreeExplainer(model)

    products = repo.get_all_products()
    if product_id:
        products = [p for p in products if p.product_id == product_id]
    if not products:
        return []

    sales_df = repo.get_sales_dataframe()
    if sales_df.empty:
        return []

    sales_df["sale_date"] = pd.to_datetime(sales_df["sale_date"])
    last_history_date = sales_df["sale_date"].max()

    results: list[dict] = []

    for prod in products:
        prod_hist = (
            sales_df[sales_df["product_id"] == prod.product_id]
            .sort_values("sale_date")
            .tail(45)
            .copy()
        )
        if prod_hist.empty:
            continue

        daily_predictions: list[dict] = []
        shap_accumulator = np.zeros(len(FEATURE_COLUMNS), dtype=float)

        working_df = prod_hist.copy()
        for step in range(1, horizon + 1):
            target_date = last_history_date + timedelta(days=step)
            is_fest, _ = _get_festival_info(target_date.date(), DEFAULT_FESTIVALS)

            placeholder_row = pd.DataFrame(
                [
                    {
                        "sale_date": target_date,
                        "product_id": prod.product_id,
                        "product_name": prod.product_name,
                        "category": prod.category,
                        "quantity_sold": 0.0,
                        "selling_price": prod.selling_price,
                        "is_festival": is_fest,
                    }
                ]
            )
            combined = pd.concat([working_df, placeholder_row], ignore_index=True)
            featured = build_time_series_features(combined)
            latest_features = featured.iloc[[-1]][FEATURE_COLUMNS]

            pred_qty = float(max(0.0, model.predict(latest_features)[0]))
            shap_vals = explainer.shap_values(latest_features)[0]
            shap_accumulator += shap_vals

            placeholder_row["quantity_sold"] = pred_qty
            working_df = pd.concat([working_df, placeholder_row], ignore_index=True)

            daily_predictions.append(
                {
                    "date": target_date.strftime("%Y-%m-%d"),
                    "predicted_qty": round(pred_qty, 2),
                    "is_festival": is_fest,
                }
            )

        total_forecast = round(sum(d["predicted_qty"] for d in daily_predictions), 2)
        avg_daily_forecast = round(total_forecast / horizon, 2)

        avg_shap = shap_accumulator / horizon
        top_drivers = sorted(
            [
                {"feature": feat, "impact": round(float(val), 3)}
                for feat, val in zip(FEATURE_COLUMNS, avg_shap, strict=True)
            ],
            key=lambda x: abs(x["impact"]),
            reverse=True,
        )[:3]

        results.append(
            {
                "product_id": prod.product_id,
                "product_name": prod.product_name,
                "category": prod.category,
                "current_stock": prod.current_stock,
                "horizon_days": horizon,
                "total_forecast_qty": total_forecast,
                "avg_daily_forecast": avg_daily_forecast,
                "top_shap_drivers": top_drivers,
                "daily_forecast": daily_predictions,
            }
        )

    return results
