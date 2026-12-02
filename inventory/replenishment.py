import math

import numpy as np
import pandas as pd

from config import settings
from database.repository import InventoryRepository
from forecasting.predict import generate_demand_forecasts
from inventory.slow_movers import identify_slow_movers
from inventory.stock_risk import assess_stock_risk


def generate_replenishment_plan(
    repo: InventoryRepository,
    budget: float = 150000.0,
    service_level_z: float | None = None,
    review_period_days: int = 7,
) -> dict:
    """Compute ROP, Safety Stock, MOQ-adjusted order quantities, and budget-constrained allocation."""
    z_score = service_level_z if service_level_z is not None else settings.default_service_level_z
    products = repo.get_all_products()
    if not products:
        return {
            "budget": budget,
            "total_allocated_cost": 0.0,
            "remaining_budget": budget,
            "items": [],
        }

    forecasts = generate_demand_forecasts(repo)
    forecast_map = {f["product_id"]: f for f in forecasts}

    risk_list = assess_stock_risk(repo, forecasts=forecasts)
    risk_map = {r["product_id"]: r for r in risk_list}

    slow_mover_ids = {s["product_id"] for s in identify_slow_movers(repo)}

    sales_df = repo.get_sales_dataframe()
    if not sales_df.empty:
        sales_df["sale_date"] = pd.to_datetime(sales_df["sale_date"])
        recent_cutoff = sales_df["sale_date"].max() - pd.Timedelta(days=60)
        recent_df = sales_df[sales_df["sale_date"] > recent_cutoff]
    else:
        recent_df = pd.DataFrame()

    candidates: list[dict] = []

    for prod in products:
        # Never recommend purchasing additional units of flagged slow-moving stock
        if prod.product_id in slow_mover_ids:
            continue

        fc = forecast_map.get(prod.product_id, {})
        risk = risk_map.get(prod.product_id, {})
        avg_daily_demand = float(fc.get("avg_daily_forecast", 0.0))
        if avg_daily_demand <= 0.05:
            continue

        lead_time = prod.supplier.lead_time_days if prod.supplier else 7
        moq = prod.supplier.moq if prod.supplier else 1

        # Historical daily demand standard deviation over last 60 days
        if not recent_df.empty:
            sku_hist = recent_df[recent_df["product_id"] == prod.product_id]["quantity_sold"]
            daily_std = float(sku_hist.std(ddof=1)) if len(sku_hist) > 1 else 0.0
            if np.isnan(daily_std):
                daily_std = 0.0
        else:
            daily_std = 0.0

        safety_stock = z_score * daily_std * math.sqrt(lead_time)
        rop = (avg_daily_demand * lead_time) + safety_stock

        # Trigger reorder when current stock drops to or below Reorder Point
        if prod.current_stock > rop:
            continue

        # Target stock covers ROP plus the next review cycle so we don't immediately re-trigger
        target_stock_level = rop + (avg_daily_demand * review_period_days)
        raw_needed = max(0.0, target_stock_level - prod.current_stock)
        recommended_qty = max(moq, math.ceil(raw_needed))
        estimated_cost = round(recommended_qty * prod.unit_cost, 2)

        # Urgency score: lower days of cover + CRITICAL status gets highest priority
        days_of_cover = float(risk.get("days_of_cover", 0.0))
        urgency_rank = 0 if risk.get("risk_level") == "CRITICAL" else 1

        candidates.append(
            {
                "product_id": prod.product_id,
                "product_name": prod.product_name,
                "category": prod.category,
                "supplier_id": prod.supplier_id,
                "supplier_name": prod.supplier.supplier_name if prod.supplier else "Unknown",
                "lead_time_days": lead_time,
                "moq": moq,
                "current_stock": prod.current_stock,
                "avg_daily_forecast": round(avg_daily_demand, 2),
                "safety_stock": round(safety_stock, 2),
                "reorder_point": round(rop, 2),
                "days_of_cover": days_of_cover,
                "risk_level": risk.get("risk_level", "LOW"),
                "recommended_qty": recommended_qty,
                "unit_cost": prod.unit_cost,
                "estimated_cost": estimated_cost,
                "top_shap_drivers": fc.get("top_shap_drivers", []),
                "_sort_key": (urgency_rank, days_of_cover, -avg_daily_demand),
            }
        )

    # Sort highest urgency first
    candidates.sort(key=lambda x: x["_sort_key"])

    remaining_budget = float(budget)
    total_allocated_cost = 0.0
    final_recommendations: list[dict] = []

    for idx, item in enumerate(candidates, start=1):
        item.pop("_sort_key", None)
        item["priority_rank"] = idx

        if item["estimated_cost"] <= remaining_budget:
            item["allocation_status"] = "FUNDED"
            item["approved_qty"] = item["recommended_qty"]
            item["allocated_cost"] = item["estimated_cost"]
            remaining_budget = round(remaining_budget - item["estimated_cost"], 2)
            total_allocated_cost = round(total_allocated_cost + item["estimated_cost"], 2)
        else:
            # Check if we can at least afford the supplier MOQ within remaining budget
            max_affordable_units = int(remaining_budget // item["unit_cost"])
            if max_affordable_units >= item["moq"]:
                partial_cost = round(max_affordable_units * item["unit_cost"], 2)
                item["allocation_status"] = "PARTIAL_BUDGET"
                item["approved_qty"] = max_affordable_units
                item["allocated_cost"] = partial_cost
                remaining_budget = round(remaining_budget - partial_cost, 2)
                total_allocated_cost = round(total_allocated_cost + partial_cost, 2)
            else:
                item["allocation_status"] = "DEFERRED_BUDGET"
                item["approved_qty"] = 0
                item["allocated_cost"] = 0.0

        final_recommendations.append(item)

    budget_utilization_pct = round((total_allocated_cost / budget) * 100, 2) if budget > 0 else 0.0

    return {
        "budget": round(budget, 2),
        "total_allocated_cost": total_allocated_cost,
        "remaining_budget": remaining_budget,
        "budget_utilization_pct": budget_utilization_pct,
        "service_level_z": z_score,
        "recommendations": final_recommendations,
    }
