from database.repository import InventoryRepository
from forecasting.predict import generate_demand_forecasts


def assess_stock_risk(
    repo: InventoryRepository,
    forecasts: list[dict] | None = None,
) -> list[dict]:
    """Evaluate stockout risk per SKU by comparing current stock against lead-time demand."""
    products = repo.get_all_products()
    if not products:
        return []

    forecast_list = forecasts if forecasts is not None else generate_demand_forecasts(repo)
    forecast_map = {item["product_id"]: item for item in forecast_list}

    risk_report: list[dict] = []

    for prod in products:
        lead_time = prod.supplier.lead_time_days if prod.supplier else 7
        fc = forecast_map.get(prod.product_id, {})
        avg_daily_demand = float(fc.get("avg_daily_forecast", 0.0))

        expected_lead_time_demand = round(avg_daily_demand * lead_time, 2)
        days_of_cover = (
            round(prod.current_stock / avg_daily_demand, 1) if avg_daily_demand > 0.05 else 999.0
        )

        # Deterministic stockout risk classification
        if prod.current_stock == 0 or prod.current_stock < expected_lead_time_demand:
            risk_level = "CRITICAL"
            reason = (
                f"Current stock ({prod.current_stock}) is below expected demand "
                f"({expected_lead_time_demand}) during {lead_time}-day supplier lead time."
            )
        elif prod.current_stock < expected_lead_time_demand * 1.5:
            risk_level = "LOW"
            reason = (
                f"Stock buffer is thin ({days_of_cover} days of cover vs. "
                f"{lead_time}-day supplier lead time)."
            )
        else:
            risk_level = "HEALTHY"
            reason = f"Sufficient cover ({days_of_cover} days) for {lead_time}-day lead time."

        risk_report.append(
            {
                "product_id": prod.product_id,
                "product_name": prod.product_name,
                "category": prod.category,
                "supplier_id": prod.supplier_id,
                "supplier_name": prod.supplier.supplier_name if prod.supplier else "Unknown",
                "lead_time_days": lead_time,
                "current_stock": prod.current_stock,
                "avg_daily_forecast": avg_daily_demand,
                "expected_lead_time_demand": expected_lead_time_demand,
                "days_of_cover": days_of_cover,
                "risk_level": risk_level,
                "risk_reason": reason,
            }
        )

    severity_order = {"CRITICAL": 0, "LOW": 1, "HEALTHY": 2}
    return sorted(risk_report, key=lambda x: (severity_order[x["risk_level"]], x["days_of_cover"]))
