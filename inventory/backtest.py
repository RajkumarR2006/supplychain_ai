import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import settings
from database.repository import InventoryRepository

BACKTEST_JSON_PATH = Path("artifacts/policy_backtest.json")
BACKTEST_CHART_PATH = Path("artifacts/policy_backtest.html")


def _simulate_single_policy(
    policy_name: str,
    products_meta: dict[str, dict],
    sales_pivot: pd.DataFrame,
    daily_budget_cap: float = 40000.0,
    z_score: float = 1.65,
) -> dict:
    """Simulate day-by-day inventory, supplier lead-time deliveries, and stockouts."""
    dates = list(sales_pivot.index)
    skus = list(products_meta.keys())

    # Initialize starting stock at 12 days of average demand so simulation starts cleanly
    stock = {
        sku: max(products_meta[sku]["moq"], int(round(products_meta[sku]["mean_demand"] * 12)))
        for sku in skus
    }
    # Pending orders: list of (arrival_day_idx, sku, qty)
    in_transit: list[tuple[int, str, int]] = []

    total_demand_units = 0
    total_fulfilled_units = 0
    total_lost_units = 0
    stockout_sku_days = 0
    total_sku_days = len(dates) * len(skus)
    total_spend = 0.0
    daily_inventory_values: list[float] = []

    for day_idx, current_date in enumerate(dates):
        # 1. Receive orders scheduled to arrive today
        remaining_transit = []
        for arr_idx, sku, qty in in_transit:
            if arr_idx <= day_idx:
                stock[sku] += qty
            else:
                remaining_transit.append((arr_idx, sku, qty))
        in_transit = remaining_transit

        # 2. Fulfill today's customer demand
        for sku in skus:
            demand = int(sales_pivot.loc[current_date, sku])
            total_demand_units += demand
            available = stock[sku]

            if available >= demand:
                stock[sku] -= demand
                total_fulfilled_units += demand
            else:
                total_fulfilled_units += available
                total_lost_units += demand - available
                stock[sku] = 0
                stockout_sku_days += 1

        # Track end-of-day working capital tied up in inventory
        eod_value = sum(stock[sku] * products_meta[sku]["unit_cost"] for sku in skus)
        daily_inventory_values.append(eod_value)

        # 3. Evaluate replenishment trigger at end of day (review every 3 days)
        if day_idx % 3 != 0:
            continue

        order_candidates = []
        for sku in skus:
            meta = products_meta[sku]
            on_order = sum(qty for _, s, qty in in_transit if s == sku)
            inventory_position = stock[sku] + on_order

            if policy_name == "reactive_stockout_only":
                if inventory_position == 0:
                    qty_to_order = max(meta["moq"], math.ceil(meta["mean_demand"] * 7))
                    order_candidates.append((0.0, sku, qty_to_order))

            elif policy_name == "static_fixed_rop":
                # Fixed 10-day rule ignoring lead-time variance and festival spikes
                static_rop = meta["mean_demand"] * 10
                if inventory_position <= static_rop:
                    qty_to_order = max(
                        meta["moq"], math.ceil((meta["mean_demand"] * 14) - inventory_position)
                    )
                    cover = inventory_position / max(meta["mean_demand"], 0.1)
                    order_candidates.append((cover, sku, qty_to_order))

            elif policy_name == "forecast_informed":
                # Look ahead over lead_time + review window using local 14-day trend + festival signal
                window_slice = sales_pivot[sku].iloc[max(0, day_idx - 14) : day_idx + 1]
                recent_rate = (
                    float(window_slice.mean()) if not window_slice.empty else meta["mean_demand"]
                )
                recent_std = (
                    float(window_slice.std(ddof=1)) if len(window_slice) > 1 else meta["std_demand"]
                )
                if np.isnan(recent_std):
                    recent_std = meta["std_demand"]

                # Blend recent velocity with baseline to stay responsive without overreacting
                est_daily = max(0.1, 0.65 * recent_rate + 0.35 * meta["mean_demand"])
                safety_stock = z_score * recent_std * math.sqrt(meta["lead_time_days"])
                dynamic_rop = (est_daily * meta["lead_time_days"]) + safety_stock

                if inventory_position <= dynamic_rop:
                    target_level = dynamic_rop + (est_daily * 7)
                    qty_to_order = max(meta["moq"], math.ceil(target_level - inventory_position))
                    cover = inventory_position / est_daily
                    order_candidates.append((cover, sku, qty_to_order))

        # Prioritize most urgent items (lowest days of cover first) within cycle budget
        order_candidates.sort(key=lambda x: x[0])
        cycle_remaining_budget = daily_budget_cap
        for _, sku, qty_to_order in order_candidates:
            cost = qty_to_order * products_meta[sku]["unit_cost"]
            if cost <= cycle_remaining_budget:
                cycle_remaining_budget -= cost
                total_spend += cost
                arrival_day = day_idx + products_meta[sku]["lead_time_days"]
                in_transit.append((arrival_day, sku, qty_to_order))

    fill_rate_pct = round((total_fulfilled_units / max(total_demand_units, 1)) * 100, 2)
    stockout_rate_pct = round((stockout_sku_days / max(total_sku_days, 1)) * 100, 2)
    avg_inventory_value = round(float(np.mean(daily_inventory_values)), 2)

    return {
        "policy": policy_name,
        "total_demand_units": total_demand_units,
        "fulfilled_units": total_fulfilled_units,
        "lost_sales_units": total_lost_units,
        "fill_rate_pct": fill_rate_pct,
        "stockout_rate_pct": stockout_rate_pct,
        "avg_inventory_value_inr": avg_inventory_value,
        "total_procurement_spend_inr": round(total_spend, 2),
    }


def run_policy_backtest(
    repo: InventoryRepository,
    eval_days: int = 60,
    cycle_budget_inr: float = 45000.0,
) -> dict:
    """Compare Reactive, Static ROP, and Forecast-Informed policies over historical demand."""
    products = repo.get_all_products()
    sales_df = repo.get_sales_dataframe()
    if not products or sales_df.empty:
        raise ValueError("Insufficient product or sales data to run policy backtest.")

    sales_df["sale_date"] = pd.to_datetime(sales_df["sale_date"])
    pivot = (
        sales_df.pivot_table(
            index="sale_date", columns="product_id", values="quantity_sold", aggfunc="sum"
        )
        .fillna(0)
        .sort_index()
    )

    if len(pivot) < eval_days + 30:
        raise ValueError("Not enough historical days for warmup + backtest window.")

    warmup_pivot = pivot.iloc[:-eval_days]
    eval_pivot = pivot.iloc[-eval_days:]

    products_meta = {}
    for prod in products:
        if prod.product_id not in eval_pivot.columns:
            continue
        hist_series = warmup_pivot[prod.product_id]
        products_meta[prod.product_id] = {
            "unit_cost": prod.unit_cost,
            "lead_time_days": prod.supplier.lead_time_days if prod.supplier else 7,
            "moq": prod.supplier.moq if prod.supplier else 1,
            "mean_demand": max(0.05, float(hist_series.mean())),
            "std_demand": float(hist_series.std(ddof=1)) if len(hist_series) > 1 else 0.1,
        }

    policies = ["reactive_stockout_only", "static_fixed_rop", "forecast_informed"]
    results = [
        _simulate_single_policy(
            policy_name=p,
            products_meta=products_meta,
            sales_pivot=eval_pivot,
            daily_budget_cap=cycle_budget_inr,
            z_score=settings.default_service_level_z,
        )
        for p in policies
    ]

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "simulation_assumptions": {
            "evaluation_days": eval_days,
            "review_cadence_days": 3,
            "cycle_budget_cap_inr": cycle_budget_inr,
            "service_level_z": settings.default_service_level_z,
            "note": "Simulated counterfactual backtest over historical sales; unfulfilled demand is lost.",
        },
        "policy_comparison": results,
    }

    BACKTEST_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    BACKTEST_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build interactive Plotly comparison chart
    labels = ["Reactive (Zero-Stock)", "Static Fixed ROP", "Forecast-Informed (SareeSense)"]
    fill_rates = [r["fill_rate_pct"] for r in results]
    stockout_rates = [r["stockout_rate_pct"] for r in results]
    lost_units = [r["lost_sales_units"] for r in results]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Fill Rate vs. Stockout Rate (%)",
            "Total Lost Sales Units (Lower is Better)",
        ),
    )
    fig.add_trace(
        go.Bar(name="Fill Rate (%)", x=labels, y=fill_rates, marker_color="#2E7D32"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="Stockout Rate (%)", x=labels, y=stockout_rates, marker_color="#C62828"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="Lost Sales Units", x=labels, y=lost_units, marker_color="#EF6C00"),
        row=1,
        col=2,
    )
    fig.update_layout(
        title="SareeSense AI — 60-Day Inventory Policy Backtest Comparison",
        barmode="group",
        template="plotly_white",
        height=450,
    )
    fig.write_html(str(BACKTEST_CHART_PATH))

    return report
