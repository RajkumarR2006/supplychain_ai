import pandas as pd

from config import settings
from database.repository import InventoryRepository


def identify_slow_movers(
    repo: InventoryRepository,
    lookback_days: int = 30,
    min_days_of_cover_threshold: float = 90.0,
) -> list[dict]:
    """Flag slow-moving SKUs tying up working capital based on velocity, sell-through, and recency."""
    products = repo.get_all_products()
    if not products:
        return []

    sales_df = repo.get_sales_dataframe()
    if sales_df.empty:
        return []

    sales_df["sale_date"] = pd.to_datetime(sales_df["sale_date"])
    max_date = sales_df["sale_date"].max()
    window_start = max_date - pd.Timedelta(days=lookback_days)

    recent_sales = sales_df[sales_df["sale_date"] > window_start]
    positive_sales = sales_df[sales_df["quantity_sold"] > 0]

    slow_movers: list[dict] = []

    for prod in products:
        if prod.current_stock <= 0:
            continue

        prod_recent = recent_sales[recent_sales["product_id"] == prod.product_id]
        units_sold_window = int(prod_recent["quantity_sold"].sum())
        daily_velocity = units_sold_window / lookback_days

        prod_pos = positive_sales[positive_sales["product_id"] == prod.product_id]
        if not prod_pos.empty:
            last_sale_dt = prod_pos["sale_date"].max()
            days_since_last_sale = int((max_date - last_sale_dt).days)
        else:
            days_since_last_sale = 999

        # Sell-through rate over lookback window: sold / (sold + ending stock)
        denominator = units_sold_window + prod.current_stock
        sell_through_rate = round(units_sold_window / denominator, 3) if denominator > 0 else 0.0
        days_of_cover = (
            round(prod.current_stock / daily_velocity, 1) if daily_velocity > 0 else 999.0
        )
        tied_up_capital = round(prod.current_stock * prod.unit_cost, 2)

        reasons: list[str] = []
        if days_since_last_sale >= settings.slow_mover_days_threshold:
            reasons.append(f"No sales in {days_since_last_sale} days")
        if days_of_cover >= min_days_of_cover_threshold and prod.current_stock >= 10:
            reasons.append(f"Excess stock cover ({days_of_cover} days)")
        if sell_through_rate < 0.12 and prod.current_stock >= 10:
            reasons.append(f"Low {lookback_days}-day sell-through ({sell_through_rate * 100:.1f}%)")

        if reasons:
            slow_movers.append(
                {
                    "product_id": prod.product_id,
                    "product_name": prod.product_name,
                    "category": prod.category,
                    "current_stock": prod.current_stock,
                    "tied_up_capital": tied_up_capital,
                    "units_sold_30d": units_sold_window,
                    "sell_through_rate": sell_through_rate,
                    "days_of_cover": days_of_cover,
                    "days_since_last_sale": days_since_last_sale,
                    "flag_reasons": reasons,
                }
            )

    return sorted(slow_movers, key=lambda x: x["tied_up_capital"], reverse=True)
