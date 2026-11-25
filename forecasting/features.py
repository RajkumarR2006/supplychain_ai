import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "day_of_week",
    "is_weekend",
    "month",
    "day_of_month",
    "is_festival",
    "selling_price",
    "price_ratio_to_median",
    "category_code",
]


def build_time_series_features(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free tabular time-series features per product_id."""
    if sales_df.empty:
        return pd.DataFrame()

    df = sales_df.copy()
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df = df.sort_values(["product_id", "sale_date"]).reset_index(drop=True)

    # Encode saree fabric category deterministically for tree models
    df["category"] = df["category"].astype("category")
    df["category_code"] = df["category"].cat.codes

    grouped = df.groupby("product_id")["quantity_sold"]

    # Point-in-time lags (strictly past observations)
    df["lag_1"] = grouped.shift(1)
    df["lag_7"] = grouped.shift(7)
    df["lag_14"] = grouped.shift(14)
    df["lag_28"] = grouped.shift(28)

    # Shifted rolling windows (shift(1) prevents target leakage)
    df["rolling_mean_7"] = grouped.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    df["rolling_std_7"] = grouped.transform(
        lambda s: s.shift(1).rolling(7, min_periods=2).std().fillna(0.0)
    )
    df["rolling_mean_14"] = grouped.transform(
        lambda s: s.shift(1).rolling(14, min_periods=1).mean()
    )
    df["rolling_mean_28"] = grouped.transform(
        lambda s: s.shift(1).rolling(28, min_periods=1).mean()
    )

    # Calendar & domain indicators
    df["day_of_week"] = df["sale_date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([4, 5, 6]).astype(int)
    df["month"] = df["sale_date"].dt.month
    df["day_of_month"] = df["sale_date"].dt.day
    df["is_festival"] = df["is_festival"].astype(int)

    # Price normalization relative to each SKU's historical median price
    median_price = df.groupby("product_id")["selling_price"].transform("median")
    df["price_ratio_to_median"] = np.where(
        median_price > 0, df["selling_price"] / median_price, 1.0
    )

    return df
