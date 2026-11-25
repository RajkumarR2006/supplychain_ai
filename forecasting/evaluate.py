import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def compute_forecast_metrics(
    y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> dict[str, float]:
    """Compute retail-standard accuracy and bias metrics."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.maximum(0.0, np.asarray(y_pred, dtype=float))  # Demand cannot be negative

    mae = float(mean_absolute_error(actual, pred))
    rmse = float(root_mean_squared_error(actual, pred))

    total_actual = float(np.sum(actual))
    if total_actual > 0:
        wape = float(np.sum(np.abs(actual - pred)) / total_actual)
        bias = float(np.sum(pred - actual) / total_actual)
    else:
        wape = 0.0
        bias = 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "wape": round(wape, 4),
        "bias": round(bias, 4),
    }


def chronological_split(
    feature_df: pd.DataFrame, test_days: int = 28
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split time-series features strictly by cutoff date (never random shuffle)."""
    df = feature_df.dropna(subset=["lag_28"]).copy()
    max_date = df["sale_date"].max()
    cutoff_date = max_date - pd.Timedelta(days=test_days)

    train_df = df[df["sale_date"] <= cutoff_date].copy()
    test_df = df[df["sale_date"] > cutoff_date].copy()
    return train_df, test_df


def evaluate_seasonal_naive(test_df: pd.DataFrame) -> dict[str, float]:
    """Benchmark: Seasonal Naive forecast using same-day-last-week demand (lag_7)."""
    return compute_forecast_metrics(test_df["quantity_sold"], test_df["lag_7"])
