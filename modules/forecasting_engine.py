"""Demand forecasting engine using scikit-learn Ridge regression with weekday seasonality."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def _build_features(day_indices: np.ndarray, weekdays: np.ndarray) -> np.ndarray:
    """Create deterministic time-trend and cyclical weekday features."""
    sin_w = np.sin(2 * np.pi * weekdays / 7.0)
    cos_w = np.cos(2 * np.pi * weekdays / 7.0)
    is_weekend = np.isin(weekdays, [4, 5, 6]).astype(float)
    return np.column_stack([day_indices, sin_w, cos_w, is_weekend])


def forecast_product_demand(
    sales_history_df: Optional[pd.DataFrame],
    inventory_df: Optional[pd.DataFrame] = None,
    horizon_days: int = 14,
) -> pd.DataFrame:
    """Forecast daily demand per (Product_ID, Store_ID) and compute real holdout MAE when feasible."""
    if sales_history_df is None or sales_history_df.empty:
        if inventory_df is None or inventory_df.empty:
            return pd.DataFrame(
                columns=["Product_ID", "Store_ID", "Forecast_Daily_Demand", "Trend_Pct", "Backtest_MAE"]
            )
        out = inventory_df[["Product_ID", "Store_ID", "Daily_Sales"]].copy()
        out["Forecast_Daily_Demand"] = out["Daily_Sales"].astype(float)
        out["Trend_Pct"] = 0.0
        out["Backtest_MAE"] = np.nan
        return out[["Product_ID", "Store_ID", "Forecast_Daily_Demand", "Trend_Pct", "Backtest_MAE"]]

    sh = sales_history_df.copy()
    sh["Date"] = pd.to_datetime(sh["Date"], errors="coerce")
    sh = sh.dropna(subset=["Date"]).sort_values("Date")

    results = []
    for (pid, store_id), grp in sh.groupby(["Product_ID", "Store_ID"]):
        grp = grp.sort_values("Date").reset_index(drop=True)
        y = grp["Units_Sold"].astype(float).values
        n = len(y)

        if n < 10:
            forecast_mean = float(np.mean(y))
            results.append({
                "Product_ID": pid,
                "Store_ID": store_id,
                "Forecast_Daily_Demand": round(max(0.1, forecast_mean), 2),
                "Trend_Pct": 0.0,
                "Backtest_MAE": np.nan,
            })
            continue

        day_idx = np.arange(n, dtype=float)
        weekdays = grp["Date"].dt.weekday.values.astype(float)
        X = _build_features(day_idx, weekdays)

        # Honest out-of-sample backtest on last 14 days (if >= 30 days exist)
        backtest_mae = np.nan
        if n >= 30:
            split = n - 14
            bt_model = Ridge(alpha=2.0)
            bt_model.fit(X[:split], y[:split])
            bt_preds = np.maximum(0.0, bt_model.predict(X[split:]))
            backtest_mae = round(float(np.mean(np.abs(y[split:] - bt_preds))), 2)

        model = Ridge(alpha=2.0)
        model.fit(X, y)

        last_date = grp["Date"].iloc[-1]
        future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
        f_idx = np.arange(n, n + horizon_days, dtype=float)
        f_weekdays = future_dates.weekday.values.astype(float)
        X_future = _build_features(f_idx, f_weekdays)
        preds = np.maximum(0.1, model.predict(X_future))

        # Blend model forecast with recent 14-day exponential weighted average for responsiveness
        recent_ewm = float(pd.Series(y).ewm(span=14, adjust=False).mean().iloc[-1])
        forecast_daily = 0.65 * float(np.mean(preds)) + 0.35 * recent_ewm

        # Compare recent 14-day avg vs prior 14-day avg for transparent trend signal
        if n >= 28:
            prev_14 = float(np.mean(y[-28:-14]))
            curr_14 = float(np.mean(y[-14:]))
            trend_pct = ((curr_14 - prev_14) / max(prev_14, 0.1)) * 100.0
        else:
            trend_pct = 0.0

        results.append({
            "Product_ID": pid,
            "Store_ID": store_id,
            "Forecast_Daily_Demand": round(max(0.1, forecast_daily), 2),
            "Trend_Pct": round(trend_pct, 1),
            "Backtest_MAE": backtest_mae,
        })

    return pd.DataFrame(results)


def get_demand_trends(sales_history_df: pd.DataFrame, inventory_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Aggregate historical daily units sold and revenue by Date and Category (if available)."""
    if sales_history_df is None or sales_history_df.empty:
        return pd.DataFrame(columns=["Date", "Category", "Units_Sold", "Revenue"])

    sh = sales_history_df.copy()
    sh["Date"] = pd.to_datetime(sh["Date"], errors="coerce")
    sh = sh.dropna(subset=["Date"])

    if inventory_df is not None and "Category" in inventory_df.columns:
        cat_map = inventory_df[["Product_ID", "Category"]].drop_duplicates(subset=["Product_ID"])
        sh = sh.merge(cat_map, on="Product_ID", how="left")
        sh["Category"] = sh["Category"].fillna("General")
    else:
        sh["Category"] = "All Products"

    agg = (
        sh.groupby(["Date", "Category"], as_index=False)[["Units_Sold", "Revenue"]]
        .sum()
        .sort_values("Date")
    )
    return agg
