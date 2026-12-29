"""Inventory intelligence, validation, risk scoring, expiry analytics, and anomaly detection."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.currency import USD_TO_INR, format_inr


REQUIRED_INVENTORY_COLUMNS = [
    "Product_ID",
    "Product_Name",
    "Category",
    "Current_Stock",
    "Daily_Sales",
    "Unit_Cost",
    "Selling_Price",
    "Lead_Time_Days",
    "Expiry_Date",
    "Supplier",
    "Store_ID",
    "Minimum_Stock",
]


def load_and_validate_inventory(source: Any) -> Tuple[pd.DataFrame, List[str]]:
    """Load CSV/Excel or DataFrame and sanitize types, missing values, and edge cases.

    Returns (cleaned_dataframe, warning_messages).
    """
    warnings: List[str] = []

    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        name = getattr(source, "name", str(source)).lower()
        if name.endswith(".xlsx") or name.endswith(".xls"):
            df = pd.read_excel(source)
        else:
            df = pd.read_csv(source)

    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in REQUIRED_INVENTORY_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required inventory columns: {', '.join(missing_cols)}")

    if df.empty:
        raise ValueError("Uploaded inventory dataset is empty.")

    # Clean string fields
    for str_col, default_val in [
        ("Product_ID", "UNKNOWN"),
        ("Product_Name", "Unnamed Product"),
        ("Category", "General"),
        ("Supplier", "Unassigned Supplier"),
        ("Store_ID", "STORE_A"),
    ]:
        missing_count = int(df[str_col].isna().sum())
        if missing_count > 0:
            warnings.append(f"{missing_count} row(s) had missing `{str_col}`; filled with '{default_val}'.")
        df[str_col] = df[str_col].fillna(default_val).astype(str).str.strip()
        df.loc[df[str_col] == "", str_col] = default_val

    # Clean numeric fields safely
    numeric_defaults = {
        "Current_Stock": (0.0, 0.0),
        "Daily_Sales": (1.0, 0.0),
        "Unit_Cost": (round(1.0 * USD_TO_INR, 2), 0.5),
        "Selling_Price": (round(1.5 * USD_TO_INR, 2), 0.5),
        "Lead_Time_Days": (3.0, 1.0),
        "Minimum_Stock": (10.0, 0.0),
    }
    for col, (fallback, min_val) in numeric_defaults.items():
        coerced = pd.to_numeric(df[col], errors="coerce")
        invalid_count = int(coerced.isna().sum())
        if invalid_count > 0:
            warnings.append(f"{invalid_count} invalid/missing value(s) in `{col}`; defaulted to {fallback}.")
        coerced = coerced.fillna(fallback)
        neg_count = int((coerced < min_val).sum())
        if neg_count > 0:
            warnings.append(f"{neg_count} value(s) in `{col}` were below {min_val}; clamped safely.")
        df[col] = coerced.clip(lower=min_val)

    # Parse expiry dates safely across formats; missing stays NaT
    raw_exp = df["Expiry_Date"]
    parsed_exp = pd.to_datetime(raw_exp, errors="coerce", format="mixed")
    non_empty_unparsed = int((raw_exp.notna() & (raw_exp.astype(str).str.strip() != "") & parsed_exp.isna()).sum())
    if non_empty_unparsed > 0:
        warnings.append(f"{non_empty_unparsed} unparseable `Expiry_Date` value(s) treated as no expiry.")
    df["Expiry_Date"] = parsed_exp

    # Strip SKU/branch identifiers and detect duplicate SKUs per branch cleanly
    df["Product_ID"] = df["Product_ID"].astype(str).str.strip()
    df["Store_ID"] = df["Store_ID"].astype(str).str.strip()
    dup_mask = df.duplicated(subset=["Product_ID", "Store_ID"], keep="first")
    dup_count = int(dup_mask.sum())
    if dup_count > 0:
        dup_skus = (
            df.loc[dup_mask, ["Product_ID", "Store_ID"]]
            .apply(lambda r: f"{r['Product_ID']}@{r['Store_ID']}", axis=1)
            .unique()
            .tolist()
        )
        warnings.append(
            f"Detected {dup_count} duplicate SKU row(s) ({', '.join(dup_skus[:5])}); kept first occurrence per branch."
        )
        df = df.loc[~dup_mask].reset_index(drop=True)

    return df, warnings


def get_inventory_status(
    inventory_df: pd.DataFrame,
    forecast_df: Optional[pd.DataFrame] = None,
    demand_multiplier: float = 1.0,
    lead_time_delta: int = 0,
    reference_date: Optional[date] = None,
) -> pd.DataFrame:
    """Compute core inventory health metrics, stockout risk, overstock, and expiry exposure."""
    ref_ts = pd.Timestamp(reference_date or date.today())
    df = inventory_df.copy()

    # Merge forecast demand if available
    if forecast_df is not None and not forecast_df.empty:
        f_cols = forecast_df[["Product_ID", "Store_ID", "Forecast_Daily_Demand"]].drop_duplicates(
            subset=["Product_ID", "Store_ID"]
        )
        df = df.merge(f_cols, on=["Product_ID", "Store_ID"], how="left")
        # Blend historical average & ML forecast (60% forecast, 40% current daily sales) when forecast exists
        df["Expected_Daily_Demand"] = np.where(
            df["Forecast_Daily_Demand"].notna(),
            0.6 * df["Forecast_Daily_Demand"] + 0.4 * df["Daily_Sales"],
            df["Daily_Sales"],
        )
    else:
        df["Forecast_Daily_Demand"] = df["Daily_Sales"]
        df["Expected_Daily_Demand"] = df["Daily_Sales"]

    df["Expected_Daily_Demand"] = (df["Expected_Daily_Demand"] * max(0.0, float(demand_multiplier))).round(2)
    df["Effective_Lead_Time_Days"] = (df["Lead_Time_Days"] + int(lead_time_delta)).clip(lower=1)

    # Zero-sales safe Days Remaining
    safe_demand = df["Expected_Daily_Demand"].replace(0, np.nan)
    days_rem = (df["Current_Stock"] / safe_demand).fillna(999.0).clip(upper=999.0)
    df["Days_Remaining"] = days_rem.round(2)

    # Reorder point = Expected demand during lead time + safety stock
    df["Demand_During_Lead_Time"] = (df["Expected_Daily_Demand"] * df["Effective_Lead_Time_Days"]).round(1)
    df["Safety_Stock"] = np.maximum(
        df["Minimum_Stock"] * 0.5,
        df["Expected_Daily_Demand"] * np.maximum(1.5, 0.35 * df["Effective_Lead_Time_Days"]),
    ).round(1)
    df["Reorder_Point"] = (df["Demand_During_Lead_Time"] + df["Safety_Stock"]).round(1)

    # Target stock for replenishment (lead time + 7-day operating cycle + safety stock)
    df["Target_Stock"] = np.maximum(
        df["Minimum_Stock"] * 1.4,
        df["Reorder_Point"] + df["Expected_Daily_Demand"] * 5.0,
    ).round(0)

    # Expiry calculations (safe when Expiry_Date is NaT)
    has_exp = df["Expiry_Date"].notna()
    days_to_exp = np.where(
        has_exp,
        (df["Expiry_Date"] - ref_ts).dt.days,
        np.nan,
    )
    df["Days_To_Expiry"] = days_to_exp

    # Projected units sold before expiry
    sellable_before_expiry = np.where(
        has_exp,
        np.maximum(0.0, df["Days_To_Expiry"].fillna(9999)) * df["Expected_Daily_Demand"],
        df["Current_Stock"],
    )
    df["Units_At_Expiry_Risk"] = np.where(
        has_exp,
        np.maximum(0.0, df["Current_Stock"] - sellable_before_expiry).round(0),
        0.0,
    )
    df["Expiry_Risk_Value"] = (df["Units_At_Expiry_Risk"] * df["Unit_Cost"]).round(2)

    df["Expiry_Risk"] = np.select(
        [
            ~has_exp,
            df["Days_To_Expiry"] <= 0,
            (df["Days_To_Expiry"] <= 7) & (df["Units_At_Expiry_Risk"] > 0),
            (df["Days_To_Expiry"] <= 14) & (df["Units_At_Expiry_Risk"] > 0),
            df["Days_To_Expiry"] <= 7,
        ],
        ["None", "Expired", "Critical", "Moderate", "Watch"],
        default="Low",
    )

    # Overstock detection: stock substantially exceeds expected demand + safety buffer
    df["Overstock_Threshold"] = np.maximum(
        df["Reorder_Point"] * 1.65,
        df["Expected_Daily_Demand"] * (df["Effective_Lead_Time_Days"] + 10.0),
    ).round(1)
    df["Overstock_Flag"] = (df["Current_Stock"] > df["Overstock_Threshold"]) & (df["Current_Stock"] > df["Minimum_Stock"])
    df["Excess_Units"] = np.where(
        df["Overstock_Flag"],
        np.maximum(0.0, df["Current_Stock"] - df["Target_Stock"]).round(0),
        0.0,
    )

    # Risk Status classification
    is_critical = (
        (df["Expected_Daily_Demand"] > 0)
        & (
            (df["Days_Remaining"] < df["Effective_Lead_Time_Days"])
            | (df["Current_Stock"] < df["Demand_During_Lead_Time"])
        )
    )
    is_high = (
        ~is_critical
        & (df["Expected_Daily_Demand"] > 0)
        & (
            (df["Current_Stock"] <= df["Reorder_Point"] * 1.15)
            | (df["Days_Remaining"] <= df["Effective_Lead_Time_Days"] + 2.0)
        )
    )
    df["Risk_Status"] = np.select(
        [is_critical, is_high, df["Overstock_Flag"]],
        ["Critical", "High", "Overstock"],
        default="Healthy",
    )

    # Stockout exposure during lead time + 3-day recovery buffer
    horizon_days = df["Effective_Lead_Time_Days"] + 3.0
    projected_demand_horizon = df["Expected_Daily_Demand"] * horizon_days
    df["Projected_Shortage_Units"] = np.maximum(0.0, projected_demand_horizon - df["Current_Stock"]).round(0)
    df["Unit_Margin"] = np.maximum(0.0, df["Selling_Price"] - df["Unit_Cost"]).round(2)
    df["Stockout_Exposure_Value"] = (df["Projected_Shortage_Units"] * df["Selling_Price"]).round(2)
    df["Inventory_Value"] = (df["Current_Stock"] * df["Unit_Cost"]).round(2)

    # Deterministic recommended action label
    actions = []
    for row in df.itertuples(index=False):
        if row.Expiry_Risk in ("Critical", "Expired") and row.Units_At_Expiry_Risk > 0:
            if row.Overstock_Flag:
                actions.append("Markdown Discount / Transfer Excess (Do Not Reorder)")
            else:
                actions.append("Prioritize Existing Stock & Apply Markdown")
        elif row.Risk_Status == "Critical":
            actions.append("Urgent Replenishment / Check Cross-Store Transfer")
        elif row.Risk_Status == "High":
            actions.append("Schedule Procurement Order")
        elif row.Risk_Status == "Overstock":
            actions.append("Hold Reorders / Eligible for Outbound Transfer")
        else:
            actions.append("Maintain Current Coverage")
    df["Recommended_Action"] = actions

    return df


def identify_stockout_risk(enriched_df: pd.DataFrame) -> pd.DataFrame:
    """Return products with Critical or High stockout risk sorted by urgency."""
    risky = enriched_df[enriched_df["Risk_Status"].isin(["Critical", "High"])].copy()
    risk_order = {"Critical": 0, "High": 1}
    risky["_rank"] = risky["Risk_Status"].map(risk_order).fillna(2)
    risky = risky.sort_values(
        by=["_rank", "Days_Remaining", "Stockout_Exposure_Value"],
        ascending=[True, True, False],
    ).drop(columns=["_rank"])
    return risky


def identify_overstock(enriched_df: pd.DataFrame) -> pd.DataFrame:
    """Return overstocked items sorted by excess units and expiry risk."""
    over = enriched_df[enriched_df["Overstock_Flag"]].copy()
    return over.sort_values(by=["Units_At_Expiry_Risk", "Excess_Units"], ascending=[False, False])


def detect_inventory_anomalies(
    inventory_df: pd.DataFrame,
    sales_history_df: Optional[pd.DataFrame] = None,
    suppliers_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Detect sales spikes, abnormal stock-to-sales ratios, and supplier price spreads."""
    anomalies: List[Dict[str, Any]] = []

    # 1. Sales spike detection via Z-score on last 7 days vs prior baseline
    if sales_history_df is not None and not sales_history_df.empty:
        sh = sales_history_df.copy()
        sh["Date"] = pd.to_datetime(sh["Date"], errors="coerce")
        sh = sh.dropna(subset=["Date"]).sort_values("Date")
        for (pid, store_id), grp in sh.groupby(["Product_ID", "Store_ID"]):
            if len(grp) < 14:
                continue
            baseline = grp.iloc[:-7]["Units_Sold"]
            recent_max = grp.iloc[-7:]["Units_Sold"].max()
            mean_b = float(baseline.mean())
            std_b = float(baseline.std(ddof=0))
            if std_b > 0.5:
                z = (float(recent_max) - mean_b) / std_b
                if z >= 2.2:
                    pname = str(grp["Product_Name"].iloc[-1])
                    anomalies.append({
                        "Type": "Demand Spike",
                        "Severity": "High" if z >= 3.0 else "Moderate",
                        "Product_ID": pid,
                        "Product_Name": pname,
                        "Store_ID": store_id,
                        "Signal": f"Peak recent sales ({int(recent_max)}/day) is +{z:.1f}σ above 83-day baseline ({mean_b:.1f}/day).",
                    })

    # 2. Abnormal stock depletion vs minimum threshold
    for row in inventory_df.itertuples(index=False):
        if row.Daily_Sales > 0 and (row.Current_Stock / row.Daily_Sales) < 0.75:
            anomalies.append({
                "Type": "Severe Stock Depletion",
                "Severity": "Critical",
                "Product_ID": row.Product_ID,
                "Product_Name": row.Product_Name,
                "Store_ID": row.Store_ID,
                "Signal": f"Only {row.Current_Stock:.0f} units on hand (<18 hrs of cover at {row.Daily_Sales:.0f}/day).",
            })

    # 3. Supplier price variance anomalies (>28% spread between lowest and highest quote)
    if suppliers_df is not None and not suppliers_df.empty:
        for pid, grp in suppliers_df.groupby("Product_ID"):
            if len(grp) < 2:
                continue
            min_p = float(grp["Unit_Price"].min())
            max_p = float(grp["Unit_Price"].max())
            if min_p > 0 and (max_p - min_p) / min_p >= 0.28:
                spread_pct = ((max_p - min_p) / min_p) * 100
                pname_match = inventory_df.loc[inventory_df["Product_ID"] == pid, "Product_Name"]
                pname = str(pname_match.iloc[0]) if not pname_match.empty else pid
                anomalies.append({
                    "Type": "Supplier Price Spread",
                    "Severity": "Moderate",
                    "Product_ID": pid,
                    "Product_Name": pname,
                    "Store_ID": "ALL",
                    "Signal": f"Quote spread of {spread_pct:.0f}% ({format_inr(min_p, 2)} to {format_inr(max_p, 2)}) across suppliers.",
                })

    if not anomalies:
        return pd.DataFrame(columns=["Type", "Severity", "Product_ID", "Product_Name", "Store_ID", "Signal"])
    return pd.DataFrame(anomalies)
