"""Supplier intelligence, weighted scoring, availability validation, and rejection reasoning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.currency import format_inr


DEFAULT_WEIGHTS = {
    "delivery": 0.35,
    "reliability": 0.35,
    "price": 0.30,
}


def check_supplier_availability(
    suppliers_df: pd.DataFrame,
    product_id: str,
    required_qty: float,
    disrupted_suppliers: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """Return supplier quotes for a product with effective lead times, MOQ-adjusted order qty, and feasibility."""
    if suppliers_df is None or suppliers_df.empty:
        return pd.DataFrame()

    sub = suppliers_df[suppliers_df["Product_ID"] == product_id].copy()
    if sub.empty:
        return sub

    disrupted = disrupted_suppliers or {}
    sub["Delay_Penalty_Days"] = sub["Supplier_ID"].map(lambda sid: int(disrupted.get(sid, 0)))
    sub["Effective_Delivery_Days"] = (sub["Delivery_Days"] + sub["Delay_Penalty_Days"]).clip(lower=1)
    sub["Is_Disrupted"] = sub["Delay_Penalty_Days"] > 0

    req = max(1.0, float(required_qty))
    sub["Effective_Order_Qty"] = np.maximum(req, sub["Minimum_Order_Quantity"]).round(0)
    sub["Is_Eligible"] = (sub["Available_Quantity"] >= sub["Minimum_Order_Quantity"]) & (
        sub["Available_Quantity"] >= req
    )
    sub["Total_Cost"] = (sub["Effective_Order_Qty"] * sub["Unit_Price"]).round(2)
    return sub


def compare_suppliers(
    suppliers_df: pd.DataFrame,
    product_id: str,
    required_qty: float,
    weights: Optional[Dict[str, float]] = None,
    disrupted_suppliers: Optional[Dict[str, int]] = None,
    lead_time_delta: int = 0,
) -> Dict[str, Any]:
    """Score and rank suppliers deterministically; return comparison table, winner, and rejection reasons."""
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    w_sum = max(1e-6, w["delivery"] + w["reliability"] + w["price"])
    w_del = w["delivery"] / w_sum
    w_rel = w["reliability"] / w_sum
    w_prc = w["price"] / w_sum

    df = check_supplier_availability(
        suppliers_df,
        product_id=product_id,
        required_qty=required_qty,
        disrupted_suppliers=disrupted_suppliers,
    )
    if df.empty:
        return {
            "comparison_df": df,
            "recommended": None,
            "rejected": [],
            "selection_reason": "No supplier quotes found for this product in sample supplier catalog.",
        }

    if lead_time_delta != 0:
        df["Effective_Delivery_Days"] = (df["Effective_Delivery_Days"] + int(lead_time_delta)).clip(lower=1)

    # Normalize metrics across available quotes for this product (0 to 100 scale)
    min_days = float(df["Effective_Delivery_Days"].min())
    max_days = float(df["Effective_Delivery_Days"].max())
    if max_days > min_days:
        df["Delivery_Score"] = ((max_days - df["Effective_Delivery_Days"]) / (max_days - min_days)) * 100.0
    else:
        df["Delivery_Score"] = 100.0

    # Reliability is 0..1 -> 0..100 (disrupted suppliers receive a reliability penalty)
    eff_rel = np.where(df["Is_Disrupted"], df["Reliability_Score"] * 0.60, df["Reliability_Score"])
    df["Reliability_Pct"] = (eff_rel * 100.0).round(1)

    min_price = float(df["Unit_Price"].min())
    max_price = float(df["Unit_Price"].max())
    if max_price > min_price:
        df["Price_Score"] = ((max_price - df["Unit_Price"]) / (max_price - min_price)) * 100.0
    else:
        df["Price_Score"] = 100.0

    # Availability penalty if stock cannot cover required qty
    df["Composite_Score"] = (
        w_del * df["Delivery_Score"]
        + w_rel * df["Reliability_Pct"]
        + w_prc * df["Price_Score"]
    ).round(1)
    df.loc[~df["Is_Eligible"], "Composite_Score"] = (df.loc[~df["Is_Eligible"], "Composite_Score"] * 0.45).round(1)

    df = df.sort_values(by=["Is_Eligible", "Composite_Score", "Total_Cost"], ascending=[False, False, True]).reset_index(
        drop=True
    )
    df["Recommended"] = False
    if not df.empty:
        df.loc[0, "Recommended"] = True

    rec_row = df.iloc[0].to_dict()
    rejected_reasons: List[Dict[str, str]] = []
    for _, r in df.iloc[1:].iterrows():
        reasons = []
        if not r["Is_Eligible"]:
            reasons.append(f"insufficient available stock ({int(r['Available_Quantity'])} < {int(required_qty)} needed)")
        if r["Is_Disrupted"]:
            reasons.append(f"active delivery delay (+{int(r['Delay_Penalty_Days'])} days)")
        if r["Effective_Delivery_Days"] > rec_row["Effective_Delivery_Days"]:
            reasons.append(
                f"slower delivery ({int(r['Effective_Delivery_Days'])}d vs {int(rec_row['Effective_Delivery_Days'])}d)"
            )
        if r["Unit_Price"] > rec_row["Unit_Price"]:
            reasons.append(f"higher unit price ({format_inr(r['Unit_Price'], 2)} vs {format_inr(rec_row['Unit_Price'], 2)})")
        if r["Reliability_Score"] < rec_row["Reliability_Score"]:
            reasons.append(f"lower reliability ({r['Reliability_Score']*100:.0f}% vs {rec_row['Reliability_Score']*100:.0f}%)")
        if not reasons:
            reasons.append(f"lower overall weighted score ({r['Composite_Score']:.1f} vs {rec_row['Composite_Score']:.1f})")
        rejected_reasons.append({
            "Supplier_ID": str(r["Supplier_ID"]),
            "Supplier_Name": str(r["Supplier_Name"]),
            "Score": f"{r['Composite_Score']:.1f}",
            "Reason": "; ".join(reasons).capitalize(),
        })

    sel_reason = (
        f"Selected {rec_row['Supplier_Name']} (Score {rec_row['Composite_Score']:.1f}/100): "
        f"{format_inr(rec_row['Unit_Price'], 2)}/unit, {int(rec_row['Effective_Delivery_Days'])}-day delivery, "
        f"{rec_row['Reliability_Score']*100:.0f}% historical reliability, "
        f"MOQ {int(rec_row['Minimum_Order_Quantity'])} ({int(rec_row['Available_Quantity'])} available)."
    )

    return {
        "comparison_df": df,
        "recommended": rec_row,
        "rejected": rejected_reasons,
        "selection_reason": sel_reason,
    }
