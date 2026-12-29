"""Autonomous AI Procurement Agent: 9-stage deterministic decision workflow."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.currency import (
    DEFAULT_BUDGET_INR,
    DEFAULT_TRANSFER_COST_PER_UNIT_INR,
    USD_TO_INR,
    format_inr,
)
from modules.forecasting_engine import forecast_product_demand
from modules.inventory_engine import (
    get_inventory_status,
    identify_overstock,
    identify_stockout_risk,
)
from modules.supplier_engine import DEFAULT_WEIGHTS, compare_suppliers


def check_cross_store_inventory(
    enriched_df: pd.DataFrame,
    product_id: str,
    target_store_id: str,
    needed_qty: float,
    transfer_cost_per_unit: float = DEFAULT_TRANSFER_COST_PER_UNIT_INR,
) -> Optional[Dict[str, Any]]:
    """Evaluate if another branch holds safe transferable surplus for an urgent SKU."""
    if needed_qty <= 0:
        return None

    donors = enriched_df[
        (enriched_df["Product_ID"] == product_id) & (enriched_df["Store_ID"] != target_store_id)
    ].copy()
    if donors.empty:
        return None

    best_transfer: Optional[Dict[str, Any]] = None
    best_qty = 0.0

    for d in donors.itertuples(index=False):
        # Donor retains a 15% safety cushion above Reorder_Point unless donor stock faces expiry waste
        safety_floor = max(float(d.Minimum_Stock) * 1.2, float(d.Reorder_Point) * 1.15)
        if d.Expiry_Risk in ("Critical", "Moderate") and d.Units_At_Expiry_Risk > 0:
            # Allow transferring units that would otherwise expire at donor branch
            surplus = max(0.0, float(d.Current_Stock) - float(d.Expected_Daily_Demand) * max(1.0, float(d.Days_To_Expiry or 5)))
            surplus = max(surplus, float(d.Current_Stock) - float(d.Reorder_Point))
        else:
            surplus = max(0.0, float(d.Current_Stock) - safety_floor)

        surplus = math.floor(surplus)
        if surplus < 15:
            continue

        transfer_qty = float(min(needed_qty, surplus))
        transfer_cost = round(transfer_qty * transfer_cost_per_unit, 2)
        unit_purchase_cost = float(d.Unit_Cost)
        net_savings = round(transfer_qty * max(0.0, unit_purchase_cost - transfer_cost_per_unit), 2)

        if transfer_qty > best_qty and transfer_cost_per_unit < unit_purchase_cost:
            best_qty = transfer_qty
            best_transfer = {
                "Product_ID": product_id,
                "Product_Name": str(d.Product_Name),
                "From_Store": str(d.Store_ID),
                "To_Store": target_store_id,
                "Donor_Stock": float(d.Current_Stock),
                "Donor_Excess": surplus,
                "Transfer_Qty": transfer_qty,
                "Transfer_Unit_Cost": transfer_cost_per_unit,
                "Transfer_Cost": transfer_cost,
                "Transfer_Lead_Days": 1,
                "Net_Cost_Avoided": net_savings,
                "Selling_Price": float(d.Selling_Price),
                "Saves_Donor_Expiry": bool(d.Units_At_Expiry_Risk > 0),
                "Reason": (
                    f"Branch {d.Store_ID} holds {int(d.Current_Stock)} units "
                    f"({int(surplus)} transferable surplus). Transferring {int(transfer_qty)} units "
                    f"arrives in 1 day at {format_inr(transfer_cost, 2)} vs {format_inr(transfer_qty * unit_purchase_cost, 2)} new purchase."
                ),
            }

    return best_transfer


def calculate_reorder_quantity(row: Any, incoming_transfer_qty: float = 0.0) -> float:
    """Calculate deterministic reorder quantity while preventing expiry waste."""
    # Prevent unnecessary replenishment if existing stock faces imminent expiry
    if row.Expiry_Risk in ("Critical", "Expired") and row.Units_At_Expiry_Risk > 0:
        return 0.0

    effective_stock = float(row.Current_Stock) + float(incoming_transfer_qty)
    gap = float(row.Target_Stock) - effective_stock
    if gap <= 0:
        return 0.0
    return float(math.ceil(gap))


def optimize_purchase_budget(
    candidates: List[Dict[str, Any]],
    available_budget: float,
) -> Dict[str, Any]:
    """Allocate procurement budget strictly within limit by urgency, lost sales, and importance."""
    budget_limit = max(0.0, float(available_budget))
    remaining = budget_limit

    # Sort descending by Priority_Score
    ranked = sorted(candidates, key=lambda x: (-x["Priority_Score"], x["Days_Remaining"], -x["Stockout_Exposure"]))

    approved: List[Dict[str, Any]] = []
    deferred: List[Dict[str, Any]] = []

    for item in ranked:
        qty = float(item["Recommended_Qty"])
        if qty <= 0:
            continue

        unit_price = float(item["Unit_Price"])
        moq = float(item["Minimum_Order_Quantity"])
        avail = float(item["Available_Quantity"])

        if avail < moq or unit_price <= 0:
            deferred.append({
                **item,
                "Deferred_Reason": f"Supplier {item['Selected_Supplier']} cannot meet MOQ ({int(moq)}) with {int(avail)} available.",
            })
            continue

        order_qty = min(avail, max(qty, moq))
        full_cost = round(order_qty * unit_price, 2)

        if full_cost <= remaining + 1e-6:
            remaining = round(remaining - full_cost, 2)
            approved.append({
                **item,
                "Order_Qty": int(order_qty),
                "Estimated_Cost": full_cost,
                "Allocation_Status": "Full Target Allocated" if order_qty >= qty else "Capped by Supplier Availability",
            })
        else:
            # Check if a reduced quantity >= MOQ fits in remaining budget for urgent needs
            max_affordable_qty = math.floor(remaining / unit_price)
            if max_affordable_qty >= moq and max_affordable_qty >= 1:
                partial_cost = round(max_affordable_qty * unit_price, 2)
                remaining = round(remaining - partial_cost, 2)
                approved.append({
                    **item,
                    "Order_Qty": int(max_affordable_qty),
                    "Estimated_Cost": partial_cost,
                    "Allocation_Status": f"Budget-Constrained Partial Order ({int(max_affordable_qty)}/{int(order_qty)} units)",
                    "Why_Quantity": (
                        f"Target gap was {int(qty)} units, adjusted to {int(max_affordable_qty)} units "
                        f"to satisfy MOQ ({int(moq)}) within remaining budget ({format_inr(remaining + partial_cost, 2)})."
                    ),
                })
            else:
                deferred.append({
                    **item,
                    "Order_Qty": int(order_qty),
                    "Estimated_Cost": full_cost,
                    "Deferred_Reason": (
                        f"Remaining budget ({format_inr(remaining, 2)}) is below minimum feasible order cost "
                        f"({format_inr(max(moq * unit_price, unit_price), 2)} for MOQ {int(moq)}); "
                        f"higher-urgency items prioritized first."
                    ),
                })

    total_spend = round(sum(x["Estimated_Cost"] for x in approved), 2)
    return {
        "approved": approved,
        "deferred": deferred,
        "budget_limit": budget_limit,
        "total_spend": total_spend,
        "remaining_budget": round(max(0.0, budget_limit - total_spend), 2),
        "utilization_pct": round((total_spend / budget_limit) * 100.0, 1) if budget_limit > 0 else 0.0,
    }


def run_procurement_agent(
    inventory_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    sales_history_df: Optional[pd.DataFrame] = None,
    available_budget: float = DEFAULT_BUDGET_INR,
    supplier_weights: Optional[Dict[str, float]] = None,
    disrupted_suppliers: Optional[Dict[str, int]] = None,
    transfer_cost_per_unit: float = DEFAULT_TRANSFER_COST_PER_UNIT_INR,
    enable_transfers: bool = True,
) -> Dict[str, Any]:
    """Execute the full 9-stage autonomous procurement decision workflow."""
    weights = supplier_weights or DEFAULT_WEIGHTS
    disrupted = disrupted_suppliers or {}

    # Stage 1 & 3: Forecast demand & Observe inventory
    forecast_df = forecast_product_demand(sales_history_df, inventory_df=inventory_df)
    enriched_df = get_inventory_status(inventory_df, forecast_df=forecast_df)

    # Stage 2: Detect risks
    at_risk_df = identify_stockout_risk(enriched_df)
    overstock_df = identify_overstock(enriched_df)
    expiry_alerts_df = enriched_df[
        enriched_df["Expiry_Risk"].isin(["Critical", "Expired", "Moderate"]) & (enriched_df["Units_At_Expiry_Risk"] > 0)
    ].copy()

    # Cross-store transfers & markdown actions
    transfers: List[Dict[str, Any]] = []
    transfer_credits: Dict[tuple, float] = {}
    markdown_actions: List[Dict[str, Any]] = []

    for exp_row in expiry_alerts_df.itertuples(index=False):
        discount = 30 if exp_row.Expiry_Risk in ("Critical", "Expired") else 15
        recoverable_rev = round(
            float(exp_row.Units_At_Expiry_Risk) * float(exp_row.Selling_Price) * (1.0 - discount / 100.0), 2
        )
        markdown_actions.append({
            "Product_ID": exp_row.Product_ID,
            "Product_Name": exp_row.Product_Name,
            "Store_ID": exp_row.Store_ID,
            "Days_To_Expiry": int(exp_row.Days_To_Expiry) if pd.notna(exp_row.Days_To_Expiry) else 0,
            "Units_At_Risk": int(exp_row.Units_At_Expiry_Risk),
            "Waste_Exposure": float(exp_row.Expiry_Risk_Value),
            "Recommended_Discount_Pct": discount,
            "Est_Recoverable_Revenue": recoverable_rev,
            "Action": f"Apply {discount}% clearance markdown & halt replenishment until excess clears.",
        })

    # Stage 4, 5, 6: Evaluate cross-store transfers & supplier options for at-risk items
    candidates: List[Dict[str, Any]] = []
    for row in at_risk_df.itertuples(index=False):
        raw_gap = calculate_reorder_quantity(row, incoming_transfer_qty=0.0)
        if raw_gap <= 0:
            continue

        incoming_transfer = 0.0
        if enable_transfers and row.Risk_Status == "Critical":
            xfer = check_cross_store_inventory(
                enriched_df,
                product_id=row.Product_ID,
                target_store_id=row.Store_ID,
                needed_qty=raw_gap,
                transfer_cost_per_unit=transfer_cost_per_unit,
            )
            if xfer is not None:
                transfers.append(xfer)
                incoming_transfer = xfer["Transfer_Qty"]
                transfer_credits[(row.Product_ID, row.Store_ID)] = incoming_transfer

        net_order_qty = calculate_reorder_quantity(row, incoming_transfer_qty=incoming_transfer)
        if net_order_qty <= 0:
            continue

        sup_eval = compare_suppliers(
            suppliers_df,
            product_id=row.Product_ID,
            required_qty=net_order_qty,
            weights=weights,
            disrupted_suppliers=disrupted,
        )
        rec_sup = sup_eval["recommended"]
        if rec_sup is None:
            continue

        # Deterministic Priority Score (higher = more urgent/valuable), scaled consistently for INR
        urgency_base = 100.0 if row.Risk_Status == "Critical" else 55.0
        coverage_penalty = max(0.0, (float(row.Effective_Lead_Time_Days) - float(row.Days_Remaining)) * 18.0)
        revenue_impact = min(80.0, float(row.Stockout_Exposure_Value) / (25.0 * USD_TO_INR))
        margin_importance = min(30.0, float(row.Unit_Margin) * float(row.Expected_Daily_Demand) / (4.0 * USD_TO_INR))
        priority_score = round(urgency_base + coverage_penalty + revenue_impact + margin_importance, 2)

        unit_price = float(rec_sup["Unit_Price"])
        est_lost_sales_prevented = round(
            min(net_order_qty, max(float(row.Projected_Shortage_Units), float(row.Expected_Daily_Demand) * 3.0))
            * float(row.Selling_Price),
            2,
        )

        why_selected = (
            f"{row.Risk_Status} stockout risk at {row.Store_ID}: only {row.Days_Remaining:.1f} days of cover "
            f"({int(row.Current_Stock)} units vs {row.Expected_Daily_Demand:.1f}/day demand, "
            f"lead time {int(row.Effective_Lead_Time_Days)}d). "
            f"Potential lost sales exposure: {format_inr(row.Stockout_Exposure_Value, 2)}."
        )
        why_qty = (
            f"Target stock is {int(row.Target_Stock)} units (Lead-time demand {int(row.Demand_During_Lead_Time)} + "
            f"Safety stock {int(row.Safety_Stock)} + 5-day cycle buffer). "
            + (
                f"After {int(incoming_transfer)}-unit branch transfer, net procurement gap is {int(net_order_qty)} units."
                if incoming_transfer > 0
                else f"Net replenishment gap is {int(net_order_qty)} units."
            )
        )

        candidates.append({
            "Product_ID": row.Product_ID,
            "Product_Name": row.Product_Name,
            "Category": row.Category,
            "Store_ID": row.Store_ID,
            "Risk_Status": row.Risk_Status,
            "Current_Stock": int(row.Current_Stock),
            "Days_Remaining": float(row.Days_Remaining),
            "Reorder_Point": float(row.Reorder_Point),
            "Expected_Daily_Demand": float(row.Expected_Daily_Demand),
            "Stockout_Exposure": float(row.Stockout_Exposure_Value),
            "Recommended_Qty": float(net_order_qty),
            "Selected_Supplier_ID": str(rec_sup["Supplier_ID"]),
            "Selected_Supplier": str(rec_sup["Supplier_Name"]),
            "Supplier_Score": float(rec_sup["Composite_Score"]),
            "Unit_Price": unit_price,
            "Delivery_Days": int(rec_sup["Effective_Delivery_Days"]),
            "Reliability_Score": float(rec_sup["Reliability_Score"]),
            "Minimum_Order_Quantity": int(rec_sup["Minimum_Order_Quantity"]),
            "Available_Quantity": int(rec_sup["Available_Quantity"]),
            "Priority_Score": priority_score,
            "Why_Selected": why_selected,
            "Why_Quantity": why_qty,
            "Selection_Reason": sup_eval["selection_reason"],
            "Rejected_Suppliers": sup_eval["rejected"],
            "Expected_Impact": f"Protects ~{format_inr(est_lost_sales_prevented, 2)} in projected sales across {int(row.Effective_Lead_Time_Days)+3}d cycle.",
            "Est_Sales_Protected": est_lost_sales_prevented,
        })

    # Stage 7: Optimize within available budget (accounting for transfer spend if transfers consume budget)
    transfer_spend = round(sum(t["Transfer_Cost"] for t in transfers), 2)
    remaining_for_po = max(0.0, float(available_budget) - transfer_spend)
    opt_result = optimize_purchase_budget(candidates, available_budget=remaining_for_po)

    total_cost_all = round(opt_result["total_spend"] + transfer_spend, 2)
    total_sales_protected = round(
        sum(x["Est_Sales_Protected"] for x in opt_result["approved"])
        + sum(t["Transfer_Qty"] * t.get("Selling_Price", round(1.95 * USD_TO_INR, 2)) for t in transfers),
        2,
    )
    transfer_savings = round(sum(t["Net_Cost_Avoided"] for t in transfers), 2)
    expiry_waste_avoided = round(sum(m["Est_Recoverable_Revenue"] for m in markdown_actions), 2)

    # Build transparent 9-stage workflow trace
    workflow_stages = [
        {
            "stage": 1,
            "name": "Observe Inventory",
            "status": "Completed",
            "summary": f"Audited {len(enriched_df)} SKU-branch records across {enriched_df['Store_ID'].nunique()} branches ({format_inr(enriched_df['Inventory_Value'].sum(), 2)} total value).",
        },
        {
            "stage": 2,
            "name": "Detect Inventory Risks",
            "status": "Completed",
            "summary": (
                f"Flagged {int((enriched_df['Risk_Status']=='Critical').sum())} Critical, "
                f"{int((enriched_df['Risk_Status']=='High').sum())} High-Risk, "
                f"{int(overstock_df.shape[0])} Overstocked, and {len(markdown_actions)} Expiry-Risk items."
            ),
        },
        {
            "stage": 3,
            "name": "Forecast Demand",
            "status": "Completed",
            "summary": f"Ran Ridge seasonal regression across {len(forecast_df)} SKU-branch time series for 14-day demand projection.",
        },
        {
            "stage": 4,
            "name": "Check Supplier Options",
            "status": "Completed",
            "summary": (
                f"Scored {len(suppliers_df)} supplier quotes across {suppliers_df['Supplier_ID'].nunique()} vendors "
                f"(Delivery {weights['delivery']*100:.0f}% / Reliability {weights['reliability']*100:.0f}% / Price {weights['price']*100:.0f}%)."
            ),
        },
        {
            "stage": 5,
            "name": "Evaluate Purchasing Budget",
            "status": "Completed",
            "summary": f"Budget cap: {format_inr(available_budget, 2)}. Reserved {format_inr(transfer_spend, 2)} for branch transfers; {format_inr(remaining_for_po, 2)} allocated to vendor POs.",
        },
        {
            "stage": 6,
            "name": "Compare Possible Actions",
            "status": "Completed",
            "summary": f"Evaluated cross-store redistribution ({len(transfers)} feasible), markdown clearance ({len(markdown_actions)}), and external procurement ({len(candidates)} candidates).",
        },
        {
            "stage": 7,
            "name": "Generate Procurement Recommendations",
            "status": "Completed",
            "summary": f"Approved {len(opt_result['approved'])} purchase recommendations ({format_inr(opt_result['total_spend'], 2)}); deferred {len(opt_result['deferred'])} due to budget.",
        },
        {
            "stage": 8,
            "name": "Explain Decisions",
            "status": "Completed",
            "summary": "Generated per-SKU rationale, quantity math, rejected vendor reasons, and deferred order justifications.",
        },
        {
            "stage": 9,
            "name": "Prepare Purchase Orders",
            "status": "Ready for Manager Approval",
            "summary": f"{len(opt_result['approved'])} line item(s) staged for Purchase Order generation and PDF export.",
        },
    ]

    return {
        "enriched_df": enriched_df,
        "forecast_df": forecast_df,
        "at_risk_df": at_risk_df,
        "overstock_df": overstock_df,
        "transfers": transfers,
        "markdown_actions": markdown_actions,
        "recommendations": opt_result["approved"],
        "deferred_orders": opt_result["deferred"],
        "workflow_stages": workflow_stages,
        "financial_summary": {
            "available_budget": float(available_budget),
            "transfer_spend": transfer_spend,
            "po_spend": opt_result["total_spend"],
            "total_committed": total_cost_all,
            "remaining_budget": round(max(0.0, float(available_budget) - total_cost_all), 2),
            "budget_utilization_pct": round((total_cost_all / available_budget) * 100.0, 1) if available_budget > 0 else 0.0,
            "transfer_savings": transfer_savings,
            "est_sales_protected": total_sales_protected,
            "expiry_recovery_est": expiry_waste_avoided,
        },
    }
