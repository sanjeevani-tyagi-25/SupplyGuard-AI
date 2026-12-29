"""Procurement Battle Arena & Supply Chain Time Machine simulation engines."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from modules.currency import (
    DEFAULT_BUDGET_INR,
    DEFAULT_TRANSFER_COST_PER_UNIT_INR,
    format_inr,
)
from modules.forecasting_engine import forecast_product_demand
from modules.inventory_engine import get_inventory_status, identify_stockout_risk
from modules.procurement_agent import (
    calculate_reorder_quantity,
    check_cross_store_inventory,
    run_procurement_agent,
)
from modules.supplier_engine import DEFAULT_WEIGHTS, check_supplier_availability


def _simulate_simple_strategy(
    at_risk_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    budget: float,
    mode: str,
    disrupted_suppliers: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Simulate Strategy A (Cheapest) or Strategy B (Fastest) deterministically without hardcoding winners."""
    remaining = max(0.0, float(budget))
    total_cost = 0.0
    delivery_days_list: List[int] = []
    uncovered_units = 0.0
    est_lost_sales = 0.0
    orders_placed = 0

    # Sort items by urgency (Days_Remaining ascending)
    ordered = at_risk_df.sort_values(by=["Days_Remaining", "Stockout_Exposure_Value"], ascending=[True, False])

    for row in ordered.itertuples(index=False):
        qty_needed = calculate_reorder_quantity(row, incoming_transfer_qty=0.0)
        if qty_needed <= 0:
            continue

        quotes = check_supplier_availability(
            suppliers_df,
            product_id=row.Product_ID,
            required_qty=qty_needed,
            disrupted_suppliers=disrupted_suppliers,
        )
        eligible = quotes[quotes["Is_Eligible"]] if not quotes.empty else quotes
        if eligible.empty:
            uncovered_units += float(row.Projected_Shortage_Units)
            est_lost_sales += float(row.Stockout_Exposure_Value)
            continue

        if mode == "cheapest":
            chosen = eligible.sort_values(by=["Unit_Price", "Effective_Delivery_Days"], ascending=[True, True]).iloc[0]
        else:
            chosen = eligible.sort_values(by=["Effective_Delivery_Days", "Unit_Price"], ascending=[True, True]).iloc[0]

        unit_price = float(chosen["Unit_Price"])
        moq = float(chosen["Minimum_Order_Quantity"])
        order_qty = max(qty_needed, moq)
        cost = round(order_qty * unit_price, 2)
        del_days = int(chosen["Effective_Delivery_Days"])

        if cost <= remaining + 1e-6:
            remaining = round(remaining - cost, 2)
            total_cost = round(total_cost + cost, 2)
            delivery_days_list.append(del_days)
            orders_placed += 1
            # If supplier delivery exceeds current days remaining, store loses sales during gap
            gap_days = max(0.0, del_days - float(row.Days_Remaining))
            shortage = round(gap_days * float(row.Expected_Daily_Demand), 1)
            uncovered_units += shortage
            est_lost_sales += round(shortage * float(row.Selling_Price), 2)
        else:
            max_aff = math.floor(remaining / unit_price)
            if max_aff >= moq and max_aff >= 1:
                p_cost = round(max_aff * unit_price, 2)
                remaining = round(remaining - p_cost, 2)
                total_cost = round(total_cost + p_cost, 2)
                delivery_days_list.append(del_days)
                orders_placed += 1
                shortage = max(0.0, float(row.Projected_Shortage_Units) - max_aff) + max(
                    0.0, del_days - float(row.Days_Remaining)
                ) * float(row.Expected_Daily_Demand)
                uncovered_units += round(shortage, 1)
                est_lost_sales += round(shortage * float(row.Selling_Price), 2)
            else:
                uncovered_units += float(row.Projected_Shortage_Units)
                est_lost_sales += float(row.Stockout_Exposure_Value)

    avg_del = round(float(np.mean(delivery_days_list)), 2) if delivery_days_list else 0.0
    max_del = int(max(delivery_days_list)) if delivery_days_list else 0
    util_pct = round((total_cost / budget) * 100.0, 1) if budget > 0 else 0.0
    feasibility = (
        "Feasible" if uncovered_units <= 20 else ("Partially Covered" if orders_placed > 0 else "Infeasible")
    )

    return {
        "Total_Cost": round(total_cost, 2),
        "Avg_Delivery_Days": avg_del,
        "Max_Delivery_Days": max_del,
        "Expected_Shortage_Units": round(uncovered_units, 1),
        "Budget_Utilization_Pct": util_pct,
        "Estimated_Lost_Sales": round(est_lost_sales, 2),
        "Orders_Placed": orders_placed,
        "Transfers_Used": 0,
        "Feasibility": feasibility,
    }


def compare_procurement_strategies(
    inventory_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    sales_history_df: Optional[pd.DataFrame],
    budget: float = DEFAULT_BUDGET_INR,
    weights: Optional[Dict[str, float]] = None,
    transfer_cost_per_unit: float = DEFAULT_TRANSFER_COST_PER_UNIT_INR,
    disrupted_suppliers: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Compare Strategy A (Cheapest), Strategy B (Fastest), and Strategy C (Hybrid) objectively."""
    forecast_df = forecast_product_demand(sales_history_df, inventory_df=inventory_df)
    enriched_df = get_inventory_status(inventory_df, forecast_df=forecast_df)
    at_risk_df = identify_stockout_risk(enriched_df)

    res_a = _simulate_simple_strategy(
        at_risk_df, suppliers_df, budget=budget, mode="cheapest", disrupted_suppliers=disrupted_suppliers
    )
    res_b = _simulate_simple_strategy(
        at_risk_df, suppliers_df, budget=budget, mode="fastest", disrupted_suppliers=disrupted_suppliers
    )

    # Strategy C: Intelligent Hybrid via full procurement agent
    hybrid = run_procurement_agent(
        inventory_df=inventory_df,
        suppliers_df=suppliers_df,
        sales_history_df=sales_history_df,
        available_budget=budget,
        supplier_weights=weights or DEFAULT_WEIGHTS,
        disrupted_suppliers=disrupted_suppliers,
        transfer_cost_per_unit=transfer_cost_per_unit,
        enable_transfers=True,
    )
    fin_c = hybrid["financial_summary"]

    # Compute Strategy C shortage & lost sales transparently using the same gap logic
    xfer_map = {(t["Product_ID"], t["To_Store"]): t["Transfer_Qty"] for t in hybrid["transfers"]}
    rec_map = {(r["Product_ID"], r["Store_ID"]): r for r in hybrid["recommendations"]}

    c_del_days: List[int] = [1 for _ in hybrid["transfers"]]
    c_shortage = 0.0
    c_lost_sales = 0.0

    for row in at_risk_df.itertuples(index=False):
        if calculate_reorder_quantity(row) <= 0:
            continue
        key = (row.Product_ID, row.Store_ID)
        t_qty = xfer_map.get(key, 0.0)
        rec = rec_map.get(key)

        if t_qty > 0:
            c_del_days.append(1)
            # 1-day transfer arrives quickly
            gap_days = max(0.0, 1.0 - float(row.Days_Remaining))
            shortage = gap_days * float(row.Expected_Daily_Demand)
            if rec:
                c_del_days.append(int(rec["Delivery_Days"]))
                # Check if residual demand after transfer runs out before PO arrives
                days_covered_by_stock_and_xfer = (float(row.Current_Stock) + t_qty) / max(
                    0.1, float(row.Expected_Daily_Demand)
                )
                po_gap = max(0.0, float(rec["Delivery_Days"]) - days_covered_by_stock_and_xfer)
                shortage += po_gap * float(row.Expected_Daily_Demand)
        elif rec:
            c_del_days.append(int(rec["Delivery_Days"]))
            gap_days = max(0.0, float(rec["Delivery_Days"]) - float(row.Days_Remaining))
            shortage = gap_days * float(row.Expected_Daily_Demand) + max(
                0.0, float(row.Projected_Shortage_Units) - float(rec["Order_Qty"])
            )
        else:
            shortage = float(row.Projected_Shortage_Units)

        shortage = round(shortage, 1)
        c_shortage += shortage
        c_lost_sales += round(shortage * float(row.Selling_Price), 2)

    res_c = {
        "Total_Cost": fin_c["total_committed"],
        "Avg_Delivery_Days": round(float(np.mean(c_del_days)), 2) if c_del_days else 0.0,
        "Max_Delivery_Days": int(max(c_del_days)) if c_del_days else 0,
        "Expected_Shortage_Units": round(c_shortage, 1),
        "Budget_Utilization_Pct": fin_c["budget_utilization_pct"],
        "Estimated_Lost_Sales": round(c_lost_sales, 2),
        "Orders_Placed": len(hybrid["recommendations"]),
        "Transfers_Used": len(hybrid["transfers"]),
        "Feasibility": (
            "Feasible" if c_shortage <= 20 else ("Partially Covered" if (len(hybrid["recommendations"]) + len(hybrid["transfers"])) > 0 else "Infeasible")
        ),
    }

    rows = [
        {"Strategy": "Strategy A: Cheapest Supplier", **res_a},
        {"Strategy": "Strategy B: Fastest Supplier", **res_b},
        {"Strategy": "Strategy C: Intelligent Hybrid", **res_c},
    ]
    comp_df = pd.DataFrame(rows)

    # Objective business score (0-100): minimizes Lost Sales (45%), Total Cost (30%), Avg Delivery Time (25%)
    max_loss = max(1.0, float(comp_df["Estimated_Lost_Sales"].max()))
    max_cost = max(1.0, float(comp_df["Total_Cost"].max()))
    max_del = max(1.0, float(comp_df["Avg_Delivery_Days"].max()))

    scores = []
    for r in comp_df.itertuples(index=False):
        loss_score = (1.0 - (r.Estimated_Lost_Sales / max_loss)) * 100.0 if max_loss > 0 else 100.0
        cost_score = (1.0 - (r.Total_Cost / max_cost)) * 100.0 if max_cost > 0 else 100.0
        speed_score = (1.0 - (r.Avg_Delivery_Days / max_del)) * 100.0 if max_del > 0 else 100.0
        # Penalize infeasible strategies that place zero orders
        feasibility_mult = 1.0 if r.Orders_Placed + r.Transfers_Used > 0 else 0.3
        composite = round((0.45 * loss_score + 0.30 * cost_score + 0.25 * speed_score) * feasibility_mult, 1)
        scores.append(composite)

    comp_df["Objective_Score"] = scores
    comp_df = comp_df.sort_values(by="Objective_Score", ascending=False).reset_index(drop=True)
    winner = str(comp_df.iloc[0]["Strategy"])

    return {
        "comparison_df": comp_df,
        "winning_strategy": winner,
        "winning_score": float(comp_df.iloc[0]["Objective_Score"]),
        "winner_reason": (
            f"{winner} achieved the highest composite business objective score ({comp_df.iloc[0]['Objective_Score']:.1f}/100) "
            f"with {format_inr(comp_df.iloc[0]['Estimated_Lost_Sales'], 2)} estimated lost sales, "
            f"{format_inr(comp_df.iloc[0]['Total_Cost'], 2)} total spend, and "
            f"{comp_df.iloc[0]['Avg_Delivery_Days']:.2f}d average fulfillment time."
        ),
    }


def run_time_machine(
    inventory_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    sales_history_df: Optional[pd.DataFrame],
    baseline_budget: float = DEFAULT_BUDGET_INR,
    demand_increase_pct: float = 25.0,
    supplier_delay_days: int = 2,
    budget_reduction_pct: float = 20.0,
    sales_growth_pct: float = 10.0,
) -> Dict[str, Any]:
    """Compare Baseline Scenario vs Simulated Future Shock Scenario."""
    forecast_df = forecast_product_demand(sales_history_df, inventory_df=inventory_df)

    # Baseline
    base_enriched = get_inventory_status(inventory_df, forecast_df=forecast_df, demand_multiplier=1.0, lead_time_delta=0)
    base_agent = run_procurement_agent(
        inventory_df=inventory_df,
        suppliers_df=suppliers_df,
        sales_history_df=sales_history_df,
        available_budget=baseline_budget,
    )

    # Simulated Shock
    combined_demand_mult = (1.0 + demand_increase_pct / 100.0) * (1.0 + sales_growth_pct / 100.0)
    sim_budget = round(max(0.0, baseline_budget * (1.0 - budget_reduction_pct / 100.0)), 2)

    sim_inv = inventory_df.copy()
    sim_inv["Daily_Sales"] = (sim_inv["Daily_Sales"] * combined_demand_mult).round(2)
    sim_inv["Lead_Time_Days"] = (sim_inv["Lead_Time_Days"] + int(supplier_delay_days)).clip(lower=1)

    # Also scale forecast proportionally so blended demand reflects the simulation controls
    sim_forecast = forecast_df.copy()
    if not sim_forecast.empty:
        sim_forecast["Forecast_Daily_Demand"] = (sim_forecast["Forecast_Daily_Demand"] * combined_demand_mult).round(2)

    sim_sup = suppliers_df.copy()
    sim_sup["Delivery_Days"] = (sim_sup["Delivery_Days"] + int(supplier_delay_days)).clip(lower=1)

    sim_enriched = get_inventory_status(sim_inv, forecast_df=sim_forecast, demand_multiplier=1.0, lead_time_delta=0)
    sim_agent = run_procurement_agent(
        inventory_df=sim_inv,
        suppliers_df=sim_sup,
        sales_history_df=None,  # already adjusted Daily_Sales directly for responsiveness
        available_budget=sim_budget,
    )

    def _summarize(enriched: pd.DataFrame, agent_out: Dict[str, Any], bgt: float) -> Dict[str, Any]:
        fin = agent_out["financial_summary"]
        total_req_qty = sum(r["Recommended_Qty"] for r in agent_out["recommendations"]) + sum(
            d["Recommended_Qty"] for d in agent_out["deferred_orders"]
        )
        ordered_qty = sum(r["Order_Qty"] for r in agent_out["recommendations"])
        unmet_qty = max(0.0, total_req_qty - ordered_qty)
        return {
            "Expected_Daily_Units": round(float(enriched["Expected_Daily_Demand"].sum()), 1),
            "Avg_Coverage_Days": round(float(enriched["Days_Remaining"].replace(999.0, np.nan).mean()), 2),
            "Critical_SKUs": int((enriched["Risk_Status"] == "Critical").sum()),
            "High_Risk_SKUs": int((enriched["Risk_Status"] == "High").sum()),
            "Required_Procurement_Qty": int(round(total_req_qty)),
            "Procurement_Cost": round(float(fin["total_committed"]), 2),
            "Available_Budget": round(float(bgt), 2),
            "Potential_Shortage_Units": int(round(float(enriched["Projected_Shortage_Units"].sum()))),
            "Stockout_Exposure": round(float(enriched["Stockout_Exposure_Value"].sum()), 2),
            "Unfunded_Gap_Units": int(round(unmet_qty)),
        }

    base_summary = _summarize(base_enriched, base_agent, baseline_budget)
    sim_summary = _summarize(sim_enriched, sim_agent, sim_budget)

    # Per-product comparison table
    comp_rows = base_enriched[
        ["Product_ID", "Product_Name", "Store_ID", "Current_Stock", "Expected_Daily_Demand", "Days_Remaining", "Risk_Status"]
    ].merge(
        sim_enriched[
            ["Product_ID", "Store_ID", "Expected_Daily_Demand", "Days_Remaining", "Risk_Status", "Projected_Shortage_Units"]
        ],
        on=["Product_ID", "Store_ID"],
        suffixes=("_Baseline", "_Simulated"),
    )

    return {
        "baseline": base_summary,
        "simulated": sim_summary,
        "comparison_table": comp_rows,
        "simulated_recommendations": sim_agent["recommendations"],
        "simulated_deferred": sim_agent["deferred_orders"],
    }
