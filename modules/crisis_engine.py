"""Crisis Mode engine: Autonomous multi-branch disruption response and recovery planner."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from modules.currency import (
    DEFAULT_BUDGET_INR,
    DEFAULT_TRANSFER_COST_PER_UNIT_INR,
    USD_TO_INR,
    format_inr,
)
from modules.procurement_agent import (
    check_cross_store_inventory,
    optimize_purchase_budget,
    run_procurement_agent,
)
from modules.supplier_engine import compare_suppliers


def simulate_crisis(
    inventory_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    sales_history_df: Optional[pd.DataFrame] = None,
    budget: float = DEFAULT_BUDGET_INR,
    disrupted_supplier_id: str = "SUP01",
    delay_days: int = 4,
    transfer_cost_per_unit: float = DEFAULT_TRANSFER_COST_PER_UNIT_INR,
) -> Dict[str, Any]:
    """Run full emergency crisis detection, multi-strategy evaluation, and recovery planning.

    All activity timeline entries are clearly marked as simulated demonstration events.
    """
    disrupted_map = {disrupted_supplier_id: int(delay_days)}

    # Run baseline hybrid recovery with disruption active
    agent_res = run_procurement_agent(
        inventory_df=inventory_df,
        suppliers_df=suppliers_df,
        sales_history_df=sales_history_df,
        available_budget=budget,
        disrupted_suppliers=disrupted_map,
        transfer_cost_per_unit=transfer_cost_per_unit,
        enable_transfers=True,
    )

    enriched = agent_res["enriched_df"]
    critical_items = enriched[enriched["Risk_Status"] == "Critical"].copy()
    affected_products = critical_items["Product_Name"].unique().tolist()
    affected_branches = critical_items["Store_ID"].unique().tolist()

    # Highlight specific supplier disruption name
    sup_match = suppliers_df.loc[suppliers_df["Supplier_ID"] == disrupted_supplier_id, "Supplier_Name"]
    disrupted_name = str(sup_match.iloc[0]) if not sup_match.empty else disrupted_supplier_id

    # Compute total stockout exposure across critical items
    critical_exposure = round(float(critical_items["Stockout_Exposure_Value"].sum()), 2)
    expiry_exposure = round(sum(m["Waste_Exposure"] for m in agent_res["markdown_actions"]), 2)

    # Compare 3 Crisis Recovery Strategies explicitly
    # Strategy 1: Emergency Suppliers Only (No Transfers)
    no_xfer_res = run_procurement_agent(
        inventory_df=inventory_df,
        suppliers_df=suppliers_df,
        sales_history_df=sales_history_df,
        available_budget=budget,
        disrupted_suppliers=disrupted_map,
        transfer_cost_per_unit=transfer_cost_per_unit,
        enable_transfers=False,
    )

    # Strategy 2: Wait for Primary Supplier (Do Nothing / Standard Delay)
    total_unmitigated_loss = round(critical_exposure + expiry_exposure * 0.7, 2)

    # Strategy 3: Autonomous Hybrid Recovery (Transfers + Emergency Backup + Markdowns)
    fin_hybrid = agent_res["financial_summary"]
    fin_no_xfer = no_xfer_res["financial_summary"]

    hybrid_units_secured = sum(t["Transfer_Qty"] for t in agent_res["transfers"]) + sum(
        r["Order_Qty"] for r in agent_res["recommendations"]
    )
    no_xfer_units_secured = sum(r["Order_Qty"] for r in no_xfer_res["recommendations"])

    strategies = [
        {
            "Strategy": "Wait for Delayed Primary Supplier",
            "Expected_Cost": 0.0,
            "Units_Secured": 0,
            "Max_Recovery_Days": int(delay_days + 2),
            "Losses_Avoided": 0.0,
            "Net_Outcome": f"Severe stockouts across {', '.join(affected_branches[:2])}; ~{format_inr(total_unmitigated_loss, 2)} projected exposure.",
            "Feasibility": "High Risk (Unacceptable)",
        },
        {
            "Strategy": "Emergency Vendor Procurement Only",
            "Expected_Cost": fin_no_xfer["total_committed"],
            "Units_Secured": int(no_xfer_units_secured),
            "Max_Recovery_Days": max([r["Delivery_Days"] for r in no_xfer_res["recommendations"]], default=2),
            "Losses_Avoided": fin_no_xfer["est_sales_protected"],
            "Net_Outcome": (
                f"Purchases {int(no_xfer_units_secured)} units via emergency vendors; "
                f"defers {len(no_xfer_res['deferred_orders'])} item(s) under {format_inr(budget)} cap."
            ),
            "Feasibility": "Moderate (Higher Cost)",
        },
        {
            "Strategy": "Hybrid Transfer + Emergency Backup + Markdowns (Recommended)",
            "Expected_Cost": fin_hybrid["total_committed"],
            "Units_Secured": int(hybrid_units_secured),
            "Max_Recovery_Days": 1 if agent_res["transfers"] else 2,
            "Losses_Avoided": round(fin_hybrid["est_sales_protected"] + fin_hybrid["expiry_recovery_est"], 2),
            "Net_Outcome": (
                f"Redistributes {int(sum(t['Transfer_Qty'] for t in agent_res['transfers']))} excess branch units in 24h, "
                f"orders {int(sum(r['Order_Qty'] for r in agent_res['recommendations']))} urgent units within budget, "
                f"and triggers {len(agent_res['markdown_actions'])} expiry markdowns."
            ),
            "Feasibility": "Optimal (Recommended)",
        },
    ]

    # Severity assessment (threshold scaled consistently for INR)
    n_crit = len(critical_items)
    if n_crit >= 4 or critical_exposure >= (1500.0 * USD_TO_INR):
        severity = "CRITICAL — Level 1 Supply Disruption"
    elif n_crit >= 2:
        severity = "HIGH — Multi-SKU Replenishment Alert"
    else:
        severity = "MODERATE — Localized Stock Watch"

    # Simulated timestamped demonstration timeline
    first_crit = critical_items.iloc[0] if not critical_items.empty else None
    xfer_msg = (
        f"Transferable surplus verified at {agent_res['transfers'][0]['From_Store']}: "
        f"{int(agent_res['transfers'][0]['Transfer_Qty'])} units of {agent_res['transfers'][0]['Product_Name']} "
        f"available for 1-day dispatch ({format_inr(agent_res['transfers'][0]['Transfer_Cost'], 2)})."
        if agent_res["transfers"]
        else "No cross-store surplus exceeded safety thresholds; routing directly to supplier quotes."
    )
    exp_msg = (
        f"Expiry risk flagged on {agent_res['markdown_actions'][0]['Product_Name']} at "
        f"{agent_res['markdown_actions'][0]['Store_ID']} ({agent_res['markdown_actions'][0]['Units_At_Risk']} units); "
        f"replenishment blocked & {agent_res['markdown_actions'][0]['Recommended_Discount_Pct']}% markdown advised."
        if agent_res["markdown_actions"]
        else "No acute short-term expiry risks detected."
    )

    timeline = [
        {
            "Time": "[10:01]",
            "Event": "Critical inventory shortage detected",
            "Detail": (
                f"{n_crit} critical SKU-branch shortages identified; most urgent: "
                f"{first_crit['Product_Name']} at {first_crit['Store_ID']} ({first_crit['Days_Remaining']:.1f}d cover)."
                if first_crit is not None
                else "Inventory scan completed."
            ),
            "Mode": "Simulated Demo Event",
        },
        {
            "Time": "[10:02]",
            "Event": "Supplier delivery delay identified",
            "Detail": f"{disrupted_name} ({disrupted_supplier_id}) flagged with +{delay_days}-day disruption penalty.",
            "Mode": "Simulated Demo Event",
        },
        {
            "Time": "[10:03]",
            "Event": "Alternative branch stock checked",
            "Detail": xfer_msg,
            "Mode": "Simulated Demo Event",
        },
        {
            "Time": "[10:04]",
            "Event": "Emergency suppliers compared",
            "Detail": (
                f"Evaluated backup vendors (including MetroExpress Wholesale) across price, speed, reliability, and MOQ; "
                f"{len(agent_res['recommendations'])} PO items fit within {format_inr(budget, 2)} budget."
            ),
            "Mode": "Simulated Demo Event",
        },
        {
            "Time": "[10:05]",
            "Event": "Expiry & waste guard applied",
            "Detail": exp_msg,
            "Mode": "Simulated Demo Event",
        },
        {
            "Time": "[10:06]",
            "Event": "Recovery plan generated",
            "Detail": (
                f"Total plan cost {format_inr(fin_hybrid['total_committed'], 2)} / {format_inr(budget, 2)} budget; "
                f"est. {format_inr(fin_hybrid['est_sales_protected'] + fin_hybrid['expiry_recovery_est'], 2)} losses/waste mitigated. "
                "Awaiting manager approval."
            ),
            "Mode": "Simulated Demo Event",
        },
    ]

    return {
        "severity": severity,
        "affected_products": affected_products,
        "affected_branches": affected_branches,
        "disrupted_supplier": f"{disrupted_name} ({disrupted_supplier_id}, +{delay_days}d delay)",
        "critical_items_df": critical_items,
        "strategies": strategies,
        "recommended_strategy": "Hybrid Transfer + Emergency Backup + Markdowns",
        "expected_cost": fin_hybrid["total_committed"],
        "potential_losses_avoided": round(fin_hybrid["est_sales_protected"] + fin_hybrid["expiry_recovery_est"], 2),
        "transfer_savings": fin_hybrid["transfer_savings"],
        "transfers": agent_res["transfers"],
        "recommendations": agent_res["recommendations"],
        "deferred_orders": agent_res["deferred_orders"],
        "markdown_actions": agent_res["markdown_actions"],
        "financial_summary": fin_hybrid,
        "timeline": timeline,
    }
