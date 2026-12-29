"""Streamlit page renderers for SupplyGuard AI (Clean Vendor-Facing UI, Backend 9-Stage Logic Preserved)."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.crisis_engine import simulate_crisis
from modules.currency import DEFAULT_BUDGET_INR, USD_TO_INR, format_inr
from modules.forecasting_engine import forecast_product_demand, get_demand_trends
from modules.inventory_engine import (
    detect_inventory_anomalies,
    get_inventory_status,
    identify_overstock,
    identify_stockout_risk,
    load_and_validate_inventory,
)
from modules.mobile_notification_service import (
    build_po_lifecycle_event,
    dispatch_mobile_events,
    get_provider_config,
    load_mobile_history,
    load_owner_settings,
    mask_phone,
    save_owner_settings,
    send_test_mobile_notification,
    send_verification_otp,
    verify_owner_otp,
)
from modules.procurement_agent import check_cross_store_inventory, run_procurement_agent
from modules.purchase_order import export_po_pdf, generate_purchase_order, update_po_status
from modules.simulation_engine import compare_procurement_strategies, run_time_machine
from modules.smartscan_engine import (
    confirm_checkout_sale,
    decode_barcode_image,
    generate_demo_qr_png,
    lookup_product,
    persist_inventory,
    prioritize_inventory,
    validate_cart_addition,
)
from modules.store_health_engine import (
    annotate_batches,
    build_store_comparison_table,
    classify_store_products,
    compute_smart_transfers,
    compute_store_health_summary,
    execute_smart_transfer,
    save_alerts_history,
    save_batches,
    sync_batches_with_inventory,
)
from modules.supplier_engine import compare_suppliers
from modules.ui_theme import (
    render_kpi_grid,
    render_page_header,
    render_section_header,
    style_plotly,
)


RISK_COLORS = {
    "Critical": "#FF5B69",
    "High": "#FB923C",
    "Healthy": "#00E58A",
    "Overstock": "#FFB547",
}

PRIORITY_COLORS = {
    "OUT OF STOCK": "#FF5B69",
    "CRITICAL": "#FF5B69",
    "LOW STOCK": "#FB923C",
    "HEALTHY": "#00E58A",
    "OVERSTOCK": "#FFB547",
}


def _priority_badge_cls(tier: str) -> str:
    """Map exact 5-tier inventory priority label to CSS badge class."""
    t = str(tier).upper()
    if t in ("OUT OF STOCK", "CRITICAL"):
        return "sg-badge-critical"
    if t == "LOW STOCK":
        return "sg-badge-low"
    if t == "OVERSTOCK":
        return "sg-badge-overstock"
    return "sg-badge-healthy"


GREEN_TREND_PALETTE = ["#00E58A", "#69F0AE", "#2DD4BF", "#FFB547", "#38BDF8"]


def log_agent_activity(action: str, detail: str, status: str = "Completed") -> None:
    """Append an event to the session activity log."""
    logs: List[Dict[str, str]] = st.session_state.setdefault("agent_logs", [])
    logs.insert(
        0,
        {
            "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "Action": action,
            "Detail": detail,
            "Status": status,
        },
    )
    st.session_state["agent_logs"] = logs[:30]


def _get_live_analysis() -> Dict[str, Any]:
    """Run (or reuse cached) 9-stage backend procurement workflow on current session state."""
    inv_df = st.session_state["inventory_df"]
    sup_df = st.session_state["suppliers_df"]
    sal_df = st.session_state["sales_history_df"]
    budget = float(st.session_state.get("available_budget", DEFAULT_BUDGET_INR))
    weights = st.session_state.get("supplier_weights", {"delivery": 0.35, "reliability": 0.35, "price": 0.30})
    disrupted = st.session_state.get("disrupted_suppliers", {})
    cached = st.session_state.get("_cached_agent_out")
    if cached is not None and not disrupted and weights == {"delivery": 0.35, "reliability": 0.35, "price": 0.30}:
        return cached
    return run_procurement_agent(
        inventory_df=inv_df,
        suppliers_df=sup_df,
        sales_history_df=sal_df,
        available_budget=budget,
        supplier_weights=weights,
        disrupted_suppliers=disrupted,
    )


def _trigger_po_mobile_alert(po: Dict[str, Any], action_label: str) -> None:
    """Dispatch automatic WhatsApp/mobile notification when a PO is created or status changes."""
    owner_cfg = st.session_state.get("owner_notification_settings") or load_owner_settings()
    if not owner_cfg.get("Phone_Verified") or not owner_cfg.get("Notify_PO", True):
        return
    ev = build_po_lifecycle_event(po, action_label)
    hist = st.session_state.get("mobile_notifications_history", [])
    updated_hist, dispatched = dispatch_mobile_events(
        [ev],
        owner_settings=owner_cfg,
        history=hist,
        persist=True,
    )
    st.session_state["mobile_notifications_history"] = updated_hist
    if dispatched:
        rec = dispatched[0]
        if rec["Status"] in ("Sent", "Delivered"):
            st.toast(f"WhatsApp PO update sent ({po['PO_ID']} · {action_label})", icon="📱")
        elif rec["Mode"] == "DEMO MODE":
            st.toast(f"DEMO MODE mobile notification simulated ({po['PO_ID']} · {action_label})", icon="📱")


def _fx_caption() -> None:
    """Show transparent exchange-rate assumption caption for demo data."""
    st.caption(
        f"Currency: Indian Rupee (₹ INR). Sample store data uses 1 USD = ₹{USD_TO_INR:.2f} INR; "
        "uploaded files are processed directly in INR."
    )


# ---------------------------------------------------------------------------
# SECTION 1: COMMAND CENTER
# ---------------------------------------------------------------------------
def _ack_single_alert(alert_id: str) -> None:
    """Callback to mark one alert as Read/Acknowledged and persist to CSV."""
    alerts = st.session_state.get("smart_alerts", [])
    for a in alerts:
        if a.get("Alert_ID") == alert_id:
            a["Status"] = "Acknowledged"
            break
    save_alerts_history(alerts)


def _ack_all_alerts() -> None:
    """Callback to mark all unread alerts as Read/Acknowledged and persist to CSV."""
    alerts = st.session_state.get("smart_alerts", [])
    for a in alerts:
        if a.get("Status") == "Active":
            a["Status"] = "Acknowledged"
    save_alerts_history(alerts)


def _queue_page_sound(kind: str) -> None:
    """Queue a sound event for next rerun if sound alerts are enabled (or explicit test)."""
    seq = int(st.session_state.get("sound_seq", 0)) + 1
    st.session_state["sound_seq"] = seq
    st.session_state["queued_sound_event"] = {"id": f"snd-{seq}", "kind": kind}


def _render_owner_notification_settings() -> None:
    """Clean Owner Mobile (+91) OTP verification, channel status & alert preference controls."""
    owner_cfg: Dict[str, Any] = st.session_state.setdefault("owner_notification_settings", load_owner_settings())
    prov_cfg = get_provider_config()

    if prov_cfg["is_demo_mode"]:
        st.info(
            "**DEMO MODE (API Credentials Not Set):** Simulated WhatsApp/SMS messages are generated below. "
            "No real WhatsApp or SMS is sent until `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, and `MSG91_AUTH_KEY` are configured in environment variables."
        )

    is_verified = bool(owner_cfg.get("Phone_Verified") and owner_cfg.get("Phone_Number"))
    ver_badge = (
        f'<span class="sg-badge sg-badge-healthy">VERIFIED · {html.escape(mask_phone(owner_cfg.get("Phone_Number", "")))}</span>'
        if is_verified
        else '<span class="sg-badge sg-badge-critical">UNVERIFIED · NO REAL ALERTS SENT</span>'
    )
    wa_badge = (
        '<span class="sg-badge sg-badge-healthy">WhatsApp: LIVE API</span>'
        if prov_cfg["whatsapp_configured"]
        else '<span class="sg-badge sg-badge-yellow">WhatsApp: DEMO MODE</span>'
    )
    sms_badge = (
        '<span class="sg-badge sg-badge-healthy">MSG91 SMS: LIVE API</span>'
        if prov_cfg["sms_configured"]
        else '<span class="sg-badge sg-badge-yellow">MSG91 SMS: DEMO MODE</span>'
    )
    st.markdown(
        f'<div style="display:flex; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.55rem;">{ver_badge}{wa_badge}{sms_badge}</div>',
        unsafe_allow_html=True,
    )

    otp_notice = st.session_state.pop("otp_notice", None)
    if otp_notice:
        kind, msg = otp_notice
        getattr(st, kind)(msg)

    test_notice = st.session_state.pop("mobile_test_notice", None)
    if test_notice:
        kind, msg = test_notice
        getattr(st, kind)(msg)

    with st.container(border=True):
        c_n, c_p = st.columns([1.0, 1.35], gap="small")
        with c_n:
            owner_name = st.text_input(
                "Owner Name",
                value=str(owner_cfg.get("Owner_Name", "Store Owner")),
                key="owner_cfg_name",
            )
        with c_p:
            phone_input = st.text_input(
                "Indian Mobile Number (+91)",
                value=str(owner_cfg.get("Phone_Number", "")),
                placeholder="+91 9876543210",
                key="owner_cfg_phone",
            )

        b_otp, b_test = st.columns(2, gap="small")
        with b_otp:
            otp_btn_lbl = "Update Number & Send OTP" if is_verified else "Send Verification OTP"
            if st.button(otp_btn_lbl, key="btn_send_owner_otp", type="primary", width="stretch"):
                res = send_verification_otp(phone_input)
                if not res["ok"]:
                    st.session_state["otp_notice"] = ("error", res["message"])
                else:
                    st.session_state["otp_challenge"] = res["otp_state"]
                    # Reset verification if owner initiates number change
                    owner_cfg["Owner_Name"] = owner_name.strip() or "Store Owner"
                    owner_cfg["Phone_Number"] = res["phone"]
                    owner_cfg["Phone_Verified"] = False
                    owner_cfg["Verified_At"] = ""
                    st.session_state["owner_notification_settings"] = save_owner_settings(owner_cfg)
                    st.session_state["otp_notice"] = ("info", res["message"])
                st.rerun()
        with b_test:
            if st.button("Send Test Notification", key="btn_send_test_mobile", width="stretch"):
                hist = st.session_state.get("mobile_notifications_history", [])
                new_hist, dispatched, t_msg = send_test_mobile_notification(owner_cfg, hist, persist=True)
                st.session_state["mobile_notifications_history"] = new_hist
                if not dispatched:
                    st.session_state["mobile_test_notice"] = ("warning", t_msg)
                elif dispatched[0]["Status"] == "Failed":
                    st.session_state["mobile_test_notice"] = ("error", t_msg)
                elif dispatched[0]["Mode"] == "DEMO MODE":
                    st.session_state["mobile_test_notice"] = ("info", t_msg)
                else:
                    st.session_state["mobile_test_notice"] = ("success", t_msg)
                st.rerun()

        challenge = st.session_state.get("otp_challenge")
        if challenge:
            if challenge.get("mode") == "DEMO MODE" and challenge.get("demo_otp"):
                st.warning(
                    f"**DEMO MODE Simulated OTP:** `{challenge['demo_otp']}` for `{challenge['phone']}` "
                    "(Provider credentials unavailable; enter this code below to complete demo verification)."
                )
            v_col1, v_col2 = st.columns([1.4, 1.0], gap="small", vertical_alignment="bottom")
            with v_col1:
                entered_otp = st.text_input("Enter 6-Digit OTP", max_chars=6, key="owner_otp_entry")
            with v_col2:
                if st.button("Verify OTP", key="btn_verify_owner_otp", type="primary", width="stretch"):
                    ok, v_msg = verify_owner_otp(challenge, entered_otp)
                    if ok:
                        owner_cfg["Owner_Name"] = owner_name.strip() or "Store Owner"
                        owner_cfg["Phone_Number"] = challenge["phone"]
                        owner_cfg["Phone_Verified"] = True
                        owner_cfg["Verified_At"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        st.session_state["owner_notification_settings"] = save_owner_settings(owner_cfg)
                        st.session_state["otp_challenge"] = None
                        st.session_state["otp_notice"] = ("success", v_msg + " Automatic mobile alerts enabled.")
                        log_agent_activity("Owner Mobile Verified", f"Verified {mask_phone(challenge['phone'])} for WhatsApp & SMS alerts.")
                    else:
                        st.session_state["otp_notice"] = ("error", v_msg)
                    st.rerun()

    with st.expander("Notification Channels & Alert Preferences", expanded=False):
        c_ch1, c_ch2, c_ch3 = st.columns(3, gap="small")
        with c_ch1:
            wa_opt_in = st.checkbox("WhatsApp Opt-In Consent", value=bool(owner_cfg.get("WhatsApp_Opt_In", True)), key="pref_wa_optin")
        with c_ch2:
            wa_en = st.checkbox("WhatsApp Primary Channel", value=bool(owner_cfg.get("WhatsApp_Enabled", True)), key="pref_wa_en")
        with c_ch3:
            sms_en = st.checkbox("MSG91 SMS Critical Backup", value=bool(owner_cfg.get("SMS_Fallback_Enabled", True)), key="pref_sms_en")

        p1, p2 = st.columns(2, gap="small")
        with p1:
            n_exp = st.checkbox("Expiry <= 7d & Expired Alerts", value=bool(owner_cfg.get("Notify_Expiry", True)), key="pref_n_exp")
            n_oos = st.checkbox("Out-of-Stock Alerts (0 units)", value=bool(owner_cfg.get("Notify_Stockout", True)), key="pref_n_oos")
            n_crit = st.checkbox("Critical & Low Stock Alerts", value=bool(owner_cfg.get("Notify_Critical", True)), key="pref_n_crit")
            n_over = st.checkbox("Overstock Alerts", value=bool(owner_cfg.get("Notify_Overstock", True)), key="pref_n_over")
        with p2:
            n_proc = st.checkbox("Urgent Procurement Plans", value=bool(owner_cfg.get("Notify_Procurement", True)), key="pref_n_proc")
            n_po = st.checkbox("PO Created / Approved / Rejected", value=bool(owner_cfg.get("Notify_PO", True)), key="pref_n_po")
            n_xfer = st.checkbox("Branch Stock Transfer Alerts", value=bool(owner_cfg.get("Notify_Transfer", True)), key="pref_n_xfer")

        if st.button("Save Notification Preferences", key="btn_save_owner_prefs", width="stretch"):
            owner_cfg.update({
                "Owner_Name": owner_name.strip() or "Store Owner",
                "WhatsApp_Opt_In": wa_opt_in,
                "WhatsApp_Enabled": wa_en,
                "SMS_Fallback_Enabled": sms_en,
                "Notify_Expiry": n_exp,
                "Notify_Stockout": n_oos,
                "Notify_Critical": n_crit,
                "Notify_Overstock": n_over,
                "Notify_Procurement": n_proc,
                "Notify_PO": n_po,
                "Notify_Transfer": n_xfer,
            })
            st.session_state["owner_notification_settings"] = save_owner_settings(owner_cfg)
            st.session_state["otp_notice"] = ("success", "Owner notification preferences saved.")
            st.rerun()


def _render_mobile_delivery_log() -> None:
    """Compact delivery log showing WhatsApp / SMS statuses & exact DEMO MODE previews."""
    hist: List[Dict[str, Any]] = st.session_state.get("mobile_notifications_history", [])
    sent_cnt = sum(1 for h in hist if h.get("Status") in ("Sent", "Delivered"))
    fail_cnt = sum(1 for h in hist if h.get("Status") == "Failed")
    demo_cnt = sum(1 for h in hist if h.get("Status") == "Demo Simulated")
    st.caption(
        f"Total Logs: **{len(hist)}** · Live Sent/Delivered: **{sent_cnt}** · "
        f"Failed: **{fail_cnt}** · Demo Simulated: **{demo_cnt}**"
    )
    st.caption(
        "Background reach when browser is closed: run `python monitor_worker.py` with `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, and `MSG91_AUTH_KEY` set."
    )
    if not hist:
        st.info("No mobile notifications dispatched yet. Verify your +91 mobile number in Owner Notification Settings to trigger automatic alerts.")
        return

    latest = hist[0]
    status_badge_cls = (
        "sg-badge-healthy" if latest["Status"] in ("Sent", "Delivered")
        else ("sg-badge-critical" if latest["Status"] == "Failed" else "sg-badge-yellow")
    )
    st.markdown(
        f"""
        <div class="sg-card" style="padding:0.72rem 0.9rem; margin-bottom:0.5rem; border-left:3px solid #00E58A;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.3rem;">
                <span class="sg-badge {status_badge_cls}">{html.escape(str(latest['Status']).upper())} · {html.escape(str(latest['Channel']))}</span>
                <span style="color:#A5B9AD; font-size:0.72rem;">{html.escape(str(latest['Created_At']))} · {html.escape(str(latest['Mode']))}</span>
            </div>
            <pre style="white-space:pre-wrap; font-family:inherit; font-size:0.78rem; color:#F0FFF6; margin:0.4rem 0 0.25rem 0;">{html.escape(str(latest['Message_Text']))}</pre>
            <div style="color:#A5B9AD; font-size:0.72rem;">{html.escape(str(latest.get('Error_Detail') or ('Message ID: ' + str(latest.get('Provider_Message_ID', '')))))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    h_df = pd.DataFrame(hist[:25])
    st.dataframe(
        h_df[["Notification_ID", "Channel", "Status", "Mode", "Product_Name", "Store_ID", "Updated_At"]],
        width="stretch",
        hide_index=True,
        column_config={
            "Notification_ID": st.column_config.TextColumn("ID"),
            "Updated_At": st.column_config.TextColumn("Timestamp"),
        },
    )


def render_command_center() -> None:
    agent_out = _get_live_analysis()
    enriched = agent_out["enriched_df"]
    fin = agent_out["financial_summary"]
    sal_df = st.session_state["sales_history_df"]
    inv_df = st.session_state["inventory_df"]
    pos: List[Dict[str, Any]] = st.session_state.get("purchase_orders", [])
    txns: List[Dict[str, Any]] = st.session_state.get("smartscan_transactions", [])

    n_branches = int(enriched["Store_ID"].nunique())
    last_upd = st.session_state.get("last_inventory_update", "Just now")
    render_page_header(
        "Inventory Command Dashboard",
        "Executive view of store inventory value, priority shortages, pending purchase orders, and restock budget.",
        status_text=f"Store Monitor Active · {n_branches} Branches",
        status_kind="healthy",
    )
    st.caption(
        f"Last inventory update: {last_upd} · Active data source: {st.session_state.get('data_source_label', 'Demo Dataset')}"
    )

    prioritized = prioritize_inventory(inv_df, sales_history_df=sal_df)
    total_products = int(enriched["Product_ID"].nunique())
    total_units = int(enriched["Current_Stock"].sum())
    total_value = float(enriched["Inventory_Value"].sum())
    out_of_stock_count = int((prioritized["Priority_Tier"] == "OUT OF STOCK").sum())
    critical_count = int(prioritized["Priority_Tier"].isin(["OUT OF STOCK", "CRITICAL"]).sum())
    overstock_count = int(enriched["Overstock_Flag"].sum())
    pending_po_count = sum(1 for p in pos if p["Status"] in ("Pending", "Pending Manager Approval"))
    approved_po_count = sum(1 for p in pos if p["Status"] == "Approved")
    budget = float(st.session_state.get("available_budget", DEFAULT_BUDGET_INR))

    render_kpi_grid(
        [
            {
                "label": "Total Products",
                "value": f"{total_products}",
                "delta": f"{total_units:,} total units in stock",
                "accent": "#69F0AE",
                "icon": "box",
            },
            {
                "label": "Total Inventory Value",
                "value": format_inr(total_value),
                "delta": "Current stock at cost",
                "accent": "#00E58A",
                "icon": "rupee",
            },
            {
                "label": "Critical Stock Items",
                "value": f"{critical_count}",
                "delta": f"{out_of_stock_count} out of stock · urgent restock",
                "accent": "#FF5B69",
                "icon": "alert",
            },
            {
                "label": "Overstocked Products",
                "value": f"{overstock_count}",
                "delta": f"{int(enriched['Excess_Units'].sum()):,} excess units",
                "accent": "#FFB547",
                "icon": "layers",
            },
            {
                "label": "Pending Purchase Orders",
                "value": f"{pending_po_count}",
                "delta": f"{approved_po_count} approved · {len(pos)} total",
                "accent": "#FFB547",
                "icon": "clock",
            },
            {
                "label": "Budget Utilization",
                "value": f"{fin['budget_utilization_pct']:.0f}%",
                "delta": f"{format_inr(fin['total_committed'])} of {format_inr(budget)}",
                "accent": "#00E58A",
                "icon": "wallet",
            },
        ],
        columns=6,
    )

    classified = st.session_state.get("classified_store_df")
    if classified is None or classified.empty:
        classified = classify_store_products(inv_df, sal_df, st.session_state.get("batches_df"))
    batches_df = st.session_state.get("batches_df", pd.DataFrame())

    # -----------------------------------------------------------------------
    # STORE-WISE INVENTORY HEALTH (STORE_A vs STORE_B)
    # -----------------------------------------------------------------------
    render_section_header(
        "Store-wise Inventory Health",
        "Independent health breakdown across STORE_A and STORE_B · Synthetic batch dates labeled DEMO DATA",
    )
    store_summaries = compute_store_health_summary(classified)
    if store_summaries:
        s_cols = st.columns(min(2, len(store_summaries)), gap="medium")
        for idx, sid in enumerate(sorted(store_summaries.keys())[:2]):
            sm = store_summaries[sid]
            with s_cols[idx]:
                st.markdown(
                    f"""
                    <div class="sg-card" style="border-left: 3px solid #00E58A; margin-bottom:0.55rem;">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.55rem;">
                            <div>
                                <span class="sg-badge sg-badge-healthy">{html.escape(sid)}</span>
                                <strong style="color:#F0FFF6; font-size:0.98rem; margin-left:0.45rem;">{sm['Total_Products']} Products · {sm['Total_Units']:,} Units</strong>
                            </div>
                            <span class="sg-mono" style="color:#69F0AE; font-size:0.9rem; font-weight:700;">{format_inr(sm['Inventory_Value'])}</span>
                        </div>
                        <div style="display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap:0.45rem; font-size:0.78rem;">
                            <div style="background:rgba(251,146,60,0.10); border:1px solid rgba(251,146,60,0.32); border-radius:8px; padding:0.42rem 0.5rem;">
                                <div style="color:#FDBA74; font-weight:600;">Critical Stock</div>
                                <div class="sg-mono" style="font-size:1.05rem; font-weight:700; color:#F0FFF6;">{sm['Critical_Stock']}</div>
                                <div style="color:#A5B9AD; font-size:0.70rem;">{sm['Low_Stock']} low stock</div>
                            </div>
                            <div style="background:rgba(250,204,21,0.10); border:1px solid rgba(250,204,21,0.32); border-radius:8px; padding:0.42rem 0.5rem;">
                                <div style="color:#FDE047; font-weight:600;">Expiring Soon</div>
                                <div class="sg-mono" style="font-size:1.05rem; font-weight:700; color:#F0FFF6;">{sm['Expiring_Soon']}</div>
                                <div style="color:#FF8E98; font-size:0.70rem;">{sm['Expired']} expired batch</div>
                            </div>
                            <div style="background:rgba(250,204,21,0.08); border:1px solid rgba(250,204,21,0.28); border-radius:8px; padding:0.42rem 0.5rem;">
                                <div style="color:#FDE047; font-weight:600;">Overstock</div>
                                <div class="sg-mono" style="font-size:1.05rem; font-weight:700; color:#F0FFF6;">{sm['Overstocked']}</div>
                                <div style="color:#A5B9AD; font-size:0.70rem;">{sm['Healthy']} healthy SKUs</div>
                            </div>
                            <div style="background:rgba(56,189,248,0.10); border:1px solid rgba(56,189,248,0.32); border-radius:8px; padding:0.42rem 0.5rem;">
                                <div style="color:#7DD3FC; font-weight:600;">High Demand</div>
                                <div class="sg-mono" style="font-size:1.05rem; font-weight:700; color:#F0FFF6;">{sm['High_Demand']}</div>
                                <div style="color:#69F0AE; font-size:0.70rem;">{sm['Low_Usage']} low usage</div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with st.expander("Store Comparison View (STORE_A vs STORE_B · Stock, Sales Velocity & Status)", expanded=False):
            comp_tbl = build_store_comparison_table(classified)
            st.dataframe(comp_tbl, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # ATTENTION REQUIRED + OWNER MOBILE NOTIFICATIONS | TOP PRIORITY PRODUCTS
    # -----------------------------------------------------------------------
    col_alert, col_top = st.columns([1.05, 1.30], gap="medium")
    with col_alert:
        render_section_header("Notification & Mobile Alert Center", "In-app chimes + automated +91 WhatsApp & MSG91 SMS alerts")
        t_inapp, t_owner, t_moblog = st.tabs([
            "In-App Alerts",
            "Owner Notification Settings",
            "Mobile Delivery Log",
        ])

        with t_inapp:
            sound_on = bool(st.session_state.get("sound_enabled", False))
            aud1, aud2, aud3 = st.columns([1.45, 1.05, 1.15], gap="small", vertical_alignment="center")
            with aud1:
                if sound_on:
                    st.caption("🔊 Audible Alerts: **Enabled** (Urgent, Low Stock & Success chimes active)")
                else:
                    st.caption("🔇 Audio muted by browser policy — click **Enable Sound** to allow chimes.")
            with aud2:
                if sound_on:
                    if st.button("Disable Sound", key="cmd_sound_off", width="stretch"):
                        st.session_state["sound_enabled"] = False
                        st.rerun()
                else:
                    if st.button("Enable Sound", key="cmd_sound_on", type="primary", width="stretch"):
                        st.session_state["sound_enabled"] = True
                        st.session_state["request_desktop_perm"] = True
                        _queue_page_sound("test")
                        st.rerun()
            with aud3:
                if st.button("Test Sound", key="cmd_test_sound", width="stretch"):
                    if not sound_on:
                        st.session_state["sound_enabled"] = True
                    _queue_page_sound("urgent")
                    st.rerun()

            alerts_list: List[Dict[str, Any]] = st.session_state.get("smart_alerts", [])
            f_a1, f_a2 = st.columns([1.4, 1.0], gap="small", vertical_alignment="center")
            with f_a1:
                alert_view = st.selectbox(
                    "Alert Filter",
                    ["Unread Alerts", "All Alerts (History)", "Read Alerts", "Resolved"],
                    key="cmd_alert_filter",
                    label_visibility="collapsed",
                )
            with f_a2:
                active_cnt = sum(1 for a in alerts_list if a["Status"] == "Active")
                st.button(
                    f"Mark All Read ({active_cnt})",
                    key="btn_ack_all_alerts",
                    width="stretch",
                    disabled=(active_cnt == 0),
                    on_click=_ack_all_alerts,
                )

            if alert_view == "Unread Alerts":
                shown_alerts = [a for a in alerts_list if a["Status"] == "Active"]
            elif alert_view == "Read Alerts":
                shown_alerts = [a for a in alerts_list if a["Status"] == "Acknowledged"]
            elif alert_view == "Resolved":
                shown_alerts = [a for a in alerts_list if a["Status"] == "Resolved"]
            else:
                shown_alerts = alerts_list

            if not shown_alerts:
                st.success("No matching alerts in this view.")
            else:
                for al in shown_alerts[:5]:
                    cat_u = al["Category"].upper()
                    if cat_u in ("EXPIRED PRODUCT", "STOCKOUT ALERT", "EXPIRED", "OUT OF STOCK") or al["Severity"] == "URGENT":
                        b_cls, b_col = "sg-badge-critical", "#FF5B69"
                    elif cat_u in ("CRITICAL STOCK", "LOW STOCK"):
                        b_cls, b_col = "sg-badge-orange", "#FB923C"
                    elif "EXPIR" in cat_u or "OVERSTOCK" in cat_u:
                        b_cls, b_col = "sg-badge-yellow", "#FACC15"
                    elif "HIGH DEMAND" in cat_u:
                        b_cls, b_col = "sg-badge-blue", "#38BDF8"
                    else:
                        b_cls, b_col = "sg-badge-healthy", "#00E58A"

                    read_lbl = "Unread" if al["Status"] == "Active" else ("Read" if al["Status"] == "Acknowledged" else "Resolved")
                    reason_txt = al.get("Reason") or al.get("Detail_Info", "")
                    ts_txt = al.get("Updated_At") or al.get("Created_At", "")

                    c_al_card, c_al_btn = st.columns([3.7, 1.0], gap="small", vertical_alignment="center")
                    with c_al_card:
                        st.markdown(
                            f"""
                            <div class="sg-alert-card" style="border-left: 3px solid {b_col}; margin-bottom:0.42rem;">
                                <span class="sg-badge {b_cls}">{html.escape(al['Category'])}</span>
                                <span style="color:#A5B9AD; font-size:0.72rem; margin-left:0.35rem;">{html.escape(al['Severity'])} · {read_lbl} · {html.escape(str(ts_txt))}</span>
                                <div style="margin-top:0.2rem; font-size:0.88rem; color:#F0FFF6; font-weight:600;">
                                    {html.escape(al['Product_Name'])} ({html.escape(al['Store_ID'])}) · Affected Qty: {int(al['Quantity_Affected'])}
                                </div>
                                <div style="color:#A5B9AD; font-size:0.78rem;">{html.escape(reason_txt)}</div>
                                <div style="color:#69F0AE; font-size:0.76rem; margin-top:0.15rem;">Recommended: {html.escape(al['Recommended_Action'])}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with c_al_btn:
                        if al["Status"] == "Active":
                            st.button(
                                "Mark Read",
                                key=f"cmd_ack_{al['Alert_ID']}",
                                width="stretch",
                                help="Mark this notification as Read",
                                on_click=_ack_single_alert,
                                args=(al["Alert_ID"],),
                            )
                        else:
                            st.caption(read_lbl)

        with t_owner:
            _render_owner_notification_settings()

        with t_moblog:
            _render_mobile_delivery_log()

    with col_top:
        render_section_header("Top Priority Products", "Sorted by stockout & expiry priority across all stores")
        top_src = prioritized.head(7).copy()
        status_lookup = classified.set_index(["Product_ID", "Store_ID"])["Status_Badges"].to_dict()
        top_src["Signals"] = [
            status_lookup.get((r.Product_ID, r.Store_ID), r.Priority_Tier)
            for r in top_src.itertuples(index=False)
        ]
        top_src["Exposure"] = top_src["Stockout_Exposure_Value"].map(lambda v: format_inr(v, 2))
        st.dataframe(
            top_src[
                [
                    "Priority_Tier",
                    "Product_Name",
                    "Store_ID",
                    "Current_Stock",
                    "Days_Remaining",
                    "Signals",
                    "Exposure",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "Priority_Tier": st.column_config.TextColumn("Priority"),
                "Product_Name": st.column_config.TextColumn("Product"),
                "Store_ID": st.column_config.TextColumn("Branch"),
                "Current_Stock": st.column_config.NumberColumn("Stock", format="%d"),
                "Days_Remaining": st.column_config.NumberColumn("Days Left", format="%.1f"),
                "Signals": st.column_config.TextColumn("Health & Velocity Tags"),
                "Exposure": st.column_config.TextColumn("Sales at Risk"),
            },
        )

    # -----------------------------------------------------------------------
    # SMART TRANSFER OPPORTUNITIES (BRANCH SURPLUS + SHELF-LIFE SAFE)
    # -----------------------------------------------------------------------
    render_section_header(
        "Smart Transfer Opportunities",
        "Safe branch-to-branch transfers after donor safety stock & expiry checks (saves supplier spend)",
    )
    smart_xfers = compute_smart_transfers(classified, batches_df=batches_df)
    if not smart_xfers:
        st.info("No safe cross-store transfers currently needed or eligible after donor safety stock checks.")
    else:
        for xf in smart_xfers[:4]:
            c_xf_card, c_xf_btn = st.columns([4.1, 1.15], gap="medium", vertical_alignment="center")
            with c_xf_card:
                st.markdown(
                    f"""
                    <div class="sg-spotlight-card" style="margin:0 0 0.55rem 0; padding:0.82rem 1.05rem;">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                            <div>
                                <span class="sg-badge sg-badge-healthy">SMART TRANSFER</span>
                                <strong style="color:#F0FFF6; font-size:0.95rem; margin-left:0.45rem;">{html.escape(xf['Product_Name'])}</strong>
                                <span style="color:#A5B9AD; font-size:0.82rem; margin-left:0.4rem;">({html.escape(xf['From_Store'])} → {html.escape(xf['To_Store'])})</span>
                            </div>
                            <span class="sg-mono" style="color:#00E58A; font-weight:700; font-size:0.92rem;">
                                Est. Savings: {format_inr(xf['Estimated_Savings'], 2)}
                            </span>
                        </div>
                        <div style="color:#F0FFF6; font-size:0.84rem; margin-top:0.32rem;">
                            {html.escape(xf['Message'])}
                        </div>
                        <div style="color:#A5B9AD; font-size:0.78rem; margin-top:0.22rem;">
                            {html.escape(xf['To_Store'])}: {xf['Receiver_Stock']} left ({xf['Receiver_Days_Left']:.1f}d cover, {xf['Receiver_Daily_Demand']}/day) ·
                            {html.escape(xf['From_Store'])}: {xf['Donor_Stock']} stock ({xf['Transferable_Surplus']} safe surplus above {xf['Donor_Safety_Stock']} safety) ·
                            Transfer cost: <b style="color:#F0FFF6;">{format_inr(xf['Transfer_Cost'], 2)}</b> vs Supplier: {format_inr(xf['Supplier_Cost'], 2)} ·
                            <span style="color:#69F0AE;">{html.escape(xf['Expiry_Check'])}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_xf_btn:
                if st.button(
                    "Execute Transfer",
                    key=f"btn_exec_xfer_{xf['Product_ID']}_{xf['From_Store']}_{xf['To_Store']}",
                    width="stretch",
                ):
                    new_inv, new_bat, xmsg = execute_smart_transfer(
                        xf,
                        st.session_state["inventory_df"],
                        st.session_state.get("batches_df", pd.DataFrame()),
                    )
                    st.session_state["inventory_df"] = new_inv
                    st.session_state["batches_df"] = new_bat
                    persist_inventory(new_inv)
                    save_batches(new_bat)
                    st.session_state["last_inventory_update"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    if st.session_state.get("sound_enabled", False):
                        _queue_page_sound("success")
                    log_agent_activity("Stock Transfer Executed", xmsg)
                    st.toast(xmsg, icon="✅")
                    st.rerun()

    render_section_header("Recent Store & Procurement Activity", "Live inventory sync events and purchase order tracking")
    col_inv_act, col_po_act = st.columns(2, gap="medium")

    with col_inv_act:
        st.markdown("**Recent Inventory Activity**")
        logs = st.session_state.get("agent_logs", [])
        if txns:
            for tx in txns[:3]:
                st.markdown(
                    f"""
                    <div class="sg-timeline-item">
                        <span class="sg-mono" style="color:#69F0AE; font-size:0.76rem; font-weight:600;">[{html.escape(str(tx['Timestamp']))}]</span>
                        <strong style="font-size:0.84rem; color:#F0FFF6;"> Checkout Sale · {html.escape(str(tx['Product_Name']))} ({html.escape(str(tx['Branch']))})</strong><br/>
                        <span style="color:#A5B9AD; font-size:0.79rem;">Sold {int(tx['Quantity_Sold'])} unit(s) for {format_inr(tx['Total_Amount'], 2)} · Inventory synced</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        inv_events = [
            item for item in logs
            if item.get("Action") not in ("SmartScan Sale Confirmed",)
        ][:4]
        if inv_events:
            for item in inv_events:
                st.markdown(
                    f"""
                    <div class="sg-timeline-item">
                        <span class="sg-mono" style="color:#69F0AE; font-size:0.76rem; font-weight:600;">[{html.escape(item['Timestamp'])}]</span>
                        <strong style="font-size:0.84rem; color:#F0FFF6;"> {html.escape(item['Action'])}</strong><br/>
                        <span style="color:#A5B9AD; font-size:0.79rem;">{html.escape(item['Detail'])}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        elif not txns:
            st.info("No recent inventory changes recorded yet.")

    with col_po_act:
        st.markdown("**Recent Purchase Order Activity**")
        if not pos:
            st.info("No Purchase Orders created yet. Open **Autonomous Procurement Planner** to create orders.")
        else:
            po_summary = pd.DataFrame([
                {
                    "PO_ID": p["PO_ID"],
                    "Product": p.get("Product_Names") or ", ".join(i["Product_Name"] for i in p.get("Line_Items", [])),
                    "Branch": p.get("Branches") or ", ".join({i["Store_ID"] for i in p.get("Line_Items", [])}),
                    "Supplier": p["Supplier_Name"],
                    "Total_Cost": format_inr(p["Total_Cost"], 2),
                    "Status": "Pending" if p["Status"] == "Pending Manager Approval" else p["Status"],
                }
                for p in pos[:6]
            ])
            st.dataframe(
                po_summary,
                width="stretch",
                hide_index=True,
                column_config={
                    "PO_ID": st.column_config.TextColumn("PO ID"),
                    "Total_Cost": st.column_config.TextColumn("Total Cost (INR)"),
                },
            )

    _fx_caption()


# ---------------------------------------------------------------------------
# SECTION 2: INVENTORY INTELLIGENCE
# ---------------------------------------------------------------------------
def render_inventory_intelligence() -> None:
    render_page_header(
        "Smart Inventory Analytics",
        "Upload inventory files and monitor health distribution, stock cover, demand trends, shortages, overstock, branch comparisons, and supplier reliability.",
        status_text="Inventory Monitor Ready",
        status_kind="info",
    )

    with st.container(border=True):
        up_col, btn_col = st.columns([3.5, 1.0], gap="medium", vertical_alignment="bottom")
        with up_col:
            uploaded = st.file_uploader(
                "Upload Inventory Dataset (CSV or Excel)",
                type=["csv", "xlsx", "xls"],
                key="inv_uploader",
                help="Required columns: Product_ID, Product_Name, Category, Current_Stock, Daily_Sales, Unit_Cost, Selling_Price, Lead_Time_Days, Expiry_Date, Supplier, Store_ID, Minimum_Stock",
            )
        with btn_col:
            if st.button("Load Uploaded File", width="stretch", type="primary", disabled=uploaded is None, key="btn_apply_upload"):
                try:
                    clean_df, warns = load_and_validate_inventory(uploaded)
                    st.session_state["inventory_df"] = clean_df
                    persist_inventory(clean_df)
                    synced_b = sync_batches_with_inventory(st.session_state.get("batches_df", pd.DataFrame()), clean_df)
                    st.session_state["batches_df"] = synced_b
                    save_batches(synced_b)
                    st.session_state["last_inventory_update"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.session_state["data_source_label"] = f"Uploaded: {uploaded.name}"
                    if st.session_state.get("sound_enabled", False):
                        _queue_page_sound("success")
                    log_agent_activity("Inventory Uploaded", f"Loaded {len(clean_df)} rows from {uploaded.name}.")
                    st.success(f"Loaded {len(clean_df)} records from `{uploaded.name}`.")
                    for w in warns:
                        st.warning(w)
                except Exception as exc:
                    st.error(f"Could not parse uploaded inventory file: {exc}")

    inv_df = st.session_state["inventory_df"]
    sup_df = st.session_state["suppliers_df"]
    sal_df = st.session_state["sales_history_df"]

    forecast_df = forecast_product_demand(sal_df, inventory_df=inv_df)
    enriched = prioritize_inventory(inv_df, sales_history_df=sal_df)

    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        branches = ["All Branches"] + sorted(enriched["Store_ID"].unique().tolist())
        sel_branch = st.selectbox("Filter by Branch", branches, key="inv_filter_branch")
    with f2:
        cats = ["All Categories"] + sorted(enriched["Category"].unique().tolist())
        sel_cat = st.selectbox("Filter by Category", cats, key="inv_filter_cat")
    with f3:
        risks = ["All Priority Levels", "OUT OF STOCK", "CRITICAL", "LOW STOCK", "HEALTHY", "OVERSTOCK"]
        sel_risk = st.selectbox("Filter by Priority", risks, key="inv_filter_risk")

    # Apply Branch + Category filter for analytics charts, then Priority filter for queue
    scope_df = enriched.copy()
    if sel_branch != "All Branches":
        scope_df = scope_df[scope_df["Store_ID"] == sel_branch]
    if sel_cat != "All Categories":
        scope_df = scope_df[scope_df["Category"] == sel_cat]

    filtered = scope_df.copy()
    if sel_risk != "All Priority Levels":
        filtered = filtered[filtered["Priority_Tier"] == sel_risk]

    urgent_count = int(filtered["Priority_Tier"].isin(["OUT OF STOCK", "CRITICAL", "LOW STOCK"]).sum())
    crit_count = int(filtered["Priority_Tier"].isin(["OUT OF STOCK", "CRITICAL"]).sum())
    low_count = int((filtered["Priority_Tier"] == "LOW STOCK").sum())

    render_kpi_grid(
        [
            {
                "label": "Matching SKUs",
                "value": f"{len(filtered)}",
                "delta": st.session_state.get("data_source_label", "Demo"),
                "accent": "#69F0AE",
                "icon": "box",
            },
            {
                "label": "Shortage & Low Stock",
                "value": f"{urgent_count}",
                "delta": f"{crit_count} Critical/OOS · {low_count} Low Stock",
                "accent": "#FF5B69",
                "icon": "alert",
            },
            {
                "label": "Overstocked Items",
                "value": f"{int(filtered['Overstock_Flag'].sum())}",
                "delta": f"{int(filtered['Excess_Units'].sum()):,} excess units",
                "accent": "#FFB547",
                "icon": "layers",
            },
            {
                "label": "Expiry Waste Risk",
                "value": format_inr(filtered["Expiry_Risk_Value"].sum()),
                "delta": f"{int(filtered['Units_At_Expiry_Risk'].sum()):,} units at risk",
                "accent": "#FFB547",
                "icon": "clock",
            },
        ],
        columns=4,
    )

    render_section_header("Inventory Health, Stock Cover & Branch Overview", "Compact visual analytics highlighting critical items")
    c_a1, c_a2 = st.columns(2, gap="medium")
    with c_a1:
        if filtered.empty:
            st.info("No matching stock records for the selected filters.")
        else:
            health_counts = filtered["Priority_Tier"].value_counts().reset_index()
            health_counts.columns = ["Priority_Tier", "Count"]
            fig_h = px.pie(
                health_counts,
                names="Priority_Tier",
                values="Count",
                hole=0.58,
                color="Priority_Tier",
                color_discrete_map=PRIORITY_COLORS,
            )
            fig_h.update_traces(textposition="inside", textinfo="value+percent", textfont=dict(color="#06130F", size=11))
            st.plotly_chart(style_plotly(fig_h, height=290, title="Inventory Health Distribution"), width="stretch")

    with c_a2:
        if filtered.empty:
            st.info("No stock cover data available for selected filters.")
        else:
            cov = filtered.sort_values("Days_Remaining", ascending=True).head(10).copy()
            cov["Label"] = cov["Product_Name"] + " (" + cov["Store_ID"] + ")"
            fig_cov = px.bar(
                cov.iloc[::-1],
                x="Days_Remaining",
                y="Label",
                orientation="h",
                color="Priority_Tier",
                color_discrete_map=PRIORITY_COLORS,
            )
            fig_cov.update_layout(xaxis_title="Days of Cover Remaining", yaxis_title="")
            st.plotly_chart(style_plotly(fig_cov, height=290, title="Stock Cover Analysis (Most Urgent)"), width="stretch")

    c_b1, c_b2 = st.columns(2, gap="medium")
    with c_b1:
        trends = get_demand_trends(sal_df, scope_df if not scope_df.empty else enriched)
        if not trends.empty:
            top_cats = trends.groupby("Category")["Units_Sold"].sum().nlargest(4).index.tolist()
            t_plot = trends[trends["Category"].isin(top_cats)].copy()
            t_plot["Rolling_7d"] = t_plot.groupby("Category")["Units_Sold"].transform(
                lambda s: s.rolling(7, min_periods=1).mean()
            )
            fig_tr = px.line(
                t_plot,
                x="Date",
                y="Rolling_7d",
                color="Category",
                color_discrete_sequence=GREEN_TREND_PALETTE,
            )
            fig_tr.update_layout(xaxis_title="", yaxis_title="Avg Daily Units Sold")
            st.plotly_chart(style_plotly(fig_tr, height=290, title="Demand Trends (7-Day Avg)"), width="stretch")
        else:
            st.info("Upload sales history to view demand trends.")

    with c_b2:
        branch_src = enriched if sel_branch == "All Branches" else scope_df
        if not branch_src.empty:
            b_comp = (
                branch_src.groupby("Store_ID", as_index=False)
                .agg(
                    Stock_Value=("Inventory_Value", "sum"),
                    Critical_Items=("Priority_Tier", lambda s: int(s.isin(["OUT OF STOCK", "CRITICAL"]).sum())),
                    Total_Units=("Current_Stock", "sum"),
                )
            )
            b_comp["Value_Label"] = b_comp["Stock_Value"].map(format_inr)
            fig_br = px.bar(
                b_comp,
                x="Store_ID",
                y="Stock_Value",
                color="Critical_Items",
                color_continuous_scale=[[0.0, "#00E58A"], [0.5, "#FFB547"], [1.0, "#FF5B69"]],
                custom_data=["Value_Label", "Total_Units", "Critical_Items"],
            )
            fig_br.update_traces(
                hovertemplate="%{x}<br>Value: %{customdata[0]}<br>Units: %{customdata[1]}<br>Critical SKUs: %{customdata[2]}<extra></extra>"
            )
            fig_br.update_layout(xaxis_title="Branch", yaxis_title="Stock Value (INR)", yaxis_tickprefix="₹")
            st.plotly_chart(style_plotly(fig_br, height=290, title="Branch-Wise Inventory Comparison"), width="stretch")

    # Supplier Reliability Information (compact single chart)
    sup_perf = (
        sup_df.groupby("Supplier_Name", as_index=False)
        .agg(
            Avg_Reliability=("Reliability_Score", "mean"),
            Avg_Delivery_Days=("Delivery_Days", "mean"),
            SKUs_Supplied=("Product_ID", "nunique"),
        )
    )
    if not sup_perf.empty:
        sup_perf["Reliability_Pct"] = (sup_perf["Avg_Reliability"] * 100).round(1)
        fig_sup = px.bar(
            sup_perf,
            x="Supplier_Name",
            y="Reliability_Pct",
            color="Avg_Delivery_Days",
            color_continuous_scale=[[0.0, "#00E58A"], [0.5, "#69F0AE"], [1.0, "#FFB547"]],
            text="Reliability_Pct",
        )
        fig_sup.update_layout(xaxis_title="", yaxis_title="On-Time Reliability (%)", yaxis_range=[0, 108])
        st.plotly_chart(style_plotly(fig_sup, height=265, title="Supplier Reliability & Average Delivery Speed"), width="stretch")

    render_section_header("Stock Shortage, Overstock & Actionable Details", "Single organized view without duplicate tables")
    tab_shortage, tab_overstock, tab_batches, tab_xfer_anom = st.tabs([
        "Priority & Stock Shortage Analysis",
        "Overstock & Expiry Analysis",
        "Batch-Wise Expiry (DEMO DATA)",
        "Branch Transfers & Sales Alerts",
    ])

    with tab_shortage:
        if filtered.empty:
            st.info("No matching stock records.")
        else:
            matrix_src = filtered.copy()
            matrix_src["Unit_Cost_INR"] = matrix_src["Unit_Cost"].map(lambda v: format_inr(v, 2))
            matrix_src["Sales_At_Risk"] = matrix_src["Stockout_Exposure_Value"].map(lambda v: format_inr(v, 2))
            st.dataframe(
                matrix_src[
                    [
                        "Priority_Tier",
                        "Product_ID",
                        "Product_Name",
                        "Store_ID",
                        "Category",
                        "Current_Stock",
                        "Expected_Daily_Demand",
                        "Days_Remaining",
                        "Reorder_Point",
                        "Sales_At_Risk",
                        "Recommended_Action",
                    ]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "Priority_Tier": st.column_config.TextColumn("Priority"),
                    "Product_ID": st.column_config.TextColumn("SKU"),
                    "Store_ID": st.column_config.TextColumn("Branch"),
                    "Current_Stock": st.column_config.NumberColumn("Current Stock", format="%d"),
                    "Expected_Daily_Demand": st.column_config.NumberColumn("Daily Sales", format="%.1f"),
                    "Days_Remaining": st.column_config.NumberColumn("Days Left", format="%.1f"),
                    "Reorder_Point": st.column_config.NumberColumn("Reorder At", format="%.1f"),
                    "Sales_At_Risk": st.column_config.TextColumn("Exposure (INR)"),
                    "Recommended_Action": st.column_config.TextColumn("Recommended Action"),
                },
            )

    with tab_overstock:
        over_or_exp = scope_df[scope_df["Overstock_Flag"] | (scope_df["Units_At_Expiry_Risk"] > 0)].copy()
        if over_or_exp.empty:
            st.success("No overstocked items or projected expiry waste in the selected scope.")
        else:
            over_or_exp["Tied_Capital_INR"] = (over_or_exp["Excess_Units"] * over_or_exp["Unit_Cost"]).map(lambda v: format_inr(v, 2))
            over_or_exp["Expiry_Risk_INR"] = over_or_exp["Expiry_Risk_Value"].map(lambda v: format_inr(v, 2))
            st.dataframe(
                over_or_exp[
                    [
                        "Priority_Tier",
                        "Product_Name",
                        "Store_ID",
                        "Current_Stock",
                        "Excess_Units",
                        "Tied_Capital_INR",
                        "Days_To_Expiry",
                        "Units_At_Expiry_Risk",
                        "Expiry_Risk_INR",
                        "Recommended_Action",
                    ]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "Priority_Tier": st.column_config.TextColumn("Priority"),
                    "Tied_Capital_INR": st.column_config.TextColumn("Excess Value (INR)"),
                    "Expiry_Risk_INR": st.column_config.TextColumn("Waste Risk (INR)"),
                },
            )

    with tab_batches:
        st.caption(
            "Batch-wise expiry schedule (FEFO prioritized: EXPIRED ≤ 0d, URGENT ≤ 3d, EXPIRING SOON ≤ 7d). Synthetic demo batch dates are marked DEMO DATA."
        )
        bat_raw = st.session_state.get("batches_df", pd.DataFrame())
        if bat_raw.empty:
            st.info("No batch records available.")
        else:
            ann_b = annotate_batches(bat_raw)
            if sel_branch != "All Branches":
                ann_b = ann_b[ann_b["Store_ID"] == sel_branch]
            ann_b = ann_b[ann_b["Available_Qty"] > 0].sort_values(
                by=["Days_To_Expiry", "Store_ID"], ascending=[True, True], na_position="last"
            ).copy()
            ann_b["Batch_Source"] = ann_b["Is_Synthetic_Demo"].map(
                lambda x: "DEMO DATA (Synthetic)" if bool(x) else "Uploaded Data"
            )
            st.dataframe(
                ann_b[
                    [
                        "Batch_Expiry_Status",
                        "Batch_ID",
                        "Product_ID",
                        "Product_Name",
                        "Store_ID",
                        "Available_Qty",
                        "Expiry_Date",
                        "Days_To_Expiry",
                        "Batch_Source",
                    ]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "Batch_Expiry_Status": st.column_config.TextColumn("Expiry Status"),
                    "Available_Qty": st.column_config.NumberColumn("Batch Qty", format="%d"),
                    "Days_To_Expiry": st.column_config.NumberColumn("Days Left", format="%d"),
                    "Batch_Source": st.column_config.TextColumn("Source Label"),
                },
            )

    with tab_xfer_anom:
        c_t1, c_t2 = st.columns(2, gap="medium")
        with c_t1:
            st.markdown("**Available Cross-Store Surplus Transfers**")
            risky_for_xfer = identify_stockout_risk(enriched)
            xfer_rows = []
            for r in risky_for_xfer.itertuples(index=False):
                needed = max(0.0, float(r.Target_Stock) - float(r.Current_Stock))
                x = check_cross_store_inventory(enriched, r.Product_ID, r.Store_ID, needed)
                if x:
                    xfer_rows.append(x)
            if not xfer_rows:
                st.info("No branch surplus transfers needed right now.")
            else:
                xdf = pd.DataFrame(xfer_rows)
                xdf["Transfer_Cost_INR"] = xdf["Transfer_Cost"].map(lambda v: format_inr(v, 2))
                xdf["Net_Cost_Avoided_INR"] = xdf["Net_Cost_Avoided"].map(lambda v: format_inr(v, 2))
                st.dataframe(
                    xdf[["Product_Name", "From_Store", "To_Store", "Transfer_Qty", "Transfer_Cost_INR", "Net_Cost_Avoided_INR"]],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Transfer_Cost_INR": st.column_config.TextColumn("Transfer Cost"),
                        "Net_Cost_Avoided_INR": st.column_config.TextColumn("Savings (INR)"),
                    },
                )
        with c_t2:
            st.markdown("**Sales & Supplier Price Alerts**")
            anom_df = detect_inventory_anomalies(inv_df, sal_df, sup_df)
            if anom_df.empty:
                st.info("No unusual sales spikes or supplier price variances detected.")
            else:
                st.dataframe(anom_df, width="stretch", hide_index=True)

    _fx_caption()


# ---------------------------------------------------------------------------
# SECTION 3: AI PROCUREMENT AGENT (VENDOR-FACING ACTIONABLE VIEW)
# ---------------------------------------------------------------------------
def _send_recommendations_to_po(recs: List[Dict[str, Any]], strategy_name: str) -> None:
    """Create Pending PO records in the centralized session queue without duplicating active orders."""
    po_res = generate_purchase_order(
        recs,
        strategy_name=strategy_name,
        existing_pos=st.session_state["purchase_orders"],
        per_item=True,
    )
    if po_res["created_pos"]:
        st.session_state["purchase_orders"] = po_res["created_pos"] + st.session_state["purchase_orders"]
        for created_po in po_res["created_pos"]:
            _trigger_po_mobile_alert(created_po, "Created")
        log_agent_activity("Sent to Purchase Orders", po_res["message"])
        st.session_state["agent_po_notice"] = ("success", f"{po_res['message']} Open the Purchase Order Management tab to review and approve.")
    elif po_res["skipped_duplicates"] > 0:
        st.session_state["agent_po_notice"] = ("info", "An active Pending or Approved purchase order already exists for this recommendation.")
    else:
        st.session_state["agent_po_notice"] = ("warning", po_res["message"])


def _render_restock_recommendations_tab() -> None:
    """Analysis, Budget Optimization & Restock Recommendations (no PO management UI here)."""
    with st.container(border=True):
        c1, c2 = st.columns([1.4, 1.0], gap="medium", vertical_alignment="bottom")
        with c1:
            budget_val = st.number_input(
                "Available Restock Budget (₹ INR)",
                min_value=0.0,
                max_value=5000000.0,
                value=float(st.session_state.get("available_budget", DEFAULT_BUDGET_INR)),
                step=5000.0,
                key="agent_budget_input",
                help="SupplyGuard AI prioritizes critical stock and never exceeds this budget.",
            )
            st.session_state["available_budget"] = budget_val
        with c2:
            send_all_clicked = st.button(
                "Send All to Purchase Orders",
                type="primary",
                width="stretch",
                key="btn_agent_stage_po",
            )

    # Backend executes the complete 9-stage autonomous workflow without exposing internal stages
    norm_weights = st.session_state.get("supplier_weights", {"delivery": 0.35, "reliability": 0.35, "price": 0.30})
    agent_res = run_procurement_agent(
        inventory_df=st.session_state["inventory_df"],
        suppliers_df=st.session_state["suppliers_df"],
        sales_history_df=st.session_state["sales_history_df"],
        available_budget=budget_val,
        supplier_weights=norm_weights,
        disrupted_suppliers=st.session_state.get("disrupted_suppliers", {}),
        enable_transfers=True,
    )
    fin = agent_res["financial_summary"]
    recs = agent_res["recommendations"]

    if send_all_clicked:
        _send_recommendations_to_po(recs, strategy_name="AI Restock Plan")

    notice = st.session_state.pop("agent_po_notice", None)
    if notice:
        kind, msg = notice
        getattr(st, kind)(msg)

    render_kpi_grid(
        [
            {
                "label": "Available Budget",
                "value": format_inr(fin["available_budget"]),
                "delta": f"{fin['budget_utilization_pct']:.1f}% allocated",
                "accent": "#69F0AE",
                "icon": "wallet",
            },
            {
                "label": "Planned Procurement",
                "value": format_inr(fin["total_committed"]),
                "delta": f"Suppliers: {format_inr(fin['po_spend'])} · Transfers: {format_inr(fin['transfer_spend'])}",
                "accent": "#00E58A",
                "icon": "rupee",
            },
            {
                "label": "Remaining Budget",
                "value": format_inr(fin["remaining_budget"]),
                "delta": "Within budget cap",
                "accent": "#00E58A",
                "icon": "check",
            },
            {
                "label": "Items Recommended",
                "value": f"{len(recs)}",
                "delta": f"{len(agent_res['deferred_orders'])} deferred by budget",
                "accent": "#00E58A",
                "icon": "box",
            },
        ],
        columns=4,
    )

    render_section_header(
        "AI Restock Recommendations",
        f"{len(recs)} prioritized item(s) optimized for demand, stockout risk & budget",
    )

    if not recs:
        st.info("All products currently have sufficient stock coverage or fall outside the remaining budget.")
    else:
        enriched_agent = agent_res["enriched_df"]
        xfers_by_pid = {
            (x["Product_ID"], x["To_Store"]): x
            for x in agent_res.get("transfers", [])
        }
        for idx, r in enumerate(recs):
            reliability_pct = int(round(float(r["Reliability_Score"]) * 100))
            donor_rows = enriched_agent[
                (enriched_agent["Product_ID"] == r["Product_ID"])
                & (enriched_agent["Store_ID"] != r["Store_ID"])
                & (enriched_agent["Excess_Units"] > 0)
            ].sort_values("Excess_Units", ascending=False)
            xfer_match = xfers_by_pid.get((r["Product_ID"], r["Store_ID"]))

            if not donor_rows.empty:
                d_row = donor_rows.iloc[0]
                short_reason = (
                    f"Recommended because {r['Store_ID']} has only {r['Days_Remaining']:.1f} days of stock remaining, "
                    f"while {d_row['Store_ID']} has surplus inventory ({int(d_row['Excess_Units'])} extra units)."
                )
            elif r["Days_Remaining"] < 1.5:
                short_reason = (
                    f"Recommended because {r['Store_ID']} has only {r['Days_Remaining']:.1f} days of supply left "
                    f"against a {int(r['Delivery_Days'])}-day supplier delivery lead time."
                )
            else:
                short_reason = (
                    f"Recommended to avoid stockout at {r['Store_ID']} ({r['Days_Remaining']:.1f} days remaining); "
                    f"{r['Selected_Supplier']} offers the best balance of cost, delivery speed, and reliability."
                )

            xfer_cmp_html = ""
            if xfer_match is not None:
                xfer_cmp_html = (
                    f"<div style=\"color:#69F0AE; font-size:0.79rem; margin-top:0.25rem;\">"
                    f"<b>Transfer vs Purchase:</b> Moving {int(xfer_match['Transfer_Qty'])} surplus units from "
                    f"{html.escape(str(xfer_match['From_Store']))} costs {format_inr(xfer_match['Transfer_Cost'], 2)} "
                    f"(saving {format_inr(xfer_match['Net_Cost_Avoided'], 2)}) before ordering {int(r['Order_Qty'])} units from "
                    f"{html.escape(str(r['Selected_Supplier']))} ({format_inr(r['Estimated_Cost'], 2)})."
                    f"</div>"
                )
            elif not donor_rows.empty:
                d_row = donor_rows.iloc[0]
                est_xfer_unit = float(d_row["Unit_Cost"]) * 0.12
                xfer_cmp_html = (
                    f"<div style=\"color:#69F0AE; font-size:0.79rem; margin-top:0.25rem;\">"
                    f"<b>Transfer vs Purchase:</b> Surplus transfer from {html.escape(str(d_row['Store_ID']))} "
                    f"(~{format_inr(est_xfer_unit, 2)}/unit transport) can supplement vendor purchase "
                    f"({format_inr(r['Unit_Price'], 2)}/unit)."
                    f"</div>"
                )

            c_card, c_act = st.columns([4.2, 1.15], gap="medium", vertical_alignment="center")
            with c_card:
                card_html = (
                    '<div class="sg-spotlight-card" style="margin: 0 0 0.45rem 0; padding: 0.88rem 1.15rem;">'
                    '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.4rem;">'
                    '<div>'
                    f'<span class="sg-badge sg-badge-healthy">REC #{idx + 1}</span>'
                    f'<strong style="font-size:1rem; color:#F0FFF6; margin-left:0.5rem;">{html.escape(str(r["Product_Name"]))} · {html.escape(str(r["Store_ID"]))}</strong>'
                    '</div>'
                    f'<span class="sg-mono" style="color:#00E58A; font-size:1rem; font-weight:700;">Total: {format_inr(r["Estimated_Cost"], 2)}</span>'
                    '</div>'
                    '<div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap:0.45rem; margin-bottom:0.42rem; font-size:0.83rem;">'
                    f'<div><span style="color:#A5B9AD;">Quantity:</span> <b style="color:#F0FFF6;">{int(r["Order_Qty"]):,} units</b></div>'
                    f'<div><span style="color:#A5B9AD;">Supplier:</span> <b style="color:#F0FFF6;">{html.escape(str(r["Selected_Supplier"]))}</b></div>'
                    f'<div><span style="color:#A5B9AD;">Unit Price:</span> <b style="color:#F0FFF6;">{format_inr(r["Unit_Price"], 2)}</b></div>'
                    f'<div><span style="color:#A5B9AD;">Delivery:</span> <b style="color:#F0FFF6;">{int(r["Delivery_Days"])} day(s)</b></div>'
                    f'<div><span style="color:#A5B9AD;">Reliability:</span> <b style="color:#69F0AE;">{reliability_pct}%</b></div>'
                    '</div>'
                    '<div style="color:#D8EFE2; font-size:0.82rem; border-top: 1px solid rgba(105, 240, 174, 0.14); padding-top:0.38rem;">'
                    f'<b style="color:#69F0AE;">Reason:</b> {html.escape(short_reason)}'
                    f'{xfer_cmp_html}'
                    '</div>'
                    '</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)
            with c_act:
                if st.button(
                    "Create Purchase Order",
                    key=f"btn_create_po_{r['Product_ID']}_{r['Store_ID']}",
                    width="stretch",
                ):
                    _send_recommendations_to_po([r], strategy_name="AI Restock Plan")
                    st.rerun()

            with st.expander(f"Demand & stock details — {r['Product_Name']} ({r['Store_ID']})", expanded=False):
                d1, d2, d3 = st.columns(3)
                d1.metric("Current Stock", f"{int(r['Current_Stock'])} units")
                d2.metric("Expected Daily Sales", f"{r['Expected_Daily_Demand']:.1f} / day")
                d3.metric("Minimum Order Qty", f"{int(r['Minimum_Order_Quantity'])} units")

    # Budget Optimization summary: Branch transfers & deferred items
    if agent_res["transfers"] or agent_res["deferred_orders"]:
        with st.expander(
            f"Budget Optimization: Branch Transfers ({len(agent_res['transfers'])}) & Deferred Items ({len(agent_res['deferred_orders'])})",
            expanded=False,
        ):
            c_x, c_d = st.columns(2, gap="medium")
            with c_x:
                if agent_res["transfers"]:
                    st.markdown("**Move Excess Stock Between Branches**")
                    for t in agent_res["transfers"]:
                        st.markdown(
                            f"- **{t['Product_Name']}**: Move **{int(t['Transfer_Qty'])} units** "
                            f"from {t['From_Store']} → {t['To_Store']} ({format_inr(t['Transfer_Cost'], 2)}, 1-day transfer)"
                        )
            with c_d:
                if agent_res["deferred_orders"]:
                    st.markdown("**Deferred Due to Budget Constraints**")
                    for d in agent_res["deferred_orders"]:
                        st.markdown(
                            f"- **{d['Product_Name']} ({d['Store_ID']})** · Est. {format_inr(d['Estimated_Cost'], 2)}"
                        )


def _render_supplier_comparison_tab() -> None:
    """Supplier Comparison module: price, delivery time, reliability, MOQ & availability."""
    render_section_header("Supplier Comparison", "Compare eligible suppliers and highlight the best option per product")
    inv_df = st.session_state["inventory_df"]
    sup_df = st.session_state["suppliers_df"]
    weights = st.session_state.get("supplier_weights", {"delivery": 0.35, "reliability": 0.35, "price": 0.30})

    prod_opts = inv_df[["Product_ID", "Product_Name"]].drop_duplicates().sort_values("Product_ID")
    prod_labels = {f"{r.Product_ID} — {r.Product_Name}": r.Product_ID for r in prod_opts.itertuples(index=False)}

    with st.container(border=True):
        s_col1, s_col2 = st.columns([2.0, 1.0], gap="medium")
        with s_col1:
            sel_prod_label = st.selectbox("Select Product", list(prod_labels.keys()), key="sup_intel_prod")
        with s_col2:
            req_qty = st.number_input("Order Quantity", min_value=10, max_value=1000, value=60, step=10, key="sup_intel_qty")

    sel_pid = prod_labels[sel_prod_label]
    sup_eval = compare_suppliers(
        sup_df,
        product_id=sel_pid,
        required_qty=float(req_qty),
        weights=weights,
        disrupted_suppliers=st.session_state.get("disrupted_suppliers", {}),
    )
    comp_df = sup_eval["comparison_df"]
    if comp_df.empty:
        st.warning("No supplier records found for this product.")
        return

    rec = sup_eval["recommended"]
    if rec is not None:
        st.markdown(
            f"""
            <div class="sg-spotlight-card" style="margin-top:0.2rem;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <div>
                        <span class="sg-badge sg-badge-healthy">RECOMMENDED SUPPLIER</span>
                        <strong style="font-size:1.02rem; color:#F0FFF6; margin-left:0.5rem;">{html.escape(str(rec['Supplier_Name']))}</strong>
                    </div>
                    <span class="sg-mono" style="color:#00E58A; font-weight:700;">Total: {format_inr(rec['Total_Cost'], 2)}</span>
                </div>
                <div style="color:#A5B9AD; font-size:0.83rem; margin-top:0.35rem;">
                    Unit Price: <b style="color:#F0FFF6;">{format_inr(rec['Unit_Price'], 2)}</b> ·
                    Delivery: <b style="color:#F0FFF6;">{int(rec['Effective_Delivery_Days'])} day(s)</b> ·
                    Reliability: <b style="color:#69F0AE;">{float(rec['Reliability_Score'])*100:.0f}%</b> ·
                    MOQ: <b style="color:#F0FFF6;">{int(rec['Minimum_Order_Quantity'])}</b> ·
                    Available: <b style="color:#F0FFF6;">{int(rec['Available_Quantity'])}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    comp_disp = comp_df.copy()
    comp_disp["Unit_Price_INR"] = comp_disp["Unit_Price"].map(lambda v: format_inr(v, 2))
    comp_disp["Total_Cost_INR"] = comp_disp["Total_Cost"].map(lambda v: format_inr(v, 2))
    show_cols = [
        "Supplier_Name",
        "Unit_Price_INR",
        "Effective_Delivery_Days",
        "Reliability_Pct",
        "Minimum_Order_Quantity",
        "Available_Quantity",
        "Effective_Order_Qty",
        "Total_Cost_INR",
        "Is_Eligible",
        "Recommended",
    ]
    st.dataframe(
        comp_disp[show_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "Supplier_Name": st.column_config.TextColumn("Supplier"),
            "Unit_Price_INR": st.column_config.TextColumn("Unit Price (INR)"),
            "Effective_Delivery_Days": st.column_config.NumberColumn("Delivery (d)", format="%d"),
            "Reliability_Pct": st.column_config.NumberColumn("Reliability (%)", format="%.1f%%"),
            "Minimum_Order_Quantity": st.column_config.NumberColumn("MOQ", format="%d"),
            "Available_Quantity": st.column_config.NumberColumn("Available", format="%d"),
            "Effective_Order_Qty": st.column_config.NumberColumn("Order Qty", format="%d"),
            "Total_Cost_INR": st.column_config.TextColumn("Total Cost (INR)"),
            "Is_Eligible": st.column_config.CheckboxColumn("Can Fulfill"),
            "Recommended": st.column_config.CheckboxColumn("Best Match"),
        },
    )


def _render_crisis_simulation_subsection() -> None:
    """Sub-section 2: Business-friendly Supply Disruption & Recovery Planner."""
    sup_df = st.session_state["suppliers_df"]
    sup_choices = sup_df[["Supplier_ID", "Supplier_Name"]].drop_duplicates()
    sup_map = {f"{r.Supplier_ID} — {r.Supplier_Name}": r.Supplier_ID for r in sup_choices.itertuples(index=False)}

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.5, 1.0, 1.0, 1.25], gap="medium", vertical_alignment="bottom")
        with c1:
            disrupted_label = st.selectbox("Delayed Supplier", list(sup_map.keys()), index=0, key="crisis_sup_sel")
            disrupted_id = sup_map[disrupted_label]
        with c2:
            delay_days = st.slider("Delivery Delay (+Days)", 1, 10, 4, key="crisis_delay_days")
        with c3:
            crisis_budget = st.number_input(
                "Emergency Budget (₹ INR)",
                min_value=5000.0,
                max_value=5000000.0,
                value=float(st.session_state.get("available_budget", DEFAULT_BUDGET_INR)),
                step=5000.0,
                key="crisis_budget",
            )
        with c4:
            trigger = st.button("INITIATE CRISIS ANALYSIS", type="primary", width="stretch", key="btn_init_crisis")

    if trigger:
        crisis_out = simulate_crisis(
            inventory_df=st.session_state["inventory_df"],
            suppliers_df=sup_df,
            sales_history_df=st.session_state["sales_history_df"],
            budget=crisis_budget,
            disrupted_supplier_id=disrupted_id,
            delay_days=delay_days,
        )
        st.session_state["crisis_result"] = crisis_out
        st.session_state["crisis_approval_status"] = "Pending Manager Approval"
        log_agent_activity(
            "Disruption Plan Created",
            f"Evaluated +{delay_days}d delay on {disrupted_id}; recovery plan {format_inr(crisis_out['expected_cost'], 2)}.",
            status="Awaiting Approval",
        )

    crisis_out = st.session_state.get("crisis_result")
    if crisis_out is None:
        st.info("Select a delayed supplier above and click **INITIATE CRISIS ANALYSIS** to evaluate backup suppliers and recovery options.")
        return

    render_kpi_grid(
        [
            {
                "label": "Situation Severity",
                "value": crisis_out["severity"].split("—")[0].strip(),
                "delta": crisis_out["disrupted_supplier"],
                "accent": "#FF5B69",
                "icon": "alert",
            },
            {
                "label": "Products Affected",
                "value": f"{len(crisis_out['affected_products'])}",
                "delta": ", ".join(crisis_out["affected_branches"]),
                "accent": "#FFB547",
                "icon": "box",
            },
            {
                "label": "Estimated Recovery Cost",
                "value": format_inr(crisis_out["expected_cost"], 2),
                "delta": f"Within {format_inr(crisis_budget)} budget",
                "accent": "#69F0AE",
                "icon": "rupee",
            },
            {
                "label": "Est. Losses Avoided",
                "value": format_inr(crisis_out["potential_losses_avoided"], 2),
                "delta": "Protected store revenue",
                "accent": "#00E58A",
                "icon": "shield",
            },
        ],
        columns=4,
    )

    st.markdown(
        f"""
        <div class="sg-spotlight-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.3rem;">
                <span class="sg-badge sg-badge-healthy">RECOMMENDED RECOVERY PLAN</span>
                <span class="sg-mono" style="color:#00E58A; font-size:0.82rem; font-weight:600;">
                    Cost: {format_inr(crisis_out['expected_cost'], 2)} · Protects: {format_inr(crisis_out['potential_losses_avoided'], 2)}
                </span>
            </div>
            <div style="color:#F0FFF6; font-size:0.95rem; font-weight:600;">{html.escape(crisis_out['recommended_strategy'])}</div>
            <div style="color:#A5B9AD; font-size:0.81rem; margin-top:0.2rem;">
                Includes {len(crisis_out['transfers'])} internal branch transfer(s), {len(crisis_out['recommendations'])} backup supplier recommendation(s), and {len(crisis_out['markdown_actions'])} clearance markdown(s).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_plan, col_act = st.columns([1.45, 1.0], gap="medium")
    with col_plan:
        render_section_header("Recovery Options Compared", "Waiting vs backup suppliers vs hybrid plan")
        strat_df = pd.DataFrame(crisis_out["strategies"]).copy()
        strat_df["Expected_Cost"] = strat_df["Expected_Cost"].map(lambda v: format_inr(v, 2))
        strat_df["Losses_Avoided"] = strat_df["Losses_Avoided"].map(lambda v: format_inr(v, 2))
        st.dataframe(
            strat_df[["Strategy", "Expected_Cost", "Units_Secured", "Max_Recovery_Days", "Losses_Avoided", "Feasibility"]],
            width="stretch",
            hide_index=True,
            column_config={
                "Expected_Cost": st.column_config.TextColumn("Cost (INR)"),
                "Losses_Avoided": st.column_config.TextColumn("Losses Avoided (INR)"),
                "Max_Recovery_Days": st.column_config.NumberColumn("Delivery (d)", format="%d"),
            },
        )

        if crisis_out["recommendations"]:
            render_section_header("Recommended Backup Supplier Adjustments", "Send to Purchase Orders for approval")
            rec_df = pd.DataFrame(crisis_out["recommendations"]).copy()
            rec_df["Cost"] = rec_df["Estimated_Cost"].map(lambda v: format_inr(v, 2))
            rec_df["Unit_Price_INR"] = rec_df["Unit_Price"].map(lambda v: format_inr(v, 2))
            st.dataframe(
                rec_df[["Product_Name", "Store_ID", "Order_Qty", "Selected_Supplier", "Unit_Price_INR", "Delivery_Days", "Cost"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "Unit_Price_INR": st.column_config.TextColumn("Unit Price"),
                    "Cost": st.column_config.TextColumn("Total Cost"),
                },
            )
            if st.button("Send Recovery Plan to Purchase Orders", type="primary", width="stretch", key="btn_crisis_send_po"):
                _send_recommendations_to_po(crisis_out["recommendations"], strategy_name="Supply Disruption Plan")
                st.rerun()

    with col_act:
        render_section_header("Immediate Store Actions", "Transfers & expiry markdowns")
        if crisis_out["transfers"]:
            for t in crisis_out["transfers"]:
                st.success(
                    f"**Branch Transfer:** Move {int(t['Transfer_Qty'])} units of **{t['Product_Name']}** "
                    f"({t['From_Store']} → {t['To_Store']}) · {format_inr(t['Transfer_Cost'], 2)} · 1-day arrival"
                )
        if crisis_out["markdown_actions"]:
            for m in crisis_out["markdown_actions"]:
                st.warning(
                    f"**Expiry Guard ({m['Product_Name']} @ {m['Store_ID']}):** "
                    f"{m['Units_At_Risk']} units expire in {m['Days_To_Expiry']}d. {m['Action']}"
                )
        if not crisis_out["transfers"] and not crisis_out["markdown_actions"]:
            st.info("No branch transfers or clearance markdowns needed.")


def _render_whatif_strategy_subsection() -> None:
    """Sub-section 3: Vendor-friendly Purchasing Strategy & What-If Scenario Simulator."""
    render_section_header("Purchasing Strategy Comparison", "Cheapest vs Fastest vs Recommended Hybrid")
    with st.container(border=True):
        c1, c2 = st.columns([1.2, 1.5], gap="medium", vertical_alignment="center")
        with c1:
            arena_budget = st.number_input(
                "Budget Cap (₹ INR)",
                min_value=5000.0,
                max_value=5000000.0,
                value=float(st.session_state.get("available_budget", DEFAULT_BUDGET_INR)),
                step=5000.0,
                key="arena_budget_input",
            )
        with c2:
            sim_delay = st.checkbox("Include Primary Supplier Delay (+4 days)", value=True, key="arena_disrupt")

    disrupted = {"SUP01": 4} if sim_delay else {}
    inv_df = st.session_state["inventory_df"]
    sup_df = st.session_state["suppliers_df"]
    sal_df = st.session_state["sales_history_df"]
    weights = st.session_state.get("supplier_weights", {"delivery": 0.35, "reliability": 0.35, "price": 0.30})

    battle = compare_procurement_strategies(
        inventory_df=inv_df,
        suppliers_df=sup_df,
        sales_history_df=sal_df,
        budget=arena_budget,
        weights=weights,
        disrupted_suppliers=disrupted,
    )
    comp_df = battle["comparison_df"]

    st.success(f"**Best Overall Option:** {battle['winner_reason']}")

    comp_disp = comp_df.copy()
    comp_disp["Total_Cost_INR"] = comp_disp["Total_Cost"].map(lambda v: format_inr(v, 2))
    comp_disp["Estimated_Lost_Sales_INR"] = comp_disp["Estimated_Lost_Sales"].map(lambda v: format_inr(v, 2))
    show_cols = [
        "Strategy",
        "Total_Cost_INR",
        "Avg_Delivery_Days",
        "Expected_Shortage_Units",
        "Budget_Utilization_Pct",
        "Estimated_Lost_Sales_INR",
        "Feasibility",
    ]
    st.dataframe(
        comp_disp[show_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "Total_Cost_INR": st.column_config.TextColumn("Total Spend (INR)"),
            "Estimated_Lost_Sales_INR": st.column_config.TextColumn("Est. Lost Sales (INR)"),
            "Budget_Utilization_Pct": st.column_config.NumberColumn("Budget Used (%)", format="%.1f%%"),
            "Avg_Delivery_Days": st.column_config.NumberColumn("Avg Delivery (d)", format="%.1f"),
        },
    )

    cost_labels = [format_inr(v) for v in comp_df["Total_Cost"]]
    loss_labels = [format_inr(v) for v in comp_df["Estimated_Lost_Sales"]]
    fig_cost = go.Figure()
    fig_cost.add_trace(
        go.Bar(
            name="Total Cost (₹)",
            x=comp_df["Strategy"],
            y=comp_df["Total_Cost"],
            marker_color="#00E58A",
            customdata=cost_labels,
            hovertemplate="%{x}<br>Total Cost: %{customdata}<extra></extra>",
        )
    )
    fig_cost.add_trace(
        go.Bar(
            name="Est. Lost Sales (₹)",
            x=comp_df["Strategy"],
            y=comp_df["Estimated_Lost_Sales"],
            marker_color="#FF5B69",
            customdata=loss_labels,
            hovertemplate="%{x}<br>Est. Lost Sales: %{customdata}<extra></extra>",
        )
    )
    fig_cost.update_layout(barmode="group", yaxis_title="INR (₹)", yaxis_tickprefix="₹")
    st.plotly_chart(style_plotly(fig_cost, height=320, title="Order Cost vs Potential Lost Sales"), width="stretch")

    render_section_header("What-If Business Scenario Simulator", "Test demand spikes, supplier delays & budget changes")
    with st.container(border=True):
        s1, s2, s3, s4 = st.columns(4, gap="medium")
        with s1:
            demand_inc = st.slider("Demand Increase (%)", -20, 100, 25, step=5, key="tm_demand_inc")
        with s2:
            sup_delay = st.slider("Supplier Delay (+Days)", 0, 10, 2, step=1, key="tm_sup_delay")
        with s3:
            budget_cut = st.slider("Budget Reduction (%)", 0, 70, 20, step=5, key="tm_budget_cut")
        with s4:
            sales_growth = st.slider("Sales Growth (%)", -10, 60, 10, step=5, key="tm_sales_growth")

    base_budget = float(st.session_state.get("available_budget", DEFAULT_BUDGET_INR))
    tm = run_time_machine(
        inventory_df=inv_df,
        suppliers_df=sup_df,
        sales_history_df=sal_df,
        baseline_budget=base_budget,
        demand_increase_pct=float(demand_inc),
        supplier_delay_days=int(sup_delay),
        budget_reduction_pct=float(budget_cut),
        sales_growth_pct=float(sales_growth),
    )

    base = tm["baseline"]
    sim = tm["simulated"]

    render_kpi_grid(
        [
            {
                "label": "Daily Sales (Units)",
                "value": f"{sim['Expected_Daily_Units']:,.0f}",
                "delta": f"Normal: {base['Expected_Daily_Units']:,.0f}",
                "accent": "#69F0AE",
                "icon": "trend",
            },
            {
                "label": "Avg Stock Cover",
                "value": f"{sim['Avg_Coverage_Days']:.1f}d",
                "delta": f"Normal: {base['Avg_Coverage_Days']:.1f}d",
                "accent": "#FFB547",
                "icon": "clock",
            },
            {
                "label": "Critical Items",
                "value": f"{sim['Critical_SKUs']}",
                "delta": f"Normal: {base['Critical_SKUs']}",
                "accent": "#FF5B69",
                "icon": "alert",
            },
            {
                "label": "Restock Spend",
                "value": format_inr(sim["Procurement_Cost"]),
                "delta": f"Sim Budget: {format_inr(sim['Available_Budget'])}",
                "accent": "#00E58A",
                "icon": "rupee",
            },
            {
                "label": "Potential Shortage",
                "value": f"{sim['Potential_Shortage_Units']:,}",
                "delta": f"Normal: {base['Potential_Shortage_Units']:,} units",
                "accent": "#FF5B69",
                "icon": "layers",
            },
        ],
        columns=5,
    )

    c_l, c_r = st.columns(2, gap="medium")
    with c_l:
        metrics_df = pd.DataFrame({
            "Metric": ["Critical Items", "High-Risk Items", "Unfunded Units"],
            "Baseline": [base["Critical_SKUs"], base["High_Risk_SKUs"], base["Unfunded_Gap_Units"]],
            "Simulated": [sim["Critical_SKUs"], sim["High_Risk_SKUs"], sim["Unfunded_Gap_Units"]],
        })
        fig_m = go.Figure()
        fig_m.add_trace(go.Bar(name="Normal", x=metrics_df["Metric"], y=metrics_df["Baseline"], marker_color="#00E58A"))
        fig_m.add_trace(go.Bar(name="Scenario", x=metrics_df["Metric"], y=metrics_df["Simulated"], marker_color="#FFB547"))
        fig_m.update_layout(barmode="group")
        st.plotly_chart(style_plotly(fig_m, height=320, title="Stock Risk Comparison"), width="stretch")

    with c_r:
        fin_df = pd.DataFrame({
            "Metric": ["Budget (₹)", "Order Spend (₹)", "Sales at Risk (₹)"],
            "Baseline": [base["Available_Budget"], base["Procurement_Cost"], base["Stockout_Exposure"]],
            "Simulated": [sim["Available_Budget"], sim["Procurement_Cost"], sim["Stockout_Exposure"]],
        })
        fig_f = go.Figure()
        fig_f.add_trace(
            go.Bar(
                name="Normal",
                x=fin_df["Metric"],
                y=fin_df["Baseline"],
                marker_color="#00E58A",
                customdata=[format_inr(v) for v in fin_df["Baseline"]],
                hovertemplate="%{x}<br>Normal: %{customdata}<extra></extra>",
            )
        )
        fig_f.add_trace(
            go.Bar(
                name="Scenario",
                x=fin_df["Metric"],
                y=fin_df["Simulated"],
                marker_color="#FF5B69",
                customdata=[format_inr(v) for v in fin_df["Simulated"]],
                hovertemplate="%{x}<br>Scenario: %{customdata}<extra></extra>",
            )
        )
        fig_f.update_layout(barmode="group", yaxis_title="INR (₹)", yaxis_tickprefix="₹")
        st.plotly_chart(style_plotly(fig_f, height=320, title="Budget & Exposure Impact (INR)"), width="stretch")


def render_ai_procurement_agent() -> None:
    """Dedicated procurement intelligence, planning & recommendations workspace (no PO management UI)."""
    st.markdown(
        """
        <div class="sg-agent-hero">
            <div>
                <div class="sg-agent-hero-title">Autonomous Procurement Planner</div>
                <div class="sg-agent-hero-sub">
                    Procurement analysis, supplier comparison, supply disruption planning, scenario simulation, and budget optimization. Send plans to Purchase Order Management.
                </div>
            </div>
            <span class="sg-agent-hero-pill">PROCUREMENT PLANNING · INR</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_rec, tab_sup, tab_crisis, tab_sim = st.tabs([
        "Restock Recommendations",
        "Supplier Comparison",
        "Supply Disruption Planner",
        "What-If Scenario Planner",
    ])

    with tab_rec:
        _render_restock_recommendations_tab()

    with tab_sup:
        _render_supplier_comparison_tab()

    with tab_crisis:
        _render_crisis_simulation_subsection()

    with tab_sim:
        _render_whatif_strategy_subsection()

    _fx_caption()


# ---------------------------------------------------------------------------
# SECTION 4: PURCHASE ORDERS (SINGLE CENTRALIZED PO MANAGEMENT HUB)
# ---------------------------------------------------------------------------
def render_purchase_orders() -> None:
    render_page_header(
        "Purchase Order Management",
        "Centralized order hub: review generated purchase orders, approve or reject requests, track order history, and download approved PDFs.",
        status_text="Centralized PO Hub",
        status_kind="info",
    )

    pos: List[Dict[str, Any]] = st.session_state.get("purchase_orders", [])
    pending_count = sum(1 for p in pos if p["Status"] in ("Pending", "Pending Manager Approval"))
    approved_count = sum(1 for p in pos if p["Status"] == "Approved")
    rejected_count = sum(1 for p in pos if p["Status"] == "Rejected")
    approved_val = sum(float(p["Total_Cost"]) for p in pos if p["Status"] == "Approved")

    render_kpi_grid(
        [
            {"label": "Total Orders", "value": f"{len(pos)}", "delta": "All recorded orders", "accent": "#69F0AE", "icon": "box"},
            {"label": "Pending Orders", "value": f"{pending_count}", "delta": "Awaiting decision", "accent": "#FFB547", "icon": "clock"},
            {"label": "Approved Orders", "value": f"{approved_count}", "delta": "PDF download ready", "accent": "#00E58A", "icon": "check"},
            {"label": "Rejected Orders", "value": f"{rejected_count}", "delta": "Declined orders", "accent": "#FF5B69", "icon": "alert"},
            {"label": "Total Approved Spend", "value": format_inr(approved_val, 2), "delta": "Confirmed PO value", "accent": "#00E58A", "icon": "rupee"},
        ],
        columns=5,
    )

    po_notice = st.session_state.pop("po_page_notice", None)
    if po_notice:
        kind, msg = po_notice
        getattr(st, kind)(msg)

    if not pos:
        st.info("No purchase orders yet. Open **Autonomous Procurement Planner** and click **Create Purchase Order** or **Send All to Purchase Orders**.")
        _fx_caption()
        return

    # Filters shared across approval cards and order history
    all_products = sorted({item["Product_Name"] for p in pos for item in p.get("Line_Items", [])})
    all_suppliers = sorted({str(p["Supplier_Name"]) for p in pos})

    with st.container(border=True):
        f1, f2, f3 = st.columns(3, gap="medium")
        with f1:
            sel_status = st.selectbox("Filter by Status", ["All Statuses", "Pending", "Approved", "Rejected"], key="po_filter_status")
        with f2:
            sel_product = st.selectbox("Filter by Product", ["All Products"] + all_products, key="po_filter_product")
        with f3:
            sel_supplier = st.selectbox("Filter by Supplier", ["All Suppliers"] + all_suppliers, key="po_filter_supplier")

    filtered_pos: List[Dict[str, Any]] = []
    for p in pos:
        p_status = "Pending" if p["Status"] == "Pending Manager Approval" else p["Status"]
        if sel_status != "All Statuses" and p_status != sel_status:
            continue
        p_prods = {item["Product_Name"] for item in p.get("Line_Items", [])}
        if sel_product != "All Products" and sel_product not in p_prods:
            continue
        if sel_supplier != "All Suppliers" and p["Supplier_Name"] != sel_supplier:
            continue
        filtered_pos.append(p)

    render_section_header("Purchase Order Queue", f"Showing {len(filtered_pos)} of {len(pos)} order(s)")
    if not filtered_pos:
        st.info("No purchase orders match the selected filters.")
    else:
        for idx, po in enumerate(filtered_pos):
            status = "Pending" if po["Status"] == "Pending Manager Approval" else po["Status"]
            badge_cls = (
                "sg-badge-healthy" if status == "Approved" else ("sg-badge-critical" if status == "Rejected" else "sg-badge-high")
            )
            border_accent = "#00E58A" if status == "Approved" else ("#FF5B69" if status == "Rejected" else "#FFB547")
            prod_label = po.get("Product_Names") or ", ".join(item["Product_Name"] for item in po.get("Line_Items", []))
            branch_label = po.get("Branches") or ", ".join(sorted({item["Store_ID"] for item in po.get("Line_Items", [])}))
            unit_price_val = po.get("Unit_Price")
            if unit_price_val is None and po.get("Line_Items"):
                unit_price_val = po["Line_Items"][0]["Unit_Price"]

            st.markdown(
                f"""
                <div class="sg-card" style="border-left: 3px solid {border_accent}; margin-bottom:0.45rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.35rem;">
                        <div>
                            <span class="sg-mono" style="font-size:1.02rem; font-weight:700; color:#00E58A;">{html.escape(po['PO_ID'])}</span>
                            <strong style="margin-left:0.55rem; color:#F0FFF6;">{html.escape(prod_label)}</strong>
                            <span style="color:#A5B9AD; margin-left:0.5rem; font-size:0.83rem;">({html.escape(branch_label)})</span>
                        </div>
                        <span class="sg-badge {badge_cls}">{html.escape(status.upper())}</span>
                    </div>
                    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap:0.4rem; color:#A5B9AD; font-size:0.83rem;">
                        <div>Supplier: <b style="color:#F0FFF6;">{html.escape(po['Supplier_Name'])}</b></div>
                        <div>Quantity: <b style="color:#F0FFF6;">{po['Total_Units']:,} units</b></div>
                        <div>Unit Price: <b style="color:#F0FFF6;">{format_inr(unit_price_val or 0.0, 2)}</b></div>
                        <div>Delivery: <b style="color:#F0FFF6;">{int(po['Expected_Delivery_Days'])} day(s)</b></div>
                        <div>Total Cost: <b style="color:#69F0AE;">{format_inr(po['Total_Cost'], 2)}</b></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Action controls strictly enforce Pending -> Approved/Rejected, and PDF only for Approved
            if status == "Pending":
                b1, b2, b3 = st.columns([1.0, 1.0, 1.6], gap="medium")
                with b1:
                    if st.button("Approve Order", key=f"po_app_{po['PO_ID']}", type="primary", width="stretch"):
                        ok, msg = update_po_status(st.session_state["purchase_orders"], po["PO_ID"], "Approved")
                        if ok:
                            _trigger_po_mobile_alert(po, "Approved")
                            log_agent_activity("PO Approved", f"{po['PO_ID']} ({prod_label}, {format_inr(po['Total_Cost'], 2)}) approved.")
                            st.session_state["po_page_notice"] = ("success", msg)
                        st.rerun()
                with b2:
                    if st.button("Reject Order", key=f"po_rej_{po['PO_ID']}", width="stretch"):
                        ok, msg = update_po_status(st.session_state["purchase_orders"], po["PO_ID"], "Rejected")
                        if ok:
                            _trigger_po_mobile_alert(po, "Rejected")
                            log_agent_activity("PO Rejected", f"{po['PO_ID']} ({prod_label}) rejected.", status="Rejected")
                            st.session_state["po_page_notice"] = ("warning", msg)
                        st.rerun()
                with b3:
                    st.caption("Approve this order to unlock PDF export.")
            elif status == "Approved":
                b_pdf, b_info = st.columns([1.2, 2.4], gap="medium", vertical_alignment="center")
                with b_pdf:
                    pdf_bytes = export_po_pdf(po)
                    st.download_button(
                        "Download PDF",
                        data=pdf_bytes,
                        file_name=f"{po['PO_ID']}.pdf",
                        mime="application/pdf",
                        width="stretch",
                        key=f"po_pdf_{po['PO_ID']}",
                    )
                with b_info:
                    st.caption(f"Approved for store records (does not automatically place a live vendor order) · {po.get('Decision_Note', '')}")
            else:
                st.caption(f"Rejected · PDF export disabled for rejected orders.")

    render_section_header("Order History", "Centralized log of Pending, Approved, and Rejected orders")
    hist_rows = []
    for po in filtered_pos:
        status = "Pending" if po["Status"] == "Pending Manager Approval" else po["Status"]
        prod_label = po.get("Product_Names") or ", ".join(item["Product_Name"] for item in po.get("Line_Items", []))
        branch_label = po.get("Branches") or ", ".join(sorted({item["Store_ID"] for item in po.get("Line_Items", [])}))
        unit_price_val = po.get("Unit_Price")
        if unit_price_val is None and po.get("Line_Items"):
            unit_price_val = po["Line_Items"][0]["Unit_Price"]
        hist_rows.append({
            "PO_ID": po["PO_ID"],
            "Order_Date": po["Order_Date"],
            "Product": prod_label,
            "Branch": branch_label,
            "Supplier": po["Supplier_Name"],
            "Quantity": int(po["Total_Units"]),
            "Unit_Price": format_inr(unit_price_val or 0.0, 2),
            "Delivery_Days": f"{int(po['Expected_Delivery_Days'])}d",
            "Total_Cost": format_inr(po["Total_Cost"], 2),
            "Status": status,
        })

    st.dataframe(
        pd.DataFrame(hist_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "PO_ID": st.column_config.TextColumn("PO ID"),
            "Order_Date": st.column_config.TextColumn("Order Date"),
            "Unit_Price": st.column_config.TextColumn("Unit Price"),
            "Delivery_Days": st.column_config.TextColumn("ETA"),
            "Total_Cost": st.column_config.TextColumn("Total Cost"),
        },
    )

    _fx_caption()


# ---------------------------------------------------------------------------
# SECTION 5: SMARTSCAN — SMART CHECKOUT & REAL-TIME INVENTORY SYNC
# ---------------------------------------------------------------------------
def render_smartscan() -> None:
    render_page_header(
        "SmartScan Checkout",
        "Scan barcodes or enter SKUs, confirm customer checkout, and automatically sync store stock and priority alerts.",
        status_text="Checkout Simulation Active",
        status_kind="info",
    )

    st.markdown(
        """
        <div class="sg-card" style="padding:0.62rem 0.95rem; margin-bottom:0.75rem; border-left:3px solid #00E58A; font-size:0.79rem; color:#A5B9AD;">
            <b style="color:#69F0AE;">Checkout Flow:</b>
            1. Select Branch → 2. Scan / Enter SKU → 3. Identify Product → 4. Select Qty → 5. Add to Cart →
            6. Confirm Sale → 7. Deduct Inventory → 8. Save CSV &amp; Transaction History → 9. Refresh Priority Alerts
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Checkout simulation: Scanning identifies current stock only. Inventory decreases only after clicking Confirm Sale."
    )

    inv_df = st.session_state["inventory_df"]
    sal_df = st.session_state["sales_history_df"]
    cart: List[Dict[str, Any]] = st.session_state.setdefault("smartscan_cart", [])
    txns: List[Dict[str, Any]] = st.session_state.setdefault("smartscan_transactions", [])

    notice = st.session_state.pop("smartscan_notice", None)
    if notice:
        kind, msg = notice
        getattr(st, kind)(msg)

    # Top row: Scanner & Product Checkout (Left) | Shopping Cart & Confirm Sale (Right)
    col_scan, col_cart = st.columns([1.35, 1.0], gap="medium")

    with col_scan:
        render_section_header("1. Scan or Enter Product Barcode / SKU", "Camera scanner with manual SKU fallback")
        branches = sorted(inv_df["Store_ID"].unique().tolist())

        with st.container(border=True):
            b_col, m_col = st.columns([1.0, 1.8], gap="medium")
            with b_col:
                sel_branch = st.selectbox("Store Branch", branches, index=0, key="smartscan_branch")
            with m_col:
                manual_code = st.text_input(
                    "Barcode / SKU / Product Name",
                    value=st.session_state.get("smartscan_last_code", "P001"),
                    placeholder="e.g. P001, P003|STORE_A, or Milk",
                    key="smartscan_manual_input",
                )

            with st.expander("Camera Barcode / QR Scanner (Optional)", expanded=False):
                cam_col, qr_col = st.columns([1.5, 1.0], gap="medium")
                with cam_col:
                    cam_img = st.camera_input("Point camera at a barcode or QR label", key="smartscan_camera")
                    if cam_img is not None:
                        decoded = decode_barcode_image(cam_img.getvalue())
                        if decoded:
                            st.success(f"Camera decoded: `{decoded}`")
                            manual_code = decoded
                        else:
                            st.warning("Could not detect a barcode/QR in this frame. Use the manual SKU field above.")
                with qr_col:
                    sample_qr = generate_demo_qr_png("P001", sel_branch)
                    if sample_qr:
                        st.image(sample_qr, caption=f"Sample QR: P001|{sel_branch}", width=130)

        # Compute unified 5-tier priority engine once for badge consistency & priority queue
        prioritized_df = prioritize_inventory(inv_df, sales_history_df=sal_df)

        # Lookup product without deducting stock
        scanned = lookup_product(inv_df, manual_code, branch=sel_branch)
        if scanned is None:
            st.warning("No matching product found. Enter a valid SKU such as `P001`, `P002`, or `P003`.")
        else:
            avail = scanned["Current_Stock"]
            match_prio = prioritized_df[
                (prioritized_df["Product_ID"] == scanned["Product_ID"])
                & (prioritized_df["Store_ID"] == scanned["Store_ID"])
            ]
            tier_label = (
                str(match_prio["Priority_Tier"].iloc[0])
                if not match_prio.empty
                else ("OUT OF STOCK" if avail <= 0 else "HEALTHY")
            )
            stock_badge = f'<span class="sg-badge {_priority_badge_cls(tier_label)}">{html.escape(tier_label)}</span>'

            # FEFO next-batch preview without deducting inventory
            fefo_line = "No batch expiry date recorded"
            bat_df = st.session_state.get("batches_df", pd.DataFrame())
            if not bat_df.empty:
                ann_b = annotate_batches(bat_df)
                sub_b = ann_b[
                    (ann_b["Product_ID"] == scanned["Product_ID"])
                    & (ann_b["Store_ID"] == scanned["Store_ID"])
                    & (ann_b["Available_Qty"] > 0)
                    & (ann_b["Batch_Expiry_Status"] != "EXPIRED")
                ].sort_values("Days_To_Expiry", ascending=True, na_position="last")
                if not sub_b.empty:
                    fb = sub_b.iloc[0]
                    d_left = int(fb["Days_To_Expiry"]) if pd.notna(fb["Days_To_Expiry"]) else 0
                    src_tag = "DEMO DATA" if bool(fb.get("Is_Synthetic_Demo", True)) else "Batch"
                    fefo_line = f"FEFO Batch {fb['Batch_ID']} · {int(fb['Available_Qty'])}u exp {fb['Expiry_Date']} ({d_left}d, {fb['Batch_Expiry_Status']} · {src_tag})"

            st.markdown(
                f"""
                <div class="sg-spotlight-card" style="margin: 0.45rem 0 0.7rem 0;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.4rem;">
                        <div>
                            {stock_badge}
                            <strong style="font-size:1.02rem; color:#F0FFF6; margin-left:0.5rem;">
                                {html.escape(scanned['Product_Name'])}
                            </strong>
                        </div>
                        <span class="sg-mono" style="color:#00E58A; font-size:1.02rem; font-weight:700;">
                            {format_inr(scanned['Selling_Price'], 2)} / unit
                        </span>
                    </div>
                    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap:0.45rem; font-size:0.83rem;">
                        <div><span style="color:#A5B9AD;">SKU:</span> <b style="color:#F0FFF6;">{html.escape(scanned['Product_ID'])}</b></div>
                        <div><span style="color:#A5B9AD;">Branch:</span> <b style="color:#F0FFF6;">{html.escape(scanned['Store_ID'])}</b></div>
                        <div><span style="color:#A5B9AD;">Available Stock:</span> <b style="color:#69F0AE;">{avail:,} units</b></div>
                    </div>
                    <div style="color:#FDE047; font-size:0.78rem; margin-top:0.35rem;">
                        {html.escape(fefo_line)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            q_col, add_col = st.columns([1.0, 1.4], gap="medium", vertical_alignment="bottom")
            with q_col:
                qty_val = st.number_input(
                    "Sale Quantity",
                    min_value=1,
                    max_value=max(1, avail),
                    value=min(2, max(1, avail)),
                    step=1,
                    key="smartscan_qty_input",
                )
            with add_col:
                if st.button(
                    "Add to Cart",
                    width="stretch",
                    disabled=(avail <= 0),
                    key="btn_smartscan_add",
                ):
                    ok, msg = validate_cart_addition(
                        inv_df,
                        cart,
                        product_id=scanned["Product_ID"],
                        store_id=scanned["Store_ID"],
                        add_qty=int(qty_val),
                    )
                    if not ok:
                        st.session_state["smartscan_notice"] = ("error", msg)
                    else:
                        # Merge into existing cart line for same SKU+Branch
                        merged = False
                        for item in cart:
                            if item["Product_ID"] == scanned["Product_ID"] and item["Store_ID"] == scanned["Store_ID"]:
                                item["Quantity"] += int(qty_val)
                                item["Line_Total"] = round(item["Quantity"] * float(item["Unit_Price"]), 2)
                                merged = True
                                break
                        if not merged:
                            cart.append({
                                "Product_ID": scanned["Product_ID"],
                                "Product_Name": scanned["Product_Name"],
                                "Store_ID": scanned["Store_ID"],
                                "Quantity": int(qty_val),
                                "Unit_Price": float(scanned["Selling_Price"]),
                                "Line_Total": round(int(qty_val) * float(scanned["Selling_Price"]), 2),
                            })
                        st.session_state["smartscan_cart"] = cart
                        st.session_state["smartscan_notice"] = (
                            "success",
                            f"Added {int(qty_val)} × {scanned['Product_Name']} ({scanned['Store_ID']}) to checkout cart. Stock not deducted yet.",
                        )
                    st.rerun()

    with col_cart:
        render_section_header("2. Checkout Cart", f"{sum(int(x['Quantity']) for x in cart)} unit(s) staged")
        if not cart:
            st.info("Your checkout cart is empty. Scan a product and click **Add to Cart**.")
        else:
            cart_df = pd.DataFrame(cart).copy()
            cart_df["Price"] = cart_df["Unit_Price"].map(lambda v: format_inr(v, 2))
            cart_df["Subtotal"] = cart_df["Line_Total"].map(lambda v: format_inr(v, 2))
            st.dataframe(
                cart_df[["Product_Name", "Product_ID", "Store_ID", "Quantity", "Price", "Subtotal"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "Product_ID": st.column_config.TextColumn("SKU"),
                    "Store_ID": st.column_config.TextColumn("Branch"),
                },
            )
            cart_total = sum(float(x["Line_Total"]) for x in cart)
            st.markdown(
                f"""
                <div class="sg-card" style="padding:0.75rem 1rem; border-left:3px solid #00E58A; display:flex; justify-content:space-between; align-items:center;">
                    <span style="color:#A5B9AD; font-size:0.88rem;">Checkout Total</span>
                    <span class="sg-mono" style="color:#00E58A; font-size:1.15rem; font-weight:700;">{format_inr(cart_total, 2)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            c_conf, c_clr = st.columns(2, gap="medium")
            with c_conf:
                if st.button("Confirm Sale", type="primary", width="stretch", key="btn_smartscan_confirm"):
                    result = confirm_checkout_sale(
                        inv_df,
                        cart,
                        existing_transactions=txns,
                        persist=True,
                        batches_df=st.session_state.get("batches_df"),
                    )
                    if not result["ok"]:
                        st.session_state["smartscan_notice"] = ("error", result["message"])
                    else:
                        st.session_state["inventory_df"] = result["inventory_df"]
                        if "batches_df" in result:
                            st.session_state["batches_df"] = result["batches_df"]
                        st.session_state["smartscan_transactions"] = result["transactions"]
                        st.session_state["smartscan_cart"] = []
                        st.session_state["last_inventory_update"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        if st.session_state.get("sound_enabled", False):
                            _queue_page_sound("success")
                        fefo_summary = ", ".join(
                            f"{c['Batch_ID']} (-{c['Units_Deducted']}u)" for c in result.get("fefo_consumed", [])[:3]
                        )
                        fefo_note = f" FEFO: {fefo_summary}." if fefo_summary else ""
                        log_agent_activity(
                            "SmartScan Sale Confirmed",
                            f"{result['message']} Total {format_inr(result['total_amount'], 2)}.{fefo_note} Dashboard, Alerts & Procurement Planner synced.",
                        )
                        st.session_state["smartscan_notice"] = (
                            "success",
                            f"{result['message']} Total: {format_inr(result['total_amount'], 2)}.{fefo_note} Alerts & Dashboard updated.",
                        )
                    st.rerun()
            with c_clr:
                if st.button("Clear Cart", width="stretch", key="btn_smartscan_clear"):
                    st.session_state["smartscan_cart"] = []
                    st.rerun()

    # Smart Inventory Priority Engine (sorted: OUT OF STOCK -> CRITICAL -> LOW STOCK -> HEALTHY -> OVERSTOCK)
    prioritized_df = prioritize_inventory(st.session_state["inventory_df"], sales_history_df=sal_df)
    oos_cnt = int((prioritized_df["Priority_Tier"] == "OUT OF STOCK").sum())
    crit_cnt = int((prioritized_df["Priority_Tier"] == "CRITICAL").sum())
    low_cnt = int((prioritized_df["Priority_Tier"] == "LOW STOCK").sum())

    render_section_header(
        "Smart Inventory Priority Queue",
        f"Sorted by urgency: OUT OF STOCK ({oos_cnt}) → CRITICAL ({crit_cnt}) → LOW STOCK ({low_cnt}) → HEALTHY → OVERSTOCK",
    )

    urgent_items = prioritized_df[prioritized_df["Priority_Tier"].isin(["OUT OF STOCK", "CRITICAL", "LOW STOCK"])]
    if not urgent_items.empty:
        alert_cols = st.columns(min(3, len(urgent_items)), gap="medium")
        for idx, r in enumerate(urgent_items.head(3).itertuples(index=False)):
            badge_cls = _priority_badge_cls(r.Priority_Tier)
            border_c = "#FF5B69" if r.Priority_Tier in ("OUT OF STOCK", "CRITICAL") else "#FB923C"
            with alert_cols[idx]:
                st.markdown(
                    f"""
                    <div class="sg-alert-card" style="border-left: 3px solid {border_c};">
                        <span class="sg-badge {badge_cls}">{html.escape(r.Priority_Tier)}</span>
                        <div style="margin-top:0.35rem; font-weight:600; color:#F0FFF6;">
                            {html.escape(str(r.Product_Name))} ({html.escape(str(r.Store_ID))})
                        </div>
                        <div style="color:#A5B9AD; font-size:0.80rem; margin-top:0.2rem;">
                            Stock: <b style="color:#FF8E98;">{int(r.Current_Stock)} units</b> · Cover: {r.Days_Remaining:.1f}d · Reorder at {r.Reorder_Point:.0f}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    prio_disp = prioritized_df[
        [
            "Priority_Tier",
            "Product_ID",
            "Product_Name",
            "Store_ID",
            "Current_Stock",
            "Days_Remaining",
            "Reorder_Point",
            "Recommended_Action",
        ]
    ]
    st.dataframe(
        prio_disp,
        width="stretch",
        hide_index=True,
        column_config={
            "Priority_Tier": st.column_config.TextColumn("Priority Status"),
            "Product_ID": st.column_config.TextColumn("SKU"),
            "Store_ID": st.column_config.TextColumn("Branch"),
            "Current_Stock": st.column_config.NumberColumn("Available Stock", format="%d"),
            "Days_Remaining": st.column_config.NumberColumn("Days Left", format="%.1f"),
            "Reorder_Point": st.column_config.NumberColumn("Reorder At", format="%.0f"),
            "Recommended_Action": st.column_config.TextColumn("Next Step"),
        },
    )

    # Transaction History
    render_section_header("Sales Transaction History", f"{len(txns)} recorded checkout line(s)")
    if not txns:
        st.info("No SmartScan sales recorded yet.")
    else:
        txn_df = pd.DataFrame(txns).copy()
        txn_df["Total_INR"] = txn_df["Total_Amount"].map(lambda v: format_inr(v, 2))
        st.dataframe(
            txn_df[
                ["Transaction_ID", "Product_Name", "SKU", "Branch", "Quantity_Sold", "Total_INR", "Timestamp", "Status"]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "Transaction_ID": st.column_config.TextColumn("Transaction ID"),
                "Quantity_Sold": st.column_config.NumberColumn("Qty Sold", format="%d"),
                "Total_INR": st.column_config.TextColumn("Total Amount"),
            },
        )

    _fx_caption()
