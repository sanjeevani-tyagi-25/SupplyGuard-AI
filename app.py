"""SupplyGuard AI — Autonomous Retail Supply Chain Intelligence & Procurement Agent."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.currency import DEFAULT_BUDGET_INR, USD_TO_INR, format_inr
from modules.demo_data import DATA_DIR, write_demo_csvs
from modules.inventory_engine import load_and_validate_inventory
from modules.mobile_notification_service import (
    build_mobile_events,
    dispatch_mobile_events,
    get_provider_config,
    load_mobile_history,
    load_owner_settings,
    mask_phone,
    save_mobile_history,
)
from modules.pages import (
    log_agent_activity,
    render_ai_procurement_agent,
    render_command_center,
    render_inventory_intelligence,
    render_purchase_orders,
    render_smartscan,
)
from modules.notification_audio import render_notification_audio_bridge
from modules.procurement_agent import run_procurement_agent
from modules.smartscan_engine import load_transactions, persist_inventory, save_transactions
from modules.store_health_engine import (
    DEMO_SCENARIOS,
    apply_demo_scenario,
    classify_store_products,
    compute_smart_transfers,
    generate_smart_alerts,
    load_alerts_history,
    load_or_init_batches,
    save_alerts_history,
    save_batches,
    sync_alert_state,
)
from modules.ui_theme import inject_theme


st.set_page_config(
    page_title="SupplyGuard AI — Autonomous Supply Chain Command Center",
    page_icon="SG",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_theme()


def _init_session_state(force_reset: bool = False) -> None:
    """Initialize or reset INR demo datasets and application session state."""
    if force_reset or "inventory_df" not in st.session_state:
        inv_csv = DATA_DIR / "inventory.csv"
        sup_csv = DATA_DIR / "suppliers.csv"
        sal_csv = DATA_DIR / "sales_history.csv"

        if force_reset or not (inv_csv.exists() and sup_csv.exists() and sal_csv.exists()):
            write_demo_csvs(DATA_DIR)
            if force_reset:
                save_transactions([])
                save_alerts_history([])
                save_mobile_history([])

        inv_df, _ = load_and_validate_inventory(inv_csv)
        sup_df = pd.read_csv(sup_csv)
        sal_df = pd.read_csv(sal_csv)

        st.session_state["inventory_df"] = inv_df
        st.session_state["batches_df"] = load_or_init_batches(inv_df, force_reset=force_reset)
        st.session_state["suppliers_df"] = sup_df
        st.session_state["sales_history_df"] = sal_df
        st.session_state["smartscan_transactions"] = [] if force_reset else load_transactions()
        st.session_state["smartscan_cart"] = []
        st.session_state["smart_alerts"] = [] if force_reset else load_alerts_history()
        st.session_state["owner_notification_settings"] = load_owner_settings()
        st.session_state["mobile_notifications_history"] = [] if force_reset else load_mobile_history()
        st.session_state["otp_challenge"] = None
        st.session_state["otp_notice"] = None
        st.session_state["mobile_test_notice"] = None
        st.session_state["alert_toast_keys"] = set()
        st.session_state["alerts_bootstrapped"] = False
        st.session_state.setdefault("sound_enabled", False)
        st.session_state.setdefault("desktop_notify_enabled", True)
        st.session_state["queued_sound_event"] = None
        st.session_state["queued_desktop_alerts"] = []
        st.session_state["request_desktop_perm"] = False
        st.session_state.setdefault("sound_seq", 0)
        st.session_state["active_demo_scenario"] = "Baseline Store Mix"
        st.session_state["data_source_label"] = "Demo Supermarket Chain (2 Branches)"
        st.session_state["available_budget"] = DEFAULT_BUDGET_INR
        st.session_state["supplier_weights"] = {"delivery": 0.35, "reliability": 0.35, "price": 0.30}
        st.session_state["disrupted_suppliers"] = {}
        st.session_state["purchase_orders"] = []
        st.session_state["crisis_result"] = None
        st.session_state["crisis_approval_status"] = "Pending Manager Approval"
        st.session_state["agent_logs"] = [
            {
                "Timestamp": "10:00:00",
                "Action": "Inventory Loaded",
                "Detail": "Loaded 15 products across STORE_A & STORE_B with 90-day sales history and supplier catalog (INR).",
                "Status": "Ready",
            }
        ]
    if "last_inventory_update" not in st.session_state or force_reset:
        from datetime import datetime
        st.session_state["last_inventory_update"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


_init_session_state(force_reset=False)


def _enqueue_sound(kind: str) -> None:
    """Queue a single deduplicated sound event for the active browser session."""
    seq = int(st.session_state.get("sound_seq", 0)) + 1
    st.session_state["sound_seq"] = seq
    st.session_state["queued_sound_event"] = {"id": f"snd-{seq}", "kind": kind}


def _sync_live_alerts() -> None:
    """Keep CSV-backed Store Alerts & verified Owner Mobile Notifications synced across reruns."""
    inv_df = st.session_state["inventory_df"]
    sup_df = st.session_state["suppliers_df"]
    sal_df = st.session_state["sales_history_df"]
    bat_df = st.session_state["batches_df"]
    budget = float(st.session_state.get("available_budget", DEFAULT_BUDGET_INR))

    classified = classify_store_products(inv_df, sal_df, bat_df)
    fresh = generate_smart_alerts(classified, batches_df=bat_df)
    transfers = compute_smart_transfers(classified, batches_df=bat_df)

    # Share cached agent run for current state to avoid duplicate Ridge fits across widgets
    cache_sig = (
        len(inv_df),
        float(inv_df["Current_Stock"].sum()),
        float(bat_df["Available_Qty"].sum()) if not bat_df.empty else 0.0,
        round(budget, 2),
        str(st.session_state.get("last_inventory_update", "")),
    )
    if st.session_state.get("_cached_agent_sig") != cache_sig:
        st.session_state["_cached_agent_out"] = run_procurement_agent(
            inventory_df=inv_df,
            suppliers_df=sup_df,
            sales_history_df=sal_df,
            available_budget=budget,
            supplier_weights=st.session_state.get("supplier_weights", {"delivery": 0.35, "reliability": 0.35, "price": 0.30}),
            disrupted_suppliers=st.session_state.get("disrupted_suppliers", {}),
        )
        st.session_state["_cached_agent_sig"] = cache_sig

    agent_out = st.session_state["_cached_agent_out"]

    bootstrapped = st.session_state.get("alerts_bootstrapped", False)
    seen_keys: set[str] = st.session_state.setdefault("alert_toast_keys", set())

    merged, newly_triggered = sync_alert_state(
        st.session_state.get("smart_alerts", []),
        fresh,
        suppressed_toasts=seen_keys,
        persist=True,
    )
    st.session_state["smart_alerts"] = merged
    st.session_state["classified_store_df"] = classified
    st.session_state["smart_transfers_cache"] = transfers

    # Automatic Mobile Notification dispatch when owner mobile number is OTP-verified
    owner_settings = st.session_state.setdefault("owner_notification_settings", load_owner_settings())
    if owner_settings.get("Phone_Verified"):
        mob_events = build_mobile_events(
            smart_alerts=merged,
            recommendations=agent_out.get("recommendations", []),
            transfers=transfers,
            owner_settings=owner_settings,
        )
        mob_hist, mob_dispatched = dispatch_mobile_events(
            mob_events,
            owner_settings=owner_settings,
            history=st.session_state.get("mobile_notifications_history", []),
            persist=True,
        )
        st.session_state["mobile_notifications_history"] = mob_hist
        if bootstrapped and mob_dispatched:
            live_ok = [d for d in mob_dispatched if d["Status"] in ("Sent", "Delivered")]
            demo_ok = [d for d in mob_dispatched if d["Mode"] == "DEMO MODE"]
            if live_ok:
                st.toast(
                    f"Mobile alert dispatched via {live_ok[0]['Channel']}: {live_ok[0]['Product_Name']} ({live_ok[0]['Store_ID']})",
                    icon="📱",
                )
            elif demo_ok:
                st.toast(
                    f"DEMO MODE mobile alert simulated ({demo_ok[0]['Channel']}): {demo_ok[0]['Product_Name']}",
                    icon="📱",
                )

    if not bootstrapped:
        # Mark baseline active alerts so repeated page refreshes never duplicate baseline toasts/sounds
        st.session_state["alerts_bootstrapped"] = True
        for a in merged:
            seen_keys.add(a["Alert_Key"])
        st.session_state["alert_toast_keys"] = seen_keys
    elif newly_triggered:
        urgent_new = [a for a in newly_triggered if a.get("Sound_Tier") == "urgent" or a.get("Severity") == "URGENT"]
        low_new = [a for a in newly_triggered if a not in urgent_new and a.get("Category") == "LOW STOCK"]

        # Show visible in-app toast notifications for urgent/new inventory alerts
        toast_pool = urgent_new or low_new or newly_triggered
        for al in toast_pool[:3]:
            icon = "🚨" if al.get("Sound_Tier") == "urgent" else "⚠️"
            st.toast(
                f"{al['Category']} · {al['Product_Name']} ({al['Store_ID']}): {al['Reason']}",
                icon=icon,
            )

        # Play highest-priority audible alert sound when enabled (urgent overrides low/success)
        if st.session_state.get("sound_enabled", False):
            if urgent_new:
                _enqueue_sound("urgent")
            elif low_new:
                _enqueue_sound("normal")

        if st.session_state.get("desktop_notify_enabled", True):
            st.session_state["queued_desktop_alerts"] = (urgent_new or toast_pool)[:3]


_sync_live_alerts()

# Dispatch any pending audible chime or desktop notification once per event, then clear queue
render_notification_audio_bridge(
    sound_enabled=bool(st.session_state.get("sound_enabled", False)),
    queued_sound=st.session_state.pop("queued_sound_event", None),
    desktop_alerts=st.session_state.pop("queued_desktop_alerts", None),
    request_desktop_permission=bool(st.session_state.pop("request_desktop_perm", False)),
)

PAGES = [
    "Inventory Command Dashboard",
    "Smart Inventory Analytics",
    "Autonomous Procurement Planner",
    "Purchase Order Management",
    "SmartScan Checkout",
]

# ---------------------------------------------------------------------------
# TOP HORIZONTAL NAVIGATION BAR
# ---------------------------------------------------------------------------
nav_brand, nav_tabs, nav_settings = st.columns([1.48, 7.92, 2.60], vertical_alignment="center")

with nav_brand:
    st.markdown(
        """
        <div class="sg-navbar-anchor"></div>
        <div class="sg-brand-wrap">
            <div class="sg-brand-icon">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#00E58A" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                    <path d="M9 12l2 2 4-4"/>
                </svg>
            </div>
            <div>
                <div class="sg-brand-title">SupplyGuard <span style="color:#00E58A;">AI</span></div>
                <div class="sg-brand-sub">Retail Procurement · INR</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with nav_tabs:
    selected_page = st.radio(
        "Navigation",
        PAGES,
        horizontal=True,
        key="nav_page",
        label_visibility="collapsed",
    )

with nav_settings:
    alerts_list = st.session_state.get("smart_alerts", [])
    active_alerts = [a for a in alerts_list if a["Status"] == "Active"]
    urgent_cnt = sum(1 for a in active_alerts if a["Severity"] == "URGENT")
    sound_on = bool(st.session_state.get("sound_enabled", False))
    bell_col, snd_col, ws_col = st.columns([0.92, 0.56, 1.12], gap="small", vertical_alignment="center")

    with bell_col:
        bell_label = f"🔔 {len(active_alerts)}" if active_alerts else "🔔 0"
        owner_cfg = st.session_state.get("owner_notification_settings", {})
        prov_cfg = get_provider_config()
        mob_hist = st.session_state.get("mobile_notifications_history", [])
        with st.popover(bell_label, width="stretch", help="Open real-time alerts, sound & mobile notification status"):
            phone_lbl = (
                f"Verified ({mask_phone(owner_cfg.get('Phone_Number', ''))})"
                if owner_cfg.get("Phone_Verified")
                else "Unverified (+91 OTP needed)"
            )
            wa_mode = "LIVE" if prov_cfg["whatsapp_configured"] else "DEMO MODE"
            sms_mode = "LIVE" if prov_cfg["sms_configured"] else "DEMO MODE"
            st.markdown(f"**Unread Alerts:** {len(active_alerts)} ({urgent_cnt} urgent)")
            st.caption(
                f"Owner Phone: **{phone_lbl}** · WhatsApp: **{wa_mode}** · SMS Backup: **{sms_mode}** · "
                f"Mobile Dispatches: **{len(mob_hist)}**"
            )
            st.caption("Configure +91 OTP & alert preferences in Dashboard → Owner Notification Settings.")
            s1, s2 = st.columns(2, gap="small")
            with s1:
                if sound_on:
                    if st.button("🔊 Disable Sound", key="bell_toggle_sound_off", width="stretch"):
                        st.session_state["sound_enabled"] = False
                        st.rerun()
                else:
                    if st.button("🔇 Enable Sound", key="bell_toggle_sound_on", type="primary", width="stretch"):
                        st.session_state["sound_enabled"] = True
                        st.session_state["request_desktop_perm"] = True
                        _enqueue_sound("test")
                        st.rerun()
            with s2:
                if st.button("Test Sound", key="bell_test_sound", width="stretch"):
                    if not sound_on:
                        st.session_state["sound_enabled"] = True
                    _enqueue_sound("urgent")
                    st.rerun()

            if active_alerts:
                if st.button(f"Mark All as Read ({len(active_alerts)})", key="bell_mark_all_read", width="stretch"):
                    for a in alerts_list:
                        if a["Status"] == "Active":
                            a["Status"] = "Acknowledged"
                    save_alerts_history(alerts_list)
                    st.rerun()
                st.divider()
                for al in active_alerts[:6]:
                    st.markdown(
                        f"**[{al['Severity']}] {al['Category']} · {al['Product_Name']} ({al['Store_ID']})**  \n"
                        f"<span style='font-size:0.78rem; color:#D8EFE2;'>Qty: {int(al['Quantity_Affected'])} · {al.get('Reason', al['Detail_Info'])}</span>  \n"
                        f"<span style='font-size:0.73rem; color:#69F0AE;'>Action: {al['Recommended_Action']}</span>  \n"
                        f"<span style='font-size:0.70rem; color:#A5B9AD;'>{al.get('Updated_At', '')}</span>",
                        unsafe_allow_html=True,
                    )
                    if st.button("Mark as Read", key=f"bell_ack_{al['Alert_ID']}", width="stretch"):
                        al["Status"] = "Acknowledged"
                        save_alerts_history(alerts_list)
                        st.rerun()
                if len(active_alerts) > 6:
                    st.caption(f"+ {len(active_alerts) - 6} more unread alerts in Dashboard Attention Required.")
            else:
                st.success("All alerts marked as read or resolved.")

    with snd_col:
        snd_lbl = "🔊" if sound_on else "🔇"
        snd_help = "Sound Alerts ON — Click to mute" if sound_on else "Sound Muted — Click to enable audible alerts"
        if st.button(snd_lbl, key="hdr_sound_btn", width="stretch", help=snd_help):
            st.session_state["sound_enabled"] = not sound_on
            if not sound_on:
                st.session_state["request_desktop_perm"] = True
                _enqueue_sound("test")
            st.rerun()

    with ws_col:
        with st.popover("Workspace", width="stretch"):
            inv_df = st.session_state["inventory_df"]
            n_products = int(inv_df["Product_ID"].nunique())
            n_branches = int(inv_df["Store_ID"].nunique())
            op_mode = "Disruption Plan Active" if st.session_state.get("crisis_result") else "Standard Operations"
            st.markdown(f"**Status:** {op_mode}")
            st.markdown(f"**Catalog:** {n_products} products across {n_branches} branches")
            st.markdown(f"**Store Data:** {st.session_state.get('data_source_label', 'Demo Retail')}")
            st.markdown(f"**Procurement Budget:** {format_inr(st.session_state.get('available_budget', DEFAULT_BUDGET_INR))}")
            st.markdown(f"**Demo FX Rate:** 1 USD = ₹{USD_TO_INR:.2f} INR")
            st.divider()
            st.markdown("**Demo Mode (Hackathon Scenarios)**")
            st.caption("Synthetic batch expiry schedules labeled as DEMO DATA.")
            scenario_names = list(DEMO_SCENARIOS.keys())
            cur_scen = st.session_state.get("active_demo_scenario", scenario_names[0])
            scen_idx = scenario_names.index(cur_scen) if cur_scen in scenario_names else 0
            picked_scen = st.selectbox(
                "Select Demo Scenario",
                scenario_names,
                index=scen_idx,
                key="ws_demo_scenario",
            )
            st.caption(DEMO_SCENARIOS[picked_scen])
            if st.button("Apply Demo Scenario", width="stretch", key="btn_apply_demo_scenario"):
                if picked_scen == "Baseline Store Mix":
                    _init_session_state(force_reset=True)
                    log_agent_activity("Demo Mode", "Restored Baseline Store Mix dataset.")
                else:
                    # Start cleanly from baseline, seed baseline toast keys so only the scenario's
                    # target alert fires fresh visible & audible notifications cleanly
                    _init_session_state(force_reset=True)
                    base_cls = classify_store_products(
                        st.session_state["inventory_df"],
                        st.session_state["sales_history_df"],
                        st.session_state["batches_df"],
                    )
                    base_alerts = generate_smart_alerts(base_cls, batches_df=st.session_state["batches_df"])
                    base_merged, _ = sync_alert_state([], base_alerts, suppressed_toasts=set(), persist=False)
                    seen_set = {a["Alert_Key"] for a in base_merged}
                    if picked_scen == "Scenario 2: Basmati Rice 1.8d Critical vs STORE_B":
                        seen_set.discard("STOCK:CRIT:STORE_A:P003")
                        base_merged = [a for a in base_merged if a["Alert_Key"] != "STOCK:CRIT:STORE_A:P003"]
                    elif picked_scen == "Scenario 1: Whole Milk Expiring in 2 Days":
                        seen_set.discard("BATCH:URGENT:STORE_A:P001:DEMO-P001-A-B1")
                        base_merged = [a for a in base_merged if a["Alert_Key"] != "BATCH:URGENT:STORE_A:P001:DEMO-P001-A-B1"]
                    st.session_state["smart_alerts"] = base_merged
                    st.session_state["alert_toast_keys"] = seen_set

                    new_inv, new_sal, new_bat, s_msg = apply_demo_scenario(
                        picked_scen,
                        st.session_state["inventory_df"],
                        st.session_state["sales_history_df"],
                        st.session_state["batches_df"],
                    )
                    st.session_state["inventory_df"] = new_inv
                    st.session_state["sales_history_df"] = new_sal
                    st.session_state["batches_df"] = new_bat
                    st.session_state["active_demo_scenario"] = picked_scen
                    st.session_state["alerts_bootstrapped"] = True
                    persist_inventory(new_inv)
                    save_batches(new_bat)
                    log_agent_activity("Demo Scenario Applied", s_msg)
                st.rerun()
            if st.button("Reset Demo Data", width="stretch", key="btn_reset_demo"):
                _init_session_state(force_reset=True)
                log_agent_activity("Demo Reset", "Restored default 15-SKU INR demo datasets & cleared PO queue.")
                st.rerun()

# ---------------------------------------------------------------------------
# PAGE ROUTING (4 CORE SECTIONS)
# ---------------------------------------------------------------------------
if selected_page == "Inventory Command Dashboard":
    render_command_center()
elif selected_page == "Smart Inventory Analytics":
    render_inventory_intelligence()
elif selected_page == "Autonomous Procurement Planner":
    render_ai_procurement_agent()
elif selected_page == "Purchase Order Management":
    render_purchase_orders()
elif selected_page == "SmartScan Checkout":
    render_smartscan()
