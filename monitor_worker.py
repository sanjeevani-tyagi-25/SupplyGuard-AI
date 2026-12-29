"""Background headless notification monitor for SupplyGuard AI.

Evaluates inventory, expiry batches, smart transfers, and urgent procurement
recommendations on a schedule and dispatches WhatsApp/SMS notifications to the
OTP-verified shop owner even when the Streamlit web dashboard is closed.

Usage:
    python monitor_worker.py --once
    python monitor_worker.py --interval 60
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from modules.currency import DEFAULT_BUDGET_INR
from modules.demo_data import DATA_DIR
from modules.inventory_engine import load_and_validate_inventory
from modules.mobile_notification_service import (
    build_mobile_events,
    dispatch_mobile_events,
    load_mobile_history,
    load_owner_settings,
)
from modules.procurement_agent import run_procurement_agent
from modules.store_health_engine import (
    classify_store_products,
    compute_smart_transfers,
    generate_smart_alerts,
    load_alerts_history,
    load_or_init_batches,
    sync_alert_state,
)


def run_monitor_cycle(data_dir: Path = DATA_DIR) -> int:
    """Execute one full evaluation & mobile notification dispatch cycle."""
    inv_path = data_dir / "inventory.csv"
    sup_path = data_dir / "suppliers.csv"
    sal_path = data_dir / "sales_history.csv"
    if not (inv_path.exists() and sup_path.exists() and sal_path.exists()):
        return 0

    inv_df, _ = load_and_validate_inventory(inv_path)
    sup_df = pd.read_csv(sup_path)
    sal_df = pd.read_csv(sal_path)
    bat_df = load_or_init_batches(inv_df, path=data_dir / "inventory_batches.csv")

    classified = classify_store_products(inv_df, sal_df, bat_df)
    fresh_alerts = generate_smart_alerts(classified, batches_df=bat_df)
    existing_alerts = load_alerts_history(path=data_dir / "alerts_history.csv")
    merged_alerts, _ = sync_alert_state(
        existing_alerts,
        fresh_alerts,
        persist=True,
        path=data_dir / "alerts_history.csv",
    )

    transfers = compute_smart_transfers(classified, batches_df=bat_df)
    agent_out = run_procurement_agent(
        inventory_df=inv_df,
        suppliers_df=sup_df,
        sales_history_df=sal_df,
        available_budget=DEFAULT_BUDGET_INR,
    )

    owner_settings = load_owner_settings(path=data_dir / "owner_notification_settings.csv")
    if not owner_settings.get("Phone_Verified"):
        return 0

    events = build_mobile_events(
        smart_alerts=merged_alerts,
        recommendations=agent_out.get("recommendations", []),
        transfers=transfers,
        owner_settings=owner_settings,
    )
    history = load_mobile_history(path=data_dir / "mobile_notifications_history.csv")
    _, sent = dispatch_mobile_events(
        events,
        owner_settings=owner_settings,
        history=history,
        persist=True,
        history_path=data_dir / "mobile_notifications_history.csv",
    )
    return len(sent)


def main() -> None:
    parser = argparse.ArgumentParser(description="SupplyGuard AI background owner mobile alert monitor.")
    parser.add_argument("--once", action="store_true", help="Run a single monitoring cycle and exit.")
    parser.add_argument("--interval", type=int, default=60, help="Polling interval in seconds (default: 60).")
    args = parser.parse_args()

    if args.once:
        cnt = run_monitor_cycle()
        print(f"[{datetime.now().isoformat(timespec='seconds')}] Monitor cycle completed: {cnt} notification(s) dispatched.")
        return

    print(f"SupplyGuard AI Mobile Monitor running every {args.interval}s (Ctrl+C to stop)...")
    while True:
        try:
            cnt = run_monitor_cycle()
            if cnt > 0:
                print(f"[{datetime.now().isoformat(timespec='seconds')}] Dispatched {cnt} notification(s).")
        except Exception as exc:
            print(f"[{datetime.now().isoformat(timespec='seconds')}] Monitor cycle error: {exc}")
        time.sleep(max(10, args.interval))


if __name__ == "__main__":
    main()
