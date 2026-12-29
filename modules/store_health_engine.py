"""Store-wise Inventory Health, Batch Expiry (FEFO), Smart Alerts & Branch Transfer Engine.

Tracks product health across STORE_A and STORE_B with multi-label status
classification, synthetic demo batch expiry schedules (clearly labelled as
DEMO DATA), persistent de-duplicated notifications, and safe cross-store transfers.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.currency import DEFAULT_TRANSFER_COST_PER_UNIT_INR, format_inr
from modules.demo_data import DATA_DIR
from modules.forecasting_engine import forecast_product_demand
from modules.inventory_engine import get_inventory_status


BATCHES_FILE = DATA_DIR / "inventory_batches.csv"
ALERTS_FILE = DATA_DIR / "alerts_history.csv"

ALERT_CSV_COLUMNS = [
    "Alert_ID",
    "Alert_Key",
    "Severity",
    "Sound_Tier",
    "Category",
    "Product_ID",
    "Product_Name",
    "Store_ID",
    "Quantity_Affected",
    "Reason",
    "Detail_Info",
    "Recommended_Action",
    "Status",
    "Created_At",
    "Updated_At",
]

BATCH_COLUMNS = [
    "Product_ID",
    "Product_Name",
    "Store_ID",
    "Batch_ID",
    "Available_Qty",
    "Expiry_Date",
    "Is_Synthetic_Demo",
]

REQUIRED_STATUSES = [
    "EXPIRING SOON",
    "EXPIRED",
    "OUT OF STOCK",
    "CRITICAL STOCK",
    "LOW STOCK",
    "OVERSTOCK",
    "HIGH DEMAND",
    "LOW USAGE",
    "HEALTHY",
]


# ---------------------------------------------------------------------------
# 1. BATCH-WISE EXPIRY TRACKING & FEFO LOGIC
# ---------------------------------------------------------------------------
def build_demo_batches(
    inventory_df: pd.DataFrame,
    reference_date: Optional[date] = None,
) -> pd.DataFrame:
    """Create clearly labelled synthetic demo batch records matching current stock totals."""
    ref = reference_date or date.today()
    rows: List[Dict[str, Any]] = []

    # Curated demo expiry offsets so Hackathon scenarios showcase EXPIRED, URGENT (<=3d),
    # EXPIRING SOON (<=7d), and HEALTHY batches across both STORE_A and STORE_B.
    demo_batch_specs: Dict[Tuple[str, str], List[Tuple[float, int]]] = {
        # Scenario A: Artisan Bread Loaf at STORE_A has an urgent batch expiring in 2 days
        ("P002", "STORE_A"): [(0.45, 2), (0.55, 5)],
        ("P002", "STORE_B"): [(0.40, 4), (0.60, 7)],
        # Fresh Vegetables Mix at STORE_A also has a 2-day batch + fresher stock
        ("P011", "STORE_A"): [(0.35, 2), (0.65, 6)],
        ("P011", "STORE_B"): [(0.30, 5), (0.70, 9)],
        # Milk: STORE_A low stock (expires in 4 days), STORE_B high surplus in 2 batches
        ("P001", "STORE_A"): [(1.00, 4)],
        ("P001", "STORE_B"): [(0.30, 6), (0.70, 12)],
        # Butter Biscuits: STORE_A overstocked batch expiring in 5 days
        ("P004", "STORE_A"): [(0.65, 5), (0.35, 20)],
        # Farm Fresh Eggs: STORE_A urgent/soon batch + STORE_B expired sample small batch (6 units)
        ("P007", "STORE_A"): [(0.50, 3), (0.50, 10)],
        ("P007", "STORE_B"): [(0.05, -1), (0.95, 14)],
        # Salted Butter small aging batch at STORE_B
        ("P010", "STORE_B"): [(0.15, 6), (0.85, 28)],
    }

    for r in inventory_df.itertuples(index=False):
        pid = str(r.Product_ID)
        pname = str(r.Product_Name)
        sid = str(r.Store_ID)
        total_qty = max(0, int(round(float(r.Current_Stock))))

        exp_raw = getattr(r, "Expiry_Date", None)
        exp_ts = pd.to_datetime(exp_raw, errors="coerce")
        fallback_days = int((exp_ts.date() - ref).days) if pd.notna(exp_ts) else 30

        spec = demo_batch_specs.get((pid, sid))
        if spec and total_qty > 0:
            allocated = 0
            for idx, (ratio, days_offset) in enumerate(spec):
                if idx == len(spec) - 1:
                    b_qty = max(0, total_qty - allocated)
                else:
                    b_qty = min(total_qty - allocated, max(1, int(round(total_qty * ratio))))
                allocated += b_qty
                rows.append({
                    "Product_ID": pid,
                    "Product_Name": pname,
                    "Store_ID": sid,
                    "Batch_ID": f"DEMO-{pid}-{sid[-1]}-B{idx + 1}",
                    "Available_Qty": b_qty,
                    "Expiry_Date": (ref + timedelta(days=days_offset)).isoformat(),
                    "Is_Synthetic_Demo": True,
                })
        else:
            exp_date_str = (ref + timedelta(days=max(1, fallback_days))).isoformat() if pd.isna(exp_ts) else exp_ts.strftime("%Y-%m-%d")
            rows.append({
                "Product_ID": pid,
                "Product_Name": pname,
                "Store_ID": sid,
                "Batch_ID": f"DEMO-{pid}-{sid[-1]}-B1",
                "Available_Qty": total_qty,
                "Expiry_Date": exp_date_str,
                "Is_Synthetic_Demo": bool(pd.isna(exp_ts) or True),
            })

    return pd.DataFrame(rows, columns=BATCH_COLUMNS)


def save_batches(batches_df: pd.DataFrame, path: Optional[Path] = None) -> None:
    """Persist inventory batch schedule to CSV."""
    target = path or BATCHES_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    out = batches_df.copy()
    out["Expiry_Date"] = pd.to_datetime(out["Expiry_Date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    out[BATCH_COLUMNS].to_csv(target, index=False)


def sync_batches_with_inventory(
    batches_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    reference_date: Optional[date] = None,
) -> pd.DataFrame:
    """Keep batch quantities reconciled with inventory_df (handles CSV uploads & edits safely)."""
    ref = reference_date or date.today()
    bdf = batches_df.copy() if batches_df is not None and not batches_df.empty else pd.DataFrame(columns=BATCH_COLUMNS)
    for col in BATCH_COLUMNS:
        if col not in bdf.columns:
            bdf[col] = True if col == "Is_Synthetic_Demo" else ""

    bdf["Available_Qty"] = pd.to_numeric(bdf["Available_Qty"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    bdf["Product_ID"] = bdf["Product_ID"].astype(str).str.strip()
    bdf["Store_ID"] = bdf["Store_ID"].astype(str).str.strip()

    synced_chunks: List[pd.DataFrame] = []
    for r in inventory_df.itertuples(index=False):
        pid = str(r.Product_ID).strip()
        sid = str(r.Store_ID).strip()
        pname = str(r.Product_Name)
        inv_qty = max(0, int(round(float(r.Current_Stock))))

        sub = bdf[(bdf["Product_ID"] == pid) & (bdf["Store_ID"] == sid)].copy()
        if sub.empty:
            exp_ts = pd.to_datetime(getattr(r, "Expiry_Date", None), errors="coerce")
            has_real_exp = pd.notna(exp_ts)
            exp_str = exp_ts.strftime("%Y-%m-%d") if has_real_exp else (ref + timedelta(days=30)).isoformat()
            sub = pd.DataFrame([{
                "Product_ID": pid,
                "Product_Name": pname,
                "Store_ID": sid,
                "Batch_ID": f"BATCH-{pid}-{sid[-1]}-01",
                "Available_Qty": inv_qty,
                "Expiry_Date": exp_str,
                "Is_Synthetic_Demo": not has_real_exp,
            }])
        else:
            sub["Product_Name"] = pname
            cur_sum = int(sub["Available_Qty"].sum())
            if cur_sum != inv_qty:
                diff = inv_qty - cur_sum
                # Sort by earliest expiry first when deducting, latest expiry when adding
                sub["_exp_sort"] = pd.to_datetime(sub["Expiry_Date"], errors="coerce").fillna(pd.Timestamp("2099-12-31"))
                if diff < 0:
                    need_cut = -diff
                    sub = sub.sort_values("_exp_sort", ascending=True).reset_index(drop=True)
                    for i in range(len(sub)):
                        if need_cut <= 0:
                            break
                        avail = int(sub.loc[i, "Available_Qty"])
                        take = min(avail, need_cut)
                        sub.loc[i, "Available_Qty"] = avail - take
                        need_cut -= take
                else:
                    sub = sub.sort_values("_exp_sort", ascending=False).reset_index(drop=True)
                    sub.loc[0, "Available_Qty"] = int(sub.loc[0, "Available_Qty"]) + diff
                sub = sub.drop(columns=["_exp_sort"])

        synced_chunks.append(sub[BATCH_COLUMNS])

    if not synced_chunks:
        return pd.DataFrame(columns=BATCH_COLUMNS)
    return pd.concat(synced_chunks, ignore_index=True)


def load_or_init_batches(
    inventory_df: pd.DataFrame,
    path: Optional[Path] = None,
    force_reset: bool = False,
    reference_date: Optional[date] = None,
) -> pd.DataFrame:
    """Load batches CSV or initialize realistic synthetic demo batches cleanly."""
    target = path or BATCHES_FILE
    if not force_reset and target.exists():
        try:
            existing = pd.read_csv(target)
            if not existing.empty:
                synced = sync_batches_with_inventory(existing, inventory_df, reference_date=reference_date)
                save_batches(synced, path=target)
                return synced
        except Exception:
            pass

    fresh = build_demo_batches(inventory_df, reference_date=reference_date)
    save_batches(fresh, path=target)
    return fresh


def annotate_batches(
    batches_df: pd.DataFrame,
    reference_date: Optional[date] = None,
) -> pd.DataFrame:
    """Attach Days_To_Expiry and Batch_Expiry_Status (EXPIRED / URGENT / EXPIRING SOON / HEALTHY)."""
    ref_ts = pd.Timestamp(reference_date or date.today())
    df = batches_df.copy()
    if df.empty:
        df["Days_To_Expiry"] = pd.Series(dtype=float)
        df["Batch_Expiry_Status"] = pd.Series(dtype=str)
        return df

    exp_dt = pd.to_datetime(df["Expiry_Date"], errors="coerce")
    df["Days_To_Expiry"] = (exp_dt - ref_ts).dt.days
    days = df["Days_To_Expiry"].fillna(9999)

    df["Batch_Expiry_Status"] = np.select(
        [
            exp_dt.isna(),
            days <= 0,
            days <= 3,
            days <= 7,
        ],
        [
            "HEALTHY",
            "EXPIRED",
            "URGENT",
            "EXPIRING SOON",
        ],
        default="HEALTHY",
    )
    return df


def deduct_batches_fefo(
    batches_df: pd.DataFrame,
    product_id: str,
    store_id: str,
    sold_qty: int,
    reference_date: Optional[date] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """Consume stock using FEFO (earliest-expiring valid non-expired batch first)."""
    ref_ts = pd.Timestamp(reference_date or date.today())
    bdf = batches_df.copy()
    warnings: List[str] = []
    consumed: List[Dict[str, Any]] = []

    if sold_qty <= 0 or bdf.empty:
        return bdf, consumed, warnings

    bdf["_exp_dt"] = pd.to_datetime(bdf["Expiry_Date"], errors="coerce")
    mask = (bdf["Product_ID"] == product_id) & (bdf["Store_ID"] == store_id) & (bdf["Available_Qty"] > 0)
    candidates = bdf[mask].copy()
    if candidates.empty:
        return bdf.drop(columns=["_exp_dt"]), consumed, warnings

    # Partition into valid (non-expired) vs expired batches; prioritize earliest valid FEFO first
    valid_idx = candidates[candidates["_exp_dt"].isna() | (candidates["_exp_dt"] > ref_ts)].sort_values(
        "_exp_dt", ascending=True, na_position="last"
    ).index.tolist()
    expired_idx = candidates[candidates["_exp_dt"].notna() & (candidates["_exp_dt"] <= ref_ts)].sort_values(
        "_exp_dt", ascending=True
    ).index.tolist()

    remaining = int(sold_qty)
    for idx in valid_idx:
        if remaining <= 0:
            break
        avail = int(bdf.loc[idx, "Available_Qty"])
        take = min(avail, remaining)
        if take > 0:
            bdf.loc[idx, "Available_Qty"] = avail - take
            remaining -= take
            consumed.append({
                "Batch_ID": str(bdf.loc[idx, "Batch_ID"]),
                "Expiry_Date": str(bdf.loc[idx, "Expiry_Date"]),
                "Units_Deducted": take,
                "Was_Expired_Fallback": False,
            })

    if remaining > 0 and expired_idx:
        warnings.append(
            f"Valid FEFO batches insufficient for {product_id} ({store_id}); remaining {remaining} unit(s) deducted from held expired batch record."
        )
        for idx in expired_idx:
            if remaining <= 0:
                break
            avail = int(bdf.loc[idx, "Available_Qty"])
            take = min(avail, remaining)
            if take > 0:
                bdf.loc[idx, "Available_Qty"] = avail - take
                remaining -= take
                consumed.append({
                    "Batch_ID": str(bdf.loc[idx, "Batch_ID"]),
                    "Expiry_Date": str(bdf.loc[idx, "Expiry_Date"]),
                    "Units_Deducted": take,
                    "Was_Expired_Fallback": True,
                })

    return bdf.drop(columns=["_exp_dt"]), consumed, warnings


# ---------------------------------------------------------------------------
# 2. PRODUCT STATUS CLASSIFICATION (MULTI-LABEL + VELOCITY COMPARISON)
# ---------------------------------------------------------------------------
def classify_store_products(
    inventory_df: pd.DataFrame,
    sales_history_df: Optional[pd.DataFrame],
    batches_df: Optional[pd.DataFrame] = None,
    reference_date: Optional[date] = None,
) -> pd.DataFrame:
    """Classify each (Product_ID, Store_ID) with all applicable risk, expiry, and usage tags."""
    ref = reference_date or date.today()
    forecast_df = forecast_product_demand(sales_history_df, inventory_df=inventory_df)
    enriched = get_inventory_status(inventory_df, forecast_df=forecast_df, reference_date=ref)

    # Compute sales velocity signals strictly from sales velocity (never from Current_Stock!)
    vel_map: Dict[Tuple[str, str], Dict[str, float]] = {}
    if sales_history_df is not None and not sales_history_df.empty:
        sh = sales_history_df.copy()
        sh["Date"] = pd.to_datetime(sh["Date"], errors="coerce")
        sh = sh.dropna(subset=["Date"]).sort_values("Date")
        for (pid, sid), grp in sh.groupby(["Product_ID", "Store_ID"]):
            y = pd.to_numeric(grp["Units_Sold"], errors="coerce").fillna(0.0).values
            recent_7 = float(np.mean(y[-7:])) if len(y) >= 7 else float(np.mean(y))
            hist_base = float(np.mean(y[:-7])) if len(y) >= 14 else float(np.mean(y))
            full_avg = float(np.mean(y))
            vel_map[(str(pid), str(sid))] = {
                "Recent_7d_Avg": round(recent_7, 2),
                "Historical_Avg": round(hist_base, 2),
                "Full_Avg": round(full_avg, 2),
            }

    # Peer store velocity comparison per SKU & store baseline velocity
    store_medians = enriched.groupby("Store_ID")["Expected_Daily_Demand"].median().to_dict()
    sku_store_avg: Dict[str, Dict[str, float]] = {}
    for row in enriched.itertuples(index=False):
        pid = str(row.Product_ID)
        sid = str(row.Store_ID)
        vel = vel_map.get((pid, sid), {}).get("Recent_7d_Avg", float(row.Daily_Sales))
        sku_store_avg.setdefault(pid, {})[sid] = vel

    # Batch-level expiry aggregation per (Product_ID, Store_ID)
    ann_batches = (
        annotate_batches(batches_df, reference_date=ref)
        if batches_df is not None and not batches_df.empty
        else pd.DataFrame()
    )

    records: List[Dict[str, Any]] = []
    for row in enriched.itertuples(index=False):
        pid = str(row.Product_ID)
        sid = str(row.Store_ID)
        v_info = vel_map.get((pid, sid), {})
        recent_v = float(v_info.get("Recent_7d_Avg", float(row.Daily_Sales)))
        hist_v = float(v_info.get("Historical_Avg", float(row.Daily_Sales)))
        store_med = float(store_medians.get(sid, 12.0)) or 12.0

        peer_vals = [val for st_key, val in sku_store_avg.get(pid, {}).items() if st_key != sid]
        peer_v = float(np.mean(peer_vals)) if peer_vals else recent_v

        velocity_ratio_hist = recent_v / max(hist_v, 0.5)
        velocity_ratio_peer = recent_v / max(peer_v, 0.5)

        # High Demand vs Low Usage strictly from sales velocity (never stock quantity!)
        is_high_demand = bool(
            (recent_v > 0)
            and (
                (velocity_ratio_hist >= 1.20)
                or (len(peer_vals) > 0 and velocity_ratio_peer >= 1.35)
                or (recent_v >= max(24.0, store_med * 1.65))
            )
        )
        is_low_usage = bool(
            not is_high_demand
            and (
                (recent_v <= max(8.5, store_med * 0.62))
                or (velocity_ratio_hist <= 0.72)
                or (len(peer_vals) > 0 and velocity_ratio_peer <= 0.65 and recent_v < store_med)
            )
        )

        # Batch-level expiry checks
        expired_units = 0
        urgent_exp_units = 0
        soon_exp_units = 0
        earliest_valid_days: Optional[int] = None
        earliest_batch_id = ""
        earliest_expiry_str = ""
        earliest_batch_status = "HEALTHY"
        active_batch_count = 0

        if not ann_batches.empty:
            sub_b = ann_batches[
                (ann_batches["Product_ID"] == pid)
                & (ann_batches["Store_ID"] == sid)
                & (ann_batches["Available_Qty"] > 0)
            ].copy()
            if not sub_b.empty:
                active_batch_count = len(sub_b)
                expired_rows = sub_b[sub_b["Batch_Expiry_Status"] == "EXPIRED"]
                urgent_rows = sub_b[sub_b["Batch_Expiry_Status"] == "URGENT"]
                soon_rows = sub_b[sub_b["Batch_Expiry_Status"] == "EXPIRING SOON"]

                expired_units = int(expired_rows["Available_Qty"].sum())
                urgent_exp_units = int(urgent_rows["Available_Qty"].sum())
                soon_exp_units = int(soon_rows["Available_Qty"].sum())

                # Pick earliest non-expired batch for FEFO preview, or earliest batch overall
                non_exp = sub_b[sub_b["Batch_Expiry_Status"] != "EXPIRED"].sort_values("Days_To_Expiry", ascending=True)
                pick_row = non_exp.iloc[0] if not non_exp.empty else sub_b.sort_values("Days_To_Expiry", ascending=True).iloc[0]
                earliest_valid_days = int(pick_row["Days_To_Expiry"]) if pd.notna(pick_row["Days_To_Expiry"]) else None
                earliest_batch_id = str(pick_row["Batch_ID"])
                earliest_expiry_str = str(pick_row["Expiry_Date"])
                earliest_batch_status = str(pick_row["Batch_Expiry_Status"])
        else:
            d_exp = getattr(row, "Days_To_Expiry", np.nan)
            if pd.notna(d_exp):
                earliest_valid_days = int(d_exp)
                if d_exp <= 0:
                    expired_units = int(row.Current_Stock)
                    earliest_batch_status = "EXPIRED"
                elif d_exp <= 3:
                    urgent_exp_units = int(row.Current_Stock)
                    earliest_batch_status = "URGENT"
                elif d_exp <= 7:
                    soon_exp_units = int(row.Current_Stock)
                    earliest_batch_status = "EXPIRING SOON"

        # Independent multi-label status tags (all 9 required statuses supported)
        tags: List[str] = []
        if expired_units > 0:
            tags.append("EXPIRED")
        if urgent_exp_units > 0 or soon_exp_units > 0:
            tags.append("EXPIRING SOON")

        if float(row.Current_Stock) <= 0:
            tags.append("OUT OF STOCK")
        elif row.Risk_Status == "Critical":
            tags.append("CRITICAL STOCK")
        elif row.Risk_Status == "High":
            tags.append("LOW STOCK")

        if bool(row.Overstock_Flag):
            tags.append("OVERSTOCK")
        if is_high_demand:
            tags.append("HIGH DEMAND")
        if is_low_usage:
            tags.append("LOW USAGE")

        if not tags:
            tags.append("HEALTHY")

        # Primary urgency rank for sorting attention tables
        urgency_order = [
            "EXPIRED",
            "OUT OF STOCK",
            "CRITICAL STOCK",
            "EXPIRING SOON",
            "LOW STOCK",
            "OVERSTOCK",
            "HIGH DEMAND",
            "LOW USAGE",
            "HEALTHY",
        ]
        primary_status = next((t for t in urgency_order if t in tags), "HEALTHY")

        records.append({
            **row._asdict(),
            "Recent_7d_Velocity": round(recent_v, 1),
            "Historical_Velocity": round(hist_v, 1),
            "Peer_Store_Velocity": round(peer_v, 1),
            "Velocity_Ratio": round(velocity_ratio_hist, 2),
            "Is_High_Demand": is_high_demand,
            "Is_Low_Usage": is_low_usage,
            "Expired_Batch_Units": expired_units,
            "Urgent_Expiry_Units": urgent_exp_units,
            "Expiring_Soon_Units": urgent_exp_units + soon_exp_units,
            "FEFO_Batch_ID": earliest_batch_id,
            "FEFO_Expiry_Date": earliest_expiry_str,
            "FEFO_Days_Left": earliest_valid_days,
            "FEFO_Batch_Status": earliest_batch_status,
            "Active_Batch_Count": active_batch_count,
            "Status_Tags": tags,
            "Primary_Status": primary_status,
            "Status_Badges": " · ".join(tags),
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 3. STORE-WISE INVENTORY HEALTH & COMPARISON
# ---------------------------------------------------------------------------
def compute_store_health_summary(classified_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Aggregate exact required metrics separately for STORE_A and STORE_B (and any branch)."""
    summaries: Dict[str, Dict[str, Any]] = {}
    if classified_df is None or classified_df.empty:
        return summaries

    for store_id, grp in classified_df.groupby("Store_ID", sort=True):
        has_tag = lambda tag: int(grp["Status_Tags"].apply(lambda t: tag in t).sum())
        summaries[str(store_id)] = {
            "Store_ID": str(store_id),
            "Total_Products": int(grp["Product_ID"].nunique()),
            "Expiring_Soon": has_tag("EXPIRING SOON"),
            "Expired": has_tag("EXPIRED"),
            "Out_Of_Stock": has_tag("OUT OF STOCK"),
            "Critical_Stock": has_tag("CRITICAL STOCK") + has_tag("OUT OF STOCK"),
            "Low_Stock": has_tag("LOW STOCK"),
            "Overstocked": has_tag("OVERSTOCK"),
            "High_Demand": has_tag("HIGH DEMAND"),
            "Low_Usage": has_tag("LOW USAGE"),
            "Healthy": has_tag("HEALTHY"),
            "Total_Units": int(grp["Current_Stock"].sum()),
            "Inventory_Value": round(float(grp["Inventory_Value"].sum()), 2),
            "Expiring_Units": int(grp["Expiring_Soon_Units"].sum()),
            "Expired_Units": int(grp["Expired_Batch_Units"].sum()),
        }
    return summaries


def build_store_comparison_table(classified_df: pd.DataFrame) -> pd.DataFrame:
    """Build side-by-side SKU comparison across STORE_A and STORE_B (stock, sales velocity, statuses)."""
    if classified_df is None or classified_df.empty:
        return pd.DataFrame()

    stores = sorted(classified_df["Store_ID"].unique().tolist())
    if len(stores) < 2:
        return classified_df[["Product_ID", "Product_Name", "Store_ID", "Current_Stock", "Recent_7d_Velocity", "Status_Badges"]]

    s_a, s_b = stores[0], stores[1]
    a_df = classified_df[classified_df["Store_ID"] == s_a].set_index("Product_ID")
    b_df = classified_df[classified_df["Store_ID"] == s_b].set_index("Product_ID")

    all_pids = sorted(set(a_df.index).union(set(b_df.index)))
    rows: List[Dict[str, Any]] = []
    for pid in all_pids:
        ra = a_df.loc[pid] if pid in a_df.index else None
        rb = b_df.loc[pid] if pid in b_df.index else None
        pname = str(ra["Product_Name"] if ra is not None else rb["Product_Name"])
        stk_a = int(ra["Current_Stock"]) if ra is not None else 0
        stk_b = int(rb["Current_Stock"]) if rb is not None else 0
        vel_a = float(ra["Recent_7d_Velocity"]) if ra is not None else 0.0
        vel_b = float(rb["Recent_7d_Velocity"]) if rb is not None else 0.0
        rows.append({
            "SKU": pid,
            "Product": pname,
            f"{s_a}_Stock": stk_a,
            f"{s_a}_Daily_Vel": round(vel_a, 1),
            f"{s_a}_Status": str(ra["Status_Badges"]) if ra is not None else "N/A",
            f"{s_b}_Stock": stk_b,
            f"{s_b}_Daily_Vel": round(vel_b, 1),
            f"{s_b}_Status": str(rb["Status_Badges"]) if rb is not None else "N/A",
            "Stock_Gap_B_minus_A": stk_b - stk_a,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. SMART BRANCH TRANSFER RECOMMENDATIONS (WITH SHELF-LIFE FEASIBILITY)
# ---------------------------------------------------------------------------
def compute_smart_transfers(
    classified_df: pd.DataFrame,
    batches_df: Optional[pd.DataFrame] = None,
    transfer_cost_per_unit: float = DEFAULT_TRANSFER_COST_PER_UNIT_INR,
    reference_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """Recommend operationally safe cross-store stock transfers checking demand, safety stock & expiry."""
    ref = reference_date or date.today()
    ann_batches = (
        annotate_batches(batches_df, reference_date=ref)
        if batches_df is not None and not batches_df.empty
        else pd.DataFrame()
    )

    urgent_receivers = classified_df[
        classified_df["Status_Tags"].apply(
            lambda t: any(k in t for k in ("OUT OF STOCK", "CRITICAL STOCK", "LOW STOCK"))
        )
    ].sort_values(by=["Days_Remaining", "Current_Stock"], ascending=[True, True])

    recommendations: List[Dict[str, Any]] = []
    seen_pairs: set[Tuple[str, str, str]] = set()

    for rec in urgent_receivers.itertuples(index=False):
        pid = str(rec.Product_ID)
        to_store = str(rec.Store_ID)
        needed = max(0.0, float(rec.Target_Stock) - float(rec.Current_Stock))
        if needed <= 5:
            continue

        donors = classified_df[
            (classified_df["Product_ID"] == pid) & (classified_df["Store_ID"] != to_store)
        ]
        for don in donors.itertuples(index=False):
            from_store = str(don.Store_ID)
            if (pid, from_store, to_store) in seen_pairs:
                continue

            # Exclude EXPIRED units strictly from donor transferable inventory
            usable_donor_stock = max(0.0, float(don.Current_Stock) - float(don.Expired_Batch_Units))
            safety_floor = max(float(don.Minimum_Stock) * 1.2, float(don.Reorder_Point) * 1.15)
            safe_surplus = math.floor(max(0.0, usable_donor_stock - safety_floor))
            if safe_surplus < 10:
                continue

            # Shelf-life feasibility: transfer takes 1 day; never send batches that cannot sell in time
            transfer_cap_by_expiry = safe_surplus
            expiry_note = "Standard shelf life verified."
            if not ann_batches.empty:
                valid_don_batches = ann_batches[
                    (ann_batches["Product_ID"] == pid)
                    & (ann_batches["Store_ID"] == from_store)
                    & (ann_batches["Available_Qty"] > 0)
                    & (ann_batches["Batch_Expiry_Status"] != "EXPIRED")
                ].sort_values("Days_To_Expiry", ascending=False)
                # Prefer healthiest longer-dated stock or verify near-expiry can be absorbed quickly by receiver
                feasible_units = 0
                for b in valid_don_batches.itertuples(index=False):
                    d_left = float(b.Days_To_Expiry) if pd.notna(b.Days_To_Expiry) else 30.0
                    # Must have >= 2 days remaining so 1-day transit leaves >= 1 selling day at destination
                    if d_left < 2.0:
                        continue
                    sellable_at_dest = math.floor(max(1.0, d_left - 1.0) * max(1.0, float(rec.Expected_Daily_Demand)))
                    feasible_units += min(int(b.Available_Qty), sellable_at_dest)
                transfer_cap_by_expiry = min(safe_surplus, feasible_units)
                if transfer_cap_by_expiry <= 0:
                    continue
                if don.Expiring_Soon_Units > 0:
                    expiry_note = (
                        f"Excluded expired stock; remaining valid units can be absorbed within "
                        f"{to_store} daily demand ({rec.Expected_Daily_Demand:.1f}/day)."
                    )

            rec_qty = int(min(needed, transfer_cap_by_expiry))
            if rec_qty < 10:
                continue

            unit_cost = float(rec.Unit_Cost)
            if transfer_cost_per_unit >= unit_cost:
                continue

            xfer_cost = round(rec_qty * transfer_cost_per_unit, 2)
            sup_purchase_cost = round(rec_qty * unit_cost, 2)
            est_savings = round(max(0.0, sup_purchase_cost - xfer_cost), 2)

            seen_pairs.add((pid, from_store, to_store))
            recommendations.append({
                "Product_ID": pid,
                "Product_Name": str(rec.Product_Name),
                "From_Store": from_store,
                "To_Store": to_store,
                "Receiver_Stock": int(rec.Current_Stock),
                "Receiver_Daily_Demand": round(float(rec.Expected_Daily_Demand), 1),
                "Receiver_Days_Left": round(float(rec.Days_Remaining), 1),
                "Donor_Stock": int(don.Current_Stock),
                "Donor_Daily_Demand": round(float(don.Expected_Daily_Demand), 1),
                "Donor_Safety_Stock": int(round(safety_floor)),
                "Transferable_Surplus": int(transfer_cap_by_expiry),
                "Recommended_Qty": rec_qty,
                "Transfer_Cost": xfer_cost,
                "Supplier_Cost": sup_purchase_cost,
                "Estimated_Savings": est_savings,
                "Expiry_Check": expiry_note,
                "Message": (
                    f"Transfer {rec_qty} units from {from_store} to {to_store} "
                    f"instead of placing a new supplier order."
                ),
            })

    return recommendations


# ---------------------------------------------------------------------------
# 5. SMART ALERT & NOTIFICATION CENTER (CSV-PERSISTED & DE-DUPLICATED)
# ---------------------------------------------------------------------------
def load_alerts_history(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load persisted store alert history and Read/Resolved states from CSV."""
    target = path or ALERTS_FILE
    if not target.exists():
        return []
    try:
        df = pd.read_csv(target)
        if df.empty:
            return []
        for col in ALERT_CSV_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        df["Quantity_Affected"] = pd.to_numeric(df["Quantity_Affected"], errors="coerce").fillna(0).astype(int)
        return df[ALERT_CSV_COLUMNS].to_dict(orient="records")
    except Exception:
        return []


def save_alerts_history(alerts: List[Dict[str, Any]], path: Optional[Path] = None) -> None:
    """Persist smart alert history cleanly to CSV."""
    target = path or ALERTS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(alerts or [], columns=ALERT_CSV_COLUMNS)
    df.to_csv(target, index=False)


def execute_smart_transfer(
    transfer: Dict[str, Any],
    inventory_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    reference_date: Optional[date] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Transfer safe non-expired units from donor branch to receiving branch and sync batches."""
    ref = reference_date or date.today()
    pid = str(transfer["Product_ID"])
    from_store = str(transfer["From_Store"])
    to_store = str(transfer["To_Store"])
    qty = int(transfer["Recommended_Qty"])

    inv = inventory_df.copy()
    mask_from = (inv["Product_ID"] == pid) & (inv["Store_ID"] == from_store)
    mask_to = (inv["Product_ID"] == pid) & (inv["Store_ID"] == to_store)
    if not mask_from.any() or not mask_to.any():
        return inv, batches_df, f"Transfer skipped: {pid} missing in {from_store} or {to_store}."

    avail_from = int(round(float(inv.loc[mask_from, "Current_Stock"].iloc[0])))
    move_qty = min(qty, avail_from)
    if move_qty <= 0:
        return inv, batches_df, f"Transfer skipped: {from_store} has no transferable stock for {pid}."

    inv.loc[mask_from, "Current_Stock"] = max(0, avail_from - move_qty)
    inv.loc[mask_to, "Current_Stock"] = float(inv.loc[mask_to, "Current_Stock"].iloc[0]) + move_qty

    bat, moved_rows, _ = deduct_batches_fefo(batches_df, pid, from_store, move_qty, reference_date=ref)
    for m in moved_rows:
        if not m.get("Was_Expired_Fallback", False):
            new_row = {
                "Product_ID": pid,
                "Product_Name": str(transfer["Product_Name"]),
                "Store_ID": to_store,
                "Batch_ID": f"XFER-{from_store[-1]}2{to_store[-1]}-{m['Batch_ID']}",
                "Available_Qty": int(m["Units_Deducted"]),
                "Expiry_Date": m["Expiry_Date"],
                "Is_Synthetic_Demo": True,
            }
            bat = pd.concat([bat, pd.DataFrame([new_row])], ignore_index=True)

    bat = sync_batches_with_inventory(bat, inv, reference_date=ref)
    msg = (
        f"Transferred {move_qty} units of {transfer['Product_Name']} from {from_store} to {to_store} "
        f"(saved {format_inr(transfer['Estimated_Savings'], 2)})."
    )
    return inv, bat, msg


def generate_smart_alerts(
    classified_df: pd.DataFrame,
    batches_df: Optional[pd.DataFrame] = None,
    reference_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """Build deterministic prioritized alerts covering all 8 required notification types."""
    ref = reference_date or date.today()
    ann_batches = (
        annotate_batches(batches_df, reference_date=ref)
        if batches_df is not None and not batches_df.empty
        else pd.DataFrame()
    )
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alerts: List[Dict[str, Any]] = []

    surplus_by_pid: Dict[str, List[Tuple[str, int]]] = {}
    for r in classified_df.itertuples(index=False):
        safety_floor = max(float(r.Minimum_Stock) * 1.2, float(r.Reorder_Point) * 1.15)
        usable = max(0.0, float(r.Current_Stock) - float(r.Expired_Batch_Units))
        safe_extra = int(math.floor(max(0.0, usable - safety_floor)))
        if safe_extra >= 10:
            surplus_by_pid.setdefault(str(r.Product_ID), []).append((str(r.Store_ID), safe_extra))

    # A. Batch-level Expiry & Expired Alerts
    if not ann_batches.empty:
        exp_batches = ann_batches[
            (ann_batches["Available_Qty"] > 0)
            & (ann_batches["Batch_Expiry_Status"].isin(["EXPIRED", "URGENT", "EXPIRING SOON"]))
        ].sort_values("Days_To_Expiry", ascending=True)
        for b in exp_batches.itertuples(index=False):
            b_status = str(b.Batch_Expiry_Status)
            days_left = int(b.Days_To_Expiry) if pd.notna(b.Days_To_Expiry) else 0
            if b_status == "EXPIRED":
                sev, sound_tier, cat = "URGENT", "urgent", "EXPIRED PRODUCT"
                reason = f"Batch {b.Batch_ID} already expired {abs(days_left)} day(s) ago ({b.Expiry_Date})."
                action = "Quarantine and remove expired batch immediately; never sell or transfer."
            elif b_status == "URGENT":
                sev, sound_tier, cat = "URGENT", "urgent", "EXPIRY ALERT"
                reason = f"Batch {b.Batch_ID} is expiring in {days_left} day(s) ({b.Expiry_Date})."
                action = "Prioritize via FEFO at checkout and apply urgent clearance markdown."
            else:
                sev, sound_tier, cat = "WARNING", "urgent", "EXPIRY ALERT"
                reason = f"Batch {b.Batch_ID} expires within 7 days ({days_left}d left, {b.Expiry_Date})."
                action = "Sell this batch first via FEFO and hold new purchase orders."

            alerts.append({
                "Alert_Key": f"BATCH:{b_status}:{b.Store_ID}:{b.Product_ID}:{b.Batch_ID}",
                "Severity": sev,
                "Sound_Tier": sound_tier,
                "Category": cat,
                "Product_ID": str(b.Product_ID),
                "Product_Name": str(b.Product_Name),
                "Store_ID": str(b.Store_ID),
                "Quantity_Affected": int(b.Available_Qty),
                "Reason": reason,
                "Detail_Info": reason,
                "Recommended_Action": action,
                "Status": "Active",
                "Updated_At": now_str,
            })

    # B. Product Stockout, Critical, Low Stock, Overstock, High Demand & Low Usage Alerts
    for r in classified_df.itertuples(index=False):
        pid = str(r.Product_ID)
        pname = str(r.Product_Name)
        sid = str(r.Store_ID)
        tags = list(r.Status_Tags)
        donor_opts = [(ds, dq) for ds, dq in surplus_by_pid.get(pid, []) if ds != sid]
        donor_hint = (
            f" Check {donor_opts[0][0]} surplus ({donor_opts[0][1]} transferable units available)."
            if donor_opts
            else ""
        )

        if "OUT OF STOCK" in tags:
            reason = f"Inventory at {sid} reached 0 units (demand {r.Expected_Daily_Demand:.1f}/day)."
            alerts.append({
                "Alert_Key": f"STOCK:OOS:{sid}:{pid}",
                "Severity": "URGENT",
                "Sound_Tier": "urgent",
                "Category": "STOCKOUT ALERT",
                "Product_ID": pid,
                "Product_Name": pname,
                "Store_ID": sid,
                "Quantity_Affected": 0,
                "Reason": reason,
                "Detail_Info": reason,
                "Recommended_Action": f"Immediate branch transfer or emergency supplier order.{donor_hint}",
                "Status": "Active",
                "Updated_At": now_str,
            })
        elif "CRITICAL STOCK" in tags:
            reason = f"Only {r.Days_Remaining:.1f} days of stock remaining ({int(r.Current_Stock)} units < {int(r.Effective_Lead_Time_Days)}d delivery lead time)."
            alerts.append({
                "Alert_Key": f"STOCK:CRIT:{sid}:{pid}",
                "Severity": "URGENT",
                "Sound_Tier": "urgent",
                "Category": "CRITICAL STOCK",
                "Product_ID": pid,
                "Product_Name": pname,
                "Store_ID": sid,
                "Quantity_Affected": int(r.Current_Stock),
                "Reason": reason,
                "Detail_Info": reason,
                "Recommended_Action": (
                    f"Recommend checking {donor_opts[0][0]} surplus ({donor_opts[0][1]} units) before supplier ordering."
                    if donor_opts
                    else "Place urgent replenishment order immediately."
                ),
                "Status": "Active",
                "Updated_At": now_str,
            })
        elif "LOW STOCK" in tags:
            reason = f"Stock ({int(r.Current_Stock)} units) reached reorder threshold ({int(r.Reorder_Point)} units)."
            alerts.append({
                "Alert_Key": f"STOCK:LOW:{sid}:{pid}",
                "Severity": "HIGH",
                "Sound_Tier": "normal",
                "Category": "LOW STOCK",
                "Product_ID": pid,
                "Product_Name": pname,
                "Store_ID": sid,
                "Quantity_Affected": int(r.Current_Stock),
                "Reason": reason,
                "Detail_Info": reason,
                "Recommended_Action": f"Schedule replenishment order before stock becomes critical.{donor_hint}",
                "Status": "Active",
                "Updated_At": now_str,
            })

        if "OVERSTOCK" in tags:
            reason = f"Excess stock of +{int(r.Excess_Units)} units above target cover ({int(r.Current_Stock)} on hand)."
            alerts.append({
                "Alert_Key": f"OVER:{sid}:{pid}",
                "Severity": "WARNING",
                "Sound_Tier": "normal",
                "Category": "OVERSTOCK ALERT",
                "Product_ID": pid,
                "Product_Name": pname,
                "Store_ID": sid,
                "Quantity_Affected": int(r.Excess_Units),
                "Reason": reason,
                "Detail_Info": reason,
                "Recommended_Action": "Pause new supplier orders and evaluate branch transfers or promotions.",
                "Status": "Active",
                "Updated_At": now_str,
            })

        if "HIGH DEMAND" in tags:
            reason = f"Sales velocity surged to {r.Recent_7d_Velocity:.1f}/day vs {r.Historical_Velocity:.1f}/day baseline."
            alerts.append({
                "Alert_Key": f"VEL:HIGH:{sid}:{pid}",
                "Severity": "INFO",
                "Sound_Tier": "normal",
                "Category": "HIGH DEMAND ALERT",
                "Product_ID": pid,
                "Product_Name": pname,
                "Store_ID": sid,
                "Quantity_Affected": int(round(r.Recent_7d_Velocity)),
                "Reason": reason,
                "Detail_Info": reason,
                "Recommended_Action": "Increase safety stock buffer and prioritize fast-selling replenishment.",
                "Status": "Active",
                "Updated_At": now_str,
            })

        if "LOW USAGE" in tags:
            reason = f"Unusually slow sales velocity ({r.Recent_7d_Velocity:.1f}/day) compared with store movement."
            alerts.append({
                "Alert_Key": f"VEL:LOW:{sid}:{pid}",
                "Severity": "INFO",
                "Sound_Tier": "normal",
                "Category": "LOW USAGE ALERT",
                "Product_ID": pid,
                "Product_Name": pname,
                "Store_ID": sid,
                "Quantity_Affected": int(r.Current_Stock),
                "Reason": reason,
                "Detail_Info": reason,
                "Recommended_Action": "Reduce reorder targets or bundle slow-moving stock to prevent capital tie-up.",
                "Status": "Active",
                "Updated_At": now_str,
            })

    sev_rank = {"URGENT": 0, "HIGH": 1, "WARNING": 2, "INFO": 3}
    alerts.sort(key=lambda a: (sev_rank.get(a["Severity"], 9), a["Store_ID"], a["Product_ID"]))
    return alerts


def sync_alert_state(
    existing_alerts: List[Dict[str, Any]],
    fresh_alerts: List[Dict[str, Any]],
    suppressed_toasts: Optional[set[str]] = None,
    persist: bool = False,
    path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Reconcile fresh alerts into persistent alert history without duplicating on refresh."""
    by_key: Dict[str, Dict[str, Any]] = {a["Alert_Key"]: dict(a) for a in (existing_alerts or [])}
    fresh_keys = {a["Alert_Key"] for a in fresh_alerts}
    seen_toast_keys = suppressed_toasts if suppressed_toasts is not None else set()
    newly_triggered: List[Dict[str, Any]] = []

    existing_ids = {str(a.get("Alert_ID", "")) for a in by_key.values()}
    seq = len(by_key) + 1

    for fa in fresh_alerts:
        k = fa["Alert_Key"]
        if k in by_key:
            prev = by_key[k]
            prev_status = prev.get("Status")
            next_status = "Acknowledged" if prev_status == "Acknowledged" else "Active"
            reappeared = prev_status == "Resolved"
            by_key[k] = {
                **fa,
                "Alert_ID": prev["Alert_ID"],
                "Status": next_status,
                "Created_At": prev.get("Created_At", fa["Updated_At"]),
            }
            if reappeared and k not in seen_toast_keys:
                newly_triggered.append(by_key[k])
                seen_toast_keys.add(k)
        else:
            while f"ALT-{seq:03d}" in existing_ids:
                seq += 1
            aid = f"ALT-{seq:03d}"
            existing_ids.add(aid)
            seq += 1
            new_rec = {
                **fa,
                "Alert_ID": aid,
                "Status": "Active",
                "Created_At": fa["Updated_At"],
            }
            by_key[k] = new_rec
            if k not in seen_toast_keys:
                newly_triggered.append(new_rec)
                seen_toast_keys.add(k)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for k, rec in list(by_key.items()):
        if k not in fresh_keys and rec.get("Status") != "Resolved":
            rec["Status"] = "Resolved"
            rec["Updated_At"] = now_str

    status_rank = {"Active": 0, "Acknowledged": 1, "Resolved": 2}
    sev_rank = {"URGENT": 0, "HIGH": 1, "WARNING": 2, "INFO": 3}
    merged = sorted(
        by_key.values(),
        key=lambda a: (status_rank.get(a["Status"], 9), sev_rank.get(a["Severity"], 9), a["Alert_ID"]),
    )
    if persist:
        save_alerts_history(merged, path=path)
    return merged, newly_triggered


# ---------------------------------------------------------------------------
# 6. HACKATHON DEMO SCENARIO HELPERS (SEPARATE FROM NORMAL OPERATIONS)
# ---------------------------------------------------------------------------
DEMO_SCENARIOS = {
    "Baseline Store Mix": "Default multi-store inventory with near-expiry batches, shortages, surplus, and velocity mix.",
    "Scenario 1: Whole Milk Expiring in 2 Days": "STORE_A holds 12 units of Whole Milk 1L expiring in 2 days -> triggers urgent EXPIRY ALERT with sound.",
    "Scenario 2: Basmati Rice 1.8d Critical vs STORE_B": "STORE_A has 1.8 days of Basmati Rice remaining -> CRITICAL STOCK alert recommending STORE_B surplus transfer.",
    "Scenario 3: SmartScan Zero-Stock Alert": "Prepares STORE_A Whole Milk 1L at 2 units so confirming a 2-unit SmartScan sale drops stock to 0 and triggers STOCKOUT ALERT + sound.",
    "Scenario D: Out of Stock Crisis": "Sets Farm Fresh Eggs at STORE_A to 0 units immediately -> urgent STOCKOUT ALERT.",
    "Scenario E: Low Usage + Overstock": "Sets Assam Black Tea at STORE_A to 280 units & slow velocity -> OVERSTOCK ALERT + LOW USAGE ALERT.",
}


def apply_demo_scenario(
    scenario_name: str,
    inventory_df: pd.DataFrame,
    sales_history_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    reference_date: Optional[date] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Mutate working demo DataFrames cleanly for the chosen hackathon showcase scenario."""
    ref = reference_date or date.today()
    inv = inventory_df.copy()
    sal = sales_history_df.copy()
    bat = batches_df.copy()

    if scenario_name == "Scenario 1: Whole Milk Expiring in 2 Days":
        mask = (inv["Product_ID"] == "P001") & (inv["Store_ID"] == "STORE_A")
        inv.loc[mask, "Current_Stock"] = 12
        inv.loc[mask, "Expiry_Date"] = pd.Timestamp(ref + timedelta(days=2))
        b_mask = (bat["Product_ID"] == "P001") & (bat["Store_ID"] == "STORE_A")
        bat.loc[b_mask, "Expiry_Date"] = (ref + timedelta(days=2)).isoformat()
        bat = sync_batches_with_inventory(bat, inv, reference_date=ref)
        msg = "Scenario 1 active: STORE_A has 12 units of Whole Milk 1L expiring in 2 days (URGENT EXPIRY ALERT)."
    elif scenario_name == "Scenario 2: Basmati Rice 1.8d Critical vs STORE_B":
        inv.loc[(inv["Product_ID"] == "P003") & (inv["Store_ID"] == "STORE_A"), "Current_Stock"] = 32
        inv.loc[(inv["Product_ID"] == "P003") & (inv["Store_ID"] == "STORE_B"), "Current_Stock"] = 180
        bat = sync_batches_with_inventory(bat, inv, reference_date=ref)
        msg = "Scenario 2 active: STORE_A has ~1.8 days of Basmati Rice 5kg remaining; recommend checking STORE_B surplus."
    elif scenario_name == "Scenario 3: SmartScan Zero-Stock Alert":
        inv.loc[(inv["Product_ID"] == "P001") & (inv["Store_ID"] == "STORE_A"), "Current_Stock"] = 2
        bat = sync_batches_with_inventory(bat, inv, reference_date=ref)
        msg = "Scenario 3 ready: Go to SmartScan Checkout, scan P001 (2 units in STORE_A) and Confirm Sale to trigger immediate STOCKOUT ALERT."
    elif scenario_name == "Scenario D: Out of Stock Crisis":
        inv.loc[(inv["Product_ID"] == "P007") & (inv["Store_ID"] == "STORE_A"), "Current_Stock"] = 0
        bat.loc[(bat["Product_ID"] == "P007") & (bat["Store_ID"] == "STORE_A"), "Available_Qty"] = 0
        msg = "Scenario D active: Farm Fresh Eggs (12pk) at STORE_A is now 0 units (URGENT STOCKOUT ALERT)."
    elif scenario_name == "Scenario E: Low Usage + Overstock":
        inv.loc[(inv["Product_ID"] == "P012") & (inv["Store_ID"] == "STORE_A"), "Current_Stock"] = 280
        inv.loc[(inv["Product_ID"] == "P012") & (inv["Store_ID"] == "STORE_A"), "Daily_Sales"] = 4.0
        sal_mask = (sal["Product_ID"] == "P012") & (sal["Store_ID"] == "STORE_A")
        if sal_mask.any():
            last_dates = sal.loc[sal_mask, "Date"].sort_values().tail(10).index
            sal.loc[last_dates, "Units_Sold"] = 3
        bat = sync_batches_with_inventory(bat, inv, reference_date=ref)
        msg = "Scenario E active: Assam Black Tea 250g at STORE_A set to 280 units with slow sales (OVERSTOCK & LOW USAGE ALERTS)."
    else:
        bat = sync_batches_with_inventory(bat, inv, reference_date=ref)
        msg = "Baseline store scenario active."

    return inv, sal, bat, msg
