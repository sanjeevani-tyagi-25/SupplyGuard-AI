"""SmartScan — Barcode/QR checkout simulation, stock deduction, priority ranking, and CSV persistence."""

from __future__ import annotations

import io
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.demo_data import DATA_DIR
from modules.forecasting_engine import forecast_product_demand
from modules.inventory_engine import get_inventory_status


TRANSACTIONS_FILE = DATA_DIR / "transactions.csv"

PRIORITY_ORDER = {
    "OUT OF STOCK": 0,
    "CRITICAL": 1,
    "LOW STOCK": 2,
    "HEALTHY": 3,
    "OVERSTOCK": 4,
}


def decode_barcode_image(image_bytes: bytes) -> Optional[str]:
    """Decode a QR code or 1D barcode from camera/uploaded image bytes using OpenCV."""
    try:
        import cv2

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None

        # 1. Try QR detector
        qr = cv2.QRCodeDetector()
        data, _, _ = qr.detectAndDecode(img)
        if data and str(data).strip():
            return str(data).strip()

        # 2. Try OpenCV BarcodeDetector if available
        if hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"):
            bd = cv2.barcode.BarcodeDetector()
            res = bd.detectAndDecode(img)
            if isinstance(res, tuple):
                # OpenCV 4.8+ returns (ok, decoded_info, decoded_type, points) or (decoded_info, ...)
                for item in res:
                    if isinstance(item, (list, tuple)):
                        for val in item:
                            if isinstance(val, str) and val.strip():
                                return val.strip()
                    elif isinstance(item, str) and item.strip():
                        return item.strip()
    except Exception:
        return None
    return None


def generate_demo_qr_png(sku: str, store_id: str = "STORE_A") -> Optional[bytes]:
    """Generate a sample QR code PNG for demo checkout testing."""
    try:
        import qrcode

        payload = f"{sku}|{store_id}"
        qr = qrcode.QRCode(box_size=5, border=2)
        qr.add_data(payload)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#123C32", back_color="#FFFFFF")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


def parse_scan_payload(raw_code: str, fallback_branch: str = "STORE_A") -> Tuple[str, str]:
    """Parse raw barcode/QR payload such as 'P001', 'P001|STORE_A', or 'SG-P001'."""
    cleaned = str(raw_code or "").strip()
    if "|" in cleaned:
        parts = [p.strip() for p in cleaned.split("|", 1)]
        sku = parts[0]
        branch = parts[1].upper() if parts[1] else fallback_branch
        return sku, branch
    if cleaned.upper().startswith("SG-"):
        cleaned = cleaned[3:].strip()
    return cleaned, fallback_branch


def lookup_product(
    inventory_df: pd.DataFrame,
    raw_code: str,
    branch: str = "STORE_A",
) -> Optional[Dict[str, Any]]:
    """Find a product by SKU/barcode or name in the target branch without modifying stock."""
    if inventory_df is None or inventory_df.empty or not str(raw_code or "").strip():
        return None

    code, target_branch = parse_scan_payload(raw_code, fallback_branch=branch)
    code_upper = code.upper()

    branch_df = inventory_df[inventory_df["Store_ID"].str.upper() == target_branch.upper()]
    if branch_df.empty:
        branch_df = inventory_df

    # Exact SKU match first
    exact_sku = branch_df[branch_df["Product_ID"].str.upper() == code_upper]
    if exact_sku.empty:
        # Fallback to exact/partial product name match
        exact_name = branch_df[branch_df["Product_Name"].str.lower() == code.lower()]
        if not exact_name.empty:
            exact_sku = exact_name
        else:
            partial = branch_df[branch_df["Product_Name"].str.lower().str.contains(code.lower(), na=False, regex=False)]
            exact_sku = partial

    if exact_sku.empty:
        return None

    row = exact_sku.iloc[0]
    res: Dict[str, Any] = {
        "Product_ID": str(row["Product_ID"]),
        "Product_Name": str(row["Product_Name"]),
        "Category": str(row["Category"]),
        "Store_ID": str(row["Store_ID"]),
        "Current_Stock": int(round(float(row["Current_Stock"]))),
        "Selling_Price": float(row["Selling_Price"]),
        "Unit_Cost": float(row["Unit_Cost"]),
        "Minimum_Stock": int(round(float(row["Minimum_Stock"]))),
        "Daily_Sales": float(row["Daily_Sales"]),
        "Lead_Time_Days": int(round(float(row["Lead_Time_Days"]))),
        "Expiry_Date": str(row["Expiry_Date"]) if pd.notna(row.get("Expiry_Date")) else "",
    }
    return res


def validate_cart_addition(
    inventory_df: pd.DataFrame,
    cart: List[Dict[str, Any]],
    product_id: str,
    store_id: str,
    add_qty: int,
) -> Tuple[bool, str]:
    """Validate requested quantity against available stock without allowing negative inventory."""
    if add_qty <= 0:
        return False, "Quantity must be at least 1."

    mask = (inventory_df["Product_ID"] == product_id) & (inventory_df["Store_ID"] == store_id)
    if not mask.any():
        return False, f"{product_id} is not found in {store_id}."

    avail = int(round(float(inventory_df.loc[mask, "Current_Stock"].iloc[0])))
    if avail <= 0:
        return False, f"{product_id} at {store_id} is currently Out of Stock (0 units available)."

    in_cart = sum(
        int(item["Quantity"])
        for item in cart
        if item["Product_ID"] == product_id and item["Store_ID"] == store_id
    )
    if in_cart + add_qty > avail:
        return False, (
            f"Insufficient stock for {product_id} at {store_id}: requested {in_cart + add_qty} units "
            f"({in_cart} in cart + {add_qty} new), but only {avail} available."
        )
    return True, "Validated"


def load_transactions(path: Path | None = None) -> List[Dict[str, Any]]:
    """Load persisted SmartScan transactions from CSV."""
    target = path or TRANSACTIONS_FILE
    if not target.exists():
        return []
    try:
        df = pd.read_csv(target)
        if df.empty:
            return []
        return df.to_dict(orient="records")
    except Exception:
        return []


def save_transactions(transactions: List[Dict[str, Any]], path: Path | None = None) -> None:
    """Persist SmartScan transactions to CSV safely."""
    target = path or TRANSACTIONS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "Transaction_ID",
        "Product_Name",
        "SKU",
        "Branch",
        "Quantity_Sold",
        "Unit_Price",
        "Total_Amount",
        "Timestamp",
        "Status",
    ]
    df = pd.DataFrame(transactions, columns=cols)
    df.to_csv(target, index=False)


def persist_inventory(inventory_df: pd.DataFrame, path: Path | None = None) -> None:
    """Persist updated inventory levels to CSV so browser refreshes preserve stock deductions."""
    target = path or (DATA_DIR / "inventory.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    out = inventory_df.copy()
    if "Expiry_Date" in out.columns:
        out["Expiry_Date"] = pd.to_datetime(out["Expiry_Date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    out.to_csv(target, index=False)


def confirm_checkout_sale(
    inventory_df: pd.DataFrame,
    cart: List[Dict[str, Any]],
    existing_transactions: Optional[List[Dict[str, Any]]] = None,
    persist: bool = True,
    inventory_path: Optional[Path] = None,
    transactions_path: Optional[Path] = None,
    batches_df: Optional[pd.DataFrame] = None,
    batches_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate cart atomically, deduct stock & FEFO batches on confirmation, and record sale transactions."""
    if not cart:
        return {"ok": False, "message": "Cart is empty. Scan or add a product before confirming sale."}

    existing = list(existing_transactions or [])
    inv = inventory_df.copy()

    # 1. Atomic pre-check so partial deductions never happen
    aggregated_req: Dict[Tuple[str, str], int] = {}
    for item in cart:
        key = (str(item["Product_ID"]), str(item["Store_ID"]))
        qty = int(item["Quantity"])
        if qty <= 0:
            return {"ok": False, "message": f"Invalid quantity ({qty}) for {item['Product_Name']}."}
        aggregated_req[key] = aggregated_req.get(key, 0) + qty

    for (pid, sid), req_qty in aggregated_req.items():
        mask = (inv["Product_ID"] == pid) & (inv["Store_ID"] == sid)
        if not mask.any():
            return {"ok": False, "message": f"Product {pid} at {sid} is no longer in inventory."}
        avail = float(inv.loc[mask, "Current_Stock"].iloc[0])
        if req_qty > avail + 1e-6:
            return {
                "ok": False,
                "message": f"Checkout blocked: {pid} at {sid} has only {int(avail)} units left (requested {req_qty}).",
            }

    # 2. Deduct stock cleanly (never negative) & FEFO batch deduction
    from modules.store_health_engine import deduct_batches_fefo, load_or_init_batches, save_batches

    work_batches = (
        batches_df.copy()
        if batches_df is not None
        else load_or_init_batches(inv, path=batches_path)
    )
    fefo_consumed: List[Dict[str, Any]] = []
    fefo_warnings: List[str] = []

    for (pid, sid), req_qty in aggregated_req.items():
        mask = (inv["Product_ID"] == pid) & (inv["Store_ID"] == sid)
        inv.loc[mask, "Current_Stock"] = np.maximum(0.0, inv.loc[mask, "Current_Stock"] - req_qty)
        work_batches, consumed_rows, warns = deduct_batches_fefo(work_batches, pid, sid, req_qty)
        for c in consumed_rows:
            fefo_consumed.append({"Product_ID": pid, "Store_ID": sid, **c})
        fefo_warnings.extend(warns)

    # 3. Create unique transaction records
    existing_ids = {str(t.get("Transaction_ID", "")) for t in existing}
    seq = len(existing) + 1
    date_prefix = date.today().strftime("%Y%m%d")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_txns: List[Dict[str, Any]] = []

    for item in cart:
        while f"TXN-{date_prefix}-{seq:03d}" in existing_ids:
            seq += 1
        txn_id = f"TXN-{date_prefix}-{seq:03d}"
        existing_ids.add(txn_id)
        seq += 1

        qty = int(item["Quantity"])
        unit_price = float(item["Unit_Price"])
        new_txns.append({
            "Transaction_ID": txn_id,
            "Product_Name": str(item["Product_Name"]),
            "SKU": str(item["Product_ID"]),
            "Branch": str(item["Store_ID"]),
            "Quantity_Sold": qty,
            "Unit_Price": round(unit_price, 2),
            "Total_Amount": round(qty * unit_price, 2),
            "Timestamp": now_str,
            "Status": "Completed",
        })

    updated_txns = list(reversed(new_txns)) + existing

    if persist:
        persist_inventory(inv, path=inventory_path)
        save_transactions(updated_txns, path=transactions_path)
        save_batches(work_batches, path=batches_path)

    total_units = sum(t["Quantity_Sold"] for t in new_txns)
    total_amt = round(sum(t["Total_Amount"] for t in new_txns), 2)

    return {
        "ok": True,
        "inventory_df": inv,
        "batches_df": work_batches,
        "fefo_consumed": fefo_consumed,
        "fefo_warnings": fefo_warnings,
        "transactions": updated_txns,
        "new_transactions": new_txns,
        "total_units": total_units,
        "total_amount": total_amt,
        "message": f"Sale confirmed: {total_units} unit(s) sold across {len(new_txns)} line(s).",
    }


def prioritize_inventory(
    inventory_df: pd.DataFrame,
    sales_history_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Recalculate stock risk using existing engine and sort by SmartScan 5-tier priority."""
    forecast_df = forecast_product_demand(sales_history_df, inventory_df=inventory_df)
    enriched = get_inventory_status(inventory_df, forecast_df=forecast_df)

    # Map existing Risk_Status + zero-stock condition into exact 5-tier SmartScan priority
    tier = np.select(
        [
            enriched["Current_Stock"] <= 0,
            enriched["Risk_Status"] == "Critical",
            enriched["Risk_Status"] == "High",
            enriched["Risk_Status"] == "Healthy",
            enriched["Risk_Status"] == "Overstock",
        ],
        [
            "OUT OF STOCK",
            "CRITICAL",
            "LOW STOCK",
            "HEALTHY",
            "OVERSTOCK",
        ],
        default="HEALTHY",
    )
    enriched["Priority_Tier"] = tier
    enriched["_priority_rank"] = enriched["Priority_Tier"].map(PRIORITY_ORDER).fillna(3)
    enriched = (
        enriched.sort_values(
            by=["_priority_rank", "Days_Remaining", "Stockout_Exposure_Value"],
            ascending=[True, True, False],
        )
        .drop(columns=["_priority_rank"])
        .reset_index(drop=True)
    )
    return enriched
