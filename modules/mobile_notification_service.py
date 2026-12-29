"""Real-time Shop Owner Mobile Notification Service for SupplyGuard AI.

Supports:
- Indian (+91) mobile number validation & OTP verification
- Meta WhatsApp Business Cloud API (primary channel with approved templates & opt-in)
- MSG91 Indian SMS API (critical-only backup when WhatsApp fails or is unavailable)
- Strict environment-variable credential management + clearly labelled DEMO MODE
- CSV-backed owner preferences & deduplicated delivery history
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from modules.demo_data import DATA_DIR


OWNER_SETTINGS_FILE = DATA_DIR / "owner_notification_settings.csv"
MOBILE_HISTORY_FILE = DATA_DIR / "mobile_notifications_history.csv"

SETTINGS_COLUMNS = [
    "Owner_Name",
    "Phone_Number",
    "Phone_Verified",
    "WhatsApp_Opt_In",
    "WhatsApp_Enabled",
    "SMS_Fallback_Enabled",
    "Notify_Expiry",
    "Notify_Stockout",
    "Notify_Critical",
    "Notify_Overstock",
    "Notify_Procurement",
    "Notify_PO",
    "Notify_Transfer",
    "Verified_At",
    "Updated_At",
]

HISTORY_COLUMNS = [
    "Notification_ID",
    "Alert_Key",
    "Category",
    "Severity",
    "Channel",
    "Status",
    "Recipient_Phone",
    "Product_Name",
    "Store_ID",
    "Message_Text",
    "Provider_Message_ID",
    "Error_Detail",
    "Mode",
    "Created_At",
    "Updated_At",
]

CRITICAL_SMS_CATEGORIES = {
    "OUT OF STOCK",
    "STOCKOUT ALERT",
    "CRITICAL STOCK",
    "EXPIRED PRODUCT",
    "EXPIRY URGENT",
}


# ---------------------------------------------------------------------------
# 1. CREDENTIAL INSPECTION (STRICTLY VIA ENVIRONMENT VARIABLES)
# ---------------------------------------------------------------------------
def get_provider_config() -> Dict[str, Any]:
    """Read Meta WhatsApp Cloud API & MSG91 credentials safely from environment variables."""
    wa_token = os.environ.get("WHATSAPP_ACCESS_TOKEN", "").strip()
    wa_phone_id = os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    wa_biz_id = os.environ.get("WHATSAPP_BUSINESS_ACCOUNT_ID", "").strip()
    wa_template = os.environ.get("WHATSAPP_TEMPLATE_NAME", "supplyguard_inventory_alert").strip() or "supplyguard_inventory_alert"

    msg91_key = os.environ.get("MSG91_AUTH_KEY", "").strip()
    msg91_sender = os.environ.get("MSG91_SENDER_ID", "SUPGRD").strip() or "SUPGRD"
    msg91_flow_id = os.environ.get("MSG91_SMS_FLOW_ID", "").strip()
    msg91_otp_tpl = os.environ.get("MSG91_OTP_TEMPLATE_ID", "").strip()

    env_owner_phone = os.environ.get("OWNER_PHONE_NUMBER", "").strip()

    wa_ready = bool(wa_token and wa_phone_id)
    sms_ready = bool(msg91_key)

    return {
        "whatsapp_configured": wa_ready,
        "whatsapp_token": wa_token,
        "whatsapp_phone_number_id": wa_phone_id,
        "whatsapp_business_account_id": wa_biz_id,
        "whatsapp_template_name": wa_template,
        "sms_configured": sms_ready,
        "msg91_auth_key": msg91_key,
        "msg91_sender_id": msg91_sender,
        "msg91_flow_id": msg91_flow_id,
        "msg91_otp_template_id": msg91_otp_tpl,
        "env_owner_phone": env_owner_phone,
        "is_demo_mode": not (wa_ready or sms_ready),
    }


def mask_phone(phone: str) -> str:
    """Mask middle digits of an Indian +91 mobile number for safe display."""
    clean = str(phone or "").strip()
    if len(clean) >= 7:
        return f"{clean[:4]}****{clean[-3:]}"
    return clean


# ---------------------------------------------------------------------------
# 2. INDIAN MOBILE NUMBER (+91) VALIDATION & SETTINGS PERSISTENCE
# ---------------------------------------------------------------------------
def normalize_indian_phone(raw_phone: str) -> Tuple[bool, str, str]:
    """Validate and normalize an Indian mobile number to strict +91XXXXXXXXXX format."""
    text = str(raw_phone or "").strip()
    if not text:
        return False, "", "Please enter a valid 10-digit Indian mobile number (+91)."

    digits = re.sub(r"\D+", "", text)
    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    elif digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]

    if len(digits) != 10 or digits[0] not in "6789":
        return False, "", "Invalid Indian mobile number. Enter 10 digits starting with 6, 7, 8, or 9 (e.g. +91 9876543210)."

    return True, f"+91{digits}", "Valid Indian mobile number."


def default_owner_settings() -> Dict[str, Any]:
    """Build safe default owner notification settings (starts unverified until OTP verified)."""
    cfg = get_provider_config()
    ok, norm_phone, _ = normalize_indian_phone(cfg.get("env_owner_phone", ""))
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "Owner_Name": "Store Owner",
        "Phone_Number": norm_phone if ok else "",
        "Phone_Verified": False,
        "WhatsApp_Opt_In": True,
        "WhatsApp_Enabled": True,
        "SMS_Fallback_Enabled": True,
        "Notify_Expiry": True,
        "Notify_Stockout": True,
        "Notify_Critical": True,
        "Notify_Overstock": True,
        "Notify_Procurement": True,
        "Notify_PO": True,
        "Notify_Transfer": True,
        "Verified_At": "",
        "Updated_At": now_str,
    }


def _to_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    return str(val).strip().lower() in ("true", "1", "yes", "y")


def load_owner_settings(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load persisted shop owner mobile registration & alert preferences from CSV."""
    target = path or OWNER_SETTINGS_FILE
    base = default_owner_settings()
    if not target.exists():
        return base
    try:
        df = pd.read_csv(target)
        if df.empty:
            return base
        row = df.iloc[0].to_dict()
        out = dict(base)
        out["Owner_Name"] = str(row.get("Owner_Name") or "Store Owner").strip()
        raw_phone = str(row.get("Phone_Number") or "").strip()
        if raw_phone and raw_phone.lower() != "nan":
            ok, norm_p, _ = normalize_indian_phone(raw_phone)
            out["Phone_Number"] = norm_p if ok else ""
        else:
            out["Phone_Number"] = ""

        bool_keys = [
            "Phone_Verified",
            "WhatsApp_Opt_In",
            "WhatsApp_Enabled",
            "SMS_Fallback_Enabled",
            "Notify_Expiry",
            "Notify_Stockout",
            "Notify_Critical",
            "Notify_Overstock",
            "Notify_Procurement",
            "Notify_PO",
            "Notify_Transfer",
        ]
        for k in bool_keys:
            out[k] = _to_bool(row.get(k), default=bool(base[k]))

        # Safety guard: empty/invalid number can never stay marked verified
        if not out["Phone_Number"]:
            out["Phone_Verified"] = False

        for tk in ("Verified_At", "Updated_At"):
            v = row.get(tk, "")
            out[tk] = "" if pd.isna(v) else str(v)
        return out
    except Exception:
        return base


def save_owner_settings(settings: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    """Persist shop owner mobile settings safely to CSV (contains zero API secrets)."""
    target = path or OWNER_SETTINGS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = dict(default_owner_settings())
    clean.update(settings)
    clean["Updated_At"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not clean.get("Phone_Number"):
        clean["Phone_Verified"] = False
    df = pd.DataFrame([clean], columns=SETTINGS_COLUMNS)
    df.to_csv(target, index=False)
    return clean


def load_mobile_history(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load WhatsApp/SMS mobile notification delivery history from CSV."""
    target = path or MOBILE_HISTORY_FILE
    if not target.exists():
        return []
    try:
        df = pd.read_csv(target)
        if df.empty:
            return []
        for col in HISTORY_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        df = df.fillna("")
        return df[HISTORY_COLUMNS].to_dict(orient="records")
    except Exception:
        return []


def save_mobile_history(history: List[Dict[str, Any]], path: Optional[Path] = None) -> None:
    """Persist mobile notification history safely to CSV."""
    target = path or MOBILE_HISTORY_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history or [], columns=HISTORY_COLUMNS)
    df.to_csv(target, index=False)


# ---------------------------------------------------------------------------
# 3. OTP GENERATION & PROVIDER VERIFICATION
# ---------------------------------------------------------------------------
def _hash_otp(phone: str, otp_code: str) -> str:
    return hashlib.sha256(f"{phone}|{otp_code}".encode("utf-8")).hexdigest()


def send_verification_otp(raw_phone: str, otp_ttl_seconds: int = 300) -> Dict[str, Any]:
    """Generate a 6-digit OTP and dispatch via configured provider or labelled DEMO MODE."""
    ok, norm_phone, err = normalize_indian_phone(raw_phone)
    if not ok:
        return {"ok": False, "message": err}

    otp_code = f"{secrets.randbelow(900000) + 100000:06d}"
    otp_state = {
        "phone": norm_phone,
        "otp_hash": _hash_otp(norm_phone, otp_code),
        "expires_at": time.time() + otp_ttl_seconds,
        "attempts": 0,
        "mode": "DEMO MODE",
        "demo_otp": None,
        "channel": "Demo OTP",
    }

    cfg = get_provider_config()
    digits_12 = norm_phone.lstrip("+")

    # 1. Try MSG91 OTP endpoint when auth key + OTP template are both configured
    if cfg["msg91_auth_key"] and cfg["msg91_otp_template_id"]:
        try:
            resp = requests.post(
                "https://control.msg91.com/api/v5/otp",
                headers={
                    "authkey": cfg["msg91_auth_key"],
                    "Content-Type": "application/json",
                },
                json={
                    "template_id": cfg["msg91_otp_template_id"],
                    "mobile": digits_12,
                    "otp": otp_code,
                },
                timeout=10,
            )
            data = resp.json() if resp.content else {}
            if resp.status_code in (200, 201, 202) and str(data.get("type", "")).lower() != "error":
                otp_state["mode"] = "LIVE"
                otp_state["channel"] = "MSG91 SMS OTP"
                return {
                    "ok": True,
                    "mode": "LIVE",
                    "phone": norm_phone,
                    "otp_state": otp_state,
                    "message": f"OTP sent via MSG91 SMS to {mask_phone(norm_phone)}. Valid for 5 minutes.",
                }
            api_err = data.get("message") or f"HTTP {resp.status_code}"
            return {"ok": False, "message": f"MSG91 OTP delivery failed: {api_err}"}
        except requests.RequestException as exc:
            return {"ok": False, "message": f"MSG91 OTP request error: {exc}"}

    # 2. Try Meta WhatsApp authentication/text message if WhatsApp is configured
    if cfg["whatsapp_configured"]:
        wa_res = _post_whatsapp_api(
            cfg=cfg,
            to_phone=norm_phone,
            body_text=f"SupplyGuard AI Verification OTP: {otp_code}. Valid for 5 minutes.",
            template_params=["OTP Verification", "INFO", "All Branches", otp_code, "Enter this OTP in Owner Settings"],
        )
        if wa_res["ok"]:
            otp_state["mode"] = "LIVE"
            otp_state["channel"] = "WhatsApp Cloud API"
            return {
                "ok": True,
                "mode": "LIVE",
                "phone": norm_phone,
                "otp_state": otp_state,
                "message": f"OTP dispatched via WhatsApp to {mask_phone(norm_phone)}.",
            }
        return {"ok": False, "message": f"WhatsApp OTP delivery failed: {wa_res.get('error', 'Provider rejected request')}"}

    # 3. Clean, clearly labelled DEMO MODE fallback when API keys are absent
    otp_state["mode"] = "DEMO MODE"
    otp_state["channel"] = "Demo OTP Simulator"
    otp_state["demo_otp"] = otp_code
    return {
        "ok": True,
        "mode": "DEMO MODE",
        "phone": norm_phone,
        "demo_otp": otp_code,
        "otp_state": otp_state,
        "message": (
            f"DEMO MODE: Provider credentials not configured. Simulated OTP for {norm_phone} is ready below "
            "(no real SMS or WhatsApp was sent)."
        ),
    }


def verify_owner_otp(otp_state: Optional[Dict[str, Any]], entered_otp: str) -> Tuple[bool, str]:
    """Verify entered 6-digit OTP against salted SHA-256 hash and expiry."""
    if not otp_state or not otp_state.get("otp_hash"):
        return False, "No active OTP request found. Click 'Send OTP' first."

    if time.time() > float(otp_state.get("expires_at", 0)):
        return False, "OTP expired (5-minute limit). Request a fresh OTP."

    attempts = int(otp_state.get("attempts", 0))
    if attempts >= 5:
        return False, "Too many invalid OTP attempts. Request a new OTP."

    code = re.sub(r"\s+", "", str(entered_otp or ""))
    if not re.fullmatch(r"\d{6}", code):
        otp_state["attempts"] = attempts + 1
        return False, "Enter a valid 6-digit numeric OTP."

    if secrets.compare_digest(_hash_otp(otp_state["phone"], code), otp_state["otp_hash"]):
        return True, f"Mobile number {otp_state['phone']} verified successfully."

    otp_state["attempts"] = attempts + 1
    return False, f"Incorrect OTP. {max(0, 5 - otp_state['attempts'])} attempt(s) remaining."


# ---------------------------------------------------------------------------
# 4. META WHATSAPP CLOUD API & MSG91 SMS CHANNEL ADAPTERS
# ---------------------------------------------------------------------------
def format_mobile_alert_message(event: Dict[str, Any]) -> str:
    """Format a concise UPI-style mobile alert containing all required retail fields."""
    cat = str(event.get("Category", "INVENTORY ALERT")).upper()
    sev = str(event.get("Severity", "INFO")).upper()
    product = str(event.get("Product_Name", "Unknown Product"))
    store = str(event.get("Store_ID", "STORE_A"))
    details = str(event.get("Stock_Or_Expiry_Details", event.get("Reason", "")))
    action = str(event.get("Recommended_Action", "Review dashboard immediately."))

    return (
        f"SupplyGuard AI Alert [{cat} | {sev}]\n"
        f"Product: {product}\n"
        f"Store: {store}\n"
        f"Status: {details}\n"
        f"Action: {action}"
    )


def _post_whatsapp_api(
    cfg: Dict[str, Any],
    to_phone: str,
    body_text: str,
    template_params: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Send a template or text message via Meta WhatsApp Business Cloud API."""
    url = f"https://graph.facebook.com/v20.0/{cfg['whatsapp_phone_number_id']}/messages"
    headers = {
        "Authorization": f"Bearer {cfg['whatsapp_token']}",
        "Content-Type": "application/json",
    }
    recipient_digits = re.sub(r"\D+", "", str(to_phone))

    # Prefer approved template if parameters supplied (required for business-initiated WhatsApp)
    use_tpl = os.environ.get("WHATSAPP_USE_TEXT_ONLY", "").strip().lower() not in ("1", "true", "yes")
    if use_tpl and template_params:
        payload: Dict[str, Any] = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": recipient_digits,
            "type": "template",
            "template": {
                "name": cfg["whatsapp_template_name"],
                "language": {"code": os.environ.get("WHATSAPP_TEMPLATE_LANG", "en")},
                "components": [
                    {
                        "type": "body",
                        "parameters": [{"type": "text", "text": str(p)[:250]} for p in template_params[:5]],
                    }
                ],
            },
        }
    else:
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": recipient_digits,
            "type": "text",
            "text": {"preview_url": False, "body": body_text[:1024]},
        }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=12)
        try:
            body = resp.json()
        except Exception:
            body = {"raw": resp.text[:300]}

        if resp.status_code == 429:
            return {"ok": False, "status": "Failed", "error": "WhatsApp API rate limit exceeded (HTTP 429)."}
        if resp.status_code not in (200, 201):
            err_msg = (
                body.get("error", {}).get("message")
                if isinstance(body.get("error"), dict)
                else str(body)
            )
            return {"ok": False, "status": "Failed", "error": f"HTTP {resp.status_code}: {err_msg}"}

        messages = body.get("messages") or []
        msg_id = str(messages[0].get("id", "")) if messages else ""
        msg_status = str(messages[0].get("message_status", "")).lower() if messages else ""
        if not msg_id:
            return {"ok": False, "status": "Failed", "error": "Meta API did not return a message ID."}

        # Meta returns 'accepted' on sync call; only mark 'Delivered' if provider confirms 'delivered'
        delivery_status = "Delivered" if msg_status == "delivered" else "Sent"
        return {
            "ok": True,
            "status": delivery_status,
            "message_id": msg_id,
            "error": "",
        }
    except requests.Timeout:
        return {"ok": False, "status": "Failed", "error": "WhatsApp API request timed out."}
    except requests.RequestException as exc:
        return {"ok": False, "status": "Failed", "error": f"WhatsApp network failure: {exc}"}


def _post_msg91_sms(
    cfg: Dict[str, Any],
    to_phone: str,
    event: Dict[str, Any],
    body_text: str,
) -> Dict[str, Any]:
    """Send a critical SMS backup via MSG91 Indian SMS API."""
    recipient_digits = re.sub(r"\D+", "", str(to_phone))
    headers = {
        "authkey": cfg["msg91_auth_key"],
        "Content-Type": "application/json",
    }

    if cfg["msg91_flow_id"]:
        url = "https://control.msg91.com/api/v5/flow/"
        payload: Dict[str, Any] = {
            "template_id": cfg["msg91_flow_id"],
            "short_url": "0",
            "recipients": [
                {
                    "mobiles": recipient_digits,
                    "category": str(event.get("Category", ""))[:40],
                    "product": str(event.get("Product_Name", ""))[:60],
                    "store": str(event.get("Store_ID", ""))[:20],
                    "details": str(event.get("Stock_Or_Expiry_Details", ""))[:120],
                }
            ],
        }
    else:
        url = "https://api.msg91.com/api/v2/sendsms"
        payload = {
            "sender": cfg["msg91_sender_id"][:6],
            "route": "4",
            "country": "91",
            "sms": [{"message": body_text[:320], "to": [recipient_digits[-10:]]}],
        }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=12)
        try:
            body = resp.json()
        except Exception:
            body = {"raw": resp.text[:300]}

        if resp.status_code == 429:
            return {"ok": False, "status": "Failed", "error": "MSG91 rate limit exceeded (HTTP 429)."}
        if resp.status_code not in (200, 201, 202) or str(body.get("type", "")).lower() == "error":
            err_msg = body.get("message") or str(body)
            return {"ok": False, "status": "Failed", "error": f"MSG91 HTTP {resp.status_code}: {err_msg}"}

        req_id = str(body.get("request_id") or body.get("message") or "")
        return {
            "ok": True,
            "status": "Sent",
            "message_id": req_id,
            "error": "",
        }
    except requests.Timeout:
        return {"ok": False, "status": "Failed", "error": "MSG91 SMS request timed out."}
    except requests.RequestException as exc:
        return {"ok": False, "status": "Failed", "error": f"MSG91 network failure: {exc}"}


# ---------------------------------------------------------------------------
# 5. CENTRAL EVENT COLLECTOR & AUTOMATIC DISPATCH ENGINE
# ---------------------------------------------------------------------------
def build_mobile_events(
    smart_alerts: List[Dict[str, Any]],
    recommendations: Optional[List[Dict[str, Any]]] = None,
    transfers: Optional[List[Dict[str, Any]]] = None,
    owner_settings: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Build normalized mobile notification events from existing SupplyGuard AI engines."""
    prefs = owner_settings or default_owner_settings()
    events: List[Dict[str, Any]] = []

    # 1. Store Health & Batch Expiry Alerts (from store_health_engine.generate_smart_alerts)
    for al in smart_alerts or []:
        if al.get("Status") == "Resolved":
            continue
        cat = str(al.get("Category", "")).upper()
        sev = str(al.get("Severity", "INFO")).upper()
        is_expiry = cat in ("EXPIRY ALERT", "EXPIRED PRODUCT")
        is_oos = cat in ("STOCKOUT ALERT", "OUT OF STOCK")
        is_crit = cat in ("CRITICAL STOCK", "LOW STOCK")
        is_over = "OVERSTOCK" in cat

        if is_expiry and not prefs.get("Notify_Expiry", True):
            continue
        if is_oos and not prefs.get("Notify_Stockout", True):
            continue
        if is_crit and not prefs.get("Notify_Critical", True):
            continue
        if is_over and not prefs.get("Notify_Overstock", True):
            continue
        # Only dispatch actionable inventory issues proactively to mobile (skip low-priority velocity info unless extreme)
        if cat in ("HIGH DEMAND ALERT", "LOW USAGE ALERT"):
            continue

        critical_flag = is_oos or cat == "CRITICAL STOCK" or (sev == "URGENT" and is_expiry) or cat == "EXPIRED PRODUCT"
        events.append({
            "Alert_Key": f"MOB:{al['Alert_Key']}",
            "Category": cat,
            "Severity": sev,
            "Product_Name": str(al.get("Product_Name", "")),
            "Store_ID": str(al.get("Store_ID", "")),
            "Stock_Or_Expiry_Details": f"Qty {int(al.get('Quantity_Affected', 0))} — {al.get('Reason', al.get('Detail_Info', ''))}",
            "Recommended_Action": str(al.get("Recommended_Action", "")),
            "Is_Critical_SMS_Eligible": critical_flag,
        })

    # 2. Urgent Procurement Recommendations
    if prefs.get("Notify_Procurement", True):
        for r in (recommendations or []):
            if float(r.get("Days_Remaining", 99)) < 3.0 or r.get("Risk_Status") == "Critical":
                pid = str(r["Product_ID"])
                sid = str(r["Store_ID"])
                qty = int(r["Order_Qty"])
                sup = str(r["Selected_Supplier"])
                events.append({
                    "Alert_Key": f"MOB:PROC:{sid}:{pid}:{qty}",
                    "Category": "PROCUREMENT RECOMMENDATION",
                    "Severity": "HIGH",
                    "Product_Name": str(r["Product_Name"]),
                    "Store_ID": sid,
                    "Stock_Or_Expiry_Details": f"{int(r['Current_Stock'])} units left ({r['Days_Remaining']:.1f}d cover) · Suggest buying {qty} units from {sup}",
                    "Recommended_Action": f"Approve Purchase Order for {qty} units ({sup}) in Purchase Order Management.",
                    "Is_Critical_SMS_Eligible": False,
                })

    # 3. Important Branch Stock Transfer Recommendations
    if prefs.get("Notify_Transfer", True):
        for xf in (transfers or []):
            pid = str(xf["Product_ID"])
            from_s = str(xf["From_Store"])
            to_s = str(xf["To_Store"])
            qty = int(xf.get("Recommended_Qty", xf.get("Transfer_Qty", 0)))
            if qty <= 0:
                continue
            events.append({
                "Alert_Key": f"MOB:XFER:{pid}:{from_s}:{to_s}",
                "Category": "BRANCH TRANSFER RECOMMENDATION",
                "Severity": "HIGH",
                "Product_Name": str(xf["Product_Name"]),
                "Store_ID": f"{from_s} -> {to_s}",
                "Stock_Or_Expiry_Details": f"{to_s} low ({xf.get('Receiver_Stock', '?')} left); {from_s} holds transferable surplus ({qty} units)",
                "Recommended_Action": str(xf.get("Message") or f"Transfer {qty} units from {from_s} to {to_s}."),
                "Is_Critical_SMS_Eligible": False,
            })

    return events


def build_po_lifecycle_event(po: Dict[str, Any], action_label: str) -> Dict[str, Any]:
    """Build a mobile notification event for PO Created / Approved / Rejected / Updated."""
    prod_label = po.get("Product_Names") or ", ".join(item["Product_Name"] for item in po.get("Line_Items", []))
    branch_label = po.get("Branches") or ", ".join(sorted({item["Store_ID"] for item in po.get("Line_Items", [])}))
    po_id = str(po.get("PO_ID", ""))
    status = str(po.get("Status", action_label))
    action_upper = action_label.upper()
    sev = "WARNING" if "REJECT" in action_upper else ("INFO" if "APPROV" in action_upper else "HIGH")

    return {
        "Alert_Key": f"MOB:PO:{po_id}:{action_upper}",
        "Category": f"PO {action_upper}",
        "Severity": sev,
        "Product_Name": prod_label or po_id,
        "Store_ID": branch_label or "All Branches",
        "Stock_Or_Expiry_Details": f"{po_id} · {po['Total_Units']} units · {po['Supplier_Name']} · Status: {status}",
        "Recommended_Action": (
            "Download approved PO PDF in Purchase Order Management."
            if "APPROV" in action_upper
            else (
                "Review supplier alternatives in Autonomous Procurement Planner."
                if "REJECT" in action_upper
                else "Open Purchase Order Management to review and approve."
            )
        ),
        "Is_Critical_SMS_Eligible": False,
    }


def _next_notif_id(existing: List[Dict[str, Any]]) -> str:
    ids = {str(r.get("Notification_ID", "")) for r in existing}
    seq = len(existing) + 1
    while f"MNT-{seq:04d}" in ids:
        seq += 1
    return f"MNT-{seq:04d}"


def dispatch_mobile_events(
    events: List[Dict[str, Any]],
    owner_settings: Dict[str, Any],
    history: List[Dict[str, Any]],
    active_alert_keys: Optional[set[str]] = None,
    force_send: bool = False,
    persist: bool = True,
    history_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Dispatch WhatsApp notifications + MSG91 critical SMS fallback without duplicating unresolved conditions."""
    hist = [dict(h) for h in (history or [])]
    cfg = get_provider_config()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    phone = str(owner_settings.get("Phone_Number", "")).strip()
    verified = bool(owner_settings.get("Phone_Verified", False) and phone)
    wa_opt_in = bool(owner_settings.get("WhatsApp_Opt_In", True))
    wa_enabled = bool(owner_settings.get("WhatsApp_Enabled", True))
    sms_fallback_enabled = bool(owner_settings.get("SMS_Fallback_Enabled", True))

    # Build deduplication set: already Sent/Delivered/Demo Simulated/Pending for active unresolved conditions
    sent_keys = {
        str(h.get("Alert_Key", ""))
        for h in hist
        if h.get("Status") in ("Pending", "Sent", "Delivered", "Demo Simulated")
    }

    dispatched_now: List[Dict[str, Any]] = []

    for ev in events:
        akey = str(ev["Alert_Key"])
        if not force_send and akey in sent_keys:
            continue

        msg_text = format_mobile_alert_message(ev)
        tpl_params = [
            ev.get("Category", ""),
            ev.get("Severity", ""),
            ev.get("Product_Name", ""),
            ev.get("Store_ID", ""),
            ev.get("Recommended_Action", ""),
        ]

        # Enforce verification gate strictly: never send real notifications to unverified mobile numbers
        if not verified:
            if not force_send:
                continue
            rec = {
                "Notification_ID": _next_notif_id(hist),
                "Alert_Key": akey,
                "Category": ev["Category"],
                "Severity": ev["Severity"],
                "Channel": "WhatsApp" if wa_enabled else "SMS",
                "Status": "Failed",
                "Recipient_Phone": phone or "Unregistered",
                "Product_Name": ev["Product_Name"],
                "Store_ID": ev["Store_ID"],
                "Message_Text": msg_text,
                "Provider_Message_ID": "",
                "Error_Detail": "Blocked: Owner mobile number is not OTP-verified.",
                "Mode": "VERIFICATION REQUIRED",
                "Created_At": now_str,
                "Updated_At": now_str,
            }
            hist.insert(0, rec)
            dispatched_now.append(rec)
            sent_keys.add(akey)
            continue

        # Step 1: Primary WhatsApp Business Cloud API
        wa_delivered_or_sent = False
        wa_failed_reason = ""

        if wa_enabled and wa_opt_in:
            if cfg["whatsapp_configured"]:
                res = _post_whatsapp_api(cfg, phone, msg_text, template_params=tpl_params)
                wa_rec = {
                    "Notification_ID": _next_notif_id(hist),
                    "Alert_Key": akey,
                    "Category": ev["Category"],
                    "Severity": ev["Severity"],
                    "Channel": "WhatsApp",
                    "Status": res["status"],
                    "Recipient_Phone": phone,
                    "Product_Name": ev["Product_Name"],
                    "Store_ID": ev["Store_ID"],
                    "Message_Text": msg_text,
                    "Provider_Message_ID": res.get("message_id", ""),
                    "Error_Detail": res.get("error", ""),
                    "Mode": "LIVE",
                    "Created_At": now_str,
                    "Updated_At": now_str,
                }
                hist.insert(0, wa_rec)
                dispatched_now.append(wa_rec)
                if res["ok"]:
                    wa_delivered_or_sent = True
                else:
                    wa_failed_reason = res.get("error", "WhatsApp send failed")
            else:
                wa_rec = {
                    "Notification_ID": _next_notif_id(hist),
                    "Alert_Key": akey,
                    "Category": ev["Category"],
                    "Severity": ev["Severity"],
                    "Channel": "Demo WhatsApp",
                    "Status": "Demo Simulated",
                    "Recipient_Phone": phone,
                    "Product_Name": ev["Product_Name"],
                    "Store_ID": ev["Store_ID"],
                    "Message_Text": msg_text,
                    "Provider_Message_ID": "",
                    "Error_Detail": "DEMO MODE: Set WHATSAPP_ACCESS_TOKEN & WHATSAPP_PHONE_NUMBER_ID for live WhatsApp delivery.",
                    "Mode": "DEMO MODE",
                    "Created_At": now_str,
                    "Updated_At": now_str,
                }
                hist.insert(0, wa_rec)
                dispatched_now.append(wa_rec)
                wa_failed_reason = "WhatsApp API credentials unavailable"
        else:
            wa_failed_reason = "WhatsApp channel disabled or opt-in missing"

        # Step 2: Critical-Only MSG91 SMS Backup ONLY if WhatsApp failed or unavailable (no duplicate sends)
        is_crit_sms = bool(ev.get("Is_Critical_SMS_Eligible", False))
        need_sms_backup = is_crit_sms and sms_fallback_enabled and (not wa_delivered_or_sent)

        if need_sms_backup:
            if cfg["sms_configured"]:
                sms_res = _post_msg91_sms(cfg, phone, ev, msg_text)
                sms_rec = {
                    "Notification_ID": _next_notif_id(hist),
                    "Alert_Key": akey,
                    "Category": ev["Category"],
                    "Severity": ev["Severity"],
                    "Channel": "SMS (MSG91 Backup)",
                    "Status": sms_res["status"],
                    "Recipient_Phone": phone,
                    "Product_Name": ev["Product_Name"],
                    "Store_ID": ev["Store_ID"],
                    "Message_Text": msg_text,
                    "Provider_Message_ID": sms_res.get("message_id", ""),
                    "Error_Detail": sms_res.get("error") or (f"Fallback triggered: {wa_failed_reason}" if wa_failed_reason else ""),
                    "Mode": "LIVE",
                    "Created_At": now_str,
                    "Updated_At": now_str,
                }
                hist.insert(0, sms_rec)
                dispatched_now.append(sms_rec)
            elif wa_enabled is False or wa_opt_in is False or cfg["whatsapp_configured"]:
                # Show simulated SMS fallback clearly when SMS is active fallback and WhatsApp was disabled/failed in live test
                sms_rec = {
                    "Notification_ID": _next_notif_id(hist),
                    "Alert_Key": akey,
                    "Category": ev["Category"],
                    "Severity": ev["Severity"],
                    "Channel": "Demo SMS Backup",
                    "Status": "Demo Simulated",
                    "Recipient_Phone": phone,
                    "Product_Name": ev["Product_Name"],
                    "Store_ID": ev["Store_ID"],
                    "Message_Text": msg_text,
                    "Provider_Message_ID": "",
                    "Error_Detail": f"DEMO MODE ({wa_failed_reason}): Set MSG91_AUTH_KEY for live SMS backup.",
                    "Mode": "DEMO MODE",
                    "Created_At": now_str,
                    "Updated_At": now_str,
                }
                hist.insert(0, sms_rec)
                dispatched_now.append(sms_rec)

        sent_keys.add(akey)

    hist = hist[:300]
    if persist:
        save_mobile_history(hist, path=history_path)
    return hist, dispatched_now


def send_test_mobile_notification(
    owner_settings: Dict[str, Any],
    history: List[Dict[str, Any]],
    persist: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Send a test WhatsApp / SMS alert for the registered & OTP-verified owner mobile number."""
    phone = str(owner_settings.get("Phone_Number", "")).strip()
    if not owner_settings.get("Phone_Verified") or not phone:
        return history, [], "Verify your +91 mobile number via OTP first. Real notifications are blocked for unverified numbers."

    test_event = {
        "Alert_Key": f"MOB:TEST:{int(time.time())}",
        "Category": "TEST NOTIFICATION",
        "Severity": "URGENT",
        "Product_Name": "Whole Milk 1L (Test Alert)",
        "Store_ID": "STORE_A",
        "Stock_Or_Expiry_Details": "Test alert check · SupplyGuard AI mobile dispatch verified",
        "Recommended_Action": "No action needed — live alert channel is ready.",
        "Is_Critical_SMS_Eligible": True,
    }
    updated_hist, dispatched = dispatch_mobile_events(
        [test_event],
        owner_settings=owner_settings,
        history=history,
        force_send=True,
        persist=persist,
    )
    if not dispatched:
        return updated_hist, [], "No notification was queued."
    first = dispatched[0]
    if first["Mode"] == "DEMO MODE":
        return (
            updated_hist,
            dispatched,
            f"DEMO MODE: Simulated {first['Channel']} message generated for {phone} (API credentials not configured; no real message delivered).",
        )
    if first["Status"] in ("Sent", "Delivered"):
        return updated_hist, dispatched, f"{first['Channel']} test notification {first['Status'].lower()} to {phone} (ID: {first['Provider_Message_ID']})."
    return updated_hist, dispatched, f"{first['Channel']} test failed: {first['Error_Detail']}"
