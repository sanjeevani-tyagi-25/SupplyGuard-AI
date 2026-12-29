"""Purchase Order management and ReportLab PDF export with INR Rupee glyph support."""

from __future__ import annotations

import hashlib
import io
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from modules.currency import format_inr


def _register_unicode_fonts() -> Tuple[str, str]:
    """Register a TTF font supporting the Indian Rupee (₹) glyph for ReportLab PDFs."""
    registered = pdfmetrics.getRegisteredFontNames()
    if "SG-Sans" in registered and "SG-Sans-Bold" in registered:
        return "SG-Sans", "SG-Sans-Bold"

    candidates = []
    try:
        import matplotlib

        mpl_ttf = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
        candidates.append((mpl_ttf / "DejaVuSans.ttf", mpl_ttf / "DejaVuSans-Bold.ttf"))
    except Exception:
        pass

    candidates.extend([
        (Path(r"C:\Windows\Fonts\segoeui.ttf"), Path(r"C:\Windows\Fonts\segoeuib.ttf")),
        (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf")),
    ])

    for reg_path, bold_path in candidates:
        if reg_path.exists():
            pdfmetrics.registerFont(TTFont("SG-Sans", str(reg_path)))
            if bold_path.exists():
                pdfmetrics.registerFont(TTFont("SG-Sans-Bold", str(bold_path)))
                return "SG-Sans", "SG-Sans-Bold"
            return "SG-Sans", "SG-Sans"

    return "Helvetica", "Helvetica-Bold"


def _compute_batch_signature(items: List[Dict[str, Any]], strategy_name: str) -> str:
    """Create a deterministic signature so duplicate identical pending POs are prevented."""
    parts = sorted(
        f"{x['Product_ID']}:{x['Store_ID']}:{x['Selected_Supplier_ID']}:{int(x['Order_Qty'])}"
        for x in items
    )
    raw = f"{strategy_name}|" + "|".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def generate_purchase_order(
    recommendations: List[Dict[str, Any]],
    strategy_name: str = "AI Restock Plan",
    existing_pos: Optional[List[Dict[str, Any]]] = None,
    group_by_supplier: bool = True,
    per_item: bool = False,
) -> Dict[str, Any]:
    """Build unique Pending Purchase Orders from recommendations while preventing duplicates."""
    if not recommendations:
        return {"created_pos": [], "skipped_duplicates": 0, "message": "No procurement recommendations available to convert."}

    existing = existing_pos or []
    existing_sigs = {
        po.get("Batch_Signature")
        for po in existing
        if po.get("Status") in ("Pending", "Pending Manager Approval", "Approved")
    }
    existing_ids = {str(po.get("PO_ID", "")) for po in existing}

    groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    if per_item:
        for item in recommendations:
            groups.append((str(item["Selected_Supplier_ID"]), [item]))
    elif group_by_supplier:
        by_sup: Dict[str, List[Dict[str, Any]]] = {}
        for item in recommendations:
            sid = str(item["Selected_Supplier_ID"])
            by_sup.setdefault(sid, []).append(item)
        groups = list(by_sup.items())
    else:
        groups = [("ALL", list(recommendations))]

    created: List[Dict[str, Any]] = []
    skipped = 0
    seq_num = len(existing) + 1
    today_str = date.today().isoformat()
    date_prefix = date.today().strftime("%Y%m%d")

    for sid, items in groups:
        # Signature ignores strategy label variation if same SKU+Store+Supplier+Qty is already active
        sig = _compute_batch_signature(items, "ACTIVE_PO")
        if sig in existing_sigs:
            skipped += 1
            continue

        while f"PO-{date_prefix}-{seq_num:03d}" in existing_ids:
            seq_num += 1
        po_id = f"PO-{date_prefix}-{seq_num:03d}"
        existing_ids.add(po_id)
        existing_sigs.add(sig)
        seq_num += 1

        max_del = max(int(x["Delivery_Days"]) for x in items)
        expected_date = (date.today() + timedelta(days=max_del)).isoformat()
        total_cost = round(sum(float(x["Estimated_Cost"]) for x in items), 2)
        total_units = int(sum(int(x["Order_Qty"]) for x in items))

        sup_names = sorted({str(x["Selected_Supplier"]) for x in items})
        product_names = ", ".join(sorted({str(x["Product_Name"]) for x in items}))
        branches = ", ".join(sorted({str(x["Store_ID"]) for x in items}))
        unit_prices = sorted({float(x["Unit_Price"]) for x in items})
        unit_price_display = unit_prices[0] if len(unit_prices) == 1 else round(total_cost / max(1, total_units), 2)

        line_items = [
            {
                "Product_ID": x["Product_ID"],
                "Product_Name": x["Product_Name"],
                "Store_ID": x["Store_ID"],
                "Quantity": int(x["Order_Qty"]),
                "Unit_Price": float(x["Unit_Price"]),
                "Line_Total": float(x["Estimated_Cost"]),
                "Delivery_Days": int(x["Delivery_Days"]),
            }
            for x in items
        ]

        created.append({
            "PO_ID": po_id,
            "Order_Date": today_str,
            "Created_At": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Strategy": strategy_name,
            "Supplier_ID": sid,
            "Supplier_Name": ", ".join(sup_names),
            "Product_Names": product_names,
            "Branches": branches,
            "Unit_Price": unit_price_display,
            "Total_Units": total_units,
            "Total_Cost": total_cost,
            "Expected_Delivery_Days": max_del,
            "Expected_Delivery_Date": expected_date,
            "Status": "Pending",
            "Decision_Note": "Pending manager approval.",
            "Batch_Signature": sig,
            "Line_Items": line_items,
        })

    return {
        "created_pos": created,
        "skipped_duplicates": skipped,
        "message": (
            f"Sent {len(created)} Purchase Order(s) to Purchase Orders (Status: Pending)."
            + (f" Skipped {skipped} duplicate(s) already in queue." if skipped else "")
        ),
    }


def update_po_status(
    purchase_orders: List[Dict[str, Any]],
    po_id: str,
    new_status: str,
    note: str = "",
) -> Tuple[bool, str]:
    """Transition a Pending PO to Approved or Rejected; prevent invalid transitions."""
    if new_status not in ("Approved", "Rejected"):
        return False, f"Invalid target status: {new_status}."

    for po in purchase_orders:
        if po.get("PO_ID") == po_id:
            current = po.get("Status")
            if current not in ("Pending", "Pending Manager Approval"):
                return False, f"{po_id} is already {current} and cannot be modified."
            po["Status"] = new_status
            po["Decision_Note"] = note or f"{new_status} by manager at {datetime.now().strftime('%H:%M:%S')}."
            return True, f"{po_id} marked as {new_status}."

    return False, f"Purchase Order {po_id} not found."


def export_po_pdf(po: Dict[str, Any]) -> bytes:
    """Render an enterprise-grade INR PDF Purchase Order using ReportLab and return PDF bytes."""
    font_reg, font_bold = _register_unicode_fonts()
    use_ascii_inr = font_reg == "Helvetica"

    def _fmt_pdf_inr(val: float) -> str:
        if use_ascii_inr:
            return f"INR {format_inr(val, 2, include_symbol=False)}"
        return format_inr(val, 2)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "POTitle",
        parent=styles["Heading1"],
        fontName=font_bold,
        fontSize=17,
        textColor=colors.HexColor("#123C32"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "POSub",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=9,
        textColor=colors.HexColor("#64756C"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "POSection",
        parent=styles["Heading3"],
        fontName=font_bold,
        fontSize=11,
        textColor=colors.HexColor("#1F6B50"),
        spaceBefore=10,
        spaceAfter=6,
    )

    elements: List[Any] = []
    elements.append(Paragraph("SUPPLYGUARD AI — PURCHASE ORDER (INR)", title_style))
    elements.append(
        Paragraph(
            "Autonomous Retail Supply Chain Intelligence &amp; Procurement Platform | Approval-Based Prototype Document",
            sub_style,
        )
    )

    meta_data = [
        ["Purchase Order ID:", po["PO_ID"], "Approval Status:", po["Status"]],
        ["Order Date:", po["Order_Date"], "Expected Delivery:", f"{po['Expected_Delivery_Date']} ({po['Expected_Delivery_Days']}d)"],
        ["Supplier:", f"{po['Supplier_Name']} ({po['Supplier_ID']})", "Strategy:", po["Strategy"]],
    ]
    meta_table = Table(meta_data, colWidths=[1.35 * inch, 2.25 * inch, 1.3 * inch, 2.4 * inch])
    meta_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8F5EE")),
            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#E8F5EE")),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#172B24")),
            ("FONTNAME", (0, 0), (-1, -1), font_reg),
            ("FONTNAME", (0, 0), (0, -1), font_bold),
            ("FONTNAME", (2, 0), (2, -1), font_bold),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DCE8E0")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ])
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 14))
    elements.append(Paragraph("Line Items (Currency: INR)", section_style))

    table_rows = [["SKU", "Product Name", "Branch", "Qty", "Unit Price", "ETA", "Line Total"]]
    for item in po.get("Line_Items", []):
        table_rows.append([
            str(item["Product_ID"]),
            str(item["Product_Name"]),
            str(item["Store_ID"]),
            f"{int(item['Quantity']):,}",
            _fmt_pdf_inr(float(item["Unit_Price"])),
            f"{int(item['Delivery_Days'])}d",
            _fmt_pdf_inr(float(item["Line_Total"])),
        ])
    table_rows.append(["", "", "", f"{int(po['Total_Units']):,}", "", "TOTAL:", _fmt_pdf_inr(float(po["Total_Cost"]))])

    items_table = Table(
        table_rows,
        colWidths=[0.65 * inch, 2.25 * inch, 0.85 * inch, 0.65 * inch, 1.05 * inch, 0.55 * inch, 1.3 * inch],
    )
    items_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123C32")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), font_bold),
            ("FONTNAME", (0, 1), (-1, -2), font_reg),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#172B24")),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ALIGN", (3, 0), (-1, -1), "RIGHT"),
            ("GRID", (0, 0), (-1, -2), 0.5, colors.HexColor("#DCE8E0")),
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#E8F5EE")),
            ("FONTNAME", (0, -1), (-1, -1), font_bold),
            ("LINEABOVE", (0, -1), (-1, -1), 1.2, colors.HexColor("#16A36A")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ])
    )
    elements.append(items_table)
    elements.append(Spacer(1, 16))
    elements.append(
        Paragraph(
            f"<b>Manager Governance Note:</b> {po.get('Decision_Note', '')} "
            "This document is generated from prototype sample/uploaded data (demo USD figures converted at 1 USD = ₹92.86 INR) "
            "for manager sign-off only and does not represent a live ERP/EDI transmission.",
            sub_style,
        )
    )

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
