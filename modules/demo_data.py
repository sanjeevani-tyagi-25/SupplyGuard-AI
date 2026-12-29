"""Deterministic demo data generator for SupplyGuard AI.

Produces internally consistent retail inventory, multi-supplier catalogs,
and 90-day historical sales records across two branches (STORE_A and STORE_B),
including a preconfigured supply chain crisis scenario.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from modules.currency import usd_to_inr


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

BRANCH_NAMES = {
    "STORE_A": "Store A — Downtown Flagship",
    "STORE_B": "Store B — Westside Hub",
}


def build_demo_datasets(reference_date: date | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate consistent inventory, supplier, and 90-day sales history DataFrames."""
    ref = reference_date or date.today()

    # 15 core retail products across 2 branches = 30 inventory rows
    # Preconfigured crisis highlights:
    # - P001 Milk: STORE_A critically low (18 units, 42/day), STORE_B excess (420 units, 28/day, expiring in 9 days)
    # - P003 Rice: STORE_A critical shortage (35 units, 18/day, lead time 4 days)
    # - P004 Biscuits: STORE_A approaching expiry (210 units, 12/day, expires in 6 days -> waste risk, block reorder)
    # - P002 Bread, P007 Eggs, P009 Juice, P011 Vegetables: realistic mix of High Risk, Healthy, Overstock
    products = [
        # (Product_ID, Product_Name, Category, Unit_Cost, Selling_Price, Lead_Time_Days, Primary_Supplier, Min_A, Stock_A, Sales_A, Exp_A_Days, Min_B, Stock_B, Sales_B, Exp_B_Days)
        ("P001", "Whole Milk 1L", "Dairy", 1.20, 1.95, 3, "FreshValley Dairy Co.", 80, 18, 42.0, 7, 60, 420, 28.0, 9),
        ("P002", "Artisan Bread Loaf", "Bakery", 1.10, 2.25, 2, "FreshValley Dairy Co.", 50, 28, 26.0, 4, 40, 95, 20.0, 5),
        ("P003", "Basmati Rice 5kg", "Grains & Staples", 6.50, 10.50, 4, "PrimeHarvest Distributors", 45, 35, 18.0, 240, 40, 180, 14.0, 240),
        ("P004", "Butter Biscuits Pack", "Snacks", 1.40, 2.60, 3, "Apex Consumer Goods", 40, 210, 12.0, 6, 35, 85, 11.0, 45),
        ("P005", "Sunflower Cooking Oil 1L", "Pantry", 2.80, 4.40, 4, "PrimeHarvest Distributors", 45, 110, 16.0, 300, 40, 145, 14.0, 300),
        ("P006", "Refined Sugar 1kg", "Grains & Staples", 0.95, 1.65, 3, "PrimeHarvest Distributors", 50, 165, 20.0, 365, 45, 130, 16.0, 365),
        ("P007", "Farm Fresh Eggs (12pk)", "Dairy", 2.10, 3.60, 2, "FreshValley Dairy Co.", 45, 34, 24.0, 10, 40, 190, 18.0, 12),
        ("P008", "All-Purpose Flour 2kg", "Grains & Staples", 1.60, 2.85, 4, "PrimeHarvest Distributors", 40, 260, 11.0, 180, 35, 110, 10.0, 180),
        ("P009", "Orange Juice 1L", "Beverages", 1.85, 3.30, 3, "MetroExpress Wholesale", 40, 46, 17.0, 14, 35, 115, 14.0, 18),
        ("P010", "Salted Butter 250g", "Dairy", 2.30, 3.95, 3, "FreshValley Dairy Co.", 35, 78, 13.0, 25, 30, 92, 11.0, 28),
        ("P011", "Fresh Vegetables Mix 1kg", "Produce", 1.50, 2.90, 2, "FreshValley Dairy Co.", 50, 38, 25.0, 4, 40, 74, 19.0, 5),
        ("P012", "Assam Black Tea 250g", "Beverages", 2.40, 4.50, 5, "Apex Consumer Goods", 30, 195, 7.0, 320, 25, 90, 6.0, 320),
        ("P013", "Roasted Coffee 200g", "Beverages", 4.20, 7.80, 5, "Apex Consumer Goods", 25, 58, 9.0, 270, 25, 75, 8.0, 270),
        ("P014", "Herbal Bath Soap 4pk", "Personal Care", 2.10, 3.90, 4, "Apex Consumer Goods", 35, 220, 8.0, 540, 30, 105, 7.0, 540),
        ("P015", "Revitalizing Shampoo 400ml", "Personal Care", 3.50, 6.40, 5, "Apex Consumer Goods", 25, 34, 8.0, 480, 25, 82, 7.0, 480),
    ]

    inv_rows = []
    for (
        pid, name, cat, cost, price, lt, sup,
        min_a, stk_a, sales_a, exp_a,
        min_b, stk_b, sales_b, exp_b,
    ) in products:
        inv_rows.append({
            "Product_ID": pid,
            "Product_Name": name,
            "Category": cat,
            "Current_Stock": stk_a,
            "Daily_Sales": sales_a,
            "Unit_Cost": usd_to_inr(cost),
            "Selling_Price": usd_to_inr(price),
            "Lead_Time_Days": lt,
            "Expiry_Date": (ref + timedelta(days=exp_a)).isoformat(),
            "Supplier": sup,
            "Store_ID": "STORE_A",
            "Minimum_Stock": min_a,
        })
        inv_rows.append({
            "Product_ID": pid,
            "Product_Name": name,
            "Category": cat,
            "Current_Stock": stk_b,
            "Daily_Sales": sales_b,
            "Unit_Cost": usd_to_inr(cost),
            "Selling_Price": usd_to_inr(price),
            "Lead_Time_Days": lt,
            "Expiry_Date": (ref + timedelta(days=exp_b)).isoformat(),
            "Supplier": sup,
            "Store_ID": "STORE_B",
            "Minimum_Stock": min_b,
        })

    inventory_df = pd.DataFrame(inv_rows)

    # Suppliers dataset: 4 distinct suppliers offering multiple options per product
    # SUP01 FreshValley Dairy Co. (primary dairy/fresh, high reliability normally, disrupted in crisis)
    # SUP02 MetroExpress Wholesale (fastest emergency backup, higher price, high availability)
    # SUP03 PrimeHarvest Distributors (cheapest for staples/pantry, moderate delivery)
    # SUP04 Apex Consumer Goods (broad catalog, balanced reliability/price)
    supplier_catalog = {
        "SUP01": ("FreshValley Dairy Co.", 0.94),
        "SUP02": ("MetroExpress Wholesale", 0.91),
        "SUP03": ("PrimeHarvest Distributors", 0.87),
        "SUP04": ("Apex Consumer Goods", 0.89),
    }

    sup_rows = []
    # Explicit tailored quotes per product so trade-offs (cheapest vs fastest vs balanced) are real
    quote_specs = {
        "P001": [("SUP01", 1.20, 2, 0.95, 40, 500), ("SUP02", 1.65, 1, 0.92, 20, 350), ("SUP03", 1.32, 4, 0.86, 50, 400)],
        "P002": [("SUP01", 1.10, 2, 0.94, 30, 300), ("SUP02", 1.45, 1, 0.91, 20, 250), ("SUP04", 1.22, 3, 0.88, 35, 200)],
        "P003": [("SUP03", 6.50, 4, 0.88, 20, 400), ("SUP02", 7.60, 2, 0.92, 15, 250), ("SUP04", 6.95, 3, 0.90, 25, 300)],
        "P004": [("SUP04", 1.40, 3, 0.90, 25, 400), ("SUP03", 1.30, 5, 0.85, 40, 500), ("SUP02", 1.70, 1, 0.92, 20, 300)],
        "P005": [("SUP03", 2.80, 4, 0.88, 20, 350), ("SUP04", 3.05, 3, 0.91, 20, 300), ("SUP02", 3.45, 1, 0.92, 15, 200)],
        "P006": [("SUP03", 0.95, 3, 0.89, 30, 600), ("SUP04", 1.05, 3, 0.90, 25, 450), ("SUP02", 1.28, 1, 0.92, 20, 300)],
        "P007": [("SUP01", 2.10, 2, 0.94, 25, 400), ("SUP02", 2.55, 1, 0.92, 20, 300), ("SUP03", 2.25, 4, 0.85, 30, 250)],
        "P008": [("SUP03", 1.60, 4, 0.88, 25, 500), ("SUP04", 1.75, 3, 0.90, 20, 350), ("SUP02", 2.10, 2, 0.92, 15, 250)],
        "P009": [("SUP02", 1.85, 2, 0.92, 20, 350), ("SUP01", 1.78, 3, 0.94, 25, 300), ("SUP04", 1.95, 3, 0.89, 20, 280)],
        "P010": [("SUP01", 2.30, 2, 0.95, 20, 300), ("SUP02", 2.75, 1, 0.91, 15, 250), ("SUP04", 2.48, 3, 0.89, 20, 220)],
        "P011": [("SUP01", 1.50, 2, 0.93, 25, 350), ("SUP02", 1.90, 1, 0.91, 15, 280), ("SUP03", 1.58, 3, 0.84, 30, 250)],
        "P012": [("SUP04", 2.40, 4, 0.91, 15, 300), ("SUP03", 2.25, 6, 0.86, 25, 400), ("SUP02", 2.85, 2, 0.92, 10, 200)],
        "P013": [("SUP04", 4.20, 4, 0.90, 15, 250), ("SUP03", 3.95, 6, 0.85, 20, 300), ("SUP02", 4.85, 2, 0.92, 10, 180)],
        "P014": [("SUP04", 2.10, 4, 0.91, 20, 400), ("SUP03", 1.92, 6, 0.86, 30, 500), ("SUP02", 2.50, 2, 0.92, 15, 250)],
        "P015": [("SUP04", 3.50, 4, 0.91, 15, 300), ("SUP03", 3.25, 6, 0.86, 25, 350), ("SUP02", 4.10, 2, 0.93, 10, 220)],
    }

    for pid, quotes in quote_specs.items():
        for sid, unit_price, d_days, rel, moq, avail in quotes:
            sup_name, _ = supplier_catalog[sid]
            sup_rows.append({
                "Supplier_ID": sid,
                "Supplier_Name": sup_name,
                "Product_ID": pid,
                "Unit_Price": usd_to_inr(unit_price),
                "Delivery_Days": d_days,
                "Reliability_Score": rel,
                "Minimum_Order_Quantity": moq,
                "Available_Quantity": avail,
            })

    suppliers_df = pd.DataFrame(sup_rows)

    # 90-day historical sales with deterministic seed, weekday seasonality, mild trend, and realistic spikes
    rng = np.random.default_rng(42)
    sales_rows = []
    num_days = 90
    start_date = ref - timedelta(days=num_days - 1)

    for row in inv_rows:
        pid = row["Product_ID"]
        pname = row["Product_Name"]
        store_id = row["Store_ID"]
        base_daily = float(row["Daily_Sales"])

        for day_idx in range(num_days):
            cur_date = start_date + timedelta(days=day_idx)
            weekday = cur_date.weekday()  # 0=Mon..6=Sun
            # Weekend uplift for retail groceries
            seasonal = 1.18 if weekday in (4, 5, 6) else 0.93
            # Gentle growth trend over 90 days
            trend = 0.92 + 0.16 * (day_idx / (num_days - 1))
            noise = rng.normal(1.0, 0.10)
            units = max(1, int(round(base_daily * seasonal * trend * noise)))

            # Inject 2 clear demand anomaly spikes for Anomaly Detection demo
            if pid == "P001" and store_id == "STORE_A" and day_idx >= num_days - 3:
                units = int(round(base_daily * (1.75 if day_idx == num_days - 1 else 1.45)))
            elif pid == "P003" and store_id == "STORE_A" and day_idx == num_days - 2:
                units = int(round(base_daily * 2.15))

            sales_rows.append({
                "Date": cur_date.isoformat(),
                "Product_ID": pid,
                "Product_Name": pname,
                "Store_ID": store_id,
                "Units_Sold": units,
                "Revenue": round(units * float(row["Selling_Price"]), 2),
            })

    sales_history_df = pd.DataFrame(sales_rows)
    return inventory_df, suppliers_df, sales_history_df


def write_demo_csvs(data_dir: Path | None = None, reference_date: date | None = None) -> Tuple[Path, Path, Path]:
    """Generate and persist sample CSV datasets to disk."""
    target = data_dir or DATA_DIR
    target.mkdir(parents=True, exist_ok=True)
    inv_df, sup_df, sales_df = build_demo_datasets(reference_date=reference_date)

    inv_path = target / "inventory.csv"
    sup_path = target / "suppliers.csv"
    sales_path = target / "sales_history.csv"

    inv_df.to_csv(inv_path, index=False)
    sup_df.to_csv(sup_path, index=False)
    sales_df.to_csv(sales_path, index=False)
    return inv_path, sup_path, sales_path


if __name__ == "__main__":
    paths = write_demo_csvs()
    print("Generated demo datasets:", [str(p) for p in paths])
