# SupplyGuard AI — Autonomous Retail Supply Chain Intelligence & Procurement Agent

> **"Don't just predict what to buy. Decide what, when, how much, and from whom to buy."**

SupplyGuard AI is a deterministic, budget-aware, multi-branch retail inventory and procurement decision-making platform built for supermarkets, retailers, and wholesalers.

## Key Capabilities (4 Core Sections)

1. **Command Center** — Real-time inventory KPIs, critical stock & overstock alerts, budget posture, 90-day demand trends, category valuation, supplier performance, and recommended actions.
2. **Inventory Intelligence** — CSV/Excel upload with validation, category/branch/risk filters, stockout detection, ML demand analysis, reorder matrix, cross-store redistribution, anomaly detection, and expiry waste analysis.
3. **AI Procurement Agent** — Central intelligence hub organized into three sub-sections:
   - *Supplier & Procurement Optimization*: configurable supplier scoring, cross-store transfers, strict INR budget optimization, and per-SKU explainability.
   - *Crisis Simulation*: supplier disruption, delivery delays, emergency budget evaluation, and recovery planning.
   - *What-if & Strategy Simulator*: Cheapest vs. Fastest vs. Intelligent Hybrid strategy comparison plus interactive demand, delay, budget, and growth stress testing.
4. **Purchase Orders** — Duplicate-safe PO generation, manager Approve/Reject workflow, approved spending metrics, and ReportLab INR PDF export.
5. **SmartScan** — Camera QR/barcode scanner with manual SKU fallback, cart checkout simulation, atomic stock deduction on sale confirmation, 5-tier inventory priority ranking, real-time dashboard/agent sync, and CSV transaction persistence.

## Project Structure

```text
supplyguard-ai/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── inventory.csv
│   ├── suppliers.csv
│   └── sales_history.csv
└── modules/
    ├── __init__.py
    ├── currency.py
    ├── demo_data.py
    ├── inventory_engine.py
    ├── forecasting_engine.py
    ├── supplier_engine.py
    ├── procurement_agent.py
    ├── crisis_engine.py
    ├── simulation_engine.py
    ├── purchase_order.py
    ├── ui_theme.py
    └── pages.py
```

## Setup & Execution

```bash
cd supplyguard-ai
pip install -r requirements.txt
streamlit run app.py
```

## Prototype & Data Notes

- All financial estimates, supplier quotes, and crisis timeline events are computed deterministically from the included sample datasets (`data/`) or user-uploaded files, with no external API keys required.
- Purchase Order approvals update session state and generate PDF documents for governance sign-off; no live vendor EDI orders are transmitted.
