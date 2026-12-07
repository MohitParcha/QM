# E-Commerce Profitability Decision-Support Dashboard

An interactive Streamlit decision-support application built for e-commerce management to diagnose profitability drivers, reconcile unit economics, simulate what-if operational and pricing scenarios, run goal-seeking analysis, and prioritize interventions.

## Key Features

- **In-Memory CSV Upload & Validation:** Upload any compatible order-level CSV regardless of filename. Data is processed strictly in server memory inside the user's own session—never written to disk, logged, or shared across sessions.
- **Automated Data Quality Cleaning:** Trims whitespace, standardizes city synonyms (e.g., `Bangalore` → `Bengaluru`), validates dates and numeric bounds, removes duplicate `Order_ID`s if present, preserves orders with missing `Customer_Rating` for financial totals, and reports reconciliation checks.
- **Descriptive & Diagnostic Analytics:** Financial reconciliation waterfall (`Gross Sales → Discounts → Net Sales → Refunded Returns → Realized Revenue → COGS → Delivery → Return Handling → Contribution Profit`), segment breakdowns by Category, Campaign, Channel, City, and Product, discount-band cliff analysis, return reason diagnostics, delivery SLA impact, and data-driven **Management Insights**.
- **What-If & Sensitivity Analysis:** Simulate discount caps, discount rate cuts, return-rate reductions, COGS reductions, delivery optimization, and reverse-logistics savings with explicit price-elasticity assumptions and zero double-counting.
- **Goal Seeking & Action Prioritization:** Solve for feasible lever combinations to achieve a target Contribution Profit or Profit Margin, explicitly distinguishing **already met**, **feasible**, **proven unattainable within bounds**, and **not found by search heuristic**, alongside a ranked managerial intervention plan.

## Expected CSV Schema

Required columns:
`Order_ID`, `Order_Date`, `City`, `Category`, `Product`, `Sales_Channel`, `Campaign`, `Units`, `List_Price_INR`, `Discount_Pct`, `Gross_Sales_INR`, `Net_Sales_INR`, `Unit_Cost_INR`, `Delivery_Cost_INR`, `Return_Handling_Cost_INR`, `Promised_Delivery_Hours`, `Actual_Delivery_Hours`, `Returned`, `Return_Reason`, `Customer_Rating`, `Contribution_Profit_INR`

Optional columns (used when present): `Order_Hour`, `Delivery_Distance_km`.

## Python Version & Local Setup

- **Target Python version (recorded for cloud deployment):** `3.13` (developed and tested on Python `3.13.17`).

### Windows (PowerShell)
```powershell
# 1. Create and activate an isolated virtual environment (Python 3.13)
py -3.13 -m venv .venv

# 2. Install dependencies exclusively into .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Launch the Streamlit application
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS / Linux
```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`) and upload a compatible CSV dataset through the sidebar uploader.

## Cloud Deployment (Streamlit Community Cloud)

1. Ensure `app.py`, `analytics.py`, `scenarios.py`, `requirements.txt`, and `.python-version` (`3.13`) are committed to the GitHub repository (never commit datasets, `.venv/`, `.env`, or secrets).
2. In Streamlit Community Cloud, click **New app**, select the repository and `main` branch, set the main file path to `app.py`, and confirm Python `3.13` in Advanced Settings.
3. Deploy the app. Users upload their own compatible CSV file directly in the browser session (do not upload confidential or personal data to a public deployment).
