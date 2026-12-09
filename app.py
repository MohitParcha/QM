"""Interactive E-Commerce Profitability Decision-Support Application.

Processes uploaded order CSV datasets strictly in server memory per user session,
with zero disk writes, zero shared caching, and zero external API calls.
"""

from __future__ import annotations

import hashlib
import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    REQUIRED_COLUMNS,
    DataQualityReport,
    DataValidationError,
    build_dimension_summary,
    clean_and_validate_orders,
    compute_kpis,
    generate_management_insights,
    parse_uploaded_csv,
)
from scenarios import (
    GoalSeekBounds,
    ScenarioParams,
    evaluate_scenario,
    rank_prioritized_interventions,
    run_goal_seek,
)

st.set_page_config(
    page_title="E-Commerce Profitability Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 58%, #2563EB 100%);
    color: #FFFFFF;
    padding: 1.6rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.12);
}

.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #E0E7FF;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    margin-bottom: 0.6rem;
}

.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0 0 0.35rem 0;
    line-height: 1.2;
    color: #FFFFFF;
}

.hero-subtitle {
    font-size: 0.95rem;
    color: #CBD5E1;
    margin: 0;
    line-height: 1.45;
}

/* Metric KPI Cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
    border-color: #CBD5E1;
}

[data-testid="stMetricLabel"] {
    font-size: 0.76rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    font-size: 1.65rem !important;
    font-weight: 800 !important;
    color: #0F172A !important;
    font-variant-numeric: tabular-nums;
}

[data-testid="stMetricDelta"] {
    font-size: 0.8rem !important;
    font-weight: 600 !important;
}

/* Pill Tabs */
[data-baseweb="tab-list"] {
    gap: 0.45rem;
    background-color: #F1F5F9;
    padding: 0.38rem;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    margin-bottom: 1rem;
}

[data-baseweb="tab"] {
    border-radius: 9px !important;
    padding: 0.55rem 1.05rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    color: #475569 !important;
    background-color: transparent !important;
    border: none !important;
}

[aria-selected="true"][data-baseweb="tab"] {
    background-color: #FFFFFF !important;
    color: #1D4ED8 !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08) !important;
}

/* Bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border-radius: 14px !important;
    border-color: #E2E8F0 !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}

/* Insight Cards */
.insight-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left-width: 5px;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.insight-critical { border-left-color: #DC2626; background: linear-gradient(90deg, #FEF2F2 0%, #FFFFFF 28%); }
.insight-warning  { border-left-color: #D97706; background: linear-gradient(90deg, #FFFBEB 0%, #FFFFFF 28%); }
.insight-info     { border-left-color: #2563EB; background: linear-gradient(90deg, #EFF6FF 0%, #FFFFFF 28%); }

.insight-header {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.35rem;
}

.insight-pill {
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
}
.pill-critical { background: #FEE2E2; color: #991B1B; }
.pill-warning  { background: #FEF3C7; color: #92400E; }
.pill-info     { background: #DBEAFE; color: #1E40AF; }

.insight-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #0F172A;
}

.insight-body {
    font-size: 0.9rem;
    color: #334155;
    line-height: 1.5;
    margin: 0;
}

/* Onboarding feature cards */
.feature-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.25rem 1.35rem;
    height: 100%;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}
.feature-icon {
    font-size: 1.4rem;
    margin-bottom: 0.45rem;
}
.feature-title {
    font-size: 1rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.35rem;
}
.feature-desc {
    font-size: 0.88rem;
    color: #475569;
    line-height: 1.5;
    margin: 0;
}

/* Sidebar brand pill */
.sidebar-brand {
    background: linear-gradient(135deg, #0F172A, #1E3A8A);
    color: #FFFFFF;
    padding: 0.85rem 1rem;
    border-radius: 12px;
    margin-bottom: 1rem;
}
.sidebar-brand-title {
    font-size: 0.98rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.01em;
}
.sidebar-brand-sub {
    font-size: 0.75rem;
    color: #CBD5E1;
    margin: 0.15rem 0 0 0;
}

/* Dataframe polish */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #E2E8F0;
}
</style>
"""


def _inject_styles() -> None:
    """Inject executive UI styling once per script run."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def _style_plotly(fig: go.Figure, height: int = 390) -> go.Figure:
    """Apply unified modern typography, clean gridlines, and dark tooltips to Plotly figures."""
    fig.update_layout(
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color="#0F172A", size=12),
        title_font=dict(size=15, color="#0F172A"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
        xaxis=dict(showgrid=False, linecolor="#CBD5E1", zerolinecolor="#CBD5E1"),
        yaxis=dict(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1"),
    )
    return fig


def _format_inr(value: float, decimals: int = 0) -> str:
    """Format numeric currency in INR cleanly."""
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:,.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:,.2f} L"
    return f"{sign}₹{abs_val:,.{decimals}f}"


def _format_inr_exact(value: float, decimals: int = 0) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}₹{abs(value):,.{decimals}f}"


def _clear_session_dataset_state() -> None:
    """Remove all dataset-derived state and widget keys from the current session."""
    prefixes = ("filter_", "sc_", "gs_")
    exact_keys = (
        "dataset_sig",
        "dataset_name",
        "clean_df",
        "dq_report",
        "goal_seek_result",
        "upload_error",
    )
    for key in list(st.session_state.keys()):
        if key in exact_keys or key.startswith(prefixes):
            del st.session_state[key]


def _handle_upload(uploaded_file: Any) -> None:
    """Manage session-isolated CSV ingestion and state lifecycle."""
    if uploaded_file is None:
        if "dataset_sig" in st.session_state or "upload_error" in st.session_state:
            _clear_session_dataset_state()
        return

    raw_bytes = uploaded_file.getvalue()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    sig = f"{uploaded_file.name}:{len(raw_bytes)}:{digest}"

    if st.session_state.get("dataset_sig") == sig:
        return

    _clear_session_dataset_state()
    st.session_state["dataset_sig"] = sig
    st.session_state["dataset_name"] = uploaded_file.name

    try:
        raw_df = parse_uploaded_csv(raw_bytes)
        clean_df, dq_report = clean_and_validate_orders(raw_df)
        st.session_state["clean_df"] = clean_df
        st.session_state["dq_report"] = dq_report
    except DataValidationError as exc:
        st.session_state["upload_error"] = str(exc)
    except Exception as exc:
        st.session_state["upload_error"] = f"Unexpected error while processing file: {exc}"


def _render_onboarding() -> None:
    """Display polished onboarding experience and privacy notice when no dataset is loaded."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">Management Decision-Support Studio · Session Isolated</div>
            <h1 class="hero-title">E-Commerce Profitability Intelligence</h1>
            <p class="hero-subtitle">
                Reconcile unit economics, isolate margin leakage across campaigns and returns,
                and simulate realistic profitability recovery scenarios in real time.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "**Public Classroom Privacy Notice:** Do not upload confidential, proprietary, or personal "
        "customer data to this application. Uploaded files are processed strictly in server memory "
        "within your own browser session—never saved to disk, logged, cached across sessions, "
        "or transmitted to external services."
    )

    st.info(
        "⬅️ **Upload Your Order Dataset:** Use the CSV file uploader in the left sidebar "
        "(any compatible `.csv` filename is accepted)."
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">💧</div>
                <div class="feature-title">Financial Reconciliation</div>
                <p class="feature-desc">
                    Trace every rupee from Gross Sales through Discounts, Refunded Returns,
                    Product COGS, Delivery, and Reverse Logistics to Contribution Profit.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🔬</div>
                <div class="feature-title">Segment & SLA Diagnostics</div>
                <p class="feature-desc">
                    Pinpoint margin erosion across Campaigns, Categories, Channels, Cities, and SKUs—with
                    discount-cliff curves, return-reason impact, and SLA correlations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🎯</div>
                <div class="feature-title">What-If & Goal Seeking</div>
                <p class="feature-desc">
                    Test pricing caps and operational cuts with demand-elasticity modeling,
                    and solve for feasible plans to hit target profit or net margin.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)
    with st.expander("📋 View Expected CSV Schema (21 Required Columns + 2 Optional)"):
        st.caption(
            "All required columns below must be present (case-sensitive). "
            "`Order_Hour` and `Delivery_Distance_km` are optional."
        )
        st.code(", ".join(REQUIRED_COLUMNS), language="text")


def _render_sidebar_filters(df: pd.DataFrame, dq: DataQualityReport) -> pd.DataFrame:
    """Render dynamic sidebar filters derived from the uploaded dataset."""
    st.sidebar.divider()
    st.sidebar.subheader("🔍 Segment Filters")

    if st.sidebar.button("Reset All Filters", width="stretch"):
        for k in list(st.session_state.keys()):
            if k.startswith("filter_"):
                del st.session_state[k]
        st.rerun()

    min_date = df["Order_Date"].min().date()
    max_date = df["Order_Date"].max().date()
    date_selection = st.sidebar.date_input(
        "Order Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="filter_dates",
    )
    if isinstance(date_selection, (list, tuple)):
        if len(date_selection) == 2:
            start_d, end_d = date_selection
        elif len(date_selection) == 1:
            start_d = end_d = date_selection[0]
        else:
            start_d, end_d = min_date, max_date
    else:
        start_d = end_d = date_selection

    categories = sorted(df["Category"].unique().tolist())
    sel_cats = st.sidebar.multiselect("Category", categories, default=categories, key="filter_cat")

    campaigns = sorted(df["Campaign"].unique().tolist())
    sel_camps = st.sidebar.multiselect("Campaign", campaigns, default=campaigns, key="filter_camp")

    channels = sorted(df["Sales_Channel"].unique().tolist())
    sel_chans = st.sidebar.multiselect("Sales Channel", channels, default=channels, key="filter_chan")

    cities = sorted(df["City"].unique().tolist())
    sel_cities = st.sidebar.multiselect("City", cities, default=cities, key="filter_city")

    products = sorted(df["Product"].unique().tolist())
    sel_prods = st.sidebar.multiselect("Product", products, default=products, key="filter_prod")

    ret_filter = st.sidebar.selectbox(
        "Return Status",
        ["All Orders", "Not Returned Only", "Returned Only"],
        key="filter_ret",
    )
    sla_filter = st.sidebar.selectbox(
        "Delivery SLA Status",
        ["All Orders", "On-Time Only", "Late Only"],
        key="filter_sla",
    )

    mask = (
        (df["Order_Date"].dt.date >= start_d)
        & (df["Order_Date"].dt.date <= end_d)
        & (df["Category"].isin(sel_cats))
        & (df["Campaign"].isin(sel_camps))
        & (df["Sales_Channel"].isin(sel_chans))
        & (df["City"].isin(sel_cities))
        & (df["Product"].isin(sel_prods))
    )
    if ret_filter == "Not Returned Only":
        mask = mask & (~df["Is_Returned"])
    elif ret_filter == "Returned Only":
        mask = mask & df["Is_Returned"]

    if sla_filter == "On-Time Only":
        mask = mask & (~df["Is_Late"])
    elif sla_filter == "Late Only":
        mask = mask & df["Is_Late"]

    filtered = df.loc[mask].copy()

    st.sidebar.divider()
    st.sidebar.caption(
        f"**Active Orders:** {len(filtered):,} / {dq.clean_rows:,} cleaned rows  \n"
        f"**Window:** {dq.date_min} → {dq.date_max}"
    )
    return filtered


def _build_waterfall_figure(metrics: dict[str, Any], title: str) -> go.Figure:
    """Create a financial reconciliation waterfall chart from Gross Sales to Contribution Profit."""
    labels = [
        "Gross Sales",
        "Discounts",
        "Invoiced Net Sales",
        "Refunded (Returns)",
        "Realized Revenue",
        "Product Cost (COGS)",
        "Delivery Cost",
        "Return Handling",
        "Contribution Profit",
    ]
    measures = [
        "absolute",
        "relative",
        "total",
        "relative",
        "total",
        "relative",
        "relative",
        "relative",
        "total",
    ]
    values = [
        metrics["gross_sales"],
        -metrics["discounts"],
        0.0,
        -metrics["refunded_sales"],
        0.0,
        -metrics["cogs"],
        -metrics["delivery_cost"],
        -metrics["return_handling_cost"],
        0.0,
    ]
    text_vals = [
        _format_inr(metrics["gross_sales"]),
        _format_inr(-metrics["discounts"]),
        _format_inr(metrics["net_sales"]),
        _format_inr(-metrics["refunded_sales"]),
        _format_inr(metrics["realized_revenue"]),
        _format_inr(-metrics["cogs"]),
        _format_inr(-metrics["delivery_cost"]),
        _format_inr(-metrics["return_handling_cost"]),
        _format_inr(metrics["contribution_profit"]),
    ]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=text_vals,
            textposition="outside",
            connector={"line": {"color": "#CBD5E1", "width": 1.2, "dash": "dot"}},
            increasing={"marker": {"color": "#10B981"}},
            decreasing={"marker": {"color": "#EF4444"}},
            totals={"marker": {"color": "#2563EB"}},
        )
    )
    fig.update_layout(
        title=title,
        yaxis_title="Amount (INR)",
        showlegend=False,
        margin=dict(t=55, b=40, l=16, r=16),
    )
    return _style_plotly(fig, height=430)


def _render_overview_tab(df: pd.DataFrame, dq: DataQualityReport) -> None:
    """Render Executive Overview, Financial Reconciliation, and Management Insights."""
    kpis = compute_kpis(df)

    # Top KPI Row 1: Financial Metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Gross Sales", _format_inr(kpis["gross_sales"]), f"{kpis['orders']:,} orders")
    c2.metric("Invoiced Net Sales", _format_inr(kpis["net_sales"]), f"Avg disc {kpis['avg_discount_pct']:.1f}%")
    c3.metric("Realized Revenue", _format_inr(kpis["realized_revenue"]), f"-{_format_inr(kpis['refunded_sales'])} refunded")
    c4.metric(
        "Contribution Profit",
        _format_inr(kpis["contribution_profit"]),
        f"{kpis['loss_orders']:,} loss orders ({kpis['loss_order_rate_pct']:.1f}%)",
        delta_color="inverse" if kpis["loss_order_rate_pct"] > 15 else "normal",
    )
    c5.metric(
        "Profit Margin (Net Sales)",
        f"{kpis['margin_on_net_pct']:.2f}%",
        f"{kpis['margin_on_realized_pct']:.2f}% on realized rev",
    )

    st.markdown("<div style='height: 0.45rem'></div>", unsafe_allow_html=True)

    # KPI Row 2: Operational Metrics
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Return Rate", f"{kpis['return_rate_pct']:.2f}%", f"{kpis['returned_orders']:,} returned")
    o2.metric("Late Delivery Rate", f"{kpis['late_rate_pct']:.2f}%", f"{kpis['late_orders']:,} late orders")
    rating_str = f"{kpis['avg_rating']:.2f} / 5.0" if pd.notna(kpis["avg_rating"]) else "N/A"
    o3.metric("Avg Customer Rating", rating_str, f"{kpis['rated_orders']:,} rated orders")
    o4.metric(
        "Return Profit Loss",
        _format_inr(kpis["returned_loss"]),
        f"Non-returned: {_format_inr(kpis['non_returned_profit'])}",
    )

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

    # Financial Reconciliation Waterfall + Table inside polished bordered cards
    col_wf, col_tbl = st.columns([1.35, 1.0])
    with col_wf:
        with st.container(border=True):
            fig_wf = _build_waterfall_figure(kpis, "Financial Reconciliation: Gross Sales to Contribution Profit")
            st.plotly_chart(fig_wf, width="stretch")

    with col_tbl:
        with st.container(border=True):
            st.subheader("Financial Reconciliation Ledger")
            recon_rows = [
                ("Gross Sales (Units × List Price)", kpis["gross_sales"]),
                ("Less: Discounts Given", -kpis["discounts"]),
                ("= Invoiced Net Sales", kpis["net_sales"]),
                ("Less: Refunded Sales (Returned Orders)", -kpis["refunded_sales"]),
                ("= Realized Net Revenue", kpis["realized_revenue"]),
                ("Less: Product Cost (Units × Unit Cost)", -kpis["cogs"]),
                ("Less: Outbound Delivery Cost", -kpis["delivery_cost"]),
                ("Less: Return Handling Cost", -kpis["return_handling_cost"]),
                ("= Reconciled Contribution Profit", kpis["reconciled_profit"]),
                ("Reported Contribution Profit (CSV sum)", kpis["contribution_profit"]),
            ]
            recon_df = pd.DataFrame(recon_rows, columns=["Line Item", "Amount (INR)"])
            recon_df["% of Net Sales"] = np.where(
                kpis["net_sales"] > 0,
                recon_df["Amount (INR)"] / kpis["net_sales"] * 100.0,
                0.0,
            )
            recon_df["Formatted"] = recon_df["Amount (INR)"].map(lambda v: _format_inr_exact(v, 2))
            st.dataframe(
                recon_df[["Line Item", "Formatted", "% of Net Sales"]].rename(columns={"Formatted": "Amount (INR)"}),
                hide_index=True,
                width="stretch",
                column_config={
                    "% of Net Sales": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )

    with st.expander("📘 Financial Definitions, Accounting Logic & Data-Quality Report"):
        st.markdown(
            f"""
            **Accounting Logic (No Double-Counting):**
            - **Gross Sales** = `Units × List_Price_INR`.
            - **Invoiced Net Sales** = `Net_Sales_INR` (sales after promotional discounts, before returns).
            - **Realized Revenue** = `Net_Sales_INR` for non-returned orders and `₹0` for returned orders (100% of invoiced net sales is refunded upon return).
            - **Product Cost (COGS)** = `Units × Unit_Cost_INR` (per-unit cost multiplied by order quantity). In this ledger, product cost on returned items is treated as unrecovered.
            - **Contribution Profit** = `Realized Revenue − Product Cost − Delivery Cost − Return Handling Cost`.
            - **Profit Margin Denominator:** Primary **Profit Margin (%)** uses **Invoiced Net Sales** (`Contribution Profit / Net_Sales_INR`) so pricing/discount and return losses stay comparable against top-line invoiced sales; **Realized Margin (%)** (`Contribution Profit / Realized Revenue`) is also shown alongside it.

            **In-Memory Data Quality Summary (for this uploaded file):**
            - Raw rows: **{dq.raw_rows:,}** → Valid cleaned rows: **{dq.clean_rows:,}**
            - Dropped invalid rows: **{dq.dropped_invalid_rows:,}** | Duplicate `Order_ID` removed: **{dq.duplicate_order_ids_removed:,}**
            - City names standardized: **{dq.city_names_standardized:,}** | Whitespace trimmed cells: **{dq.whitespace_trimmed_cells:,}**
            - Missing `Customer_Rating`: **{dq.missing_customer_ratings:,}** ({dq.missing_customer_ratings_pct:.1f}%)
            - Profit reconciliation mismatches (> ₹0.05): **{dq.reconciliation_mismatches:,}** (max diff ₹{dq.max_reconciliation_diff_inr:,.4f})
            """
        )
        for w in dq.warnings:
            st.caption(f"• {w}")

    st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)

    # Required Section: Management Insights
    st.subheader("Management Insights")
    st.caption("Computed dynamically from the active dataset and filters — no hard-coded findings.")
    insights = generate_management_insights(df)
    badge_label = {"critical": "Critical", "warning": "Watch", "info": "Insight"}
    for item in insights:
        sev = item["severity"] if item["severity"] in ("critical", "warning", "info") else "info"
        safe_title = html.escape(item["title"])
        safe_detail = html.escape(item["detail"])
        st.markdown(
            f"""
            <div class="insight-card insight-{sev}">
                <div class="insight-header">
                    <span class="insight-pill pill-{sev}">{badge_label[sev]}</span>
                    <span class="insight-title">{safe_title}</span>
                </div>
                <p class="insight-body">{safe_detail}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_diagnostics_tab(df: pd.DataFrame) -> None:
    """Render Segment Breakdowns, Discount Cliff, Returns, and Delivery SLA charts."""
    dim = st.selectbox(
        "Analyze Profitability By Dimension",
        ["Campaign", "Category", "Sales_Channel", "City", "Product"],
        key="diag_dim",
    )
    dim_df = build_dimension_summary(df, dim)

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            fig_cp = px.bar(
                dim_df,
                x="Contribution_Profit_INR",
                y=dim,
                orientation="h",
                color="Profit_Margin_Net_Pct",
                color_continuous_scale="RdYlGn",
                text=dim_df["Contribution_Profit_INR"].map(_format_inr),
                title=f"Contribution Profit & Net Margin (%) by {dim}",
                labels={"Contribution_Profit_INR": "Contribution Profit (INR)", "Profit_Margin_Net_Pct": "Margin %"},
            )
            fig_cp.update_layout(margin=dict(t=50, b=30, l=10, r=10))
            st.plotly_chart(_style_plotly(fig_cp, height=390), width="stretch")

    with col_b:
        with st.container(border=True):
            fig_ret = px.scatter(
                dim_df,
                x="Avg_Discount_Pct",
                y="Return_Rate_Pct",
                size="Net_Sales_INR",
                color="Profit_Margin_Net_Pct",
                color_continuous_scale="RdYlGn",
                hover_name=dim,
                text=dim,
                title=f"Discount Depth vs Return Rate by {dim} (Bubble = Net Sales)",
                labels={"Avg_Discount_Pct": "Avg Discount %", "Return_Rate_Pct": "Return Rate %"},
            )
            fig_ret.update_traces(textposition="top center")
            fig_ret.update_layout(margin=dict(t=50, b=30, l=10, r=10))
            st.plotly_chart(_style_plotly(fig_ret, height=390), width="stretch")

    st.dataframe(
        dim_df[
            [
                dim,
                "Orders",
                "Net_Sales_INR",
                "Realized_Revenue_INR",
                "Contribution_Profit_INR",
                "Profit_Margin_Net_Pct",
                "Avg_Discount_Pct",
                "Return_Rate_Pct",
                "Late_Delivery_Pct",
                "Avg_Rating",
            ]
        ].sort_values("Contribution_Profit_INR", ascending=False),
        hide_index=True,
        width="stretch",
        column_config={
            "Orders": st.column_config.NumberColumn(format="%d"),
            "Net_Sales_INR": st.column_config.NumberColumn("Net Sales (INR)", format="₹%,.0f"),
            "Realized_Revenue_INR": st.column_config.NumberColumn("Realized Rev (INR)", format="₹%,.0f"),
            "Contribution_Profit_INR": st.column_config.NumberColumn("Contribution Profit", format="₹%,.0f"),
            "Profit_Margin_Net_Pct": st.column_config.NumberColumn("Margin %", format="%.2f%%"),
            "Avg_Discount_Pct": st.column_config.NumberColumn("Avg Disc %", format="%.1f%%"),
            "Return_Rate_Pct": st.column_config.NumberColumn("Return Rate %", format="%.2f%%"),
            "Late_Delivery_Pct": st.column_config.NumberColumn("Late SLA %", format="%.1f%%"),
            "Avg_Rating": st.column_config.NumberColumn("Avg Rating", format="%.2f"),
        },
    )

    st.markdown("<div style='height: 0.65rem'></div>", unsafe_allow_html=True)

    # Discount Band Cliff & Return Reason Breakdown
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            disc_df = build_dimension_summary(df, "Discount_Band")
            band_order = ["0–10%", "10–20%", "20–30%", "30–40%", ">40%"]
            disc_df["Discount_Band"] = pd.Categorical(disc_df["Discount_Band"], categories=band_order, ordered=True)
            disc_df = disc_df.sort_values("Discount_Band")

            fig_disc = go.Figure()
            fig_disc.add_trace(
                go.Bar(
                    x=disc_df["Discount_Band"].astype(str),
                    y=disc_df["Contribution_Profit_INR"],
                    name="Contribution Profit (INR)",
                    marker_color=np.where(disc_df["Contribution_Profit_INR"] >= 0, "#2563EB", "#EF4444"),
                )
            )
            fig_disc.add_trace(
                go.Scatter(
                    x=disc_df["Discount_Band"].astype(str),
                    y=disc_df["Return_Rate_Pct"],
                    name="Return Rate (%)",
                    yaxis="y2",
                    mode="lines+markers",
                    line=dict(color="#EA580C", width=3),
                )
            )
            fig_disc.update_layout(
                title="Profitability & Return Rate by Discount Band",
                yaxis=dict(title="Contribution Profit (INR)", gridcolor="#F1F5F9"),
                yaxis2=dict(title="Return Rate (%)", overlaying="y", side="right", showgrid=False),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                margin=dict(t=60, b=30, l=10, r=10),
            )
            st.plotly_chart(_style_plotly(fig_disc, height=380), width="stretch")

    with c2:
        with st.container(border=True):
            ret_only = df[df["Is_Returned"]]
            if ret_only.empty:
                st.info("No returned orders in the current filter selection.")
            else:
                reason_df = build_dimension_summary(ret_only, "Return_Reason")
                fig_reason = px.bar(
                    reason_df,
                    x="Contribution_Profit_INR",
                    y="Return_Reason",
                    orientation="h",
                    text=reason_df["Orders"].map(lambda n: f"{int(n):,} returns"),
                    color="Contribution_Profit_INR",
                    color_continuous_scale="Reds_r",
                    title="Profit Loss by Return Reason",
                    labels={"Contribution_Profit_INR": "Profit Impact (INR)", "Return_Reason": "Return Reason"},
                )
                fig_reason.update_layout(showlegend=False, margin=dict(t=50, b=30, l=10, r=10))
                st.plotly_chart(_style_plotly(fig_reason, height=380), width="stretch")

    # Delivery SLA & Daily Trend
    d1, d2 = st.columns(2)
    with d1:
        with st.container(border=True):
            sla_df = df.assign(Delivery_Status=np.where(df["Is_Late"], "Late Delivery", "On-Time Delivery"))
            sla_sum = build_dimension_summary(sla_df, "Delivery_Status")
            fig_sla = go.Figure()
            fig_sla.add_trace(
                go.Bar(
                    x=sla_sum["Delivery_Status"],
                    y=sla_sum["Return_Rate_Pct"],
                    name="Return Rate (%)",
                    marker_color="#F97316",
                )
            )
            fig_sla.add_trace(
                go.Bar(
                    x=sla_sum["Delivery_Status"],
                    y=sla_sum["Profit_Margin_Net_Pct"],
                    name="Profit Margin (%)",
                    marker_color="#2563EB",
                )
            )
            fig_sla.update_layout(
                barmode="group",
                title="Delivery SLA Performance: Margin & Return Rate (Associational)",
                yaxis_title="Percentage (%)",
                margin=dict(t=50, b=30, l=10, r=10),
            )
            st.plotly_chart(_style_plotly(fig_sla, height=360), width="stretch")

    with d2:
        with st.container(border=True):
            daily = (
                df.groupby(df["Order_Date"].dt.date)
                .agg(
                    Net_Sales_INR=("Net_Sales_INR", "sum"),
                    Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
                )
                .reset_index()
                .rename(columns={"Order_Date": "Date"})
            )
            fig_daily = go.Figure()
            fig_daily.add_trace(
                go.Scatter(x=daily["Date"], y=daily["Net_Sales_INR"], name="Invoiced Net Sales", line=dict(color="#64748B", width=2))
            )
            fig_daily.add_trace(
                go.Scatter(
                    x=daily["Date"],
                    y=daily["Contribution_Profit_INR"],
                    name="Contribution Profit",
                    line=dict(color="#10B981", width=2.8),
                )
            )
            fig_daily.update_layout(
                title="Daily Invoiced Net Sales vs Contribution Profit",
                yaxis_title="Amount (INR)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                margin=dict(t=60, b=30, l=10, r=10),
            )
            st.plotly_chart(_style_plotly(fig_daily, height=360), width="stretch")


def _render_what_if_tab(df: pd.DataFrame) -> None:
    """Render What-If & Sensitivity Analysis with explicit assumptions."""
    st.info(
        "**Hypothetical Scenario Simulation (Non-Causal Estimates):** Adjust pricing and operational "
        "levers below to evaluate potential changes relative to the **actual historical baseline**. "
        "Estimated benefits account for joint interactions without double-counting, depend on your "
        "demand-elasticity assumption, and are **not guaranteed outcomes**."
    )

    max_data_disc = float(np.ceil(df["Discount_Pct"].max())) if not df.empty else 50.0
    slider_max_cap = max(5.0, max_data_disc)

    col_ctrl, col_out = st.columns([1.0, 1.45])
    with col_ctrl:
        with st.container(border=True):
            st.subheader("Decision Levers & Assumptions")
            if st.button("Reset Scenario to Baseline", width="stretch"):
                for k in list(st.session_state.keys()):
                    if k.startswith("sc_"):
                        del st.session_state[k]
                st.rerun()

            scope_dim = st.selectbox(
                "Intervention Scope",
                ["All Filtered Orders", "Campaign", "Category", "Sales_Channel", "City"],
                key="sc_scope_dim",
            )
            scope_vals: tuple[str, ...] = ()
            scope_col: str | None = None
            if scope_dim != "All Filtered Orders":
                scope_col = scope_dim
                opts = sorted(df[scope_col].unique().tolist())
                chosen = st.multiselect(
                    f"Target {scope_col}(s)",
                    opts,
                    default=opts[:1],
                    key=f"sc_scope_vals_{scope_col}",
                )
                scope_vals = tuple(chosen)

            enable_cap = st.checkbox("Enable Maximum Discount Cap (%)", value=False, key="sc_enable_cap")
            cap_val = (
                st.slider(
                    "Maximum Allowed Discount (%)",
                    min_value=0.0,
                    max_value=slider_max_cap,
                    value=min(30.0, slider_max_cap),
                    step=1.0,
                    key="sc_cap_val",
                )
                if enable_cap
                else None
            )

            disc_cut = st.slider(
                "Relative Discount Rate Reduction (%)",
                min_value=0.0,
                max_value=60.0,
                value=0.0,
                step=1.0,
                key="sc_disc_cut",
                help="Reduces existing order discount percentages proportionally (e.g., 20% cut turns a 30% discount into 24%).",
            )
            ret_cut = st.slider(
                "Return Rate Reduction (% relative)",
                min_value=0.0,
                max_value=70.0,
                value=0.0,
                step=1.0,
                key="sc_ret_cut",
                help="Relative reduction in return probability across returned orders in scope.",
            )
            deliv_cut = st.slider(
                "Outbound Delivery Cost Reduction (%)",
                min_value=0.0,
                max_value=40.0,
                value=0.0,
                step=1.0,
                key="sc_deliv_cut",
            )
            rh_cut = st.slider(
                "Return Handling Cost Reduction (%)",
                min_value=0.0,
                max_value=50.0,
                value=0.0,
                step=1.0,
                key="sc_rh_cut",
            )
            cogs_cut = st.slider(
                "Unit Product Cost (COGS) Reduction (%)",
                min_value=0.0,
                max_value=25.0,
                value=0.0,
                step=0.5,
                key="sc_cogs_cut",
            )
            elasticity = st.slider(
                "Demand Price Elasticity Assumption",
                min_value=-1.5,
                max_value=0.0,
                value=-0.30,
                step=0.05,
                key="sc_elasticity",
                help="Order volume % change per 1% increase in effective selling price. 0.0 assumes fixed volume; -0.30 models moderate customer drop-off when discounts are cut.",
            )

    base_metrics = evaluate_scenario(df, ScenarioParams(price_elasticity=elasticity))
    scen_params = ScenarioParams(
        max_discount_cap_pct=cap_val,
        discount_reduction_pct=disc_cut,
        return_rate_reduction_pct=ret_cut,
        delivery_cost_reduction_pct=deliv_cut,
        return_handling_cost_reduction_pct=rh_cut,
        cogs_reduction_pct=cogs_cut,
        price_elasticity=elasticity,
        scope_column=scope_col,
        scope_values=scope_vals,
    )
    scen_metrics = evaluate_scenario(df, scen_params)

    with col_out:
        st.subheader("Actual Baseline vs. Hypothetical Scenario")
        if scope_col and not scope_vals:
            st.warning(f"Select at least one {scope_col} to apply targeted scenario levers (currently showing baseline).")

        m1, m2, m3, m4 = st.columns(4)
        cp_delta = scen_metrics["contribution_profit"] - base_metrics["contribution_profit"]
        margin_delta = scen_metrics["margin_on_net_pct"] - base_metrics["margin_on_net_pct"]
        ret_delta = scen_metrics["return_rate_pct"] - base_metrics["return_rate_pct"]
        ord_delta = scen_metrics["orders"] - base_metrics["orders"]

        m1.metric(
            "Scenario Profit",
            _format_inr(scen_metrics["contribution_profit"]),
            f"{_format_inr_exact(cp_delta)} vs baseline",
        )
        m2.metric(
            "Scenario Margin (Net)",
            f"{scen_metrics['margin_on_net_pct']:.2f}%",
            f"{margin_delta:+.2f} pp",
        )
        m3.metric(
            "Expected Return Rate",
            f"{scen_metrics['return_rate_pct']:.2f}%",
            f"{ret_delta:+.2f} pp",
            delta_color="inverse",
        )
        m4.metric(
            "Expected Orders",
            f"{scen_metrics['orders']:,.0f}",
            f"{ord_delta:+,.0f} orders",
        )

        st.markdown("<div style='height: 0.4rem'></div>", unsafe_allow_html=True)

        comp_rows = [
            ("Expected Orders", base_metrics["orders"], scen_metrics["orders"], "{:,.0f}"),
            ("Gross Sales (INR)", base_metrics["gross_sales"], scen_metrics["gross_sales"], "₹{:,.0f}"),
            ("Invoiced Net Sales (INR)", base_metrics["net_sales"], scen_metrics["net_sales"], "₹{:,.0f}"),
            ("Refunded Sales (INR)", base_metrics["refunded_sales"], scen_metrics["refunded_sales"], "₹{:,.0f}"),
            ("Realized Revenue (INR)", base_metrics["realized_revenue"], scen_metrics["realized_revenue"], "₹{:,.0f}"),
            ("Product Cost / COGS (INR)", base_metrics["cogs"], scen_metrics["cogs"], "₹{:,.0f}"),
            ("Delivery Cost (INR)", base_metrics["delivery_cost"], scen_metrics["delivery_cost"], "₹{:,.0f}"),
            ("Return Handling Cost (INR)", base_metrics["return_handling_cost"], scen_metrics["return_handling_cost"], "₹{:,.0f}"),
            ("Contribution Profit (INR)", base_metrics["contribution_profit"], scen_metrics["contribution_profit"], "₹{:,.0f}"),
            ("Profit Margin on Net Sales (%)", base_metrics["margin_on_net_pct"], scen_metrics["margin_on_net_pct"], "{:.2f}%"),
            ("Profit Margin on Realized Rev (%)", base_metrics["margin_on_realized_pct"], scen_metrics["margin_on_realized_pct"], "{:.2f}%"),
            ("Return Rate (%)", base_metrics["return_rate_pct"], scen_metrics["return_rate_pct"], "{:.2f}%"),
        ]
        comp_df = pd.DataFrame(
            [
                {
                    "Metric": name,
                    "Actual Baseline": fmt.format(b),
                    "Hypothetical Scenario": fmt.format(s),
                    "Change": fmt.format(s - b) if "%" not in fmt else f"{s - b:+.2f} pp",
                }
                for name, b, s, fmt in comp_rows
            ]
        )
        st.dataframe(comp_df, hide_index=True, width="stretch")

        # Sensitivity curves
        st.subheader("Sensitivity Sweep (Holding Other Levers at Current Scenario Values)")
        s1, s2 = st.columns(2)
        with s1:
            with st.container(border=True):
                ret_grid = np.linspace(0.0, 60.0, 13)
                ret_profits = [
                    evaluate_scenario(
                        df,
                        ScenarioParams(
                            max_discount_cap_pct=cap_val,
                            discount_reduction_pct=disc_cut,
                            return_rate_reduction_pct=float(r),
                            delivery_cost_reduction_pct=deliv_cut,
                            return_handling_cost_reduction_pct=rh_cut,
                            cogs_reduction_pct=cogs_cut,
                            price_elasticity=elasticity,
                            scope_column=scope_col,
                            scope_values=scope_vals,
                        ),
                    )["contribution_profit"]
                    for r in ret_grid
                ]
                fig_s1 = px.line(
                    x=ret_grid,
                    y=ret_profits,
                    markers=True,
                    title="Profit Sensitivity to Return Rate Reduction",
                    labels={"x": "Return Rate Reduction (%)", "y": "Estimated Profit (INR)"},
                )
                fig_s1.update_traces(line=dict(color="#2563EB", width=2.8))
                fig_s1.add_hline(y=base_metrics["contribution_profit"], line_dash="dash", line_color="#64748B")
                fig_s1.update_layout(margin=dict(t=45, b=30, l=10, r=10))
                st.plotly_chart(_style_plotly(fig_s1, height=300), width="stretch")

        with s2:
            with st.container(border=True):
                cap_grid = np.linspace(10.0, slider_max_cap, 11)
                cap_profits = [
                    evaluate_scenario(
                        df,
                        ScenarioParams(
                            max_discount_cap_pct=float(c),
                            discount_reduction_pct=disc_cut,
                            return_rate_reduction_pct=ret_cut,
                            delivery_cost_reduction_pct=deliv_cut,
                            return_handling_cost_reduction_pct=rh_cut,
                            cogs_reduction_pct=cogs_cut,
                            price_elasticity=elasticity,
                            scope_column=scope_col,
                            scope_values=scope_vals,
                        ),
                    )["contribution_profit"]
                    for c in cap_grid
                ]
                fig_s2 = px.line(
                    x=cap_grid,
                    y=cap_profits,
                    markers=True,
                    title=f"Profit Sensitivity to Discount Cap (Elasticity = {elasticity:.2f})",
                    labels={"x": "Max Discount Cap (%)", "y": "Estimated Profit (INR)"},
                )
                fig_s2.update_traces(line=dict(color="#0D9488", width=2.8))
                fig_s2.add_hline(y=base_metrics["contribution_profit"], line_dash="dash", line_color="#64748B")
                fig_s2.update_layout(margin=dict(t=45, b=30, l=10, r=10))
                st.plotly_chart(_style_plotly(fig_s2, height=300), width="stretch")


def _render_goal_seek_and_actions_tab(df: pd.DataFrame) -> None:
    """Render Goal-Seeking Optimizer and Prioritized Action Plan."""
    base_kpis = compute_kpis(df)
    max_data_disc = float(np.ceil(df["Discount_Pct"].max())) if not df.empty else 50.0

    with st.container(border=True):
        st.subheader("🎯 Goal-Seeking Optimizer")
        st.caption(
            "Specify a target profit or net profit margin and configure realistic intervention bounds. "
            "The optimizer verifies whether your target is feasible inside those bounds and distinguishes "
            "mathematically unattainable targets from search-mode limitations."
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            target_type = st.selectbox(
                "Target Metric",
                ["Profit Margin on Net Sales (%)", "Contribution Profit (INR)"],
                key="gs_target_type",
            )
            metric_key = "margin_on_net_pct" if "Margin" in target_type else "contribution_profit"
        with c2:
            if metric_key == "margin_on_net_pct":
                default_tgt = round(base_kpis["margin_on_net_pct"] + 5.0, 1)
                target_val = st.number_input(
                    "Target Margin (%)",
                    min_value=-100.0,
                    max_value=95.0,
                    value=min(95.0, default_tgt),
                    step=0.5,
                    key="gs_target_margin",
                )
            else:
                default_tgt = float(round(base_kpis["contribution_profit"] * 1.35, -3))
                target_val = st.number_input(
                    "Target Contribution Profit (INR)",
                    min_value=-1e9,
                    max_value=1e11,
                    value=default_tgt,
                    step=100000.0,
                    key="gs_target_profit",
                )
        with c3:
            search_mode_label = st.selectbox(
                "Search Method",
                ["Balanced Multi-Lever", "Single-Lever Best"],
                key="gs_mode",
            )
            search_mode = "balanced" if "Balanced" in search_mode_label else "single_lever"
        with c4:
            gs_elasticity = st.slider(
                "Price Elasticity",
                min_value=-1.5,
                max_value=0.0,
                value=-0.30,
                step=0.05,
                key="gs_elasticity",
            )

        with st.expander("⚙️ Configure Intervention Limits & Scope"):
            sc_col_choice = st.selectbox(
                "Target Scope",
                ["All Filtered Orders", "Campaign", "Category", "Sales_Channel", "City"],
                key="gs_scope_dim",
            )
            gs_scope_col: str | None = None
            gs_scope_vals: tuple[str, ...] = ()
            if sc_col_choice != "All Filtered Orders":
                gs_scope_col = sc_col_choice
                opts = sorted(df[gs_scope_col].unique().tolist())
                gs_scope_vals = tuple(
                    st.multiselect(f"Target {gs_scope_col}(s)", opts, default=opts[:1], key=f"gs_vals_{gs_scope_col}")
                )

            b1, b2, b3 = st.columns(3)
            with b1:
                allow_cap = st.checkbox("Allow Discount Cap", value=True, key="gs_allow_cap")
                min_cap = st.slider(
                    "Strictest Discount Cap (%)",
                    min_value=0.0,
                    max_value=max(10.0, max_data_disc),
                    value=min(20.0, max(10.0, max_data_disc)),
                    step=1.0,
                    key="gs_min_cap",
                )
                allow_dcut = st.checkbox("Allow Discount Rate Reduction", value=True, key="gs_allow_dcut")
                max_dcut = st.slider("Max Discount Reduction (%)", 0.0, 70.0, 35.0, 1.0, key="gs_max_dcut")
            with b2:
                allow_ret = st.checkbox("Allow Return Rate Reduction", value=True, key="gs_allow_ret")
                max_ret = st.slider("Max Return Reduction (%)", 0.0, 80.0, 45.0, 1.0, key="gs_max_ret")
                allow_deliv = st.checkbox("Allow Delivery Cost Reduction", value=True, key="gs_allow_deliv")
                max_deliv = st.slider("Max Delivery Cost Reduction (%)", 0.0, 50.0, 25.0, 1.0, key="gs_max_deliv")
            with b3:
                allow_rh = st.checkbox("Allow Return Handling Cost Reduction", value=True, key="gs_allow_rh")
                max_rh = st.slider("Max Return Handling Cut (%)", 0.0, 60.0, 30.0, 1.0, key="gs_max_rh")
                allow_cogs = st.checkbox("Allow COGS Reduction", value=True, key="gs_allow_cogs")
                max_cogs = st.slider("Max COGS Reduction (%)", 0.0, 30.0, 10.0, 0.5, key="gs_max_cogs")

        if st.button("Run Goal Seek", type="primary", key="gs_run_btn"):
            if gs_scope_col and not gs_scope_vals:
                st.error(f"Please select at least one value for {gs_scope_col} in the Intervention Limits panel.")
            else:
                bounds = GoalSeekBounds(
                    allow_discount_cap=allow_cap,
                    min_discount_cap_pct=min_cap,
                    allow_discount_reduction=allow_dcut,
                    max_discount_reduction_pct=max_dcut,
                    allow_return_reduction=allow_ret,
                    max_return_reduction_pct=max_ret,
                    allow_delivery_reduction=allow_deliv,
                    max_delivery_reduction_pct=max_deliv,
                    allow_return_handling_reduction=allow_rh,
                    max_return_handling_reduction_pct=max_rh,
                    allow_cogs_reduction=allow_cogs,
                    max_cogs_reduction_pct=max_cogs,
                    price_elasticity=gs_elasticity,
                    scope_column=gs_scope_col,
                    scope_values=gs_scope_vals,
                )
                st.session_state["goal_seek_result"] = run_goal_seek(
                    df,
                    target_metric=metric_key,
                    target_value=float(target_val),
                    bounds=bounds,
                    search_mode=search_mode,
                )

        gs_res = st.session_state.get("goal_seek_result")
        if gs_res is not None:
            if gs_res.status == "ALREADY_MET":
                st.success(f"**Already Met:** {gs_res.message}")
            elif gs_res.status == "FOUND":
                st.success(f"**Feasible Solution Found:** {gs_res.message}")
            elif gs_res.status == "PROVEN_UNATTAINABLE":
                st.error(f"**Target Unattainable Within Limits:** {gs_res.message}")
            else:
                st.warning(f"**Solution Not Found by Current Search Method:** {gs_res.message}")

            if gs_res.recommended_params is not None and gs_res.recommended_metrics:
                p = gs_res.recommended_params
                m = gs_res.recommended_metrics
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Baseline Profit", _format_inr(base_kpis["contribution_profit"]), f"{base_kpis['margin_on_net_pct']:.2f}% margin")
                r2.metric(
                    "Plan / Ceiling Profit",
                    _format_inr(m["contribution_profit"]),
                    f"{m['margin_on_net_pct']:.2f}% margin",
                )
                r3.metric("Expected Return Rate", f"{m['return_rate_pct']:.2f}%", f"{m['return_rate_pct'] - base_kpis['return_rate_pct']:+.2f} pp", delta_color="inverse")
                r4.metric("Expected Orders", f"{m['orders']:,.0f}", f"{m['orders'] - base_kpis['orders']:+,.0f} orders")

                lever_rows = [
                    ("Maximum Discount Cap", f"{p.max_discount_cap_pct:.1f}%" if p.max_discount_cap_pct is not None else "No Cap"),
                    ("Discount Rate Reduction", f"{p.discount_reduction_pct:.1f}%"),
                    ("Return Rate Reduction", f"{p.return_rate_reduction_pct:.1f}%"),
                    ("Delivery Cost Reduction", f"{p.delivery_cost_reduction_pct:.1f}%"),
                    ("Return Handling Cost Reduction", f"{p.return_handling_cost_reduction_pct:.1f}%"),
                    ("Unit COGS Reduction", f"{p.cogs_reduction_pct:.1f}%"),
                    ("Price Elasticity Assumption", f"{p.price_elasticity:.2f}"),
                ]
                st.dataframe(
                    pd.DataFrame(lever_rows, columns=["Decision Lever / Assumption", "Recommended Value"]),
                    hide_index=True,
                    width="stretch",
                )

            if gs_res.single_lever_alternatives:
                with st.expander("Compare Single-Lever Feasibility"):
                    alt_df = pd.DataFrame(
                        [
                            {
                                "Single-Lever Strategy": a["strategy"],
                                "Meets Target Alone?": "Yes" if a["feasible"] else "No",
                                "Required / Max Action": a["action"],
                                "Resulting Profit (INR)": _format_inr_exact(a["metrics"]["contribution_profit"], 0),
                                "Resulting Margin %": f"{a['metrics']['margin_on_net_pct']:.2f}%",
                            }
                            for a in gs_res.single_lever_alternatives
                        ]
                    )
                    st.dataframe(alt_df, hide_index=True, width="stretch")

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

    # Prioritized Managerial Action Plan
    with st.container(border=True):
        st.subheader("📋 Prioritized Managerial Action Plan")
        st.caption(
            "Automatically evaluates and ranks standalone interventions on the currently filtered dataset "
            "(using the Goal-Seek Price Elasticity assumption above). Figures are scenario estimates, not guaranteed outcomes."
        )
        prio_df = rank_prioritized_interventions(df, price_elasticity=gs_elasticity)
        if not prio_df.empty:
            fig_prio = px.bar(
                prio_df.sort_values("Profit_Uplift_INR", ascending=True),
                x="Profit_Uplift_INR",
                y="Intervention",
                orientation="h",
                color="Lever_Area",
                text=prio_df.sort_values("Profit_Uplift_INR", ascending=True)["Profit_Uplift_INR"].map(_format_inr),
                title="Estimated Profit Uplift by Standalone Managerial Intervention",
                labels={"Profit_Uplift_INR": "Estimated Profit Uplift (INR)", "Lever_Area": "Area"},
            )
            fig_prio.update_layout(margin=dict(t=50, b=30, l=10, r=10))
            st.plotly_chart(_style_plotly(fig_prio, height=360), width="stretch")

            st.dataframe(
                prio_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Profit_Uplift_INR": st.column_config.NumberColumn("Est. Profit Uplift", format="₹%,.0f"),
                    "New_Margin_Net_Pct": st.column_config.NumberColumn("Est. Margin %", format="%.2f%%"),
                    "Margin_Change_pp": st.column_config.NumberColumn("Margin Delta (pp)", format="%+.2f"),
                    "Orders_Impact_Pct": st.column_config.NumberColumn("Est. Order Vol %", format="%+.2f%%"),
                },
            )


def main() -> None:
    _inject_styles()

    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">📊 Profitability Studio</div>
            <div class="sidebar-brand-sub">In-Memory Executive Analytics</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption(
        "Session-isolated analysis. Do not upload confidential or personal data."
    )
    uploaded_file = st.sidebar.file_uploader(
        "Upload Order CSV Dataset",
        type=["csv"],
        accept_multiple_files=False,
        help="Upload any compatible e-commerce order CSV file (any filename).",
    )
    _handle_upload(uploaded_file)

    if "upload_error" in st.session_state:
        st.error(f"**Dataset Validation Error:** {st.session_state['upload_error']}")
        st.info("Please check the CSV format and required columns, then upload a valid file.")
        with st.expander("View Required CSV Columns"):
            st.code(", ".join(REQUIRED_COLUMNS), language="text")
        return

    if "clean_df" not in st.session_state:
        _render_onboarding()
        return

    df: pd.DataFrame = st.session_state["clean_df"]
    dq: DataQualityReport = st.session_state["dq_report"]
    dataset_name: str = st.session_state.get("dataset_name", "Uploaded Dataset")

    st.sidebar.success(f"Loaded `{dataset_name}` ({dq.clean_rows:,} valid orders)")
    filtered_df = _render_sidebar_filters(df, dq)

    safe_name = html.escape(dataset_name)
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">Active Dataset: {safe_name} · Session Isolated</div>
            <h1 class="hero-title">E-Commerce Profitability Decision-Support Studio</h1>
            <p class="hero-subtitle">
                Analyzing <strong>{len(filtered_df):,}</strong> of <strong>{dq.clean_rows:,}</strong>
                validated orders ({html.escape(dq.date_min)} to {html.escape(dq.date_max)}) ·
                Processed strictly in server memory
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if filtered_df.empty:
        st.warning(
            "No orders match the current filter criteria. Adjust or reset the filters in the sidebar to view analytics and simulations."
        )
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Overview & Insights",
            "Profitability & Operational Diagnostics",
            "What-If & Sensitivity Analysis",
            "Goal Seeking & Action Plan",
        ]
    )
    with tab1:
        _render_overview_tab(filtered_df, dq)
    with tab2:
        _render_diagnostics_tab(filtered_df)
    with tab3:
        _render_what_if_tab(filtered_df)
    with tab4:
        _render_goal_seek_and_actions_tab(filtered_df)


if __name__ == "__main__":
    main()
