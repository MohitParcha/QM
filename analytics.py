"""Core data ingestion, validation, cleaning, financial reconciliation, and diagnostics.

All processing runs strictly in server memory without disk writes, external calls,
or shared caches. All analytical figures are derived dynamically from the uploaded
DataFrame.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "Order_Date",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

OPTIONAL_NUMERIC_COLUMNS: tuple[str, ...] = (
    "Order_Hour",
    "Delivery_Distance_km",
)

NUMERIC_REQUIRED_COLUMNS: tuple[str, ...] = (
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Contribution_Profit_INR",
)

CITY_SYNONYMS: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "madras": "Chennai",
    "chennai": "Chennai",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "ahmedabad": "Ahmedabad",
}

RETURNED_TRUE_VALUES: set[str] = {"yes", "y", "true", "1", "returned"}
RETURNED_FALSE_VALUES: set[str] = {"no", "n", "false", "0", "not returned"}


class DataValidationError(ValueError):
    """Raised when an uploaded file fails schema or content validation."""


@dataclass
class DataQualityReport:
    """Summary of data-quality checks and cleaning actions applied in memory."""

    raw_rows: int
    clean_rows: int
    dropped_invalid_rows: int = 0
    duplicate_order_ids_removed: int = 0
    city_names_standardized: int = 0
    city_mappings_applied: dict[str, str] = field(default_factory=dict)
    missing_customer_ratings: int = 0
    missing_customer_ratings_pct: float = 0.0
    missing_return_reason_on_returns: int = 0
    whitespace_trimmed_cells: int = 0
    reconciliation_mismatches: int = 0
    max_reconciliation_diff_inr: float = 0.0
    date_min: str = ""
    date_max: str = ""
    warnings: list[str] = field(default_factory=list)


def parse_uploaded_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Decode uploaded CSV bytes in memory using common text encodings."""
    if not raw_bytes:
        raise DataValidationError("The uploaded file is empty (0 bytes).")

    # Quick binary guard (e.g., Excel/ZIP or image renamed to .csv)
    if raw_bytes.startswith(b"PK\x03\x04") or b"\x00" in raw_bytes[:4096]:
        raise DataValidationError(
            "The uploaded file appears to be binary (not a plain-text CSV). "
            "Please export your dataset as a UTF-8 CSV file and upload it again."
        )

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            df = pd.read_csv(io.StringIO(text), low_memory=False)
            if df.empty or len(df.columns) == 0:
                raise DataValidationError("The uploaded CSV contains no data rows.")
            return df
        except DataValidationError:
            raise
        except Exception as exc:
            last_error = exc
            continue

    raise DataValidationError(
        f"Unable to parse the uploaded file as a valid CSV ({last_error})."
    )


def _normalize_city_series(series: pd.Series) -> tuple[pd.Series, int, dict[str, str]]:
    """Standardize city casing and known synonyms without modifying unknown cities."""
    cleaned = series.fillna("Unknown").astype(str).str.strip()
    cleaned = cleaned.replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})

    mappings_applied: dict[str, str] = {}
    out_values: list[str] = []
    changed_count = 0
    for val in cleaned:
        key = val.lower()
        target = CITY_SYNONYMS.get(key, val)
        if target != val:
            changed_count += 1
            mappings_applied[val] = target
        out_values.append(target)

    return pd.Series(out_values, index=series.index, dtype="object"), changed_count, mappings_applied


def _parse_returned_flag(series: pd.Series) -> pd.Series:
    """Map Returned values to boolean True/False, returning NaN for unrecognized entries."""
    norm = series.fillna("").astype(str).str.strip().str.lower()
    result = pd.Series(np.nan, index=series.index, dtype="object")
    result.loc[norm.isin(RETURNED_TRUE_VALUES)] = True
    result.loc[norm.isin(RETURNED_FALSE_VALUES)] = False
    return result


def clean_and_validate_orders(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate schema, clean data-quality issues, and derive canonical financial fields."""
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(
            "Uploaded CSV is missing required column(s): "
            + ", ".join(missing_cols)
            + ". Please upload a compatible order-level CSV."
        )

    raw_rows = len(df)
    if raw_rows == 0:
        raise DataValidationError("Uploaded CSV has headers but contains zero order rows.")

    # Trim whitespace in string/object columns
    ws_trimmed = 0
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            non_na = df[col].notna()
            as_str = df.loc[non_na, col].astype(str)
            stripped = as_str.str.strip()
            ws_trimmed += int((as_str != stripped).sum())
            df.loc[non_na, col] = stripped

    # Validate & coerce Order_Date
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")

    # Coerce required numeric columns
    for col in NUMERIC_REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Coerce optional numeric columns and Customer_Rating
    df["Customer_Rating"] = pd.to_numeric(df["Customer_Rating"], errors="coerce")
    for col in OPTIONAL_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse Returned flag
    is_returned_parsed = _parse_returned_flag(df["Returned"])
    df["_is_returned_parsed"] = is_returned_parsed

    # Identify invalid rows missing critical fields or with impossible core values
    invalid_mask = (
        df["Order_ID"].isna()
        | (df["Order_ID"].astype(str).str.strip() == "")
        | df["Order_Date"].isna()
        | df["_is_returned_parsed"].isna()
        | (df["Units"] <= 0)
        | (df["List_Price_INR"] < 0)
        | (df["Discount_Pct"] < 0)
        | (df["Discount_Pct"] > 100)
        | (df["Unit_Cost_INR"] < 0)
        | (df["Delivery_Cost_INR"] < 0)
        | (df["Return_Handling_Cost_INR"] < 0)
        | (df["Promised_Delivery_Hours"] <= 0)
        | (df["Actual_Delivery_Hours"] < 0)
    )
    for col in NUMERIC_REQUIRED_COLUMNS:
        invalid_mask = invalid_mask | df[col].isna()

    dropped_invalid = int(invalid_mask.sum())
    df = df.loc[~invalid_mask].copy()

    if df.empty:
        raise DataValidationError(
            "All rows failed numeric, date, or Returned-status validation. "
            "Please verify the uploaded CSV matches the expected order schema."
        )

    # Deduplicate Order_ID if exact/duplicate IDs exist
    dup_count = int(df["Order_ID"].duplicated(keep="first").sum())
    if dup_count > 0:
        df = df.drop_duplicates(subset=["Order_ID"], keep="first").copy()

    # Standardize categorical columns
    for cat_col in ("Category", "Product", "Sales_Channel", "Campaign"):
        df[cat_col] = (
            df[cat_col]
            .fillna("Unspecified")
            .astype(str)
            .str.strip()
            .replace({"": "Unspecified", "nan": "Unspecified", "None": "Unspecified"})
        )

    city_clean, city_changed, city_map = _normalize_city_series(df["City"])
    df["City_Raw"] = df["City"]
    df["City"] = city_clean

    df["Is_Returned"] = df["_is_returned_parsed"].astype(bool)
    df["Returned"] = np.where(df["Is_Returned"], "Yes", "No")
    df = df.drop(columns=["_is_returned_parsed"])

    # Clamp Customer_Rating outside [1, 5] to NaN if any anomalous ratings exist
    invalid_ratings = df["Customer_Rating"].notna() & (
        (df["Customer_Rating"] < 0) | (df["Customer_Rating"] > 5)
    )
    if invalid_ratings.any():
        df.loc[invalid_ratings, "Customer_Rating"] = np.nan

    missing_ratings = int(df["Customer_Rating"].isna().sum())
    missing_ratings_pct = (missing_ratings / len(df)) * 100.0 if len(df) else 0.0

    # Clean Return_Reason structurally
    reason_raw = df["Return_Reason"].fillna("").astype(str).str.strip()
    missing_reason_on_return = int((df["Is_Returned"] & (reason_raw == "")).sum())
    df["Return_Reason"] = np.where(
        ~df["Is_Returned"],
        "Not Returned",
        np.where(reason_raw == "", "Unspecified", reason_raw),
    )

    # Canonical financial & operational columns
    df["Total_COGS_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Realized_Revenue_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Refunded_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["Reconciled_Profit_INR"] = (
        df["Realized_Revenue_INR"]
        - df["Total_COGS_INR"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )

    recon_diff = (df["Contribution_Profit_INR"] - df["Reconciled_Profit_INR"]).abs()
    max_recon_diff = float(recon_diff.max()) if len(df) else 0.0
    recon_mismatches = int((recon_diff > 0.05).sum())

    df["Is_Late"] = df["Actual_Delivery_Hours"] > df["Promised_Delivery_Hours"]
    df["Delivery_Delay_Hours"] = np.maximum(
        0.0, df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    )
    df["Is_Loss_Order"] = df["Contribution_Profit_INR"] < 0
    df["Discount_Band"] = pd.cut(
        df["Discount_Pct"],
        bins=[-0.001, 10.0, 20.0, 30.0, 40.0, 100.0],
        labels=["0–10%", "10–20%", "20–30%", "30–40%", ">40%"],
    )

    warnings: list[str] = []
    if dropped_invalid > 0:
        warnings.append(
            f"Excluded {dropped_invalid:,} row(s) with missing or invalid core values."
        )
    if dup_count > 0:
        warnings.append(
            f"Removed {dup_count:,} duplicate Order_ID row(s) (kept first occurrence)."
        )
    if city_changed > 0:
        pairs = ", ".join(f"'{k}' → '{v}'" for k, v in sorted(city_map.items()))
        warnings.append(
            f"Standardized {city_changed:,} city name(s) ({pairs})."
        )
    if missing_ratings > 0:
        warnings.append(
            f"{missing_ratings:,} order(s) ({missing_ratings_pct:.1f}%) are missing Customer_Rating; "
            "rating averages are computed over rated orders only without excluding orders from financials."
        )
    if recon_mismatches > 0:
        warnings.append(
            f"Detected {recon_mismatches:,} row(s) where reported Contribution_Profit_INR differs "
            f"from Realized Revenue − COGS − Delivery − Return Handling by > ₹0.05 "
            f"(max diff ₹{max_recon_diff:,.2f})."
        )

    report = DataQualityReport(
        raw_rows=raw_rows,
        clean_rows=len(df),
        dropped_invalid_rows=dropped_invalid,
        duplicate_order_ids_removed=dup_count,
        city_names_standardized=city_changed,
        city_mappings_applied=city_map,
        missing_customer_ratings=missing_ratings,
        missing_customer_ratings_pct=missing_ratings_pct,
        missing_return_reason_on_returns=missing_reason_on_return,
        whitespace_trimmed_cells=ws_trimmed,
        reconciliation_mismatches=recon_mismatches,
        max_reconciliation_diff_inr=max_recon_diff,
        date_min=df["Order_Date"].min().strftime("%Y-%m-%d"),
        date_max=df["Order_Date"].max().strftime("%Y-%m-%d"),
        warnings=warnings,
    )
    return df, report


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core financial, return, delivery, and satisfaction KPIs."""
    n = len(df)
    if n == 0:
        return {
            "orders": 0,
            "units": 0,
            "gross_sales": 0.0,
            "discounts": 0.0,
            "net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_revenue": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "reconciled_profit": 0.0,
            "margin_on_net_pct": 0.0,
            "margin_on_realized_pct": 0.0,
            "margin_on_gross_pct": 0.0,
            "avg_discount_pct": 0.0,
            "return_rate_pct": 0.0,
            "returned_orders": 0,
            "late_rate_pct": 0.0,
            "late_orders": 0,
            "avg_delivery_hours": 0.0,
            "avg_promised_hours": 0.0,
            "avg_rating": np.nan,
            "rated_orders": 0,
            "loss_orders": 0,
            "loss_order_rate_pct": 0.0,
            "non_returned_profit": 0.0,
            "returned_loss": 0.0,
        }

    gross = float(df["Gross_Sales_INR"].sum())
    net = float(df["Net_Sales_INR"].sum())
    discounts = float(df["Discount_Amount_INR"].sum())
    refunded = float(df["Refunded_Sales_INR"].sum())
    realized = float(df["Realized_Revenue_INR"].sum())
    cogs = float(df["Total_COGS_INR"].sum())
    delivery = float(df["Delivery_Cost_INR"].sum())
    ret_handling = float(df["Return_Handling_Cost_INR"].sum())
    cp = float(df["Contribution_Profit_INR"].sum())
    reconciled_cp = float(df["Reconciled_Profit_INR"].sum())

    returned_mask = df["Is_Returned"]
    returned_orders = int(returned_mask.sum())
    late_orders = int(df["Is_Late"].sum())
    rated_series = df["Customer_Rating"].dropna()

    return {
        "orders": n,
        "units": int(df["Units"].sum()),
        "gross_sales": gross,
        "discounts": discounts,
        "net_sales": net,
        "refunded_sales": refunded,
        "realized_revenue": realized,
        "cogs": cogs,
        "delivery_cost": delivery,
        "return_handling_cost": ret_handling,
        "contribution_profit": cp,
        "reconciled_profit": reconciled_cp,
        "margin_on_net_pct": (cp / net * 100.0) if net > 0 else 0.0,
        "margin_on_realized_pct": (cp / realized * 100.0) if realized > 0 else 0.0,
        "margin_on_gross_pct": (cp / gross * 100.0) if gross > 0 else 0.0,
        "avg_discount_pct": float(df["Discount_Pct"].mean()),
        "return_rate_pct": (returned_orders / n * 100.0),
        "returned_orders": returned_orders,
        "late_rate_pct": (late_orders / n * 100.0),
        "late_orders": late_orders,
        "avg_delivery_hours": float(df["Actual_Delivery_Hours"].mean()),
        "avg_promised_hours": float(df["Promised_Delivery_Hours"].mean()),
        "avg_rating": float(rated_series.mean()) if len(rated_series) > 0 else np.nan,
        "rated_orders": int(len(rated_series)),
        "loss_orders": int(df["Is_Loss_Order"].sum()),
        "loss_order_rate_pct": float(df["Is_Loss_Order"].mean() * 100.0),
        "non_returned_profit": float(df.loc[~returned_mask, "Contribution_Profit_INR"].sum()),
        "returned_loss": float(df.loc[returned_mask, "Contribution_Profit_INR"].sum()),
    }


def build_dimension_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate sales, costs, profit, margins, returns, delivery, and ratings by dimension."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, observed=False, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Discounts_INR=("Discount_Amount_INR", "sum"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Refunded_Sales_INR=("Refunded_Sales_INR", "sum"),
            Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
            Total_COGS_INR=("Total_COGS_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Delivery_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
            Loss_Order_Pct=("Is_Loss_Order", lambda s: float(s.mean() * 100.0)),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )

    grouped["Profit_Margin_Net_Pct"] = np.where(
        grouped["Net_Sales_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Net_Sales_INR"] * 100.0,
        0.0,
    )
    grouped["Profit_Margin_Realized_Pct"] = np.where(
        grouped["Realized_Revenue_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Realized_Revenue_INR"] * 100.0,
        0.0,
    )
    grouped["Profit_Per_Order_INR"] = np.where(
        grouped["Orders"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Orders"],
        0.0,
    )
    return grouped.sort_values("Contribution_Profit_INR", ascending=True).reset_index(drop=True)


def generate_management_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Compute dynamic, data-driven managerial insights from the active dataset."""
    if df.empty:
        return [
            {
                "title": "No Orders Selected",
                "severity": "info",
                "detail": "No orders match the current filter selection. Widen your filters to view insights.",
            }
        ]

    kpis = compute_kpis(df)
    insights: list[dict[str, str]] = []

    # 1. Core Profit vs Return Drag
    non_ret_profit = kpis["non_returned_profit"]
    ret_loss = kpis["returned_loss"]
    drag_pct = (
        abs(ret_loss) / non_ret_profit * 100.0
        if non_ret_profit > 0 and ret_loss < 0
        else 0.0
    )
    insights.append(
        {
            "title": "Return Losses Are the Largest Structural Drag on Profitability",
            "severity": "critical" if kpis["return_rate_pct"] >= 10 else "warning",
            "detail": (
                f"Across {kpis['orders']:,} orders generating ₹{kpis['net_sales']:,.0f} in invoiced net sales, "
                f"non-returned orders produced ₹{non_ret_profit:,.0f} in contribution profit, "
                f"while {kpis['returned_orders']:,} returned orders ({kpis['return_rate_pct']:.2f}% return rate) "
                f"created ₹{ret_loss:,.0f} in direct losses and ₹{kpis['refunded_sales']:,.0f} in refunded sales"
                + (f" — wiping out {drag_pct:.1f}% of non-returned profit." if drag_pct > 0 else ".")
            ),
        }
    )

    # 2. Campaign & Discount Margin Compression
    camp_df = build_dimension_summary(df, "Campaign")
    if not camp_df.empty:
        worst_camp = camp_df.iloc[0]
        best_camp = camp_df.iloc[-1]
        insights.append(
            {
                "title": f"Campaign Profitability Spread: '{worst_camp['Campaign']}' vs '{best_camp['Campaign']}'",
                "severity": "critical" if worst_camp["Contribution_Profit_INR"] < 0 else "warning",
                "detail": (
                    f"'{worst_camp['Campaign']}' ({int(worst_camp['Orders']):,} orders, ₹{worst_camp['Net_Sales_INR']:,.0f} net sales) "
                    f"generated ₹{worst_camp['Contribution_Profit_INR']:,.0f} ({worst_camp['Profit_Margin_Net_Pct']:.2f}% margin) "
                    f"at an average discount of {worst_camp['Avg_Discount_Pct']:.1f}%, {worst_camp['Return_Rate_Pct']:.1f}% returns, "
                    f"and {worst_camp['Late_Delivery_Pct']:.1f}% late deliveries. By contrast, '{best_camp['Campaign']}' "
                    f"delivered ₹{best_camp['Contribution_Profit_INR']:,.0f} ({best_camp['Profit_Margin_Net_Pct']:.2f}% margin) "
                    f"at {best_camp['Avg_Discount_Pct']:.1f}% avg discount."
                ),
            }
        )

    # 3. Discount Cliff & Loss-Making Non-Returned Orders
    high_disc = df[df["Discount_Pct"] > 30.0]
    extreme_disc = df[df["Discount_Pct"] > 40.0]
    non_ret_loss = df[(~df["Is_Returned"]) & (df["Contribution_Profit_INR"] < 0)]
    if len(high_disc) > 0:
        high_net = float(high_disc["Net_Sales_INR"].sum())
        high_cp = float(high_disc["Contribution_Profit_INR"].sum())
        high_margin = (high_cp / high_net * 100.0) if high_net > 0 else 0.0
        ext_cp = float(extreme_disc["Contribution_Profit_INR"].sum()) if len(extreme_disc) > 0 else 0.0
        ext_ret = float(extreme_disc["Is_Returned"].mean() * 100.0) if len(extreme_disc) > 0 else 0.0
        insights.append(
            {
                "title": "Deep Discounting (>30%) Compresses Unit Economics and Coincides with High Returns",
                "severity": "warning",
                "detail": (
                    f"Orders discounted above 30% ({len(high_disc):,} orders, ₹{high_net:,.0f} net sales) yielded only "
                    f"₹{high_cp:,.0f} ({high_margin:.2f}% margin). Within that tier, orders above 40% discount "
                    f"({len(extreme_disc):,} orders) produced ₹{ext_cp:,.0f} with a {ext_ret:.1f}% return rate. "
                    f"Even among non-returned orders, {len(non_ret_loss):,} orders lost ₹{non_ret_loss['Contribution_Profit_INR'].sum():,.0f} "
                    f"because net selling price fell below COGS plus delivery cost."
                ),
            }
        )

    # 4. Category & Product Extremes
    cat_df = build_dimension_summary(df, "Category")
    prod_df = build_dimension_summary(df, "Product")
    if not cat_df.empty and not prod_df.empty:
        worst_cat = cat_df.iloc[0]
        highest_ret_cat = cat_df.sort_values("Return_Rate_Pct", ascending=False).iloc[0]
        worst_margin_prod = prod_df.sort_values("Profit_Margin_Net_Pct", ascending=True).iloc[0]
        best_prod = prod_df.iloc[-1]
        insights.append(
            {
                "title": f"Category & SKU Risk: '{highest_ret_cat['Category']}' Returns and Thin-Margin SKUs",
                "severity": "warning",
                "detail": (
                    f"'{highest_ret_cat['Category']}' exhibits the highest return rate at {highest_ret_cat['Return_Rate_Pct']:.1f}% "
                    f"({worst_cat['Category']} contributes the lowest category profit at ₹{worst_cat['Contribution_Profit_INR']:,.0f}, "
                    f"{worst_cat['Profit_Margin_Net_Pct']:.2f}% margin). At the SKU level, '{worst_margin_prod['Product']}' "
                    f"earns the lowest net margin ({worst_margin_prod['Profit_Margin_Net_Pct']:.2f}% on ₹{worst_margin_prod['Net_Sales_INR']:,.0f} net sales), "
                    f"whereas '{best_prod['Product']}' leads total profit at ₹{best_prod['Contribution_Profit_INR']:,.0f} "
                    f"({best_prod['Profit_Margin_Net_Pct']:.2f}% margin)."
                ),
            }
        )

    # 5. Return Reason & Channel Concentration
    ret_only = df[df["Is_Returned"]]
    chan_df = build_dimension_summary(df, "Sales_Channel")
    if not ret_only.empty and not chan_df.empty:
        reason_df = build_dimension_summary(ret_only, "Return_Reason")
        top_reason_loss = reason_df.iloc[0]  # most negative profit
        top_reason_vol = reason_df.sort_values("Orders", ascending=False).iloc[0]
        worst_chan = chan_df.iloc[0]
        insights.append(
            {
                "title": f"Return Drivers & Channel Gap: '{top_reason_vol['Return_Reason']}' & '{worst_chan['Sales_Channel']}'",
                "severity": "info",
                "detail": (
                    f"The most frequent return reason is '{top_reason_vol['Return_Reason']}' ({int(top_reason_vol['Orders']):,} returns, "
                    f"₹{top_reason_vol['Contribution_Profit_INR']:,.0f} profit impact), while the largest single profit loss comes from "
                    f"'{top_reason_loss['Return_Reason']}' (₹{top_reason_loss['Contribution_Profit_INR']:,.0f}). "
                    f"Across channels, '{worst_chan['Sales_Channel']}' records the lowest margin ({worst_chan['Profit_Margin_Net_Pct']:.2f}%) "
                    f"and {worst_chan['Return_Rate_Pct']:.1f}% return rate."
                ),
            }
        )

    # 6. Delivery SLA & Customer Satisfaction Association (explicitly non-causal)
    late_df = df[df["Is_Late"]]
    ontime_df = df[~df["Is_Late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = float(late_df["Is_Returned"].mean() * 100.0)
        ontime_ret = float(ontime_df["Is_Returned"].mean() * 100.0)
        late_rat = late_df["Customer_Rating"].mean()
        ontime_rat = ontime_df["Customer_Rating"].mean()
        rating_note = (
            f"average customer rating is {late_rat:.2f} vs {ontime_rat:.2f} for on-time orders"
            if pd.notna(late_rat) and pd.notna(ontime_rat)
            else "customer rating coverage is insufficient for comparison"
        )
        insights.append(
            {
                "title": f"Delivery SLA Misses Affect {kpis['late_rate_pct']:.1f}% of Orders",
                "severity": "warning" if kpis["late_rate_pct"] >= 25 else "info",
                "detail": (
                    f"{kpis['late_orders']:,} orders missed promised delivery hours. In the observed data, "
                    f"late deliveries are associated with a {late_ret:.1f}% return rate (vs {ontime_ret:.1f}% on-time) "
                    f"and {rating_note}. Note: these historical associations indicate where operational bottlenecks "
                    f"overlap with poor outcomes, rather than proving isolated causal effects."
                ),
            }
        )

    return insights
