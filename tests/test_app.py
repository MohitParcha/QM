"""Automated verification suite for analytics, scenario modeling, goal seeking, and session isolation."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analytics import (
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

WORKSPACE = Path(__file__).resolve().parent.parent


def _make_synthetic_csv_bytes(
    city_name: str = "Jaipur",
    campaign_name: str = "SummerBlast",
    discount_pct: float = 20.0,
    returned: str = "No",
    missing_col: str | None = None,
) -> bytes:
    rows = [
        {
            "Order_ID": "S001",
            "Order_Date": "2026-01-05",
            "Order_Hour": 11,
            "City": city_name,
            "Category": "Gadgets",
            "Product": "Widget Pro",
            "Sales_Channel": "DirectApp",
            "Campaign": campaign_name,
            "Units": 2,
            "List_Price_INR": 1000.0,
            "Discount_Pct": discount_pct,
            "Gross_Sales_INR": 2000.0,
            "Net_Sales_INR": 2000.0 * (1.0 - discount_pct / 100.0),
            "Unit_Cost_INR": 400.0,
            "Delivery_Cost_INR": 100.0,
            "Return_Handling_Cost_INR": 120.0 if returned == "Yes" else 0.0,
            "Delivery_Distance_km": 5.0,
            "Promised_Delivery_Hours": 24,
            "Actual_Delivery_Hours": 30.0 if returned == "Yes" else 20.0,
            "Returned": returned,
            "Return_Reason": "Defective" if returned == "Yes" else "",
            "Customer_Rating": 2.0 if returned == "Yes" else 4.5,
            "Contribution_Profit_INR": (
                (0.0 if returned == "Yes" else 2000.0 * (1.0 - discount_pct / 100.0))
                - 800.0
                - 100.0
                - (120.0 if returned == "Yes" else 0.0)
            ),
        },
        {
            "Order_ID": "S002",
            "Order_Date": "2026-01-06",
            "Order_Hour": 15,
            "City": "bangalore",  # tests case-insensitive city standardization -> Bengaluru
            "Category": "Apparel",
            "Product": "Cap",
            "Sales_Channel": "Web",
            "Campaign": "Evergreen",
            "Units": 1,
            "List_Price_INR": 1000.0,
            "Discount_Pct": 50.0,
            "Gross_Sales_INR": 1000.0,
            "Net_Sales_INR": 500.0,
            "Unit_Cost_INR": 400.0,
            "Delivery_Cost_INR": 80.0,
            "Return_Handling_Cost_INR": 100.0,
            "Delivery_Distance_km": 4.0,
            "Promised_Delivery_Hours": 24,
            "Actual_Delivery_Hours": 28.0,
            "Returned": "Yes",
            "Return_Reason": "Size/Fit",
            "Customer_Rating": np.nan,
            "Contribution_Profit_INR": -580.0,
        },
        {
            "Order_ID": "S003",
            "Order_Date": "2026-01-07",
            "Order_Hour": 18,
            "City": city_name,
            "Category": "Gadgets",
            "Product": "Widget Lite",
            "Sales_Channel": "DirectApp",
            "Campaign": "Evergreen",
            "Units": 1,
            "List_Price_INR": 1500.0,
            "Discount_Pct": 10.0,
            "Gross_Sales_INR": 1500.0,
            "Net_Sales_INR": 1350.0,
            "Unit_Cost_INR": 500.0,
            "Delivery_Cost_INR": 70.0,
            "Return_Handling_Cost_INR": 0.0,
            "Delivery_Distance_km": 3.0,
            "Promised_Delivery_Hours": 36,
            "Actual_Delivery_Hours": 25.0,
            "Returned": "No",
            "Return_Reason": "",
            "Customer_Rating": 4.8,
            "Contribution_Profit_INR": 780.0,
        },
    ]
    df = pd.DataFrame(rows)
    if missing_col and missing_col in df.columns:
        df = df.drop(columns=[missing_col])
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


class TestAnalyticsAndScenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        orders_path = WORKSPACE / "orders.csv"
        raw_df = parse_uploaded_csv(orders_path.read_bytes())
        cls.orders_df, cls.orders_dq = clean_and_validate_orders(raw_df)

    def test_orders_csv_cleaning_and_reconciliation(self) -> None:
        self.assertEqual(self.orders_dq.raw_rows, 30000)
        self.assertEqual(self.orders_dq.clean_rows, 30000)
        self.assertEqual(self.orders_dq.city_names_standardized, 529)
        self.assertEqual(self.orders_dq.missing_customer_ratings, 5101)
        self.assertEqual(self.orders_dq.reconciliation_mismatches, 0)
        self.assertLess(self.orders_dq.max_reconciliation_diff_inr, 1e-6)

        kpis = compute_kpis(self.orders_df)
        self.assertAlmostEqual(kpis["gross_sales"], 87319935.0, places=2)
        self.assertAlmostEqual(kpis["net_sales"], 67513614.86, places=2)
        self.assertAlmostEqual(kpis["realized_revenue"], 60241010.20, places=2)
        self.assertAlmostEqual(kpis["contribution_profit"], 9478347.42, places=2)
        self.assertAlmostEqual(kpis["return_rate_pct"], 12.65, places=2)

    def test_invalid_files_and_missing_required_columns(self) -> None:
        with self.assertRaises(DataValidationError):
            parse_uploaded_csv(b"")
        with self.assertRaises(DataValidationError):
            parse_uploaded_csv(b"PK\x03\x04binary-excel-payload")
        with self.assertRaises(DataValidationError) as ctx:
            raw = parse_uploaded_csv(_make_synthetic_csv_bytes(missing_col="Net_Sales_INR"))
            clean_and_validate_orders(raw)
        self.assertIn("Net_Sales_INR", str(ctx.exception))

    def test_modified_compatible_csv_has_dynamic_insights(self) -> None:
        raw = parse_uploaded_csv(_make_synthetic_csv_bytes(city_name="Surat", campaign_name="MonsoonSale"))
        df, dq = clean_and_validate_orders(raw)
        self.assertIn("Surat", set(df["City"]))
        self.assertIn("Bengaluru", set(df["City"]))
        self.assertEqual(dq.city_names_standardized, 1)

        insights = generate_management_insights(df)
        joined = " ".join(i["title"] + " " + i["detail"] for i in insights)
        self.assertIn("MonsoonSale", joined)
        self.assertNotIn("MegaFest", joined)

    def test_empty_filtered_dataframe_handled_cleanly(self) -> None:
        empty_df = self.orders_df.iloc[0:0].copy()
        kpis = compute_kpis(empty_df)
        self.assertEqual(kpis["orders"], 0)
        self.assertEqual(kpis["contribution_profit"], 0.0)
        self.assertTrue(build_dimension_summary(empty_df, "Category").empty)
        self.assertEqual(generate_management_insights(empty_df)[0]["title"], "No Orders Selected")
        scen = evaluate_scenario(empty_df, ScenarioParams(return_rate_reduction_pct=20.0))
        self.assertEqual(scen["contribution_profit"], 0.0)
        gs = run_goal_seek(empty_df, "contribution_profit", 1000.0, GoalSeekBounds())
        self.assertEqual(gs.status, "PROVEN_UNATTAINABLE")

    def test_zero_change_scenario_reproduces_baseline_exactly(self) -> None:
        kpis = compute_kpis(self.orders_df)
        for elasticity in (0.0, -0.3, -1.0):
            base_scen = evaluate_scenario(self.orders_df, ScenarioParams(price_elasticity=elasticity))
            self.assertAlmostEqual(base_scen["orders"], kpis["orders"], places=6)
            self.assertAlmostEqual(base_scen["gross_sales"], kpis["gross_sales"], places=4)
            self.assertAlmostEqual(base_scen["net_sales"], kpis["net_sales"], places=4)
            self.assertAlmostEqual(base_scen["realized_revenue"], kpis["realized_revenue"], places=4)
            self.assertAlmostEqual(base_scen["contribution_profit"], kpis["contribution_profit"], places=4)
            self.assertAlmostEqual(base_scen["margin_on_net_pct"], kpis["margin_on_net_pct"], places=6)
            self.assertAlmostEqual(base_scen["return_rate_pct"], kpis["return_rate_pct"], places=6)

    def test_combined_interventions_avoid_double_counting(self) -> None:
        raw = parse_uploaded_csv(_make_synthetic_csv_bytes())
        df, _ = clean_and_validate_orders(raw)
        # Apply 50% return reduction + 25% return-handling cost reduction with 0 elasticity
        scen = evaluate_scenario(
            df,
            ScenarioParams(
                return_rate_reduction_pct=50.0,
                return_handling_cost_reduction_pct=25.0,
                price_elasticity=0.0,
            ),
        )
        # Only S002 is returned: Net_Sales=500, COGS=400, Deliv=80, RH=100.
        # At 50% return reduction, p_ret=0.5 -> Realized=250, RH=100*0.5*(1-0.25)=37.5
        # S002 expected profit = 250 - 400 - 80 - 37.5 = -267.5
        # S001 profit = 1600 - 800 - 100 = 700; S003 profit = 1350 - 500 - 70 = 780
        # Total = 1212.5
        self.assertAlmostEqual(scen["contribution_profit"], 1212.5, places=6)

    def test_goal_seek_statuses_found_unattainable_and_not_found(self) -> None:
        bounds = GoalSeekBounds(
            allow_discount_cap=True,
            min_discount_cap_pct=25.0,
            allow_discount_reduction=True,
            max_discount_reduction_pct=30.0,
            allow_return_reduction=True,
            max_return_reduction_pct=40.0,
            allow_delivery_reduction=True,
            max_delivery_reduction_pct=20.0,
            allow_return_handling_reduction=True,
            max_return_handling_reduction_pct=25.0,
            allow_cogs_reduction=True,
            max_cogs_reduction_pct=10.0,
            price_elasticity=-0.30,
        )

        # Already met
        res_met = run_goal_seek(self.orders_df, "margin_on_net_pct", 10.0, bounds)
        self.assertEqual(res_met.status, "ALREADY_MET")

        # Feasible multi-lever target (e.g., 20% margin)
        res_found = run_goal_seek(self.orders_df, "margin_on_net_pct", 20.0, bounds, search_mode="balanced")
        self.assertEqual(res_found.status, "FOUND")
        self.assertGreaterEqual(res_found.achieved_value, 20.0 - 1e-4)

        # Proven unattainable target (e.g., 85% margin inside realistic bounds)
        res_unatt = run_goal_seek(self.orders_df, "margin_on_net_pct", 85.0, bounds)
        self.assertEqual(res_unatt.status, "PROVEN_UNATTAINABLE")
        self.assertLess(res_unatt.max_achievable_in_bounds, 85.0)

        # Search mode didn't find solution even though combined ceiling can reach it:
        # Target 24% margin: unreachable by any single lever alone, reachable by combined levers
        res_single = run_goal_seek(self.orders_df, "margin_on_net_pct", 24.0, bounds, search_mode="single_lever")
        self.assertEqual(res_single.status, "NOT_FOUND_IN_SEARCH")
        self.assertGreaterEqual(res_single.max_achievable_in_bounds, 24.0)

    def test_prioritized_interventions_non_empty(self) -> None:
        prio = rank_prioritized_interventions(self.orders_df, price_elasticity=-0.30)
        self.assertFalse(prio.empty)
        self.assertEqual(list(prio["Priority"]), list(range(1, len(prio) + 1)))

    def test_upload_lifecycle_validation_and_session_isolation(self) -> None:
        from unittest.mock import patch
        import app as app_mod

        class DummyUpload:
            def __init__(self, name: str, payload: bytes) -> None:
                self.name = name
                self._payload = payload

            def getvalue(self) -> bytes:
                return self._payload

        # Simulate two independent user sessions with separate session_state dicts
        session_a: dict = {}
        session_b: dict = {}

        # Session A uploads a differently named compatible CSV
        payload_a = _make_synthetic_csv_bytes(city_name="Indore", campaign_name="Alpha")
        with patch.object(app_mod.st, "session_state", session_a):
            app_mod._handle_upload(DummyUpload("custom_sales_export.csv", payload_a))
            self.assertIn("clean_df", session_a)
            self.assertNotIn("upload_error", session_a)
            self.assertEqual(session_a["dataset_name"], "custom_sales_export.csv")
            session_a["filter_cat"] = ["Gadgets"]
            session_a["goal_seek_result"] = "stale_result"

        # Session B remains completely empty and isolated
        self.assertNotIn("clean_df", session_b)
        self.assertNotIn("dataset_sig", session_b)

        # Session B uploads a different dataset
        payload_b = _make_synthetic_csv_bytes(city_name="Kochi", campaign_name="Beta")
        with patch.object(app_mod.st, "session_state", session_b):
            app_mod._handle_upload(DummyUpload("other_region.csv", payload_b))
            self.assertIn("clean_df", session_b)
            self.assertIn("Kochi", set(session_b["clean_df"]["City"]))
            self.assertNotIn("Indore", set(session_b["clean_df"]["City"]))

        # Session A replaces upload with an invalid CSV missing a required column -> old state cleared, error shown
        bad_payload = _make_synthetic_csv_bytes(missing_col="Net_Sales_INR")
        with patch.object(app_mod.st, "session_state", session_a):
            app_mod._handle_upload(DummyUpload("broken.csv", bad_payload))
            self.assertNotIn("clean_df", session_a)
            self.assertNotIn("filter_cat", session_a)
            self.assertNotIn("goal_seek_result", session_a)
            self.assertIn("upload_error", session_a)
            self.assertIn("Net_Sales_INR", session_a["upload_error"])

            # Removing the upload clears all associated state
            app_mod._handle_upload(None)
            self.assertEqual(session_a, {})

    def test_waterfall_figure_builds_cleanly(self) -> None:
        import app as app_mod

        kpis = compute_kpis(self.orders_df)
        fig = app_mod._build_waterfall_figure(kpis, "Test Waterfall")
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(len(fig.data[0].x), 9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
