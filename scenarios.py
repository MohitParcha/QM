"""What-if scenario modeling, sensitivity analysis, goal-seeking, and prioritization.

All scenario evaluations avoid double-counting by computing expected order-level
unit economics jointly across interacting levers, with explicit demand-elasticity
assumptions and exact baseline reproduction when all levers are at zero change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScenarioParams:
    """Decision variables and modeling assumptions for what-if simulation."""

    max_discount_cap_pct: float | None = None
    discount_reduction_pct: float = 0.0
    return_rate_reduction_pct: float = 0.0
    delivery_cost_reduction_pct: float = 0.0
    return_handling_cost_reduction_pct: float = 0.0
    cogs_reduction_pct: float = 0.0
    price_elasticity: float = 0.0
    scope_column: str | None = None
    scope_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class GoalSeekBounds:
    """User-configurable intervention limits for goal-seeking."""

    allow_discount_cap: bool = True
    min_discount_cap_pct: float = 20.0
    allow_discount_reduction: bool = True
    max_discount_reduction_pct: float = 40.0
    allow_return_reduction: bool = True
    max_return_reduction_pct: float = 50.0
    allow_delivery_reduction: bool = True
    max_delivery_reduction_pct: float = 25.0
    allow_return_handling_reduction: bool = True
    max_return_handling_reduction_pct: float = 30.0
    allow_cogs_reduction: bool = True
    max_cogs_reduction_pct: float = 15.0
    price_elasticity: float = -0.30
    scope_column: str | None = None
    scope_values: tuple[str, ...] = ()


@dataclass
class GoalSeekResult:
    """Result of goal-seeking optimization with explicit attainability status."""

    status: str  # "ALREADY_MET", "FOUND", "PROVEN_UNATTAINABLE", "NOT_FOUND_IN_SEARCH"
    target_metric: str
    target_value: float
    baseline_value: float
    achieved_value: float
    max_achievable_in_bounds: float
    recommended_params: ScenarioParams | None = None
    recommended_metrics: dict[str, Any] = field(default_factory=dict)
    single_lever_alternatives: list[dict[str, Any]] = field(default_factory=list)
    message: str = ""


@dataclass
class _PreparedArrays:
    """Compact contiguous NumPy arrays for fast vectorized scenario evaluation."""

    n: int
    units: np.ndarray
    discount_pct: np.ndarray
    gross_sales: np.ndarray
    net_sales: np.ndarray
    cogs: np.ndarray
    delivery_cost: np.ndarray
    return_handling_cost: np.ndarray
    is_returned: np.ndarray
    contribution_profit: np.ndarray
    residual: np.ndarray
    max_discount_in_data: float


def _prepare_arrays(df: pd.DataFrame) -> _PreparedArrays:
    """Extract contiguous NumPy arrays from a cleaned DataFrame."""
    if df.empty:
        empty = np.array([], dtype=np.float64)
        return _PreparedArrays(
            n=0,
            units=empty,
            discount_pct=empty,
            gross_sales=empty,
            net_sales=empty,
            cogs=empty,
            delivery_cost=empty,
            return_handling_cost=empty,
            is_returned=np.array([], dtype=bool),
            contribution_profit=empty,
            residual=empty,
            max_discount_in_data=0.0,
        )

    net = df["Net_Sales_INR"].to_numpy(dtype=np.float64)
    cogs = df["Total_COGS_INR"].to_numpy(dtype=np.float64)
    deliv = df["Delivery_Cost_INR"].to_numpy(dtype=np.float64)
    ret_h = df["Return_Handling_Cost_INR"].to_numpy(dtype=np.float64)
    is_ret = df["Is_Returned"].to_numpy(dtype=bool)
    cp = df["Contribution_Profit_INR"].to_numpy(dtype=np.float64)

    realized = np.where(is_ret, 0.0, net)
    reconciled = realized - cogs - deliv - ret_h
    residual = cp - reconciled

    disc = df["Discount_Pct"].to_numpy(dtype=np.float64)
    return _PreparedArrays(
        n=len(df),
        units=df["Units"].to_numpy(dtype=np.float64),
        discount_pct=disc,
        gross_sales=df["Gross_Sales_INR"].to_numpy(dtype=np.float64),
        net_sales=net,
        cogs=cogs,
        delivery_cost=deliv,
        return_handling_cost=ret_h,
        is_returned=is_ret,
        contribution_profit=cp,
        residual=residual,
        max_discount_in_data=float(disc.max()) if len(disc) else 0.0,
    )


def _build_scope_mask(df: pd.DataFrame, scope_column: str | None, scope_values: tuple[str, ...]) -> np.ndarray:
    """Return boolean mask identifying orders targeted by scenario levers."""
    if df.empty:
        return np.array([], dtype=bool)
    if not scope_column or not scope_values or scope_column not in df.columns:
        return np.ones(len(df), dtype=bool)
    return df[scope_column].isin(scope_values).to_numpy(dtype=bool)


def _evaluate_on_arrays(
    arr: _PreparedArrays,
    scope_mask: np.ndarray,
    params: ScenarioParams,
) -> dict[str, Any]:
    """Vectorized scenario evaluation on prepared arrays."""
    if arr.n == 0:
        return {
            "orders": 0.0,
            "units": 0.0,
            "gross_sales": 0.0,
            "discounts": 0.0,
            "net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_revenue": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "margin_on_net_pct": 0.0,
            "margin_on_realized_pct": 0.0,
            "return_rate_pct": 0.0,
            "returned_orders": 0.0,
            "avg_discount_pct": 0.0,
        }

    old_disc = arr.discount_pct
    new_disc = old_disc.copy()

    if params.discount_reduction_pct > 0.0:
        factor = max(0.0, 1.0 - params.discount_reduction_pct / 100.0)
        new_disc = np.where(scope_mask, new_disc * factor, new_disc)

    if params.max_discount_cap_pct is not None:
        cap = float(np.clip(params.max_discount_cap_pct, 0.0, 100.0))
        new_disc = np.where(scope_mask, np.minimum(new_disc, cap), new_disc)

    disc_changed = scope_mask & (~np.isclose(new_disc, old_disc, atol=1e-9))

    # Adjust Net Sales proportionally when discount rate changes; preserve exact base values otherwise
    denom = np.where(old_disc < 99.999, 1.0 - old_disc / 100.0, 1e-5)
    price_ratio = np.where(disc_changed, (1.0 - new_disc / 100.0) / denom, 1.0)
    new_net_per_order = np.where(
        disc_changed,
        np.minimum(arr.gross_sales, np.maximum(0.0, arr.net_sales * price_ratio)),
        arr.net_sales,
    )

    # Demand sensitivity to effective price change
    safe_old_net = np.where(arr.net_sales > 0.0, arr.net_sales, 1.0)
    price_pct_change = np.where(
        disc_changed & (arr.net_sales > 0.0),
        (new_net_per_order / safe_old_net) - 1.0,
        0.0,
    )
    volume_factor = np.where(
        disc_changed,
        np.clip(1.0 + float(params.price_elasticity) * price_pct_change, 0.0, 2.0),
        1.0,
    )

    # Return probability adjustment (only reduces returns on returned orders inside scope)
    ret_red = np.where(
        scope_mask,
        float(np.clip(params.return_rate_reduction_pct, 0.0, 100.0)) / 100.0,
        0.0,
    )
    p_ret_new = np.where(arr.is_returned, np.maximum(0.0, 1.0 - ret_red), 0.0)

    # Unit cost, delivery cost, and return handling cost adjustments inside scope
    cogs_mult = np.where(
        scope_mask,
        max(0.0, 1.0 - float(params.cogs_reduction_pct) / 100.0),
        1.0,
    )
    deliv_mult = np.where(
        scope_mask,
        max(0.0, 1.0 - float(params.delivery_cost_reduction_pct) / 100.0),
        1.0,
    )
    rh_mult = np.where(
        scope_mask,
        max(0.0, 1.0 - float(params.return_handling_cost_reduction_pct) / 100.0),
        1.0,
    )

    exp_orders = volume_factor
    exp_units = volume_factor * arr.units
    exp_gross = volume_factor * arr.gross_sales
    exp_net = volume_factor * new_net_per_order
    exp_discounts = exp_gross - exp_net
    exp_realized = exp_net * (1.0 - p_ret_new)
    exp_refunded = exp_net * p_ret_new
    exp_cogs = volume_factor * arr.cogs * cogs_mult
    exp_delivery = volume_factor * arr.delivery_cost * deliv_mult
    exp_ret_handling = volume_factor * arr.return_handling_cost * (1.0 - ret_red) * rh_mult
    exp_profit = (
        exp_realized
        - exp_cogs
        - exp_delivery
        - exp_ret_handling
        + volume_factor * arr.residual
    )

    tot_orders = float(exp_orders.sum())
    tot_net = float(exp_net.sum())
    tot_realized = float(exp_realized.sum())
    tot_cp = float(exp_profit.sum())
    tot_returned = float((exp_orders * p_ret_new).sum())
    avg_disc = float(np.sum(exp_orders * new_disc) / tot_orders) if tot_orders > 0 else 0.0

    return {
        "orders": tot_orders,
        "units": float(exp_units.sum()),
        "gross_sales": float(exp_gross.sum()),
        "discounts": float(exp_discounts.sum()),
        "net_sales": tot_net,
        "refunded_sales": float(exp_refunded.sum()),
        "realized_revenue": tot_realized,
        "cogs": float(exp_cogs.sum()),
        "delivery_cost": float(exp_delivery.sum()),
        "return_handling_cost": float(exp_ret_handling.sum()),
        "contribution_profit": tot_cp,
        "margin_on_net_pct": (tot_cp / tot_net * 100.0) if tot_net > 0 else 0.0,
        "margin_on_realized_pct": (tot_cp / tot_realized * 100.0) if tot_realized > 0 else 0.0,
        "return_rate_pct": (tot_returned / tot_orders * 100.0) if tot_orders > 0 else 0.0,
        "returned_orders": tot_returned,
        "avg_discount_pct": avg_disc,
    }


def evaluate_scenario(df: pd.DataFrame, params: ScenarioParams) -> dict[str, Any]:
    """Evaluate a what-if scenario against the provided order DataFrame."""
    arr = _prepare_arrays(df)
    scope_mask = _build_scope_mask(df, params.scope_column, params.scope_values)
    return _evaluate_on_arrays(arr, scope_mask, params)


def _metric_value(metrics: dict[str, Any], target_metric: str) -> float:
    if target_metric == "margin_on_net_pct":
        return float(metrics["margin_on_net_pct"])
    return float(metrics["contribution_profit"])


def _params_at_fraction(
    t: float,
    bounds: GoalSeekBounds,
    base_max_disc: float,
) -> ScenarioParams:
    """Interpolate all enabled levers proportionally by t in [0, 1]."""
    t = float(np.clip(t, 0.0, 1.0))
    cap: float | None = None
    if bounds.allow_discount_cap and base_max_disc > bounds.min_discount_cap_pct:
        cap = base_max_disc - t * (base_max_disc - bounds.min_discount_cap_pct)

    return ScenarioParams(
        max_discount_cap_pct=cap,
        discount_reduction_pct=t * bounds.max_discount_reduction_pct if bounds.allow_discount_reduction else 0.0,
        return_rate_reduction_pct=t * bounds.max_return_reduction_pct if bounds.allow_return_reduction else 0.0,
        delivery_cost_reduction_pct=t * bounds.max_delivery_reduction_pct if bounds.allow_delivery_reduction else 0.0,
        return_handling_cost_reduction_pct=(
            t * bounds.max_return_handling_reduction_pct if bounds.allow_return_handling_reduction else 0.0
        ),
        cogs_reduction_pct=t * bounds.max_cogs_reduction_pct if bounds.allow_cogs_reduction else 0.0,
        price_elasticity=bounds.price_elasticity,
        scope_column=bounds.scope_column,
        scope_values=bounds.scope_values,
    )


def run_goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    bounds: GoalSeekBounds,
    search_mode: str = "balanced",
) -> GoalSeekResult:
    """Find feasible intervention levers to achieve a target profit or margin.

    Distinguishes:
    - ALREADY_MET: baseline already meets/exceeds target.
    - FOUND: feasible parameter combination found inside bounds.
    - PROVEN_UNATTAINABLE: global ceiling inside bounds is strictly below target.
    - NOT_FOUND_IN_SEARCH: global ceiling inside bounds reaches target, but the
      selected search mode (e.g., single-lever only) could not reach it.
    """
    arr = _prepare_arrays(df)
    scope_mask = _build_scope_mask(df, bounds.scope_column, bounds.scope_values)

    base_params = ScenarioParams(
        price_elasticity=bounds.price_elasticity,
        scope_column=bounds.scope_column,
        scope_values=bounds.scope_values,
    )
    base_metrics = _evaluate_on_arrays(arr, scope_mask, base_params)
    baseline_val = _metric_value(base_metrics, target_metric)

    if arr.n == 0:
        return GoalSeekResult(
            status="PROVEN_UNATTAINABLE",
            target_metric=target_metric,
            target_value=target_value,
            baseline_value=0.0,
            achieved_value=0.0,
            max_achievable_in_bounds=0.0,
            message="No orders are present in the current filter selection.",
        )

    if baseline_val >= target_value - 1e-9:
        return GoalSeekResult(
            status="ALREADY_MET",
            target_metric=target_metric,
            target_value=target_value,
            baseline_value=baseline_val,
            achieved_value=baseline_val,
            max_achievable_in_bounds=baseline_val,
            recommended_params=base_params,
            recommended_metrics=base_metrics,
            message="The current baseline already meets or exceeds your specified target.",
        )

    base_max_disc = (
        float(arr.discount_pct[scope_mask].max())
        if scope_mask.any()
        else arr.max_discount_in_data
    )

    # 1. Compute global upper bound inside the user's intervention limits.
    # Return, delivery, return-handling, and COGS reductions are monotonically beneficial,
    # so setting them to their upper bounds and sweeping the 2D discount space finds the ceiling.
    max_ret = bounds.max_return_reduction_pct if bounds.allow_return_reduction else 0.0
    max_deliv = bounds.max_delivery_reduction_pct if bounds.allow_delivery_reduction else 0.0
    max_rh = bounds.max_return_handling_reduction_pct if bounds.allow_return_handling_reduction else 0.0
    max_cogs = bounds.max_cogs_reduction_pct if bounds.allow_cogs_reduction else 0.0

    disc_red_grid = (
        np.linspace(0.0, bounds.max_discount_reduction_pct, 21)
        if bounds.allow_discount_reduction and bounds.max_discount_reduction_pct > 0
        else np.array([0.0])
    )
    if bounds.allow_discount_cap and base_max_disc > bounds.min_discount_cap_pct:
        cap_grid = np.append(
            np.linspace(bounds.min_discount_cap_pct, base_max_disc, 20),
            [None],
        )
    else:
        cap_grid = np.array([None], dtype=object)

    best_ceiling_val = -np.inf
    best_ceiling_params: ScenarioParams | None = None
    best_ceiling_metrics: dict[str, Any] = {}

    for dr in disc_red_grid:
        for cap in cap_grid:
            cand = ScenarioParams(
                max_discount_cap_pct=None if cap is None else float(cap),
                discount_reduction_pct=float(dr),
                return_rate_reduction_pct=max_ret,
                delivery_cost_reduction_pct=max_deliv,
                return_handling_cost_reduction_pct=max_rh,
                cogs_reduction_pct=max_cogs,
                price_elasticity=bounds.price_elasticity,
                scope_column=bounds.scope_column,
                scope_values=bounds.scope_values,
            )
            m = _evaluate_on_arrays(arr, scope_mask, cand)
            v = _metric_value(m, target_metric)
            if v > best_ceiling_val:
                best_ceiling_val = v
                best_ceiling_params = cand
                best_ceiling_metrics = m

    # Evaluate single-lever alternatives for managerial comparison
    single_specs = [
        (
            "Return Rate Reduction Only",
            bounds.allow_return_reduction and max_ret > 0,
            lambda t: ScenarioParams(
                return_rate_reduction_pct=t * max_ret,
                price_elasticity=bounds.price_elasticity,
                scope_column=bounds.scope_column,
                scope_values=bounds.scope_values,
            ),
            lambda t: f"Reduce return rate by {t * max_ret:.1f}%",
        ),
        (
            "Discount Cap Only",
            bounds.allow_discount_cap and base_max_disc > bounds.min_discount_cap_pct,
            lambda t: ScenarioParams(
                max_discount_cap_pct=base_max_disc - t * (base_max_disc - bounds.min_discount_cap_pct),
                price_elasticity=bounds.price_elasticity,
                scope_column=bounds.scope_column,
                scope_values=bounds.scope_values,
            ),
            lambda t: f"Cap discounts at {base_max_disc - t * (base_max_disc - bounds.min_discount_cap_pct):.1f}%",
        ),
        (
            "Discount Reduction Only",
            bounds.allow_discount_reduction and bounds.max_discount_reduction_pct > 0,
            lambda t: ScenarioParams(
                discount_reduction_pct=t * bounds.max_discount_reduction_pct,
                price_elasticity=bounds.price_elasticity,
                scope_column=bounds.scope_column,
                scope_values=bounds.scope_values,
            ),
            lambda t: f"Cut discount rates by {t * bounds.max_discount_reduction_pct:.1f}%",
        ),
        (
            "COGS Reduction Only",
            bounds.allow_cogs_reduction and max_cogs > 0,
            lambda t: ScenarioParams(
                cogs_reduction_pct=t * max_cogs,
                price_elasticity=bounds.price_elasticity,
                scope_column=bounds.scope_column,
                scope_values=bounds.scope_values,
            ),
            lambda t: f"Reduce unit COGS by {t * max_cogs:.1f}%",
        ),
        (
            "Delivery Cost Optimization Only",
            bounds.allow_delivery_reduction and max_deliv > 0,
            lambda t: ScenarioParams(
                delivery_cost_reduction_pct=t * max_deliv,
                price_elasticity=bounds.price_elasticity,
                scope_column=bounds.scope_column,
                scope_values=bounds.scope_values,
            ),
            lambda t: f"Reduce delivery cost by {t * max_deliv:.1f}%",
        ),
    ]

    single_alternatives: list[dict[str, Any]] = []
    for label, enabled, builder, desc_fn in single_specs:
        if not enabled:
            continue
        ts = np.linspace(0.0, 1.0, 51)
        vals = [_metric_value(_evaluate_on_arrays(arr, scope_mask, builder(float(t))), target_metric) for t in ts]
        max_single = max(vals)
        feasible_idx = next((idx for idx, v in enumerate(vals) if v >= target_value - 1e-6), None)
        if feasible_idx is not None:
            # Refine between previous and feasible_idx
            lo = float(ts[max(0, feasible_idx - 1)])
            hi = float(ts[feasible_idx])
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                if _metric_value(_evaluate_on_arrays(arr, scope_mask, builder(mid)), target_metric) >= target_value:
                    hi = mid
                else:
                    lo = mid
            p_sol = builder(hi)
            m_sol = _evaluate_on_arrays(arr, scope_mask, p_sol)
            single_alternatives.append(
                {
                    "strategy": label,
                    "feasible": True,
                    "action": desc_fn(hi),
                    "params": p_sol,
                    "achieved_value": _metric_value(m_sol, target_metric),
                    "metrics": m_sol,
                }
            )
        else:
            single_alternatives.append(
                {
                    "strategy": label,
                    "feasible": False,
                    "action": f"At limit ({desc_fn(1.0)}), reaches {max_single:,.2f}",
                    "params": builder(1.0),
                    "achieved_value": max_single,
                    "metrics": _evaluate_on_arrays(arr, scope_mask, builder(1.0)),
                }
            )

    if best_ceiling_val + 1e-6 < target_value:
        unit_fmt = (
            f"{best_ceiling_val:.2f}% vs target {target_value:.2f}%"
            if target_metric == "margin_on_net_pct"
            else f"₹{best_ceiling_val:,.0f} vs target ₹{target_value:,.0f}"
        )
        return GoalSeekResult(
            status="PROVEN_UNATTAINABLE",
            target_metric=target_metric,
            target_value=target_value,
            baseline_value=baseline_val,
            achieved_value=best_ceiling_val,
            max_achievable_in_bounds=best_ceiling_val,
            recommended_params=best_ceiling_params,
            recommended_metrics=best_ceiling_metrics,
            single_lever_alternatives=single_alternatives,
            message=(
                f"Target is unattainable within the configured intervention limits: "
                f"the maximum achievable across your bounds is {unit_fmt}. "
                f"Widen the intervention limits, lower the target, or relax the demand-elasticity assumption."
            ),
        )

    # 2. Search according to requested search_mode
    if search_mode == "single_lever":
        feasible_singles = [a for a in single_alternatives if a["feasible"]]
        if feasible_singles:
            best_s = feasible_singles[0]
            return GoalSeekResult(
                status="FOUND",
                target_metric=target_metric,
                target_value=target_value,
                baseline_value=baseline_val,
                achieved_value=best_s["achieved_value"],
                max_achievable_in_bounds=best_ceiling_val,
                recommended_params=best_s["params"],
                recommended_metrics=best_s["metrics"],
                single_lever_alternatives=single_alternatives,
                message=f"Found single-lever solution: {best_s['action']}.",
            )
        return GoalSeekResult(
            status="NOT_FOUND_IN_SEARCH",
            target_metric=target_metric,
            target_value=target_value,
            baseline_value=baseline_val,
            achieved_value=max((a["achieved_value"] for a in single_alternatives), default=baseline_val),
            max_achievable_in_bounds=best_ceiling_val,
            recommended_params=best_ceiling_params,
            recommended_metrics=best_ceiling_metrics,
            single_lever_alternatives=single_alternatives,
            message=(
                "No single intervention lever alone reached your target within its limit, "
                "even though combining multiple levers can achieve up to "
                + (
                    f"{best_ceiling_val:.2f}%."
                    if target_metric == "margin_on_net_pct"
                    else f"₹{best_ceiling_val:,.0f}."
                )
                + " Switch search mode to 'Balanced Multi-Lever' to solve jointly."
            ),
        )

    # Balanced multi-lever proportional search along t in [0, 1]
    t_grid = np.linspace(0.0, 1.0, 101)
    first_feasible_idx = None
    for idx, t in enumerate(t_grid):
        cand = _params_at_fraction(float(t), bounds, base_max_disc)
        m = _evaluate_on_arrays(arr, scope_mask, cand)
        if _metric_value(m, target_metric) >= target_value - 1e-6:
            first_feasible_idx = idx
            break

    if first_feasible_idx is not None:
        lo = float(t_grid[max(0, first_feasible_idx - 1)])
        hi = float(t_grid[first_feasible_idx])
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            cand_m = _evaluate_on_arrays(arr, scope_mask, _params_at_fraction(mid, bounds, base_max_disc))
            if _metric_value(cand_m, target_metric) >= target_value:
                hi = mid
            else:
                lo = mid
        sol_params = _params_at_fraction(hi, bounds, base_max_disc)
        sol_metrics = _evaluate_on_arrays(arr, scope_mask, sol_params)
        return GoalSeekResult(
            status="FOUND",
            target_metric=target_metric,
            target_value=target_value,
            baseline_value=baseline_val,
            achieved_value=_metric_value(sol_metrics, target_metric),
            max_achievable_in_bounds=best_ceiling_val,
            recommended_params=sol_params,
            recommended_metrics=sol_metrics,
            single_lever_alternatives=single_alternatives,
            message=(
                f"Found a balanced multi-lever plan at {hi * 100.0:.1f}% of your configured "
                f"intervention limits."
            ),
        )

    # Fallback: if proportional t-scaling missed due to strong price elasticity on discount levers,
    # try scaling only the monotonic cost/return levers while sweeping discount levers conservatively.
    if best_ceiling_params is not None:
        # Scale monotonic levers down linearly from ceiling's discount setting
        for t in np.linspace(0.0, 1.0, 101):
            cand = ScenarioParams(
                max_discount_cap_pct=best_ceiling_params.max_discount_cap_pct,
                discount_reduction_pct=best_ceiling_params.discount_reduction_pct,
                return_rate_reduction_pct=float(t) * max_ret,
                delivery_cost_reduction_pct=float(t) * max_deliv,
                return_handling_cost_reduction_pct=float(t) * max_rh,
                cogs_reduction_pct=float(t) * max_cogs,
                price_elasticity=bounds.price_elasticity,
                scope_column=bounds.scope_column,
                scope_values=bounds.scope_values,
            )
            m = _evaluate_on_arrays(arr, scope_mask, cand)
            if _metric_value(m, target_metric) >= target_value - 1e-6:
                return GoalSeekResult(
                    status="FOUND",
                    target_metric=target_metric,
                    target_value=target_value,
                    baseline_value=baseline_val,
                    achieved_value=_metric_value(m, target_metric),
                    max_achievable_in_bounds=best_ceiling_val,
                    recommended_params=cand,
                    recommended_metrics=m,
                    single_lever_alternatives=single_alternatives,
                    message="Found a feasible solution prioritizing optimal discount structure and minimal cost/return cuts.",
                )

    return GoalSeekResult(
        status="NOT_FOUND_IN_SEARCH",
        target_metric=target_metric,
        target_value=target_value,
        baseline_value=baseline_val,
        achieved_value=best_ceiling_val,
        max_achievable_in_bounds=best_ceiling_val,
        recommended_params=best_ceiling_params,
        recommended_metrics=best_ceiling_metrics,
        single_lever_alternatives=single_alternatives,
        message=(
            "The search heuristic did not converge to a minimal-effort path, although the upper bound "
            "inside your limits exceeds the target."
        ),
    )


def rank_prioritized_interventions(
    df: pd.DataFrame,
    price_elasticity: float = -0.30,
) -> pd.DataFrame:
    """Evaluate and rank candidate managerial interventions dynamically on the dataset."""
    if df.empty:
        return pd.DataFrame()

    arr = _prepare_arrays(df)
    all_mask = np.ones(arr.n, dtype=bool)
    base = _evaluate_on_arrays(arr, all_mask, ScenarioParams(price_elasticity=price_elasticity))

    candidates: list[dict[str, Any]] = []

    # 1. Cap extreme discounts at 30%
    if arr.max_discount_in_data > 30.0:
        p = ScenarioParams(max_discount_cap_pct=30.0, price_elasticity=price_elasticity)
        m = _evaluate_on_arrays(arr, all_mask, p)
        candidates.append(
            {
                "Intervention": "Cap order discounts at 30% (all orders)",
                "Lever_Area": "Pricing & Promotions",
                "Scope": "All Orders",
                "Assumption": f"Elasticity = {price_elasticity:.2f}; discounts >30% capped at 30%",
                "Profit_Uplift_INR": m["contribution_profit"] - base["contribution_profit"],
                "New_Margin_Net_Pct": m["margin_on_net_pct"],
                "Margin_Change_pp": m["margin_on_net_pct"] - base["margin_on_net_pct"],
                "Orders_Impact_Pct": ((m["orders"] / base["orders"]) - 1.0) * 100.0 if base["orders"] else 0.0,
            }
        )

    # 2. Worst-margin Campaign discount cap at 25%
    camp_g = df.groupby("Campaign").agg(
        cp=("Contribution_Profit_INR", "sum"),
        avg_disc=("Discount_Pct", "mean"),
    )
    if not camp_g.empty:
        worst_camp = str(camp_g["cp"].idxmin())
        if float(camp_g.loc[worst_camp, "avg_disc"]) > 20.0:
            mask = _build_scope_mask(df, "Campaign", (worst_camp,))
            p = ScenarioParams(
                max_discount_cap_pct=25.0,
                price_elasticity=price_elasticity,
                scope_column="Campaign",
                scope_values=(worst_camp,),
            )
            m = _evaluate_on_arrays(arr, mask, p)
            candidates.append(
                {
                    "Intervention": f"Cap '{worst_camp}' discounts at 25%",
                    "Lever_Area": "Campaign Governance",
                    "Scope": f"Campaign: {worst_camp}",
                    "Assumption": f"Elasticity = {price_elasticity:.2f} within '{worst_camp}'",
                    "Profit_Uplift_INR": m["contribution_profit"] - base["contribution_profit"],
                    "New_Margin_Net_Pct": m["margin_on_net_pct"],
                    "Margin_Change_pp": m["margin_on_net_pct"] - base["margin_on_net_pct"],
                    "Orders_Impact_Pct": ((m["orders"] / base["orders"]) - 1.0) * 100.0 if base["orders"] else 0.0,
                }
            )

    # 3. Reduce returns by 25% in highest-return-loss Category
    ret_df = df[df["Is_Returned"]]
    if not ret_df.empty:
        cat_loss = ret_df.groupby("Category")["Contribution_Profit_INR"].sum()
        worst_ret_cat = str(cat_loss.idxmin())
        mask = _build_scope_mask(df, "Category", (worst_ret_cat,))
        p = ScenarioParams(
            return_rate_reduction_pct=25.0,
            price_elasticity=price_elasticity,
            scope_column="Category",
            scope_values=(worst_ret_cat,),
        )
        m = _evaluate_on_arrays(arr, mask, p)
        candidates.append(
            {
                "Intervention": f"Cut '{worst_ret_cat}' returns by 25%",
                "Lever_Area": "Returns & Sizing/Quality",
                "Scope": f"Category: {worst_ret_cat}",
                "Assumption": "25% fewer returns in targeted category (saves refunds & reverse logistics)",
                "Profit_Uplift_INR": m["contribution_profit"] - base["contribution_profit"],
                "New_Margin_Net_Pct": m["margin_on_net_pct"],
                "Margin_Change_pp": m["margin_on_net_pct"] - base["margin_on_net_pct"],
                "Orders_Impact_Pct": 0.0,
            }
        )

    # 4. Overall return reduction by 20%
    p_ret = ScenarioParams(return_rate_reduction_pct=20.0, price_elasticity=price_elasticity)
    m_ret = _evaluate_on_arrays(arr, all_mask, p_ret)
    candidates.append(
        {
            "Intervention": "Reduce overall return rate by 20%",
            "Lever_Area": "Returns & Quality",
            "Scope": "All Orders",
            "Assumption": "20% relative reduction in return incidence across all categories",
            "Profit_Uplift_INR": m_ret["contribution_profit"] - base["contribution_profit"],
            "New_Margin_Net_Pct": m_ret["margin_on_net_pct"],
            "Margin_Change_pp": m_ret["margin_on_net_pct"] - base["margin_on_net_pct"],
            "Orders_Impact_Pct": 0.0,
        }
    )

    # 5. COGS reduction by 5%
    p_cogs = ScenarioParams(cogs_reduction_pct=5.0, price_elasticity=price_elasticity)
    m_cogs = _evaluate_on_arrays(arr, all_mask, p_cogs)
    candidates.append(
        {
            "Intervention": "Negotiate 5% unit COGS reduction",
            "Lever_Area": "Sourcing & Vendor Terms",
            "Scope": "All Orders",
            "Assumption": "5% lower Unit_Cost_INR across SKUs",
            "Profit_Uplift_INR": m_cogs["contribution_profit"] - base["contribution_profit"],
            "New_Margin_Net_Pct": m_cogs["margin_on_net_pct"],
            "Margin_Change_pp": m_cogs["margin_on_net_pct"] - base["margin_on_net_pct"],
            "Orders_Impact_Pct": 0.0,
        }
    )

    # 6. Delivery cost reduction by 15%
    p_del = ScenarioParams(delivery_cost_reduction_pct=15.0, price_elasticity=price_elasticity)
    m_del = _evaluate_on_arrays(arr, all_mask, p_del)
    candidates.append(
        {
            "Intervention": "Optimize outbound delivery cost by 15%",
            "Lever_Area": "Logistics & Fulfillment",
            "Scope": "All Orders",
            "Assumption": "15% lower Delivery_Cost_INR via carrier mix / route batching",
            "Profit_Uplift_INR": m_del["contribution_profit"] - base["contribution_profit"],
            "New_Margin_Net_Pct": m_del["margin_on_net_pct"],
            "Margin_Change_pp": m_del["margin_on_net_pct"] - base["margin_on_net_pct"],
            "Orders_Impact_Pct": 0.0,
        }
    )

    # 7. Return handling cost reduction by 25%
    p_rh = ScenarioParams(return_handling_cost_reduction_pct=25.0, price_elasticity=price_elasticity)
    m_rh = _evaluate_on_arrays(arr, all_mask, p_rh)
    candidates.append(
        {
            "Intervention": "Cut reverse-logistics handling cost by 25%",
            "Lever_Area": "Reverse Logistics",
            "Scope": "All Orders",
            "Assumption": "25% lower Return_Handling_Cost_INR per returned order",
            "Profit_Uplift_INR": m_rh["contribution_profit"] - base["contribution_profit"],
            "New_Margin_Net_Pct": m_rh["margin_on_net_pct"],
            "Margin_Change_pp": m_rh["margin_on_net_pct"] - base["margin_on_net_pct"],
            "Orders_Impact_Pct": 0.0,
        }
    )

    res = pd.DataFrame(candidates).sort_values("Profit_Uplift_INR", ascending=False).reset_index(drop=True)
    res.insert(0, "Priority", range(1, len(res) + 1))
    return res
