"""
tests/test_inventory.py
=======================
5 tests covering:
  1.  Safety stock formula: z * σ * sqrt(lead_time)
  2.  EOQ formula: sqrt(2 * D * S / H)
  3.  Reorder point: mean_demand * lead_time + safety_stock
  4.  Stockout risk detected when forecast > available stock
  5.  No false alarm when stock is healthy (well above reorder point)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.optimization.inventory_optimizer import InventoryOptimizer
from src.optimization.procurement_planner import ProcurementPlanner


# --------------------------------------------------------------------------- #
# Shared parameters
# --------------------------------------------------------------------------- #

LEAD_TIME = 7          # days
SERVICE_LEVEL = 0.95   # → z ≈ 1.645
ORDER_COST = 500.0     # $ per order
UNIT_COST = 10.0       # $ per unit
HOLDING_RATE = 0.25    # 25% per year

Z = 1.644853626951     # scipy.stats.norm.ppf(0.95)


@pytest.fixture
def optimizer() -> InventoryOptimizer:
    return InventoryOptimizer(
        lead_time_days=LEAD_TIME,
        service_level=SERVICE_LEVEL,
        order_cost=ORDER_COST,
        unit_cost=UNIT_COST,
        holding_cost_rate=HOLDING_RATE,
    )


@pytest.fixture
def demand_series() -> pd.Series:
    """180 days of stable demand, mean≈500, std≈50."""
    rng = np.random.default_rng(1)
    n = 180
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    values = rng.normal(500, 50, n).clip(0)
    return pd.Series(values, index=dates, name="demand")


# --------------------------------------------------------------------------- #
# Test 1: Safety stock formula
# --------------------------------------------------------------------------- #


def test_safety_stock_formula(optimizer: InventoryOptimizer, demand_series: pd.Series) -> None:
    """Safety stock must equal z * σ * sqrt(lead_time)."""
    metrics = optimizer.optimise("SKU-001", demand_series)
    expected_ss = Z * metrics.demand_std * math.sqrt(LEAD_TIME)
    assert abs(metrics.safety_stock - expected_ss) < 0.01, (
        f"Expected SS={expected_ss:.2f}, got {metrics.safety_stock:.2f}"
    )


# --------------------------------------------------------------------------- #
# Test 2: EOQ formula
# --------------------------------------------------------------------------- #


def test_eoq_formula(optimizer: InventoryOptimizer, demand_series: pd.Series) -> None:
    """EOQ must equal sqrt(2 * D * S / H)."""
    metrics = optimizer.optimise("SKU-001", demand_series)
    H = UNIT_COST * HOLDING_RATE
    expected_eoq = math.sqrt(2 * metrics.annual_demand * ORDER_COST / H)
    assert abs(metrics.eoq - expected_eoq) < 0.5, (
        f"Expected EOQ={expected_eoq:.2f}, got {metrics.eoq:.2f}"
    )


# --------------------------------------------------------------------------- #
# Test 3: Reorder point = mean_demand * lead_time + safety_stock
# --------------------------------------------------------------------------- #


def test_reorder_point_formula(optimizer: InventoryOptimizer, demand_series: pd.Series) -> None:
    """Reorder point must equal mean_daily_demand * lead_time + safety_stock."""
    metrics = optimizer.optimise("SKU-001", demand_series)
    expected_rop = metrics.mean_daily_demand * LEAD_TIME + metrics.safety_stock
    assert abs(metrics.reorder_point - expected_rop) < 0.01, (
        f"Expected ROP={expected_rop:.2f}, got {metrics.reorder_point:.2f}"
    )


# --------------------------------------------------------------------------- #
# Test 4: Stockout risk detected
# --------------------------------------------------------------------------- #


def test_stockout_risk_detected() -> None:
    """
    When forecast demand exceeds current_stock + on_order, ProcurementPlanner
    should identify the SKU as at risk.
    """
    planner = ProcurementPlanner()

    # Forecast: 500 units/day for 30 days → 15,000 total
    dates = pd.date_range("2023-01-01", periods=30, freq="D")
    fc = pd.Series([500.0] * 30, index=dates)

    # Available stock: only 3,000 units (well below 15,000)
    sku_inventory = {
        "SKU-TEST": {"current_stock": 3000.0, "on_order": 0.0}
    }
    forecasts = {"SKU-TEST": fc}

    risks = planner.identify_stockout_risks(sku_inventory, forecasts)

    assert len(risks) == 1, "Expected 1 stockout risk"
    assert risks[0].sku_id == "SKU-TEST"
    assert risks[0].days_until_stockout > 0
    assert risks[0].risk_probability > 0.5


# --------------------------------------------------------------------------- #
# Test 5: No false alarm on healthy stock
# --------------------------------------------------------------------------- #


def test_no_false_alarm_healthy_stock() -> None:
    """
    When current_stock is much larger than forecast demand,
    no stockout risk should be flagged.
    """
    planner = ProcurementPlanner()

    # Forecast: 100 units/day for 30 days → 3,000 total
    dates = pd.date_range("2023-01-01", periods=30, freq="D")
    fc = pd.Series([100.0] * 30, index=dates)

    # Available stock: 50,000 units (well above 3,000)
    sku_inventory = {
        "SKU-SAFE": {"current_stock": 50_000.0, "on_order": 0.0}
    }
    forecasts = {"SKU-SAFE": fc}

    risks = planner.identify_stockout_risks(sku_inventory, forecasts)

    assert len(risks) == 0, f"Expected 0 stockout risks, got {len(risks)}"
