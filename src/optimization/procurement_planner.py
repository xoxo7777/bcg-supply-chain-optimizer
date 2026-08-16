"""
ProcurementPlanner
==================
Generates a weekly procurement schedule and identifies stockout risks.

Key outputs
-----------
- Weekly order recommendations (quantity + suggested order date)
- Stockout risk list: SKUs where forecast > current_stock + on_order
  within the planning horizon
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.optimization.inventory_optimizer import InventoryMetrics

logger = logging.getLogger(__name__)


@dataclass
class OrderRecommendation:
    sku_id: str
    order_date: str          # ISO date string
    quantity: float
    reason: str
    urgency: str             # "critical" | "high" | "normal"
    days_until_stockout: int | None = None

    def to_dict(self) -> dict:
        return {
            "sku_id": self.sku_id,
            "order_date": self.order_date,
            "quantity": round(self.quantity),
            "reason": self.reason,
            "urgency": self.urgency,
            "days_until_stockout": self.days_until_stockout,
        }


@dataclass
class StockoutRisk:
    sku_id: str
    current_stock: float
    on_order: float
    forecasted_demand: float
    days_until_stockout: int
    risk_probability: float   # 0–1

    def to_dict(self) -> dict:
        return {
            "sku_id": self.sku_id,
            "current_stock": round(self.current_stock),
            "on_order": round(self.on_order),
            "forecasted_demand": round(self.forecasted_demand),
            "days_until_stockout": self.days_until_stockout,
            "risk_probability": round(self.risk_probability, 3),
        }


class ProcurementPlanner:
    """
    Generate procurement schedules and identify stockout risks.

    Parameters
    ----------
    planning_horizon_days : int
        Number of days to look ahead when generating the schedule.
    order_day_of_week : int
        Preferred weekday to place orders (0=Mon … 6=Sun). Default: 0 (Monday).
    """

    def __init__(
        self,
        planning_horizon_days: int = 84,   # 12 weeks
        order_day_of_week: int = 0,
    ) -> None:
        self.planning_horizon_days = planning_horizon_days
        self.order_day_of_week = order_day_of_week

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate_schedule(
        self,
        sku_id: str,
        forecast_series: pd.Series,
        inventory_metrics: InventoryMetrics,
        current_stock: float,
        on_order: float = 0.0,
        as_of_date: date | None = None,
    ) -> list[OrderRecommendation]:
        """
        Build a weekly procurement schedule for a single SKU.

        The planner simulates projected inventory week by week and raises
        orders whenever projected stock falls below the reorder point.
        """
        as_of = as_of_date or date.today()
        orders: list[OrderRecommendation] = []
        projected_stock = current_stock + on_order

        # Truncate forecast to the planning horizon
        end_date = as_of + timedelta(days=self.planning_horizon_days)
        horizon_fc = forecast_series[forecast_series.index.date <= end_date]  # type: ignore[attr-defined]

        if horizon_fc.empty:
            logger.warning("No forecast data within planning horizon for %s", sku_id)
            return orders

        # Build weekly buckets
        weekly_demand = (
            horizon_fc.resample("W-MON", label="left", closed="left").sum()
        )

        for week_start, weekly_qty in weekly_demand.items():
            projected_stock -= weekly_qty

            if projected_stock <= inventory_metrics.reorder_point:
                # Next order Monday
                order_date = self._next_order_date(week_start.date(), self.order_day_of_week)
                eoq = max(inventory_metrics.eoq, weekly_qty)  # at least cover the week

                days_until_stockout = self._days_until_stockout(
                    projected_stock,
                    weekly_demand.values,
                    weekly_demand.index.get_loc(week_start),
                )

                urgency = self._urgency(days_until_stockout, inventory_metrics.lead_time_days)

                orders.append(
                    OrderRecommendation(
                        sku_id=sku_id,
                        order_date=order_date.isoformat(),
                        quantity=eoq,
                        reason=f"Projected stock ({projected_stock:.0f}) ≤ reorder point "
                               f"({inventory_metrics.reorder_point:.0f})",
                        urgency=urgency,
                        days_until_stockout=days_until_stockout,
                    )
                )
                projected_stock += eoq  # replenish after lead time (simplified)

        logger.info(
            "%s — %d order(s) scheduled over %d-day horizon",
            sku_id,
            len(orders),
            self.planning_horizon_days,
        )
        return orders

    def identify_stockout_risks(
        self,
        sku_inventory: dict[str, dict[str, Any]],
        forecasts: dict[str, pd.Series],
        lead_time_days: int = 7,
    ) -> list[StockoutRisk]:
        """
        Scan all SKUs and return those at risk of stockout.

        Parameters
        ----------
        sku_inventory : dict[str, dict]
            Per-SKU dict with 'current_stock' and 'on_order'.
        forecasts : dict[str, pd.Series]
            Per-SKU forecast Series.
        lead_time_days : int
        """
        risks: list[StockoutRisk] = []

        for sku_id, inv in sku_inventory.items():
            current_stock = float(inv.get("current_stock", 0))
            on_order = float(inv.get("on_order", 0))
            available = current_stock + on_order

            fc = forecasts.get(sku_id)
            if fc is None or fc.empty:
                continue

            # Cumulative demand over forecast horizon
            cumulative = fc.cumsum()

            # Find first day cumulative demand exceeds available stock
            breach = cumulative[cumulative > available]
            if breach.empty:
                continue   # no stockout expected

            days_until = int((breach.index[0] - fc.index[0]).days) + 1
            total_fc_demand = float(fc.sum())
            risk_prob = min(1.0, max(0.0, 1.0 - available / total_fc_demand)) if total_fc_demand > 0 else 0.0

            risks.append(
                StockoutRisk(
                    sku_id=sku_id,
                    current_stock=current_stock,
                    on_order=on_order,
                    forecasted_demand=total_fc_demand,
                    days_until_stockout=days_until,
                    risk_probability=risk_prob,
                )
            )

        risks.sort(key=lambda r: r.days_until_stockout)
        logger.info("Identified %d SKU(s) at stockout risk", len(risks))
        return risks

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _next_order_date(ref_date: date, weekday: int) -> date:
        days_ahead = (weekday - ref_date.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        return ref_date + timedelta(days=days_ahead)

    @staticmethod
    def _days_until_stockout(
        current_stock: float,
        weekly_demands: np.ndarray,
        current_week_idx: int,
    ) -> int:
        remaining = current_stock
        days = 0
        for i in range(current_week_idx, len(weekly_demands)):
            daily = weekly_demands[i] / 7
            while remaining > 0 and days < 365:
                remaining -= daily
                days += 1
            if remaining <= 0:
                break
        return max(0, days)

    @staticmethod
    def _urgency(days_until_stockout: int, lead_time_days: int) -> str:
        if days_until_stockout <= lead_time_days:
            return "critical"
        elif days_until_stockout <= lead_time_days * 2:
            return "high"
        return "normal"
