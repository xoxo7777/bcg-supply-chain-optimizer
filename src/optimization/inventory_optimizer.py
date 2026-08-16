"""
InventoryOptimizer
==================
Computes standard inventory control parameters from a demand forecast.

Key formulas
------------
Safety stock   : z * σ_demand * sqrt(lead_time)
EOQ            : sqrt(2 * annual_demand * order_cost / holding_cost_per_unit)
Reorder point  : mean_daily_demand * lead_time_days + safety_stock

where z = 1.645 for a 95% service level.
"""
from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import settings

logger = logging.getLogger(__name__)


@dataclass
class InventoryMetrics:
    sku_id: str
    mean_daily_demand: float
    demand_std: float
    lead_time_days: int
    service_level: float
    z_score: float
    safety_stock: float
    reorder_point: float
    eoq: float
    annual_demand: float
    order_cost: float
    holding_cost_per_unit: float
    # Derived convenience attributes
    days_of_supply: float = field(init=False)

    def __post_init__(self) -> None:
        if self.mean_daily_demand > 0:
            self.days_of_supply = self.eoq / self.mean_daily_demand
        else:
            self.days_of_supply = 0.0

    def to_dict(self) -> dict:
        return {
            "sku_id": self.sku_id,
            "mean_daily_demand": round(self.mean_daily_demand, 2),
            "demand_std": round(self.demand_std, 2),
            "lead_time_days": self.lead_time_days,
            "service_level": self.service_level,
            "z_score": self.z_score,
            "safety_stock": round(self.safety_stock, 2),
            "reorder_point": round(self.reorder_point, 2),
            "eoq": round(self.eoq, 2),
            "annual_demand": round(self.annual_demand, 2),
            "order_cost": self.order_cost,
            "holding_cost_per_unit": round(self.holding_cost_per_unit, 4),
            "days_of_supply": round(self.days_of_supply, 1),
        }


class InventoryOptimizer:
    """
    Derives safety stock, EOQ, and reorder point from forecast data.

    Parameters
    ----------
    lead_time_days : int
        Procurement lead time in days.
    service_level : float
        Target service level (0–1). Default: 0.95.
    order_cost : float
        Fixed cost per purchase order ($).
    unit_cost : float
        Cost per unit ($) — used to compute holding cost.
    holding_cost_rate : float
        Annual holding cost as a fraction of unit cost.
    """

    def __init__(
        self,
        lead_time_days: int | None = None,
        service_level: float | None = None,
        order_cost: float | None = None,
        unit_cost: float | None = None,
        holding_cost_rate: float | None = None,
    ) -> None:
        self.lead_time_days = lead_time_days or settings.default_lead_time_days
        self.service_level = service_level or settings.service_level
        self.order_cost = order_cost or settings.order_cost
        self.unit_cost = unit_cost or settings.default_unit_cost
        self.holding_cost_rate = holding_cost_rate or settings.holding_cost_rate

        # z-score lookup
        self._z = self._z_for_service_level(self.service_level)
        self._holding_cost_per_unit = self.unit_cost * self.holding_cost_rate

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def optimise(
        self,
        sku_id: str,
        demand_series: pd.Series,
        forecast_series: pd.Series | None = None,
    ) -> InventoryMetrics:
        """
        Compute inventory parameters.

        Parameters
        ----------
        sku_id : str
        demand_series : pd.Series
            Historical daily demand (used to estimate σ and mean).
        forecast_series : pd.Series | None
            If provided, mean demand is taken from the forecast; otherwise
            from the historical series.
        """
        hist_values = demand_series.values.astype(float)
        mean_demand = float(np.mean(hist_values))
        sigma_demand = float(np.std(hist_values, ddof=1))

        if forecast_series is not None and len(forecast_series) > 0:
            mean_demand = float(forecast_series.mean())

        annual_demand = mean_demand * 365

        safety_stock = self._safety_stock(sigma_demand)
        reorder_point = self._reorder_point(mean_demand, safety_stock)
        eoq = self._eoq(annual_demand)

        metrics = InventoryMetrics(
            sku_id=sku_id,
            mean_daily_demand=mean_demand,
            demand_std=sigma_demand,
            lead_time_days=self.lead_time_days,
            service_level=self.service_level,
            z_score=self._z,
            safety_stock=safety_stock,
            reorder_point=reorder_point,
            eoq=eoq,
            annual_demand=annual_demand,
            order_cost=self.order_cost,
            holding_cost_per_unit=self._holding_cost_per_unit,
        )

        logger.info(
            "%s — SS=%.1f  ROP=%.1f  EOQ=%.1f",
            sku_id,
            safety_stock,
            reorder_point,
            eoq,
        )
        return metrics

    # ------------------------------------------------------------------
    # Formula implementations
    # ------------------------------------------------------------------

    def _safety_stock(self, sigma_demand: float) -> float:
        """z * σ_demand * sqrt(lead_time)"""
        return self._z * sigma_demand * math.sqrt(self.lead_time_days)

    def _reorder_point(self, mean_daily_demand: float, safety_stock: float) -> float:
        """mean_daily_demand * lead_time_days + safety_stock"""
        return mean_daily_demand * self.lead_time_days + safety_stock

    def _eoq(self, annual_demand: float) -> float:
        """sqrt(2 * D * S / H)"""
        if self._holding_cost_per_unit <= 0 or annual_demand <= 0:
            return 0.0
        return math.sqrt(
            2 * annual_demand * self.order_cost / self._holding_cost_per_unit
        )

    @staticmethod
    def _z_for_service_level(service_level: float) -> float:
        """Return z-score for the given service level. 95% → 1.645."""
        from scipy.stats import norm
        return float(norm.ppf(service_level))
