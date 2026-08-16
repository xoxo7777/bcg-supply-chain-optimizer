"""
Procurement API endpoints.

GET /procurement/schedule   → weekly order plan for all SKUs
GET /procurement/risks      → list of SKUs at stockout risk
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from src.config import settings
from src.data.loader import DataLoader
from src.forecasting.ensemble import EnsembleForecaster
from src.optimization.inventory_optimizer import InventoryOptimizer
from src.optimization.procurement_planner import ProcurementPlanner

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/procurement", tags=["procurement"])


# --------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------- #


class OrderRecommendationModel(BaseModel):
    sku_id: str
    order_date: str
    quantity: float
    reason: str
    urgency: str
    days_until_stockout: int | None


class ProcurementScheduleResponse(BaseModel):
    orders: list[OrderRecommendationModel]
    total_orders: int
    planning_horizon_days: int


class StockoutRiskModel(BaseModel):
    sku_id: str
    current_stock: float
    on_order: float
    forecasted_demand: float
    days_until_stockout: int
    risk_probability: float


class StockoutRisksResponse(BaseModel):
    risks: list[StockoutRiskModel]
    total_at_risk: int


# --------------------------------------------------------------------- #
# Helper: fetch forecast for all SKUs
# --------------------------------------------------------------------- #


def _get_forecasts_and_metrics(
    horizon: int = 30,
) -> tuple[dict[str, Any], dict[str, Any]]:
    loader = DataLoader()
    forecasts: dict[str, Any] = {}
    inv_metrics: dict[str, Any] = {}
    optimizer = InventoryOptimizer()

    for sku_id in settings.sku_ids:
        df = loader.load_sku(sku_id)
        if df.empty:
            continue
        series = df["demand"].astype(float)
        try:
            forecaster = EnsembleForecaster()
            forecaster.fit(series)
            fc = forecaster.forecast(horizon=horizon)
            forecasts[sku_id] = fc["mean"]
            inv_metrics[sku_id] = optimizer.optimise(
                sku_id=sku_id,
                demand_series=series,
                forecast_series=fc["mean"],
            )
        except Exception as exc:
            logger.warning("Could not forecast %s: %s", sku_id, exc)

    return forecasts, inv_metrics


# --------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------- #


@router.get("/schedule", response_model=ProcurementScheduleResponse)
def get_procurement_schedule(
    planning_horizon_days: int = Query(default=84, ge=7, le=365),
    current_stock_multiplier: float = Query(
        default=2.0,
        description="Simulated current stock = mean_demand * multiplier",
    ),
) -> ProcurementScheduleResponse:
    """
    Generate a weekly procurement schedule for all SKUs.
    In a production system, current_stock would come from an ERP/WMS.
    Here we simulate it as a multiple of mean daily demand.
    """
    forecasts, inv_metrics = _get_forecasts_and_metrics(horizon=planning_horizon_days)
    planner = ProcurementPlanner(planning_horizon_days=planning_horizon_days)

    all_orders: list[OrderRecommendationModel] = []
    for sku_id, fc_series in forecasts.items():
        metrics = inv_metrics[sku_id]
        simulated_stock = metrics.mean_daily_demand * current_stock_multiplier

        orders = planner.generate_schedule(
            sku_id=sku_id,
            forecast_series=fc_series,
            inventory_metrics=metrics,
            current_stock=simulated_stock,
        )
        for o in orders:
            all_orders.append(OrderRecommendationModel(**o.to_dict()))

    all_orders.sort(key=lambda x: (x.order_date, x.sku_id))

    return ProcurementScheduleResponse(
        orders=all_orders,
        total_orders=len(all_orders),
        planning_horizon_days=planning_horizon_days,
    )


@router.get("/risks", response_model=StockoutRisksResponse)
def get_stockout_risks(
    horizon: int = Query(default=30, ge=1, le=180),
    current_stock_multiplier: float = Query(default=1.5),
) -> StockoutRisksResponse:
    """Identify SKUs at risk of stockout within the forecast horizon."""
    forecasts, inv_metrics = _get_forecasts_and_metrics(horizon=horizon)
    planner = ProcurementPlanner()

    sku_inventory: dict[str, dict] = {}
    for sku_id, metrics in inv_metrics.items():
        simulated_stock = metrics.mean_daily_demand * current_stock_multiplier
        sku_inventory[sku_id] = {"current_stock": simulated_stock, "on_order": 0.0}

    risks = planner.identify_stockout_risks(
        sku_inventory=sku_inventory,
        forecasts=forecasts,
        lead_time_days=settings.default_lead_time_days,
    )

    return StockoutRisksResponse(
        risks=[StockoutRiskModel(**r.to_dict()) for r in risks],
        total_at_risk=len(risks),
    )
