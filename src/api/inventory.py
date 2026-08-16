"""
Inventory API endpoints.

GET  /inventory/{sku_id}/status    → current inventory metrics
POST /inventory/optimize           → compute reorder points + safety stock for all SKUs
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.config import settings
from src.data.loader import DataLoader
from src.forecasting.ensemble import EnsembleForecaster
from src.optimization.inventory_optimizer import InventoryOptimizer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/inventory", tags=["inventory"])


# --------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------- #


class InventoryStatusResponse(BaseModel):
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
    days_of_supply: float


class OptimizeRequest(BaseModel):
    lead_time_days: int = Field(default=7, ge=1, le=90)
    service_level: float = Field(default=0.95, ge=0.5, le=0.999)
    order_cost: float = Field(default=500.0, gt=0)
    unit_cost: float = Field(default=10.0, gt=0)
    holding_cost_rate: float = Field(default=0.25, gt=0, le=1.0)


class SKUOptimizationResult(BaseModel):
    sku_id: str
    safety_stock: float
    reorder_point: float
    eoq: float
    mean_daily_demand: float
    days_of_supply: float


class OptimizeResponse(BaseModel):
    results: list[SKUOptimizationResult]
    lead_time_days: int
    service_level: float


# --------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------- #


@router.get("/{sku_id}/status", response_model=InventoryStatusResponse)
def get_inventory_status(sku_id: str) -> InventoryStatusResponse:
    if sku_id not in settings.sku_ids:
        raise HTTPException(status_code=404, detail=f"SKU {sku_id} not found")

    loader = DataLoader()
    df = loader.load_sku(sku_id)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {sku_id}")

    optimizer = InventoryOptimizer()
    metrics = optimizer.optimise(sku_id=sku_id, demand_series=df["demand"].astype(float))
    d = metrics.to_dict()

    return InventoryStatusResponse(**{k: v for k, v in d.items() if k != "order_cost" and k != "holding_cost_per_unit"})


@router.post("/optimize", response_model=OptimizeResponse)
def optimize_inventory(request: OptimizeRequest) -> OptimizeResponse:
    loader = DataLoader()
    optimizer = InventoryOptimizer(
        lead_time_days=request.lead_time_days,
        service_level=request.service_level,
        order_cost=request.order_cost,
        unit_cost=request.unit_cost,
        holding_cost_rate=request.holding_cost_rate,
    )

    results: list[SKUOptimizationResult] = []
    for sku_id in settings.sku_ids:
        df = loader.load_sku(sku_id)
        if df.empty:
            logger.warning("No data for %s, skipping optimisation", sku_id)
            continue

        try:
            # Use ensemble forecast mean for more accurate demand estimate
            series = df["demand"].astype(float)
            forecaster = EnsembleForecaster()
            forecaster.fit(series)
            fc = forecaster.forecast(horizon=30)
            metrics = optimizer.optimise(
                sku_id=sku_id,
                demand_series=series,
                forecast_series=fc["mean"],
            )
            results.append(
                SKUOptimizationResult(
                    sku_id=sku_id,
                    safety_stock=round(metrics.safety_stock, 2),
                    reorder_point=round(metrics.reorder_point, 2),
                    eoq=round(metrics.eoq, 2),
                    mean_daily_demand=round(metrics.mean_daily_demand, 2),
                    days_of_supply=round(metrics.days_of_supply, 1),
                )
            )
        except Exception as exc:
            logger.error("Optimisation failed for %s: %s", sku_id, exc)

    return OptimizeResponse(
        results=results,
        lead_time_days=request.lead_time_days,
        service_level=request.service_level,
    )
