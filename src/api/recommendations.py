"""
Recommendations API endpoints.

GET /recommendations/{sku_id}            → AI-generated procurement action items
GET /recommendations/{sku_id}/anomalies  → anomaly detection + LLM explanation
GET /recommendations/{sku_id}/scenarios  → scenario analysis (base / shock / disruption)
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from src.config import settings
from src.data.loader import DataLoader
from src.forecasting.ensemble import EnsembleForecaster
from src.optimization.inventory_optimizer import InventoryOptimizer
from src.ai.recommendation_engine import RecommendationEngine
from src.ai.anomaly_explainer import AnomalyExplainer
from src.ai.scenario_analyzer import ScenarioAnalyzer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/recommendations", tags=["recommendations"])


# --------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------- #


class RecommendationResponse(BaseModel):
    sku_id: str
    recommendation: str
    horizon_days: int
    stockout_risk_pct: float


class AnomalyPoint(BaseModel):
    date: str
    actual_demand: float
    rolling_mean: float
    z_score: float
    anomaly_type: str
    magnitude_pct: float


class AnomalyResponse(BaseModel):
    sku_id: str
    anomaly_count: int
    anomalies: list[AnomalyPoint]
    explanation: str


class ScenarioItem(BaseModel):
    scenario_name: str
    demand_multiplier: float
    supply_multiplier: float
    total_demand: float
    shortfall: float
    stockout_risk_pct: float
    recommended_order_qty: float
    llm_analysis: str


class ScenarioResponse(BaseModel):
    sku_id: str
    scenarios: list[ScenarioItem]
    summary: str


# --------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------- #


@router.get("/{sku_id}", response_model=RecommendationResponse)
def get_recommendation(
    sku_id: str,
    horizon: int = Query(default=30, ge=1, le=365),
    current_stock_days: float = Query(
        default=14.0,
        description="Current stock expressed as days of mean demand",
    ),
) -> RecommendationResponse:
    """Generate a plain-English procurement recommendation for a SKU."""
    if sku_id not in settings.sku_ids:
        raise HTTPException(status_code=404, detail=f"SKU {sku_id} not found")

    loader = DataLoader()
    df = loader.load_sku(sku_id)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {sku_id}")

    series = df["demand"].astype(float)

    try:
        forecaster = EnsembleForecaster()
        forecaster.fit(series)
        fc = forecaster.forecast(horizon=horizon)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forecast failed: {exc}") from exc

    optimizer = InventoryOptimizer()
    metrics = optimizer.optimise(sku_id=sku_id, demand_series=series, forecast_series=fc["mean"])

    current_stock = metrics.mean_daily_demand * current_stock_days

    total_fc = float(fc["mean"].sum())
    available = current_stock
    shortfall = max(0.0, total_fc - available)
    risk_pct = round(min(100.0, shortfall / total_fc * 100) if total_fc > 0 else 0.0, 1)

    engine = RecommendationEngine()
    recommendation = engine.recommend(
        sku_id=sku_id,
        forecast=fc["mean"],
        inventory_metrics=metrics,
        current_stock=current_stock,
        on_order=0.0,
    )

    return RecommendationResponse(
        sku_id=sku_id,
        recommendation=recommendation,
        horizon_days=horizon,
        stockout_risk_pct=risk_pct,
    )


@router.get("/{sku_id}/anomalies", response_model=AnomalyResponse)
def get_anomaly_analysis(sku_id: str) -> AnomalyResponse:
    """Detect demand anomalies and return an LLM explanation."""
    if sku_id not in settings.sku_ids:
        raise HTTPException(status_code=404, detail=f"SKU {sku_id} not found")

    loader = DataLoader()
    df = loader.load_sku(sku_id)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {sku_id}")

    explainer = AnomalyExplainer()
    result = explainer.detect_and_explain(sku_id=sku_id, series=df["demand"].astype(float))

    anomaly_points = [
        AnomalyPoint(
            date=a["date"],
            actual_demand=a["actual_demand"],
            rolling_mean=a["rolling_mean"],
            z_score=a["z_score"],
            anomaly_type=a["anomaly_type"],
            magnitude_pct=a["magnitude_pct"],
        )
        for a in result["anomalies"]
    ]

    return AnomalyResponse(
        sku_id=sku_id,
        anomaly_count=result["anomaly_count"],
        anomalies=anomaly_points,
        explanation=result["explanation"],
    )


@router.get("/{sku_id}/scenarios", response_model=ScenarioResponse)
def get_scenario_analysis(
    sku_id: str,
    horizon: int = Query(default=30, ge=7, le=180),
    current_stock_days: float = Query(default=14.0),
) -> ScenarioResponse:
    """Run base + stress scenarios and return strategic recommendations."""
    if sku_id not in settings.sku_ids:
        raise HTTPException(status_code=404, detail=f"SKU {sku_id} not found")

    loader = DataLoader()
    df = loader.load_sku(sku_id)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {sku_id}")

    series = df["demand"].astype(float)

    try:
        forecaster = EnsembleForecaster()
        forecaster.fit(series)
        fc = forecaster.forecast(horizon=horizon)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forecast failed: {exc}") from exc

    optimizer = InventoryOptimizer()
    metrics = optimizer.optimise(sku_id=sku_id, demand_series=series, forecast_series=fc["mean"])
    current_stock = metrics.mean_daily_demand * current_stock_days

    analyzer = ScenarioAnalyzer()
    result = analyzer.analyse(
        sku_id=sku_id,
        base_forecast=fc["mean"],
        inventory_metrics=metrics,
        current_stock=current_stock,
    )

    scenario_items = [
        ScenarioItem(
            scenario_name=s["scenario_name"],
            demand_multiplier=s["demand_multiplier"],
            supply_multiplier=s["supply_multiplier"],
            total_demand=s["total_demand"],
            shortfall=s["shortfall"],
            stockout_risk_pct=s["stockout_risk_pct"],
            recommended_order_qty=s["recommended_order_qty"],
            llm_analysis=s["llm_analysis"],
        )
        for s in result["scenarios"]
    ]

    return ScenarioResponse(
        sku_id=sku_id,
        scenarios=scenario_items,
        summary=result["summary"],
    )
