"""
Forecast API endpoints.

POST /forecast/{sku_id}
  Body: ForecastRequest { horizon: int, model: "arima"|"ml"|"ensemble" }
  Returns: ForecastResponse with forecast series + accuracy metrics
"""
from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.config import settings
from src.data.loader import DataLoader
from src.forecasting.arima_forecaster import ARIMAForecaster
from src.forecasting.ml_forecaster import MLForecaster
from src.forecasting.ensemble import EnsembleForecaster
from src.forecasting.evaluator import ForecastEvaluator

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/forecast", tags=["forecast"])


# --------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------- #


class ForecastRequest(BaseModel):
    horizon: int = Field(default=30, ge=1, le=365, description="Forecast horizon in days")
    model: Literal["arima", "ml", "ensemble"] = "ensemble"


class ForecastPoint(BaseModel):
    date: str
    forecast: float
    lower_95: float
    upper_95: float


class ForecastResponse(BaseModel):
    sku_id: str
    model: str
    horizon: int
    forecast: list[ForecastPoint]
    metrics: dict[str, float] | None = None
    feature_importance: dict[str, float] | None = None
    ensemble_weights: dict[str, float] | None = None


# --------------------------------------------------------------------- #
# Route
# --------------------------------------------------------------------- #


@router.post("/{sku_id}", response_model=ForecastResponse)
def create_forecast(sku_id: str, request: ForecastRequest) -> ForecastResponse:
    if sku_id not in settings.sku_ids:
        raise HTTPException(status_code=404, detail=f"SKU {sku_id} not found")

    loader = DataLoader()
    df = loader.load_sku(sku_id)

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No demand data found for {sku_id}. Run data generation first.",
        )

    series = df["demand"].astype(float)
    val_days = settings.validation_split_days
    train = series.iloc[:-val_days] if len(series) > val_days else series
    val = series.iloc[-val_days:] if len(series) > val_days else None

    # Fit the selected model
    feature_importance: dict[str, float] | None = None
    ensemble_weights: dict[str, float] | None = None

    try:
        if request.model == "arima":
            forecaster = ARIMAForecaster()
            forecaster.fit(train)
            fc_dict = forecaster.forecast(horizon=request.horizon)

        elif request.model == "ml":
            forecaster = MLForecaster()
            forecaster.fit(train)
            fc_dict = forecaster.forecast(horizon=request.horizon)
            feature_importance = fc_dict.get("feature_importance")

        else:  # ensemble
            forecaster = EnsembleForecaster()
            forecaster.fit(series)  # uses built-in val split
            fc_dict = forecaster.forecast(horizon=request.horizon)
            ensemble_weights = fc_dict.get("weights")

    except Exception as exc:
        logger.exception("Forecast error for %s: %s", sku_id, exc)
        raise HTTPException(status_code=500, detail=f"Forecast failed: {exc}") from exc

    # Compute metrics if validation data available
    metrics: dict[str, float] | None = None
    if val is not None and request.model != "ensemble":
        try:
            evaluator = ForecastEvaluator()
            # Re-generate forecast aligned with validation window for metrics
            fc_val: dict
            if request.model == "arima":
                fc_forecaster = ARIMAForecaster()
                fc_forecaster.fit(train)
                fc_val = fc_forecaster.forecast(horizon=val_days)
            else:
                fc_forecaster_ml = MLForecaster()
                fc_forecaster_ml.fit(train)
                fc_val = fc_forecaster_ml.forecast(horizon=val_days)
            metrics = evaluator.evaluate(val, fc_val)
        except Exception as exc:
            logger.warning("Could not compute metrics: %s", exc)

    # Build response
    mean_fc = fc_dict["mean"]
    lower_fc = fc_dict["lower_95"]
    upper_fc = fc_dict["upper_95"]

    forecast_points = [
        ForecastPoint(
            date=str(idx.date()),
            forecast=round(float(mean_fc[idx]), 2),
            lower_95=round(float(lower_fc[idx]), 2),
            upper_95=round(float(upper_fc[idx]), 2),
        )
        for idx in mean_fc.index
    ]

    return ForecastResponse(
        sku_id=sku_id,
        model=request.model,
        horizon=request.horizon,
        forecast=forecast_points,
        metrics=metrics,
        feature_importance=feature_importance,
        ensemble_weights=ensemble_weights,
    )
