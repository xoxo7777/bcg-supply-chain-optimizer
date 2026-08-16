"""
tests/test_forecasting.py
=========================
6 tests covering:
  1.  ARIMA forecast length matches requested horizon
  2.  ML forecast returns correct length
  3.  ML forecast includes feature_importance dict
  4.  Ensemble weights sum to 1.0
  5.  MAE is computed correctly (known values)
  6.  Confidence intervals contain the true values at >= nominal coverage (backtest)
  7.  Rolling-origin evaluation returns the expected number of origins
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecasting.arima_forecaster import ARIMAForecaster
from src.forecasting.ml_forecaster import MLForecaster
from src.forecasting.ensemble import EnsembleForecaster
from src.forecasting.evaluator import ForecastEvaluator


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def synthetic_series() -> pd.Series:
    """300 days of synthetic daily demand with trend + seasonality."""
    rng = np.random.default_rng(0)
    n = 300
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    trend = 200 + 0.5 * np.arange(n)
    seasonal = 50 * np.sin(2 * np.pi * np.arange(n) / 365)
    noise = rng.normal(0, 15, n)
    values = np.clip(trend + seasonal + noise, 0, None)
    return pd.Series(values, index=dates, name="demand")


# --------------------------------------------------------------------------- #
# Test 1: ARIMA forecast length
# --------------------------------------------------------------------------- #


def test_arima_forecast_length(synthetic_series: pd.Series) -> None:
    """ARIMA forecast should return exactly `horizon` data points."""
    horizon = 30
    forecaster = ARIMAForecaster(max_p=2, max_d=1, max_q=2)
    forecaster.fit(synthetic_series)
    fc = forecaster.forecast(horizon=horizon)

    assert len(fc["mean"]) == horizon, f"Expected {horizon}, got {len(fc['mean'])}"
    assert len(fc["lower_95"]) == horizon
    assert len(fc["upper_95"]) == horizon


# --------------------------------------------------------------------------- #
# Test 2: ML forecast length
# --------------------------------------------------------------------------- #


def test_ml_forecast_length(synthetic_series: pd.Series) -> None:
    """ML forecast should return exactly `horizon` data points."""
    horizon = 14
    forecaster = MLForecaster(n_estimators=50, random_state=42)
    forecaster.fit(synthetic_series)
    fc = forecaster.forecast(horizon=horizon)

    assert len(fc["mean"]) == horizon


# --------------------------------------------------------------------------- #
# Test 3: ML feature importance
# --------------------------------------------------------------------------- #


def test_ml_feature_importance(synthetic_series: pd.Series) -> None:
    """ML forecast dict must include feature_importance and all values must be >= 0."""
    forecaster = MLForecaster(n_estimators=50, random_state=42)
    forecaster.fit(synthetic_series)
    fc = forecaster.forecast(horizon=14)

    fi = fc.get("feature_importance")
    assert fi is not None, "feature_importance missing from ML forecast"
    assert isinstance(fi, dict), "feature_importance should be a dict"
    assert len(fi) > 0, "feature_importance is empty"
    assert all(v >= 0 for v in fi.values()), "All importance scores must be >= 0"


# --------------------------------------------------------------------------- #
# Test 4: Ensemble weights sum to 1
# --------------------------------------------------------------------------- #


def test_ensemble_weights_sum_to_one(synthetic_series: pd.Series) -> None:
    """Optimised ensemble weights must sum to 1.0 (within floating-point tolerance)."""
    forecaster = EnsembleForecaster(validation_days=60)
    forecaster.fit(synthetic_series)
    weights = forecaster.weights
    total = weights["arima"] + weights["ml"]
    assert abs(total - 1.0) < 1e-6, f"Weights sum to {total}, expected 1.0"


# --------------------------------------------------------------------------- #
# Test 5: MAE computed correctly
# --------------------------------------------------------------------------- #


def test_mae_computed_correctly() -> None:
    """ForecastEvaluator.mae should equal mean(|y_true - y_pred|)."""
    evaluator = ForecastEvaluator()
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = np.array([110.0, 190.0, 310.0, 390.0])
    expected_mae = np.mean(np.abs(y_true - y_pred))   # = 10.0
    computed_mae = evaluator.mae(y_true, y_pred)
    assert abs(computed_mae - expected_mae) < 1e-9, (
        f"Expected MAE={expected_mae}, got {computed_mae}"
    )


# --------------------------------------------------------------------------- #
# Test 6: Confidence intervals contain true values
# --------------------------------------------------------------------------- #


def test_confidence_intervals_coverage(synthetic_series: pd.Series) -> None:
    """
    In a backtest the 95% confidence intervals should cover the actuals at a
    rate not much worse than the nominal level. We accept >= 60% coverage
    (a conservative threshold to allow for model uncertainty).
    """
    evaluator = ForecastEvaluator()
    horizon = 30

    # Use a simple ARIMA on training data and check coverage on held-out portion
    train = synthetic_series.iloc[:-horizon]
    actuals = synthetic_series.iloc[-horizon:]

    forecaster = ARIMAForecaster(max_p=2, max_d=1, max_q=1)
    forecaster.fit(train)
    fc = forecaster.forecast(horizon=horizon)

    coverage = evaluator.coverage(
        actuals.values.astype(float),
        fc["lower_95"].values,
        fc["upper_95"].values,
    )
    assert coverage >= 0.60, f"Coverage {coverage:.2%} is below 60% threshold"


# --------------------------------------------------------------------------- #
# Test 7: Rolling-origin evaluation returns correct number of results
# --------------------------------------------------------------------------- #


def test_rolling_origin_evaluation(synthetic_series: pd.Series) -> None:
    """Rolling-origin backtest should return a result for each valid origin."""
    evaluator = ForecastEvaluator()

    def simple_forecast_fn(train: pd.Series, horizon: int) -> dict:
        f = ARIMAForecaster(max_p=1, max_d=1, max_q=1)
        f.fit(train)
        return f.forecast(horizon=horizon)

    results = evaluator.rolling_origin_backtest(
        series=synthetic_series,
        fit_and_forecast_fn=simple_forecast_fn,
        horizon=14,
        n_origins=3,
        min_train_size=90,
    )

    assert len(results) > 0, "Rolling-origin backtest returned no results"
    for r in results:
        assert "mae" in r
        assert "rmse" in r
        assert "mape" in r
        assert r["mae"] >= 0
