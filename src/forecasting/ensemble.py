"""
EnsembleForecaster
==================
Weighted average of ARIMA + ML forecasts.
Weights are optimised on a held-out validation set by minimising MAE,
subject to the constraint w_arima + w_ml = 1, 0 <= w_i <= 1.

forecast(horizon) returns a dict with:
  - 'mean'       : pd.Series of ensemble point forecasts
  - 'lower_95'   : pd.Series of lower bound
  - 'upper_95'   : pd.Series of upper bound
  - 'weights'    : {'arima': float, 'ml': float}
  - 'arima_forecast' : raw ARIMA dict
  - 'ml_forecast'    : raw ML dict
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import settings
from .arima_forecaster import ARIMAForecaster
from .ml_forecaster import MLForecaster

logger = logging.getLogger(__name__)


def _mae(predictions: np.ndarray, actuals: np.ndarray) -> float:
    return float(np.mean(np.abs(predictions - actuals)))


class EnsembleForecaster:
    """Combines ARIMA and ML forecasts via MAE-optimised weighted average."""

    def __init__(
        self,
        validation_days: int | None = None,
        arima_kwargs: dict | None = None,
        ml_kwargs: dict | None = None,
    ) -> None:
        self.validation_days = validation_days or settings.validation_split_days
        self.arima_kwargs = arima_kwargs or {}
        self.ml_kwargs = ml_kwargs or {}

        self._arima = ARIMAForecaster(**self.arima_kwargs)
        self._ml = MLForecaster(**self.ml_kwargs)
        self._w_arima: float = 0.5
        self._w_ml: float = 0.5
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(self, series: pd.Series) -> "EnsembleForecaster":
        """
        Split series into train/validation, fit both sub-models,
        then optimise ensemble weights on the validation set.
        """
        if len(series) <= self.validation_days:
            raise ValueError(
                f"Series too short ({len(series)} days) for validation split "
                f"of {self.validation_days} days"
            )

        train = series.iloc[: -self.validation_days]
        val = series.iloc[-self.validation_days :]

        logger.info(
            "Fitting ensemble — train=%d days, val=%d days",
            len(train),
            len(val),
        )

        # Fit sub-models on training portion
        self._arima.fit(train)
        self._ml.fit(train)

        # Generate validation-length forecasts
        arima_val = self._arima.forecast(horizon=self.validation_days)["mean"].values
        ml_val    = self._ml.forecast(horizon=self.validation_days)["mean"].values
        actual    = val.values

        self._optimise_weights(arima_val, ml_val, actual)

        # Refit sub-models on full series so forecasts use all available data
        self._arima.fit(series)
        self._ml.fit(series)
        self._fitted = True

        logger.info(
            "Ensemble weights — ARIMA=%.3f  ML=%.3f",
            self._w_arima,
            self._w_ml,
        )
        return self

    def forecast(self, horizon: int = 30) -> dict[str, Any]:
        """Generate a weighted ensemble forecast for ``horizon`` days."""
        if not self._fitted:
            raise RuntimeError("Call fit() before forecast()")

        arima_fc = self._arima.forecast(horizon=horizon)
        ml_fc    = self._ml.forecast(horizon=horizon)

        arima_mean = arima_fc["mean"].values
        ml_mean    = ml_fc["mean"].values

        combined_mean = self._w_arima * arima_mean + self._w_ml * ml_mean

        # Combine confidence intervals (weighted)
        combined_lower = (
            self._w_arima * arima_fc["lower_95"].values
            + self._w_ml * ml_fc["lower_95"].values
        )
        combined_upper = (
            self._w_arima * arima_fc["upper_95"].values
            + self._w_ml * ml_fc["upper_95"].values
        )

        future_index = arima_fc["mean"].index

        return {
            "mean": pd.Series(combined_mean, index=future_index, name="ensemble_forecast"),
            "lower_95": pd.Series(
                np.clip(combined_lower, 0, None), index=future_index, name="lower_95"
            ),
            "upper_95": pd.Series(combined_upper, index=future_index, name="upper_95"),
            "weights": {"arima": self._w_arima, "ml": self._w_ml},
            "arima_forecast": arima_fc,
            "ml_forecast": ml_fc,
        }

    @property
    def weights(self) -> dict[str, float]:
        return {"arima": self._w_arima, "ml": self._w_ml}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _optimise_weights(
        self,
        arima_val: np.ndarray,
        ml_val: np.ndarray,
        actual: np.ndarray,
    ) -> None:
        def objective(w: np.ndarray) -> float:
            combined = w[0] * arima_val + w[1] * ml_val
            return _mae(combined, actual)

        result = minimize(
            objective,
            x0=[0.5, 0.5],
            method="SLSQP",
            constraints={"type": "eq", "fun": lambda w: w[0] + w[1] - 1},
            bounds=[(0, 1), (0, 1)],
        )

        if result.success:
            self._w_arima = float(result.x[0])
            self._w_ml    = float(result.x[1])
        else:
            logger.warning("Weight optimisation did not converge; using equal weights")
            self._w_arima = 0.5
            self._w_ml    = 0.5
