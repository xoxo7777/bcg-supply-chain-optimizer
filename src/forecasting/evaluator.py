"""
ForecastEvaluator
=================
Computes standard forecast accuracy metrics and supports backtesting
via rolling-origin (expanding window) evaluation.

Metrics:
  - MAE   : Mean Absolute Error
  - RMSE  : Root Mean Squared Error
  - MAPE  : Mean Absolute Percentage Error (excludes zero actuals)
  - Coverage : fraction of actuals within the prediction interval
"""
from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ForecastEvaluator:
    """Evaluate forecast accuracy with standard metrics and rolling-origin backtest."""

    # ------------------------------------------------------------------
    # Static metric functions
    # ------------------------------------------------------------------

    @staticmethod
    def mae(actuals: np.ndarray, forecasts: np.ndarray) -> float:
        return float(np.mean(np.abs(actuals - forecasts)))

    @staticmethod
    def rmse(actuals: np.ndarray, forecasts: np.ndarray) -> float:
        return float(np.sqrt(np.mean((actuals - forecasts) ** 2)))

    @staticmethod
    def mape(actuals: np.ndarray, forecasts: np.ndarray) -> float:
        mask = actuals != 0
        if not mask.any():
            return float("nan")
        return float(np.mean(np.abs((actuals[mask] - forecasts[mask]) / actuals[mask])) * 100)

    @staticmethod
    def coverage(
        actuals: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> float:
        """Fraction of actuals that fall within [lower, upper]."""
        within = (actuals >= lower) & (actuals <= upper)
        return float(within.mean())

    # ------------------------------------------------------------------
    # Evaluate a single forecast dict
    # ------------------------------------------------------------------

    def evaluate(
        self,
        actuals: pd.Series,
        forecast_dict: dict[str, Any],
    ) -> dict[str, float]:
        """
        Compare a forecast dict (with 'mean', 'lower_95', 'upper_95') to actuals.

        Returns a dict with 'mae', 'rmse', 'mape', 'coverage'.
        """
        # Align on common dates
        forecast_mean = forecast_dict["mean"]
        common_idx = actuals.index.intersection(forecast_mean.index)

        if len(common_idx) == 0:
            raise ValueError("No overlapping dates between actuals and forecast")

        y_true = actuals.loc[common_idx].values.astype(float)
        y_pred = forecast_mean.loc[common_idx].values.astype(float)

        metrics: dict[str, float] = {
            "mae": self.mae(y_true, y_pred),
            "rmse": self.rmse(y_true, y_pred),
            "mape": self.mape(y_true, y_pred),
        }

        if "lower_95" in forecast_dict and "upper_95" in forecast_dict:
            lower = forecast_dict["lower_95"].loc[common_idx].values.astype(float)
            upper = forecast_dict["upper_95"].loc[common_idx].values.astype(float)
            metrics["coverage"] = self.coverage(y_true, lower, upper)
        else:
            metrics["coverage"] = float("nan")

        logger.debug(
            "Forecast evaluation — MAE=%.2f  RMSE=%.2f  MAPE=%.2f%%  Coverage=%.2f",
            metrics["mae"],
            metrics["rmse"],
            metrics["mape"],
            metrics.get("coverage", float("nan")),
        )
        return metrics

    # ------------------------------------------------------------------
    # Rolling-origin backtest
    # ------------------------------------------------------------------

    def rolling_origin_backtest(
        self,
        series: pd.Series,
        fit_and_forecast_fn: Callable[[pd.Series, int], dict[str, Any]],
        horizon: int = 30,
        n_origins: int = 5,
        min_train_size: int = 90,
    ) -> list[dict[str, Any]]:
        """
        Perform rolling-origin (expanding window) evaluation.

        Parameters
        ----------
        series : pd.Series
            Full historical series.
        fit_and_forecast_fn : callable
            A function(train_series, horizon) -> forecast_dict.
        horizon : int
            Forecast horizon (days) for each origin.
        n_origins : int
            Number of evaluation origins.
        min_train_size : int
            Minimum training days before the first origin.

        Returns
        -------
        list of dicts, one per origin, each with:
            'origin_date', 'mae', 'rmse', 'mape', 'coverage', 'horizon'
        """
        results: list[dict[str, Any]] = []
        n = len(series)

        if n < min_train_size + horizon:
            raise ValueError(
                f"Series too short ({n}) for backtest with "
                f"min_train={min_train_size} + horizon={horizon}"
            )

        # Space the origins evenly across the available evaluation window
        available = n - min_train_size - horizon
        if available <= 0:
            raise ValueError("Not enough data for even one backtest origin")

        step = max(1, available // n_origins)
        origin_indices = [min_train_size + i * step for i in range(n_origins)]
        origin_indices = [idx for idx in origin_indices if idx + horizon <= n]

        for idx in origin_indices:
            train = series.iloc[:idx]
            actuals = series.iloc[idx: idx + horizon]
            origin_date = str(series.index[idx].date())

            try:
                forecast_dict = fit_and_forecast_fn(train, horizon)
                metrics = self.evaluate(actuals, forecast_dict)
                metrics["origin_date"] = origin_date
                metrics["horizon"] = horizon
                results.append(metrics)
                logger.debug("Backtest origin %s — MAE=%.2f", origin_date, metrics["mae"])
            except Exception as exc:
                logger.warning("Backtest failed at origin %s: %s", origin_date, exc)

        return results
