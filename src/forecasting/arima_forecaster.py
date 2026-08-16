"""
ARIMAForecaster
===============
Fits a SARIMA model with automatic order selection via AIC minimisation.
Grid-searches (p, d, q) within configurable bounds.

forecast(horizon) returns a dict with:
  - 'mean'       : pd.Series of point forecasts
  - 'lower_95'   : pd.Series of lower 95% confidence bound
  - 'upper_95'   : pd.Series of upper 95% confidence bound
  - 'aic'        : float, model AIC
  - 'order'      : (p, d, q) tuple selected
"""
from __future__ import annotations

import itertools
import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from src.config import settings

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")

logger = logging.getLogger(__name__)


class ARIMAForecaster:
    """Auto-selects ARIMA(p,d,q) by AIC and generates forecasts with confidence intervals."""

    def __init__(
        self,
        max_p: int | None = None,
        max_d: int | None = None,
        max_q: int | None = None,
    ) -> None:
        self.max_p = max_p or settings.arima_max_p
        self.max_d = max_d or settings.arima_max_d
        self.max_q = max_q or settings.arima_max_q

        self._model_fit: Any = None
        self._best_order: tuple[int, int, int] = (1, 1, 1)
        self._best_aic: float = float("inf")
        self._series: pd.Series | None = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(self, series: pd.Series) -> "ARIMAForecaster":
        """
        Fit ARIMA to ``series`` (DatetimeIndex, daily demand values).
        Performs AIC-based grid search to select best (p, d, q).
        """
        self._series = series.copy()
        self._select_order(series)
        self._fit_best(series)
        logger.info(
            "ARIMA%s fitted — AIC=%.2f",
            self._best_order,
            self._best_aic,
        )
        return self

    def forecast(self, horizon: int = 30) -> dict[str, Any]:
        """
        Generate a forecast for ``horizon`` steps ahead.

        Returns
        -------
        dict with keys 'mean', 'lower_95', 'upper_95', 'aic', 'order'
        """
        if self._model_fit is None:
            raise RuntimeError("Call fit() before forecast()")

        result = self._model_fit.get_forecast(steps=horizon)
        summary_frame = result.summary_frame(alpha=0.05)

        last_date = self._series.index[-1]
        future_index = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=horizon,
            freq="D",
        )

        mean_forecast = pd.Series(
            np.clip(result.predicted_mean.values, 0, None),
            index=future_index,
            name="forecast",
        )
        lower = pd.Series(
            np.clip(summary_frame["mean_ci_lower"].values, 0, None),
            index=future_index,
            name="lower_95",
        )
        upper = pd.Series(
            np.clip(summary_frame["mean_ci_upper"].values, 0, None),
            index=future_index,
            name="upper_95",
        )

        return {
            "mean": mean_forecast,
            "lower_95": lower,
            "upper_95": upper,
            "aic": self._best_aic,
            "order": self._best_order,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _select_order(self, series: pd.Series) -> None:
        best_aic = float("inf")
        best_order = (1, 1, 1)

        p_range = range(0, self.max_p + 1)
        d_range = range(0, self.max_d + 1)
        q_range = range(0, self.max_q + 1)

        for p, d, q in itertools.product(p_range, d_range, q_range):
            if p == 0 and d == 0 and q == 0:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ARIMA(series, order=(p, d, q))
                    fit = model.fit(method_kwargs={"warn_convergence": False})
                    if fit.aic < best_aic:
                        best_aic = fit.aic
                        best_order = (p, d, q)
            except Exception:
                continue

        self._best_order = best_order
        self._best_aic = best_aic
        logger.debug("Best ARIMA order: %s  AIC=%.2f", best_order, best_aic)

    def _fit_best(self, series: pd.Series) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(series, order=self._best_order)
            self._model_fit = model.fit(method_kwargs={"warn_convergence": False})
