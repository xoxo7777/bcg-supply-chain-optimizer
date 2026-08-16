"""
MLForecaster
============
Uses GradientBoostingRegressor with lag + calendar features to forecast demand.

forecast(horizon) returns a dict with:
  - 'mean'              : pd.Series of point forecasts
  - 'lower_95'          : pd.Series (mean - 1.96 * residual_std)
  - 'upper_95'          : pd.Series (mean + 1.96 * residual_std)
  - 'feature_importance': dict mapping feature name → importance score
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from src.config import settings
from src.data.preprocessor import Preprocessor

logger = logging.getLogger(__name__)

# Public holidays in the US (simplified set for feature engineering)
US_HOLIDAYS = {
    (1, 1),   # New Year
    (7, 4),   # Independence Day
    (12, 25), # Christmas
    (11, 11), # Veterans Day
    (12, 31), # New Year's Eve
}


class MLForecaster:
    """GradientBoosting demand forecaster with rich lag + calendar features."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state or settings.random_seed

        self._model = GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            subsample=0.8,
            min_samples_leaf=5,
        )
        self._scaler = StandardScaler()
        self._preprocessor = Preprocessor(log_transform=False)
        self._feature_cols: list[str] = []
        self._residual_std: float = 0.0
        self._last_known: pd.Series | None = None   # raw demand series (for future generation)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(self, series: pd.Series) -> "MLForecaster":
        """Fit the gradient boosting model on a daily demand Series."""
        self._last_known = series.copy()
        df_raw = pd.DataFrame({"demand": series})
        df = self._preprocessor.fit_transform(df_raw)

        self._feature_cols = self._preprocessor.get_feature_columns()
        # Add holiday feature
        df["is_holiday"] = df.index.map(self._is_holiday).astype(int)
        if "is_holiday" not in self._feature_cols:
            self._feature_cols.append("is_holiday")

        X = df[self._feature_cols].values
        y = df["demand"].values

        X_scaled = self._scaler.fit_transform(X)
        self._model.fit(X_scaled, y)

        # Compute in-sample residual std for confidence intervals
        y_pred = self._model.predict(X_scaled)
        residuals = y - y_pred
        self._residual_std = float(np.std(residuals))

        logger.info(
            "MLForecaster fitted — %d samples, residual_std=%.2f",
            len(y),
            self._residual_std,
        )
        return self

    def forecast(self, horizon: int = 30) -> dict[str, Any]:
        """
        Iteratively forecast ``horizon`` days ahead.
        Uses recursive multi-step prediction: each new prediction is appended
        to the history and used to compute the next step's lag features.
        """
        if self._last_known is None:
            raise RuntimeError("Call fit() before forecast()")

        # Work on an extended copy of the known series
        extended = self._last_known.copy()
        predictions: list[float] = []

        for step in range(horizon):
            df_raw = pd.DataFrame({"demand": extended})
            df = self._preprocessor.transform(df_raw)

            # Holiday feature
            df["is_holiday"] = df.index.map(self._is_holiday).astype(int)

            if df.empty or not all(c in df.columns for c in self._feature_cols):
                predictions.append(float(extended.iloc[-1]))
                next_date = extended.index[-1] + pd.Timedelta(days=1)
                extended = pd.concat(
                    [extended, pd.Series([predictions[-1]], index=[next_date])]
                )
                continue

            latest_row = df.iloc[[-1]][self._feature_cols]
            X_scaled = self._scaler.transform(latest_row.values)
            pred = float(self._model.predict(X_scaled)[0])
            pred = max(0.0, pred)
            predictions.append(pred)

            next_date = extended.index[-1] + pd.Timedelta(days=1)
            extended = pd.concat(
                [extended, pd.Series([pred], index=[next_date])]
            )

        last_date = self._last_known.index[-1]
        future_index = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=horizon,
            freq="D",
        )

        mean_arr = np.array(predictions)
        z = 1.96
        lower_arr = np.clip(mean_arr - z * self._residual_std, 0, None)
        upper_arr = mean_arr + z * self._residual_std

        importance = dict(
            zip(self._feature_cols, self._model.feature_importances_.tolist())
        )

        return {
            "mean": pd.Series(mean_arr, index=future_index, name="forecast"),
            "lower_95": pd.Series(lower_arr, index=future_index, name="lower_95"),
            "upper_95": pd.Series(upper_arr, index=future_index, name="upper_95"),
            "feature_importance": importance,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_holiday(date: Any) -> int:
        try:
            return int((date.month, date.day) in US_HOLIDAYS)
        except AttributeError:
            return 0
