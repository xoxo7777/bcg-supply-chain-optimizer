"""
Preprocessor
============
Prepares a raw demand Series/DataFrame for forecasting:
  1. Fill missing dates (forward-fill then interpolate)
  2. Detect and cap outliers via IQR
  3. Optionally log-transform skewed series
  4. Create lag features (7, 14, 28 days)
  5. Create rolling statistics (mean, std over 7, 14, 28-day windows)
  6. Add calendar features (dayofweek, month, is_weekend)
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

LAG_DAYS = [7, 14, 28]
ROLLING_WINDOWS = [7, 14, 28]
SKEWNESS_THRESHOLD = 1.0     # abs skewness above this → log-transform


class Preprocessor:
    """Transform raw demand data into model-ready features."""

    def __init__(
        self,
        lag_days: list[int] | None = None,
        rolling_windows: list[int] | None = None,
        log_transform: Optional[bool] = None,   # None = auto-detect
        iqr_multiplier: float = 3.0,
    ) -> None:
        self.lag_days = lag_days or LAG_DAYS
        self.rolling_windows = rolling_windows or ROLLING_WINDOWS
        self.log_transform = log_transform        # None → decided during fit
        self.iqr_multiplier = iqr_multiplier
        self._log_transform_applied: bool = False
        self._lower_bound: float = 0.0
        self._upper_bound: float = float("inf")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit preprocessing parameters and transform the data."""
        df = self._ensure_daily_index(df.copy())
        df = self._fill_missing(df)
        df = self._detect_and_cap_outliers(df, fit=True)
        df = self._apply_log_transform(df, fit=True)
        df = self._add_lag_features(df)
        df = self._add_rolling_features(df)
        df = self._add_calendar_features(df)
        return df.dropna()

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply pre-fitted preprocessing to new data."""
        df = self._ensure_daily_index(df.copy())
        df = self._fill_missing(df)
        df = self._cap_outliers_transform(df)
        if self._log_transform_applied:
            df["demand"] = np.log1p(df["demand"])
        df = self._add_lag_features(df)
        df = self._add_rolling_features(df)
        df = self._add_calendar_features(df)
        return df.dropna()

    def inverse_transform_demand(self, values: np.ndarray) -> np.ndarray:
        """Reverse log-transform on forecast values if it was applied."""
        if self._log_transform_applied:
            return np.expm1(values)
        return values

    def get_feature_columns(self) -> list[str]:
        """Return names of all feature columns (excluding 'demand')."""
        cols: list[str] = []
        for lag in self.lag_days:
            cols.append(f"lag_{lag}")
        for window in self.rolling_windows:
            cols.extend([f"rolling_mean_{window}", f"rolling_std_{window}"])
        cols.extend(["dayofweek", "month", "is_weekend"])
        return cols

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_daily_index(df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            if "date" in df.columns:
                df = df.set_index("date")
            df.index = pd.to_datetime(df.index)
        return df

    @staticmethod
    def _fill_missing(df: pd.DataFrame) -> pd.DataFrame:
        full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D")
        df = df.reindex(full_idx)
        missing = df["demand"].isna().sum()
        if missing:
            df["demand"] = df["demand"].ffill().bfill()
            df["demand"] = df["demand"].interpolate(method="linear")
            logger.debug("Filled %d missing date(s)", missing)
        return df

    def _detect_and_cap_outliers(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        q1 = df["demand"].quantile(0.25)
        q3 = df["demand"].quantile(0.75)
        iqr = q3 - q1
        self._lower_bound = max(0.0, q1 - self.iqr_multiplier * iqr)
        self._upper_bound = q3 + self.iqr_multiplier * iqr
        n_outliers = ((df["demand"] < self._lower_bound) | (df["demand"] > self._upper_bound)).sum()
        if n_outliers:
            logger.debug("Capping %d outlier(s) [%.1f, %.1f]", n_outliers, self._lower_bound, self._upper_bound)
        df["demand"] = df["demand"].clip(self._lower_bound, self._upper_bound)
        return df

    def _cap_outliers_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df["demand"] = df["demand"].clip(self._lower_bound, self._upper_bound)
        return df

    def _apply_log_transform(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        skewness = abs(float(stats.skew(df["demand"].dropna())))
        if self.log_transform is True or (self.log_transform is None and skewness > SKEWNESS_THRESHOLD):
            df["demand"] = np.log1p(df["demand"])
            self._log_transform_applied = True
            logger.debug("Log-transform applied (skewness=%.2f)", skewness)
        else:
            self._log_transform_applied = False
        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for lag in self.lag_days:
            df[f"lag_{lag}"] = df["demand"].shift(lag)
        return df

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for window in self.rolling_windows:
            df[f"rolling_mean_{window}"] = df["demand"].shift(1).rolling(window).mean()
            df[f"rolling_std_{window}"]  = df["demand"].shift(1).rolling(window).std()
        return df

    @staticmethod
    def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
        df["dayofweek"] = df.index.dayofweek
        df["month"] = df.index.month
        df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
        return df
