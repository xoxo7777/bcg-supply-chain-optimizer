"""
DataGenerator
=============
Generates 2 years of realistic synthetic daily demand data for 5 SKUs.
Each SKU has its own trend slope, seasonal amplitude, and noise level.
Data is persisted to SQLite via SQLAlchemy.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from src.config import settings

logger = logging.getLogger(__name__)


# Per-SKU generation parameters
SKU_PARAMS: dict[str, dict] = {
    "SKU-001": {"base": 500, "trend": 0.15,  "seasonal_amp": 120, "noise_std": 40},
    "SKU-002": {"base": 300, "trend": -0.05, "seasonal_amp": 80,  "noise_std": 25},
    "SKU-003": {"base": 800, "trend": 0.30,  "seasonal_amp": 200, "noise_std": 70},
    "SKU-004": {"base": 150, "trend": 0.08,  "seasonal_amp": 40,  "noise_std": 15},
    "SKU-005": {"base": 1200,"trend": 0.20,  "seasonal_amp": 300, "noise_std": 100},
}


class DataGenerator:
    """Generate and persist synthetic demand data for all configured SKUs."""

    def __init__(
        self,
        database_url: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        random_seed: int | None = None,
    ) -> None:
        self.database_url = database_url or settings.database_url
        self.start_date = start_date or settings.data_start_date
        self.end_date = end_date or settings.data_end_date
        self.random_seed = random_seed if random_seed is not None else settings.random_seed

        # Ensure the directory for SQLite exists
        if self.database_url.startswith("sqlite:///"):
            db_path = Path(self.database_url.replace("sqlite:///", ""))
            db_path.parent.mkdir(parents=True, exist_ok=True)

        self.engine = create_engine(self.database_url, echo=False)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate_all(self) -> dict[str, pd.DataFrame]:
        """Generate demand data for every configured SKU and save to DB."""
        self._create_table()
        results: dict[str, pd.DataFrame] = {}
        for sku_id in settings.sku_ids:
            df = self._generate_sku(sku_id)
            self._save_to_db(sku_id, df)
            results[sku_id] = df
            logger.info("Generated %d rows for %s", len(df), sku_id)
        return results

    def generate_sku(self, sku_id: str) -> pd.DataFrame:
        """Generate and persist data for a single SKU."""
        self._create_table()
        df = self._generate_sku(sku_id)
        self._save_to_db(sku_id, df)
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _generate_sku(self, sku_id: str) -> pd.DataFrame:
        rng = np.random.default_rng(self.random_seed + hash(sku_id) % 10_000)
        params = SKU_PARAMS.get(sku_id, SKU_PARAMS["SKU-001"])

        dates = pd.date_range(self.start_date, self.end_date, freq="D")
        n = len(dates)

        # Linear trend component
        trend = params["base"] + params["trend"] * np.arange(n)

        # Yearly seasonality (sine wave, period = 365 days)
        day_of_year = np.array([d.timetuple().tm_yday for d in dates])
        seasonal = params["seasonal_amp"] * np.sin(2 * np.pi * day_of_year / 365)

        # Weekly seasonality (weekend dip)
        dow = np.array([d.dayofweek for d in dates])
        weekly = np.where(dow >= 5, -params["base"] * 0.15, params["base"] * 0.05)

        # Gaussian noise
        noise = rng.normal(0, params["noise_std"], n)

        # Combine and clip to non-negative integers
        demand = np.clip(trend + seasonal + weekly + noise, 0, None).astype(int)

        # Inject occasional demand spikes (promotions / events)
        spike_indices = rng.choice(n, size=max(1, n // 60), replace=False)
        demand[spike_indices] = (demand[spike_indices] * rng.uniform(1.5, 2.5, len(spike_indices))).astype(int)

        df = pd.DataFrame({"date": dates, "sku_id": sku_id, "demand": demand})
        return df

    def _create_table(self) -> None:
        with self.engine.connect() as conn:
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS demand_history (
                    id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    date    TEXT    NOT NULL,
                    sku_id  TEXT    NOT NULL,
                    demand  INTEGER NOT NULL,
                    UNIQUE(date, sku_id)
                )
            """))
            conn.commit()

    def _save_to_db(self, sku_id: str, df: pd.DataFrame) -> None:
        records = [
            {"date": row.date.strftime("%Y-%m-%d"), "sku_id": sku_id, "demand": int(row.demand)}
            for row in df.itertuples(index=False)
        ]
        with self.engine.connect() as conn:
            # Upsert via INSERT OR REPLACE
            conn.execute(
                text("DELETE FROM demand_history WHERE sku_id = :sku_id"),
                {"sku_id": sku_id},
            )
            conn.execute(
                text("INSERT INTO demand_history (date, sku_id, demand) VALUES (:date, :sku_id, :demand)"),
                records,
            )
            conn.commit()
        logger.debug("Saved %d rows for %s to DB", len(records), sku_id)
