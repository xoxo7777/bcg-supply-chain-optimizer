"""
DataLoader
==========
Loads demand history from SQLite and returns a pandas DataFrame
with a DatetimeIndex, one row per day.
"""
from __future__ import annotations

import logging

import pandas as pd
from sqlalchemy import create_engine, text

from src.config import settings

logger = logging.getLogger(__name__)


class DataLoader:
    """Load demand data from the SQLite database."""

    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = database_url or settings.database_url
        self.engine = create_engine(self.database_url, echo=False)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def load_sku(
        self,
        sku_id: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """
        Load daily demand for a single SKU.

        Returns
        -------
        pd.DataFrame
            Index  : DatetimeIndex (daily frequency, name='date')
            Columns: ['demand']
        """
        query = "SELECT date, demand FROM demand_history WHERE sku_id = :sku_id"
        params: dict = {"sku_id": sku_id}

        if start_date:
            query += " AND date >= :start_date"
            params["start_date"] = start_date
        if end_date:
            query += " AND date <= :end_date"
            params["end_date"] = end_date

        query += " ORDER BY date ASC"

        with self.engine.connect() as conn:
            rows = conn.execute(text(query), params).fetchall()

        if not rows:
            logger.warning("No data found for SKU %s", sku_id)
            return pd.DataFrame(columns=["demand"])

        df = pd.DataFrame(rows, columns=["date", "demand"])
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df.index.freq = pd.tseries.frequencies.to_offset("D")
        logger.info("Loaded %d rows for SKU %s", len(df), sku_id)
        return df

    def load_all_skus(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Load demand data for all configured SKUs."""
        return {
            sku_id: self.load_sku(sku_id, start_date, end_date)
            for sku_id in settings.sku_ids
        }

    def list_skus(self) -> list[str]:
        """Return the list of SKU IDs present in the database."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("SELECT DISTINCT sku_id FROM demand_history ORDER BY sku_id")
            ).fetchall()
        return [r[0] for r in rows]

    def get_latest_date(self, sku_id: str) -> str | None:
        """Return the most recent date for a SKU, or None if absent."""
        with self.engine.connect() as conn:
            row = conn.execute(
                text("SELECT MAX(date) FROM demand_history WHERE sku_id = :sku_id"),
                {"sku_id": sku_id},
            ).fetchone()
        return row[0] if row else None
