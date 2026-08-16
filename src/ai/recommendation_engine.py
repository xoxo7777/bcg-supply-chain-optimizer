"""
RecommendationEngine
====================
Sends forecast data + inventory metrics to an LLM and returns plain-English
procurement action items.

Example output:
  "SKU-003 has 87% stockout risk in 14 days — order 2,400 units by Thursday."
"""
from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd

from src.ai.llm_client import BaseLLMClient, get_llm_client
from src.optimization.inventory_optimizer import InventoryMetrics

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a senior supply chain analyst at a consulting firm.
Your role is to translate forecast data and inventory metrics into clear,
actionable procurement recommendations for supply chain managers.
Be concise (3-5 bullet points), quantitative, and prioritise by urgency.
Use $ amounts and unit quantities where possible."""


class RecommendationEngine:
    """Generates plain-English procurement recommendations via LLM."""

    def __init__(self, llm_client: BaseLLMClient | None = None) -> None:
        self._llm = llm_client or get_llm_client()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def recommend(
        self,
        sku_id: str,
        forecast: pd.Series,
        inventory_metrics: InventoryMetrics,
        current_stock: float,
        on_order: float = 0.0,
        additional_context: str = "",
    ) -> str:
        """
        Generate a procurement recommendation for a single SKU.

        Returns a plain-English string from the LLM.
        """
        horizon_days = len(forecast)
        total_forecast_demand = float(forecast.sum())
        mean_daily = float(forecast.mean())
        peak_demand = float(forecast.max())
        available = current_stock + on_order
        days_of_stock = available / mean_daily if mean_daily > 0 else float("inf")

        shortfall = max(0.0, total_forecast_demand - available)
        stockout_risk_pct = round(min(100.0, shortfall / total_forecast_demand * 100) if total_forecast_demand > 0 else 0, 1)

        context = {
            "sku_id": sku_id,
            "forecast_horizon_days": horizon_days,
            "total_forecasted_demand": round(total_forecast_demand),
            "mean_daily_demand": round(mean_daily, 1),
            "peak_daily_demand": round(peak_demand),
            "current_stock": round(current_stock),
            "on_order": round(on_order),
            "available_inventory": round(available),
            "days_of_stock_remaining": round(days_of_stock, 1),
            "stockout_risk_pct": stockout_risk_pct,
            "safety_stock": round(inventory_metrics.safety_stock),
            "reorder_point": round(inventory_metrics.reorder_point),
            "eoq": round(inventory_metrics.eoq),
            "lead_time_days": inventory_metrics.lead_time_days,
            "shortfall_units": round(shortfall),
        }

        user_msg = (
            f"Generate procurement recommendations for {sku_id}.\n\n"
            f"Inventory snapshot:\n{json.dumps(context, indent=2)}"
        )
        if additional_context:
            user_msg += f"\n\nAdditional context:\n{additional_context}"

        recommendation = self._llm.complete(_SYSTEM_PROMPT, user_msg)
        logger.info("Recommendation generated for %s (%d chars)", sku_id, len(recommendation))
        return recommendation

    def recommend_batch(
        self,
        sku_data: list[dict[str, Any]],
    ) -> dict[str, str]:
        """
        Generate recommendations for multiple SKUs.

        Each element of ``sku_data`` must have keys:
          'sku_id', 'forecast', 'inventory_metrics', 'current_stock', 'on_order'
        """
        results: dict[str, str] = {}
        for item in sku_data:
            sku_id = item["sku_id"]
            try:
                rec = self.recommend(
                    sku_id=sku_id,
                    forecast=item["forecast"],
                    inventory_metrics=item["inventory_metrics"],
                    current_stock=item["current_stock"],
                    on_order=item.get("on_order", 0.0),
                    additional_context=item.get("additional_context", ""),
                )
                results[sku_id] = rec
            except Exception as exc:
                logger.error("Failed to generate recommendation for %s: %s", sku_id, exc)
                results[sku_id] = f"[Error generating recommendation: {exc}]"
        return results
