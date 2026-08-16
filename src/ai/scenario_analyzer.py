"""
ScenarioAnalyzer
================
Runs three planning scenarios against a base forecast:
  1. base                      – no adjustment
  2. demand_shock_plus_20      – +20% demand increase
  3. supply_disruption_minus_30 – -30% available supply

For each scenario the LLM summarises the business impact and
recommends a strategic response.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.ai.llm_client import BaseLLMClient, get_llm_client
from src.optimization.inventory_optimizer import InventoryOptimizer, InventoryMetrics

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a supply chain strategy consultant.
You are presented with three demand/supply scenarios for a product SKU.
For each scenario provide:
  - A one-sentence headline impact statement
  - 2-3 tactical actions (immediate, within 30 days)
  - 1-2 strategic recommendations (3-12 month horizon)
Format your response as structured JSON with keys: 'headline', 'tactical', 'strategic'.
"""

SCENARIO_NAMES = ["base", "demand_shock_plus_20", "supply_disruption_minus_30"]


@dataclass
class ScenarioResult:
    scenario_name: str
    demand_multiplier: float
    supply_multiplier: float
    total_demand: float
    available_supply: float
    shortfall: float
    stockout_risk_pct: float
    recommended_order_qty: float
    llm_analysis: str

    def to_dict(self) -> dict:
        return {
            "scenario_name": self.scenario_name,
            "demand_multiplier": self.demand_multiplier,
            "supply_multiplier": self.supply_multiplier,
            "total_demand": round(self.total_demand),
            "available_supply": round(self.available_supply),
            "shortfall": round(self.shortfall),
            "stockout_risk_pct": round(self.stockout_risk_pct, 1),
            "recommended_order_qty": round(self.recommended_order_qty),
            "llm_analysis": self.llm_analysis,
        }


# Scenario definitions: (demand_multiplier, supply_multiplier)
_SCENARIOS: dict[str, tuple[float, float]] = {
    "base":                        (1.00, 1.00),
    "demand_shock_plus_20":        (1.20, 1.00),
    "supply_disruption_minus_30":  (1.00, 0.70),
}


class ScenarioAnalyzer:
    """
    Run base + stress scenarios on a forecast and generate strategic recommendations.
    """

    def __init__(self, llm_client: BaseLLMClient | None = None) -> None:
        self._llm = llm_client or get_llm_client()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyse(
        self,
        sku_id: str,
        base_forecast: pd.Series,
        inventory_metrics: InventoryMetrics,
        current_stock: float,
        on_order: float = 0.0,
    ) -> dict[str, Any]:
        """
        Run all three scenarios and return a dict of ScenarioResult objects.

        Returns
        -------
        dict with keys:
            'sku_id'    : str
            'scenarios' : list[dict]  – one per scenario
            'summary'   : str         – LLM cross-scenario summary
        """
        available_base = current_stock + on_order
        scenario_results: list[ScenarioResult] = []

        for scenario_name, (d_mult, s_mult) in _SCENARIOS.items():
            adj_demand = base_forecast * d_mult
            adj_supply = available_base * s_mult

            total_demand = float(adj_demand.sum())
            shortfall = max(0.0, total_demand - adj_supply)
            risk_pct = round(min(100.0, shortfall / total_demand * 100) if total_demand > 0 else 0, 1)
            order_qty = max(0.0, shortfall + inventory_metrics.safety_stock)

            # Per-scenario LLM analysis
            scenario_ctx = {
                "sku_id": sku_id,
                "scenario": scenario_name,
                "demand_multiplier": d_mult,
                "supply_multiplier": s_mult,
                "total_adjusted_demand": round(total_demand),
                "adjusted_available_supply": round(adj_supply),
                "shortfall": round(shortfall),
                "stockout_risk_pct": risk_pct,
                "recommended_order_qty": round(order_qty),
                "lead_time_days": inventory_metrics.lead_time_days,
            }
            llm_prompt = (
                f"Analyse this supply chain scenario for {sku_id}.\n"
                f"Scenario: {scenario_name}\n"
                f"Data: {json.dumps(scenario_ctx, indent=2)}"
            )
            analysis = self._llm.complete(_SYSTEM_PROMPT, llm_prompt)

            scenario_results.append(
                ScenarioResult(
                    scenario_name=scenario_name,
                    demand_multiplier=d_mult,
                    supply_multiplier=s_mult,
                    total_demand=total_demand,
                    available_supply=adj_supply,
                    shortfall=shortfall,
                    stockout_risk_pct=risk_pct,
                    recommended_order_qty=order_qty,
                    llm_analysis=analysis,
                )
            )

        # Cross-scenario summary
        summary = self._summarise(sku_id, scenario_results)

        logger.info("Scenario analysis complete for %s", sku_id)
        return {
            "sku_id": sku_id,
            "scenarios": [r.to_dict() for r in scenario_results],
            "scenario_names": [r.scenario_name for r in scenario_results],
            "summary": summary,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _summarise(self, sku_id: str, results: list[ScenarioResult]) -> str:
        comparison = [
            {
                "scenario": r.scenario_name,
                "stockout_risk_pct": r.stockout_risk_pct,
                "shortfall": round(r.shortfall),
                "recommended_order_qty": round(r.recommended_order_qty),
            }
            for r in results
        ]
        msg = (
            f"Summarise the strategic implications across these three scenarios for {sku_id}.\n"
            f"Comparison:\n{json.dumps(comparison, indent=2)}\n\n"
            "Provide an executive summary (3-4 sentences) and the single most important action."
        )
        return self._llm.complete(_SYSTEM_PROMPT, msg)
