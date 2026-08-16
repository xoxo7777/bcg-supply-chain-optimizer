"""
LLM client abstraction.
Provides a real OpenAI client and a MockLLMClient for testing / offline use.
The factory function ``get_llm_client()`` checks settings to pick the right one.
"""
from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod
from typing import Any

from src.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseLLMClient(ABC):
    @abstractmethod
    def complete(self, system_prompt: str, user_message: str) -> str:
        """Send a chat completion request and return the assistant reply."""


# ---------------------------------------------------------------------------
# Real OpenAI client
# ---------------------------------------------------------------------------


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("openai package not installed") from exc

        self._client = OpenAI(api_key=api_key or settings.openai_api_key)
        self._model = model or settings.openai_model

    def complete(self, system_prompt: str, user_message: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Mock LLM client (used when use_mock_llm=True or in tests)
# ---------------------------------------------------------------------------


_MOCK_RECOMMENDATION_TEMPLATES = [
    (
        "{sku_id} is trending {direction} with {risk_level} stockout risk over the next "
        "{days} days. Recommended action: place an order for {qty:,} units by {deadline}. "
        "Current stock covers approximately {coverage} days of demand."
    ),
    (
        "Analysis for {sku_id}: Forecast indicates {direction} demand momentum. "
        "Stockout probability is {risk_pct}% within {days} days. "
        "Order {qty:,} units immediately to maintain {service_level}% service level. "
        "Suggested order date: {deadline}."
    ),
    (
        "{sku_id} — {risk_level} priority alert. Projected demand of {fc_demand:,} units "
        "exceeds available inventory + on-order of {available:,} units within {days} days. "
        "Place emergency order of {qty:,} units no later than {deadline}."
    ),
]

_MOCK_ANOMALY_TEMPLATES = [
    (
        "Anomaly detected for {sku_id} on {anomaly_date}: demand spike of {magnitude:.0f}% "
        "above rolling average. Probable causes: (1) promotional activity, "
        "(2) competitor stockout, (3) seasonal event. "
        "Recommended mitigation: increase safety stock buffer by 15% for the next 30 days."
    ),
    (
        "Unusual demand drop for {sku_id} ({magnitude:.0f}% below average). "
        "Possible root causes: supply disruption, pricing issue, or substitution effect. "
        "Suggest reviewing supplier contracts and checking market conditions."
    ),
]

_MOCK_SCENARIO_TEMPLATES = {
    "base": (
        "Base scenario for {sku_id}: demand remains stable at {mean_demand:.0f} units/day. "
        "No immediate procurement action required. Monitor reorder point of {rop:.0f} units."
    ),
    "demand_shock_plus_20": (
        "+20%% demand shock scenario for {sku_id}: projected demand rises to "
        "{shocked_demand:.0f} units/day. Safety stock becomes insufficient within "
        "{days} days. Recommend increasing order frequency and boosting safety stock "
        "by {ss_increase:.0f} units."
    ),
    "supply_disruption_minus_30": (
        "-30%% supply disruption scenario for {sku_id}: available supply drops to "
        "{reduced_supply:.0f} units/day. Estimated stockout in {days} days. "
        "Activate secondary supplier immediately and initiate demand-rationing protocol."
    ),
}


class MockLLMClient(BaseLLMClient):
    """Returns realistic, deterministic supply chain recommendation text without API calls."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed or 42)

    def complete(self, system_prompt: str, user_message: str) -> str:
        """
        Parse keywords from the user_message to pick an appropriate template
        and fill it with plausible values.
        """
        lower = user_message.lower()

        if "anomaly" in lower or "spike" in lower or "drop" in lower:
            return self._mock_anomaly(user_message)
        if "scenario" in lower or "shock" in lower or "disruption" in lower:
            return self._mock_scenario(user_message)
        return self._mock_recommendation(user_message)

    # ------------------------------------------------------------------

    def _mock_recommendation(self, msg: str) -> str:
        sku_id = self._extract_sku(msg)
        template = self._rng.choice(_MOCK_RECOMMENDATION_TEMPLATES)
        return template.format(
            sku_id=sku_id,
            direction=self._rng.choice(["upward", "downward", "stable"]),
            risk_level=self._rng.choice(["high", "moderate", "low"]),
            days=self._rng.randint(7, 21),
            qty=self._rng.randint(500, 5000),
            deadline=self._rng.choice(["Monday", "Wednesday", "Friday", "Thursday"]),
            coverage=self._rng.randint(5, 30),
            risk_pct=self._rng.randint(40, 95),
            service_level=95,
            fc_demand=self._rng.randint(1000, 8000),
            available=self._rng.randint(200, 2000),
        )

    def _mock_anomaly(self, msg: str) -> str:
        sku_id = self._extract_sku(msg)
        template = self._rng.choice(_MOCK_ANOMALY_TEMPLATES)
        return template.format(
            sku_id=sku_id,
            anomaly_date="2023-11-15",
            magnitude=self._rng.uniform(30, 120),
        )

    def _mock_scenario(self, msg: str) -> str:
        sku_id = self._extract_sku(msg)
        scenario_key = "base"
        if "shock" in msg.lower() or "+20" in msg:
            scenario_key = "demand_shock_plus_20"
        elif "disruption" in msg.lower() or "-30" in msg:
            scenario_key = "supply_disruption_minus_30"
        template = _MOCK_SCENARIO_TEMPLATES[scenario_key]
        mean_d = self._rng.uniform(200, 1500)
        return template.format(
            sku_id=sku_id,
            mean_demand=mean_d,
            rop=mean_d * 7 + mean_d * 0.2,
            shocked_demand=mean_d * 1.2,
            reduced_supply=mean_d * 0.7,
            days=self._rng.randint(5, 25),
            ss_increase=mean_d * 0.3,
        )

    @staticmethod
    def _extract_sku(msg: str) -> str:
        """Pull the first SKU-NNN mention from the message, or fallback."""
        import re
        match = re.search(r"SKU-\d+", msg)
        return match.group(0) if match else "SKU-001"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_llm_client(force_mock: bool | None = None) -> BaseLLMClient:
    """
    Return a LLM client.

    Precedence:
    1. ``force_mock=True`` → MockLLMClient
    2. ``settings.use_mock_llm=True`` → MockLLMClient
    3. OpenAI API key present → OpenAIClient
    4. Fallback → MockLLMClient with a warning
    """
    use_mock = force_mock if force_mock is not None else settings.use_mock_llm

    if use_mock:
        logger.debug("Using MockLLMClient")
        return MockLLMClient()

    if settings.openai_api_key:
        logger.debug("Using OpenAIClient (model=%s)", settings.openai_model)
        return OpenAIClient()

    logger.warning("No OpenAI API key configured — falling back to MockLLMClient")
    return MockLLMClient()
