"""
AnomalyExplainer
================
Detects demand anomalies (> 2σ from rolling mean) and uses an LLM to
suggest root causes and mitigation strategies.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.ai.llm_client import BaseLLMClient, get_llm_client

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a supply chain risk expert.
You are given statistical demand anomalies for a product SKU.
For each anomaly, provide:
1. Top 3 probable root causes (ranked by likelihood)
2. Short-term mitigation actions (within 7 days)
3. Long-term preventive measures (within 90 days)
Keep your response structured, concise, and actionable."""


@dataclass
class Anomaly:
    date: str
    sku_id: str
    actual_demand: float
    rolling_mean: float
    rolling_std: float
    z_score: float
    anomaly_type: str       # "spike" or "drop"
    magnitude_pct: float    # % deviation from rolling mean

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "sku_id": self.sku_id,
            "actual_demand": round(self.actual_demand),
            "rolling_mean": round(self.rolling_mean, 1),
            "rolling_std": round(self.rolling_std, 1),
            "z_score": round(self.z_score, 2),
            "anomaly_type": self.anomaly_type,
            "magnitude_pct": round(self.magnitude_pct, 1),
        }


class AnomalyExplainer:
    """
    Detect demand anomalies and generate LLM-powered explanations.

    Parameters
    ----------
    z_threshold : float
        Number of standard deviations from the rolling mean to flag as anomaly.
        Default: 2.0.
    rolling_window : int
        Window (days) for computing rolling mean/std. Default: 28.
    """

    def __init__(
        self,
        z_threshold: float = 2.0,
        rolling_window: int = 28,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        self.z_threshold = z_threshold
        self.rolling_window = rolling_window
        self._llm = llm_client or get_llm_client()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def detect_anomalies(self, sku_id: str, series: pd.Series) -> list[Anomaly]:
        """
        Detect anomalies in a daily demand series.

        Returns a list of Anomaly objects sorted by date.
        """
        if len(series) < self.rolling_window + 1:
            logger.warning(
                "Series for %s too short (%d) for anomaly detection", sku_id, len(series)
            )
            return []

        rolling = series.rolling(window=self.rolling_window, min_periods=self.rolling_window // 2)
        rolling_mean = rolling.mean()
        rolling_std  = rolling.std()

        anomalies: list[Anomaly] = []

        for dt, val in series.items():
            mean = rolling_mean.get(dt)
            std  = rolling_std.get(dt)

            if mean is None or std is None or np.isnan(mean) or np.isnan(std) or std == 0:
                continue

            z = (val - mean) / std

            if abs(z) >= self.z_threshold:
                magnitude_pct = (val - mean) / mean * 100 if mean != 0 else 0.0
                anomalies.append(
                    Anomaly(
                        date=str(dt.date()) if hasattr(dt, "date") else str(dt),
                        sku_id=sku_id,
                        actual_demand=float(val),
                        rolling_mean=float(mean),
                        rolling_std=float(std),
                        z_score=float(z),
                        anomaly_type="spike" if z > 0 else "drop",
                        magnitude_pct=float(magnitude_pct),
                    )
                )

        logger.info("Detected %d anomaly(ies) for %s", len(anomalies), sku_id)
        return sorted(anomalies, key=lambda a: a.date)

    def explain(self, anomalies: list[Anomaly]) -> str:
        """
        Ask the LLM to explain a list of anomalies and suggest mitigations.

        Returns a plain-English explanation string.
        """
        if not anomalies:
            return "No anomalies detected in the provided demand series."

        sku_id = anomalies[0].sku_id
        anomaly_data = [a.to_dict() for a in anomalies[:10]]  # cap at 10 for prompt length

        user_msg = (
            f"Explain the following demand anomalies for {sku_id} "
            f"and suggest root causes and mitigation strategies.\n\n"
            f"Anomalies:\n{json.dumps(anomaly_data, indent=2)}"
        )

        explanation = self._llm.complete(_SYSTEM_PROMPT, user_msg)
        logger.info("Anomaly explanation generated for %s (%d chars)", sku_id, len(explanation))
        return explanation

    def detect_and_explain(self, sku_id: str, series: pd.Series) -> dict[str, Any]:
        """Convenience method: detect anomalies and return both raw data and explanation."""
        anomalies = self.detect_anomalies(sku_id, series)
        explanation = self.explain(anomalies)
        return {
            "sku_id": sku_id,
            "anomaly_count": len(anomalies),
            "anomalies": [a.to_dict() for a in anomalies],
            "explanation": explanation,
        }
