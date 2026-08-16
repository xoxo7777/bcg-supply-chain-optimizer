"""
tests/test_recommendation.py
=============================
4 tests covering:
  1.  MockLLMClient returns non-empty recommendation text
  2.  AnomalyExplainer triggers and returns explanation for a known spike
  3.  ScenarioAnalyzer returns results for all three expected scenario names
  4.  Recommendation text contains the SKU name
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ai.llm_client import MockLLMClient
from src.ai.recommendation_engine import RecommendationEngine
from src.ai.anomaly_explainer import AnomalyExplainer
from src.ai.scenario_analyzer import ScenarioAnalyzer, SCENARIO_NAMES
from src.optimization.inventory_optimizer import InventoryOptimizer


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def mock_llm() -> MockLLMClient:
    return MockLLMClient(seed=0)


@pytest.fixture
def demand_series_with_spike() -> pd.Series:
    """200 days of stable demand with a clear spike around day 100."""
    rng = np.random.default_rng(42)
    n = 200
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    values = rng.normal(300, 20, n).clip(0)
    # inject obvious spike at day 100
    values[100] = 900.0
    return pd.Series(values, index=dates, name="demand")


@pytest.fixture
def inventory_metrics(demand_series_with_spike: pd.Series):
    optimizer = InventoryOptimizer()
    return optimizer.optimise("SKU-001", demand_series_with_spike)


@pytest.fixture
def base_forecast() -> pd.Series:
    dates = pd.date_range("2022-07-21", periods=30, freq="D")
    return pd.Series([300.0] * 30, index=dates, name="demand")


# --------------------------------------------------------------------------- #
# Test 1: MockLLMClient returns recommendation text
# --------------------------------------------------------------------------- #


def test_mock_llm_returns_recommendation_text(
    mock_llm: MockLLMClient,
    demand_series_with_spike: pd.Series,
    inventory_metrics,
    base_forecast: pd.Series,
) -> None:
    """RecommendationEngine with MockLLMClient must return a non-empty string."""
    engine = RecommendationEngine(llm_client=mock_llm)
    result = engine.recommend(
        sku_id="SKU-001",
        forecast=base_forecast,
        inventory_metrics=inventory_metrics,
        current_stock=5000.0,
        on_order=0.0,
    )

    assert isinstance(result, str), "Result must be a string"
    assert len(result) > 20, "Recommendation text is too short"


# --------------------------------------------------------------------------- #
# Test 2: Anomaly triggers explainer
# --------------------------------------------------------------------------- #


def test_anomaly_triggers_explainer(
    mock_llm: MockLLMClient,
    demand_series_with_spike: pd.Series,
) -> None:
    """
    AnomalyExplainer should detect the spike we injected and return
    an explanation with at least one anomaly.
    """
    explainer = AnomalyExplainer(z_threshold=2.0, rolling_window=28, llm_client=mock_llm)
    result = explainer.detect_and_explain("SKU-001", demand_series_with_spike)

    assert result["anomaly_count"] >= 1, (
        f"Expected at least 1 anomaly, got {result['anomaly_count']}"
    )
    assert isinstance(result["explanation"], str)
    assert len(result["explanation"]) > 10
    # The spike we injected should appear as a "spike" type anomaly
    spike_anomalies = [a for a in result["anomalies"] if a["anomaly_type"] == "spike"]
    assert len(spike_anomalies) >= 1, "Expected at least one spike anomaly"


# --------------------------------------------------------------------------- #
# Test 3: Scenario names correct
# --------------------------------------------------------------------------- #


def test_scenario_names_correct(
    mock_llm: MockLLMClient,
    base_forecast: pd.Series,
    inventory_metrics,
) -> None:
    """ScenarioAnalyzer must produce results for exactly the three defined scenarios."""
    analyzer = ScenarioAnalyzer(llm_client=mock_llm)
    result = analyzer.analyse(
        sku_id="SKU-003",
        base_forecast=base_forecast,
        inventory_metrics=inventory_metrics,
        current_stock=5000.0,
    )

    returned_names = result["scenario_names"]
    assert set(returned_names) == set(SCENARIO_NAMES), (
        f"Expected scenarios {SCENARIO_NAMES}, got {returned_names}"
    )
    assert len(result["scenarios"]) == 3


# --------------------------------------------------------------------------- #
# Test 4: Recommendation text contains SKU name
# --------------------------------------------------------------------------- #


def test_recommendation_contains_sku_name(
    mock_llm: MockLLMClient,
    base_forecast: pd.Series,
    inventory_metrics,
) -> None:
    """The recommendation text returned by the LLM must reference the SKU ID."""
    target_sku = "SKU-003"
    engine = RecommendationEngine(llm_client=mock_llm)
    result = engine.recommend(
        sku_id=target_sku,
        forecast=base_forecast,
        inventory_metrics=inventory_metrics,
        current_stock=3000.0,
    )

    assert target_sku in result, (
        f"SKU name '{target_sku}' not found in recommendation: {result!r}"
    )
