"""
Central configuration for bcg-supply-chain-optimizer.
All settings are read from environment variables with sensible defaults.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Application
    # ------------------------------------------------------------------ #
    app_name: str = "BCG Supply Chain Optimizer"
    app_version: str = "1.0.0"
    log_level: str = "INFO"
    debug: bool = False

    # ------------------------------------------------------------------ #
    # Database
    # ------------------------------------------------------------------ #
    database_url: str = f"sqlite:///{BASE_DIR / 'data' / 'supply_chain.db'}"

    # ------------------------------------------------------------------ #
    # OpenAI / LLM
    # ------------------------------------------------------------------ #
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    use_mock_llm: bool = True          # set False to call real OpenAI API

    # ------------------------------------------------------------------ #
    # SKUs
    # ------------------------------------------------------------------ #
    sku_ids: List[str] = ["SKU-001", "SKU-002", "SKU-003", "SKU-004", "SKU-005"]

    # ------------------------------------------------------------------ #
    # Data generation
    # ------------------------------------------------------------------ #
    data_start_date: str = "2022-01-01"
    data_end_date: str = "2023-12-31"
    random_seed: int = 42

    # ------------------------------------------------------------------ #
    # Forecasting
    # ------------------------------------------------------------------ #
    default_forecast_horizon: int = 30   # days
    arima_max_p: int = 3
    arima_max_d: int = 2
    arima_max_q: int = 3
    validation_split_days: int = 60      # last N days used as validation

    # ------------------------------------------------------------------ #
    # Inventory optimisation
    # ------------------------------------------------------------------ #
    default_lead_time_days: int = 7
    service_level: float = 0.95          # 95% → z = 1.645
    z_score_95: float = 1.645
    order_cost: float = 500.0            # $ per order
    holding_cost_rate: float = 0.25      # fraction of unit cost per year
    default_unit_cost: float = 10.0      # $ per unit


settings = Settings()
