"""
FastAPI application entry point for BCG Supply Chain Optimizer.

Startup sequence:
  1. Create DB directory if needed
  2. Generate synthetic data (if table is empty)
  3. Mount all routers
  4. Wire up Prometheus metrics
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from src.config import settings
from src.api.health import router as health_router
from src.api.forecast import router as forecast_router
from src.api.inventory import router as inventory_router
from src.api.procurement import router as procurement_router
from src.api.recommendations import router as recommendations_router

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Startup / shutdown
# --------------------------------------------------------------------------- #


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)

    # Ensure data directory exists
    if settings.database_url.startswith("sqlite:///"):
        db_path = Path(settings.database_url.replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)

    # Seed the database with synthetic data on first run
    _seed_database_if_empty()

    yield
    logger.info("Shutting down %s", settings.app_name)


def _seed_database_if_empty() -> None:
    """Generate synthetic data if the database has no rows yet."""
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(settings.database_url, echo=False)
        with engine.connect() as conn:
            # Check if table exists and has data
            try:
                row = conn.execute(
                    text("SELECT COUNT(*) FROM demand_history")
                ).fetchone()
                count = row[0] if row else 0
            except Exception:
                count = 0

        if count == 0:
            logger.info("Database empty — generating synthetic demand data ...")
            from src.data.generator import DataGenerator

            gen = DataGenerator()
            gen.generate_all()
            logger.info("Synthetic data generation complete.")
        else:
            logger.info("Database has %d demand rows — skipping generation", count)
    except Exception as exc:
        logger.warning("Could not seed database: %s", exc)


# --------------------------------------------------------------------------- #
# Application factory
# --------------------------------------------------------------------------- #


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "AI-powered supply chain demand forecasting and optimization platform. "
            "Combines ARIMA, ML (gradient boosting), and LLM-powered recommendations."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS (permissive for local dev; restrict in production)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routers
    application.include_router(health_router)
    application.include_router(forecast_router)
    application.include_router(inventory_router)
    application.include_router(procurement_router)
    application.include_router(recommendations_router)

    # Prometheus metrics at /metrics
    Instrumentator().instrument(application).expose(application)

    return application


app = create_app()
