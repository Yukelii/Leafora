"""Leafora FastAPI application.

Startup behaviour:
    * build the model, class mapping and sensor services once
    * load the Keras model once (never per request)
    * leave the API usable when the model is missing: `/api/health` reports it
      and `/api/predict` answers 503 instead of crashing the process
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import diagnosis, health, history, predict, sensors
from app.api.errors import install_error_handlers
from app.config import settings
from app.decision.diagnosis import DiagnosisEngine, DiagnosisSettings
from app.ml.inference import ModelService
from app.net.discovery import DiscoveryService
from app.pages import router as pages_router
from app.services.prediction_service import PredictionService
from app.services.sensor_service import SensorService

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def build_model_service() -> ModelService:
    return ModelService(
        model_path=settings.model_path,
        class_names_path=settings.class_names_path,
        model_version=settings.model_version,
        image_size=settings.image_size,
        prediction_views=settings.prediction_views,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model_service: ModelService = app.state.model_service
    logger.info("Starting Leafora API %s", settings.model_version)
    model_service.load()
    if not model_service.is_loaded:
        logger.warning(
            "Inference disabled: /api/predict will return 503 until a model is exported "
            "and MODEL_PATH points at it."
        )
    # So the ESP32 and the app can find this laptop after a Wi-Fi change with
    # no address typed anywhere. A busy port never stops the API: the service
    # logs it and carries on.
    discovery: DiscoveryService | None = app.state.discovery_service
    if discovery is not None:
        await discovery.start()
    yield
    if discovery is not None:
        await discovery.stop()
    model_service.unload()
    logger.info("Leafora API stopped")


def _install_security_schemes(app: FastAPI) -> None:
    """Teach the docs page about the two header keys.

    Both keys arrive as plain headers, so FastAPI publishes no security scheme
    and Swagger UI renders no Authorize button: "Try it out" then sends nothing
    and answers 401 with no way to fix it from the page. This adds the schemes
    and marks every operation that really reads one of them.
    """
    default_openapi = app.openapi

    def openapi() -> dict[str, Any]:
        schema = default_openapi()
        schemes = schema.setdefault("components", {}).setdefault("securitySchemes", {})
        schemes["AppKey"] = {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-Key",
            "description": "Key the mobile app sends.",
        }
        schemes["DeviceKey"] = {
            "type": "apiKey",
            "in": "header",
            "name": "X-Device-Key",
            "description": "Key an ESP32 device sends.",
        }
        for path_item in schema.get("paths", {}).values():
            for operation in path_item.values():
                if not isinstance(operation, dict):
                    continue
                names = {
                    str(parameter.get("name", "")).lower()
                    for parameter in operation.get("parameters", [])
                    if isinstance(parameter, dict)
                }
                required = []
                if "x-api-key" in names:
                    required.append({"AppKey": []})
                if "x-device-key" in names:
                    required.append({"DeviceKey": []})
                if required:
                    operation["security"] = required
        return schema

    app.openapi = openapi  # type: ignore[method-assign]


def create_app() -> FastAPI:
    """Application factory, so tests can build an app with a stub model."""
    app = FastAPI(
        title="Leafora API",
        version="1.0.0",
        description=(
            "Tomato leaf disease prediction and ESP32 environmental sensor intake. "
            "OpenAPI docs stay enabled at /docs and /openapi.json."
        ),
        lifespan=lifespan,
    )

    # Services live on app.state: created once, shared by every request.
    app.state.model_service = build_model_service()
    app.state.prediction_service = PredictionService(app.state.model_service)
    app.state.sensor_service = SensorService(
        db_path=settings.sensor_db_path,
        history_limit=settings.sensor_history_limit,
    )
    # API keys are read once from the environment. Empty means nothing matches.
    app.state.app_api_key = settings.api_key
    app.state.device_api_keys = settings.device_api_keys
    # Answer the "where is the backend?" probe on the local network.
    app.state.discovery_service = (
        DiscoveryService(http_port=settings.http_port, port=settings.discovery_port)
        if settings.discovery_port
        else None
    )
    # Rule-based layer: separate from the classifier on purpose. It never touches
    # the image and never changes a probability.
    app.state.diagnosis_engine = DiagnosisEngine(
        DiagnosisSettings(
            image_weight=settings.diagnosis_image_weight,
            symptom_weight=settings.diagnosis_symptom_weight,
            min_confidence=settings.diagnosis_min_confidence,
            min_margin=settings.diagnosis_min_margin,
            climate_weight=settings.diagnosis_climate_weight,
            climate_bonus=settings.diagnosis_climate_bonus,
        )
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    install_error_handlers(app)

    app.include_router(health.router, prefix="/api")
    app.include_router(predict.router, prefix="/api")
    app.include_router(diagnosis.router, prefix="/api")
    app.include_router(sensors.router, prefix="/api")
    app.include_router(history.router, prefix="/api")
    # Browser page for the demo; not part of the API contract.
    app.include_router(pages_router)

    _install_security_schemes(app)

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": "Leafora API",
            "readings": "/readings",
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
