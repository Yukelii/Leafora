"""Shared dependencies.

Services are created once in `app.main` and stored on `app.state`. These helpers
hand them to the route modules, which keeps the API layer free of construction
logic and makes the tests able to swap in a stub model.
"""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, Request, status

from app.decision.diagnosis import DiagnosisEngine
from app.ml.inference import ModelService
from app.services.prediction_service import PredictionService
from app.services.sensor_service import SensorService


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def get_sensor_service(request: Request) -> SensorService:
    return request.app.state.sensor_service


def get_diagnosis_engine(request: Request) -> DiagnosisEngine:
    return request.app.state.diagnosis_engine


def require_app_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    """The mobile app must send its key in the `X-API-Key` header.

    With no key configured, nothing matches and every request is refused.
    """
    expected = request.app.state.app_api_key
    if not expected or not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key.",
        )


def require_device_key(request: Request, x_device_key: str | None = Header(default=None)) -> None:
    """An ESP32 device must send its own key in the `X-Device-Key` header."""
    if not x_device_key or not any(
        secrets.compare_digest(x_device_key, key) for key in request.app.state.device_api_keys
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid device key.",
        )
