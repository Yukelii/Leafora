"""Plain-language meaning of one historical sensor record.

This module only explains numbers the ESP32 already sent. It reuses the
thresholds in environment.py (the soil dry and wet limits, and the wet-air
humidity limit) and the temperature bands that match its ramps.

It is not a disease check. Good or bad growing conditions never prove that a
plant is healthy or infected.
"""

from __future__ import annotations

import math
from typing import Any

from app.decision.environment import EnvironmentSettings

INTERPRETATION_NOTE = (
    "These readings describe the growing conditions only. They do not prove "
    "that a plant is healthy or infected."
)

_SETTINGS = EnvironmentSettings()

# Temperature bands in degrees C, matching the ramps used in environment.py.
_TEMP_MILD_FROM = 16.0
_TEMP_WARM_FROM = 22.0
_TEMP_HOT_FROM = 30.0

# Humidity bands in % RH. The wet limit is the leaf-wetness threshold from environment.py.
_HUMIDITY_LOW_BELOW = 40.0
_HUMIDITY_HIGH_FROM = 60.0
_HUMIDITY_WET_FROM = _SETTINGS.wet_humidity

# The same valid ranges the sensor schema accepts.
_LIMITS = {
    "soil_moisture": (0.0, 100.0),
    "temperature": (-40.0, 85.0),
    "humidity": (0.0, 100.0),
}

_TIPS = {
    ("soil_moisture", "Low"): "Water the plant soon.",
    ("soil_moisture", "High"): "Let the soil dry a little and check the drainage.",
    ("temperature", "Hot"): "Shade the plant or give it airflow in the hottest hours.",
    ("humidity", "High"): "Improve airflow so the leaves can dry faster.",
}


def _usable(name: str, raw: Any) -> float | None:
    """The value as a float when it is present, finite and in range; otherwise None."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return None
    low, high = _LIMITS[name]
    if not math.isfinite(number) or not (low <= number <= high):
        return None
    return number


def _soil_rule(value: float) -> tuple[str, str, bool]:
    if value < _SETTINGS.dry_moisture:
        return ("Low",
                f"Soil is drier than the set limit of {_SETTINGS.dry_moisture:.0f}%.",
                True)
    if value > _SETTINGS.wet_moisture:
        return ("High",
                f"Soil is wetter than the set limit of {_SETTINGS.wet_moisture:.0f}%.",
                True)
    return ("Adequate",
            f"Soil moisture is within the configured range "
            f"({_SETTINGS.dry_moisture:.0f}% to {_SETTINGS.wet_moisture:.0f}%).",
            False)


def _temperature_rule(value: float) -> tuple[str, str, bool]:
    if value >= _TEMP_HOT_FROM:
        return ("Hot",
                "The recorded temperature indicates hot conditions, which can dry out soil and stress leaves.",
                True)
    if value >= _TEMP_WARM_FROM:
        return ("Warm", "The recorded temperature indicates relatively warm conditions.", False)
    if value >= _TEMP_MILD_FROM:
        return ("Mild", "The recorded temperature is in a comfortable range.", False)
    return ("Cool", "The recorded temperature is cool.", False)


def _humidity_rule(value: float) -> tuple[str, str, bool]:
    if value >= _HUMIDITY_WET_FROM:
        return ("High",
                f"Air moisture is at or above {_HUMIDITY_WET_FROM:.0f}%, which can keep leaves wet for long periods.",
                True)
    if value >= _HUMIDITY_HIGH_FROM:
        return ("Moderately high", "Atmospheric moisture is relatively elevated.", False)
    if value >= _HUMIDITY_LOW_BELOW:
        return ("Normal", "Air moisture is in a usual range.", False)
    return ("Low", "The air is dry.", False)


_RULES = {
    "soil_moisture": ("Soil moisture", "%", _soil_rule),
    "temperature": ("Temperature", "\u00b0C", _temperature_rule),
    "humidity": ("Humidity", "%", _humidity_rule),
}


def _measure(name: str, raw: Any, stale: bool = False) -> dict[str, Any]:
    label, unit, rule = _RULES[name]
    value = None if stale else _usable(name, raw)
    if value is None:
        return {
            "measurement": label,
            "value": None,
            "unit": unit,
            "status": "Unavailable",
            "explanation": ("The reading is too old to interpret." if stale
                            else "No valid value was recorded for this measurement."),
            "attention": True,
        }
    status, explanation, attention = rule(value)
    return {
        "measurement": label,
        "value": round(value, 1),
        "unit": unit,
        "status": status,
        "explanation": explanation,
        "attention": attention,
    }


def _suggestion(measurements: dict[str, dict[str, Any]]) -> str:
    tips: list[str] = []
    missing = False
    for key, item in measurements.items():
        if item["status"] == "Unavailable":
            missing = True
            continue
        tip = _TIPS.get((key, item["status"]))
        if tip:
            tips.append(tip)
    if missing:
        tips.append("Check the sensor for the missing value.")
    if not tips:
        tips.append("Conditions look steady. Keep watching the readings.")
    return " ".join(tips)


def interpret_reading(reading: Any, stale: bool = False) -> dict[str, Any]:
    """Interpret the three measurements of one reading, each on its own.

    ``reading`` is any object with ``soil_moisture``, ``temperature`` and
    ``humidity`` attributes. A missing or invalid value gives status
    "Unavailable" and no interpretation is made for it. A stale reading
    (``stale=True``) is Unavailable on every measurement.
    """
    measurements = {
        name: _measure(name, getattr(reading, name, None), stale)
        for name in ("soil_moisture", "temperature", "humidity")
    }
    return {
        "measurements": measurements,
        "suggestion": _suggestion(measurements),
        "needs_attention": any(item["attention"] for item in measurements.values()),
        "note": INTERPRETATION_NOTE,
    }


def reading_with_interpretation(reading: Any, stale: bool = False) -> dict[str, Any]:
    """One stored reading: its original values plus its own interpretation."""
    result = interpret_reading(reading, stale)
    return {
        "device_id": reading.device_id,
        "timestamp": reading.timestamp.isoformat(),
        "stale": stale,
        "soil_moisture": reading.soil_moisture,
        "temperature": reading.temperature,
        "humidity": reading.humidity,
        "interpretation": result["measurements"],
        "suggestion": result["suggestion"],
        "needs_attention": result["needs_attention"],
        "note": result["note"],
    }
