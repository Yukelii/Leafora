"""Application configuration.

All values come from environment variables (see `.env.example`). The keys
below are copied from a local `.env` file when one exists, in the project
root or in `backend/`. That file is git-ignored, so the API keys are never
in the code or in the repository.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
APP_ROOT = Path(__file__).resolve().parent


def _load_dotenv() -> None:
    """Copy KEY=VALUE lines from a local .env into the environment.

    A variable already set in the real environment wins, so a shell can still
    override the file. Missing files are fine - that is how a server with no
    keys configured behaves.
    """
    for folder in (BACKEND_ROOT, BACKEND_ROOT.parent):
        path = folder / ".env"
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            value = value.strip().strip('"').strip("'")
            if name and name not in os.environ:
                os.environ[name] = value
        return


_load_dotenv()


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw).expanduser().resolve() if raw else default


def _env_list(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]


def _env_optional_port(name: str, default: int) -> int | None:
    """Port from the environment, or None when the value is set to empty."""
    raw = os.getenv(name)
    if raw is not None and not raw.strip():
        return None
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _env_optional_path(name: str, default: Path) -> Path | None:
    """Path from the environment, or None when the value is set to empty.

    An empty value is the way to say "keep readings in memory only" - useful on
    a read-only host where nothing can be written to disk.
    """
    raw = os.getenv(name)
    if raw is not None and not raw.strip():
        return None
    return _env_path(name, default)


#: Stage-2 export: the lab model fine-tuned on real field photos.
FIELD_MODEL_PATH = BACKEND_ROOT / "models" / "exported" / "leafora_densenet121_field.keras"
#: Stage-1 export: the notebook-reproduction lab model.
LAB_MODEL_PATH = BACKEND_ROOT / "models" / "exported" / "leafora_densenet121.keras"


def _default_model_path() -> Path:
    """Prefer the field fine-tuned model; fall back to the lab model."""
    return FIELD_MODEL_PATH if FIELD_MODEL_PATH.is_file() else LAB_MODEL_PATH


def _default_model_version() -> str:
    """Keep the version string honest about which export is loaded.

    The served slot (`FIELD_MODEL_PATH`) holds the joint model v2 as of the
    2026-12-09 swap; the v1 file is kept in `models/exported/previous/`.
    Restoring that backup means copying it back over the served name (or
    setting MODEL_VERSION explicitly in the environment).
    """
    return "leafora-densenet121-joint-v2" if FIELD_MODEL_PATH.is_file() else "leafora-densenet121-v1"


@dataclass(frozen=True)
class Settings:
    # --- ML model -----------------------------------------------------------
    #: Exported Keras model produced by `training/train.py`.
    model_path: Path = field(
        default_factory=lambda: _env_path("MODEL_PATH", _default_model_path())
    )
    #: JSON list with the exact class ordering used during training.
    class_names_path: Path = field(
        default_factory=lambda: _env_path(
            "CLASS_NAMES_PATH", APP_ROOT / "ml" / "class_names.json"
        )
    )
    #: Version string reported by `/api/health` and every prediction.
    model_version: str = field(
        default_factory=lambda: os.getenv("MODEL_VERSION", _default_model_version())
    )

    # --- image input --------------------------------------------------------
    #: Must match training: 256x256 RGB.
    image_size: int = field(default_factory=lambda: int(os.getenv("IMAGE_SIZE", "256")))
    #: How many crops of the uploaded photo are averaged into one answer.
    #: 1 = plain centre view (the old behaviour). 5 = centre + left/right/top/bottom,
    #: which keeps one badly framed real photo from deciding the answer alone.
    #: Costs five forward passes per request instead of one, so it is tunable.
    prediction_views: int = field(
        default_factory=lambda: int(os.getenv("PREDICTION_VIEWS", "5"))
    )
    #: Reject uploads above this size (bytes). 10 MiB by default.
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    )
    allowed_image_types: tuple[str, ...] = ("image/jpeg", "image/png", "image/webp")

    # --- sensors ------------------------------------------------------------
    #: SQLite file that keeps the sensor history across restarts.
    sensor_db_path: Path = field(
        default_factory=lambda: _env_path("SENSOR_DB_PATH", BACKEND_ROOT / "data" / "sensors.db")
    )
    #: How many recent readings the history keeps.
    sensor_history_limit: int = field(
        default_factory=lambda: int(os.getenv("SENSOR_HISTORY_LIMIT", "200"))
    )
    #: JSON Lines file the readings are appended to, so history survives a restart.
    #: Set SENSOR_STORE_PATH to an empty value to keep readings in memory only.
    sensor_store_path: Path | None = field(
        default_factory=lambda: _env_optional_path(
            "SENSOR_STORE_PATH", BACKEND_ROOT / "data" / "readings.jsonl"
        )
    )

    # --- rule-based diagnosis layer ----------------------------------------
    #: Weight of the photo probabilities when symptom answers are supplied.
    diagnosis_image_weight: float = field(
        default_factory=lambda: float(os.getenv("DIAGNOSIS_IMAGE_WEIGHT", "0.6"))
    )
    #: Weight of the symptom checklist when answers are supplied.
    diagnosis_symptom_weight: float = field(
        default_factory=lambda: float(os.getenv("DIAGNOSIS_SYMPTOM_WEIGHT", "0.4"))
    )
    #: Below this photo confidence the answer is reported as uncertain.
    diagnosis_min_confidence: float = field(
        default_factory=lambda: float(os.getenv("DIAGNOSIS_MIN_CONFIDENCE", "0.75"))
    )
    #: Top-1 and top-2 closer than this are not separated.
    #: Measured on 933 field photos: 0.00 answers the same photos as 0.15 at the
    #: same accuracy, so the margin gate no longer refuses anything. Confidence
    #: (above) is doing the whole job. See training/results/decision_layer_sweep.json.
    diagnosis_min_margin: float = field(
        default_factory=lambda: float(os.getenv("DIAGNOSIS_MIN_MARGIN", "0.00"))
    )

    # --- climate prior (sensor history) -------------------------------------
    #: Share of the answer the climate prior may take when readings exist.
    diagnosis_climate_weight: float = field(
        default_factory=lambda: float(os.getenv("DIAGNOSIS_CLIMATE_WEIGHT", "0.2"))
    )
    #: Largest confidence lift the prior may add when it backs the photo.
    diagnosis_climate_bonus: float = field(
        default_factory=lambda: float(os.getenv("DIAGNOSIS_CLIMATE_BONUS", "0.08"))
    )
    #: Readings needed before a climate prior is produced at all.
    climate_min_readings: int = field(
        default_factory=lambda: int(os.getenv("CLIMATE_MIN_READINGS", "3"))
    )
    #: Hours of history kept for the prior; older readings age out.
    climate_window_hours: float = field(
        default_factory=lambda: float(os.getenv("CLIMATE_WINDOW_HOURS", "24"))
    )
    #: How many stored readings the prior may look at.
    climate_max_readings: int = field(
        default_factory=lambda: int(os.getenv("CLIMATE_MAX_READINGS", "200"))
    )
    #: Relative humidity (% RH) counted as leaf wetness.
    climate_wet_humidity: float = field(
        default_factory=lambda: float(os.getenv("CLIMATE_WET_HUMIDITY", "85"))
    )
    #: How strongly the prior pulls a class (0 = no effect).
    climate_strength: float = field(
        default_factory=lambda: float(os.getenv("CLIMATE_STRENGTH", "0.35"))
    )

    # --- API keys (values come from the environment only, never from code) --
    #: Key the mobile app sends in the `X-API-Key` header.
    api_key: str = field(default_factory=lambda: os.getenv("APP_API_KEY", "").strip())
    #: Keys the ESP32 devices send in the `X-Device-Key` header (comma-separated).
    device_api_keys: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            item.strip() for item in os.getenv("SENSOR_API_KEYS", "").split(",") if item.strip()
        )
    )

    # --- server -------------------------------------------------------------
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    #: The port uvicorn is serving on. Reported to devices that ask for it.
    http_port: int = field(default_factory=lambda: int(os.getenv("PORT", "8000")))
    #: UDP port the ESP32 and the app use to find this backend automatically.
    #: Set DISCOVERY_PORT to an empty value to switch the feature off.
    discovery_port: int | None = field(
        default_factory=lambda: _env_optional_port("DISCOVERY_PORT", 8001)
    )
    cors_origins: list[str] = field(
        default_factory=lambda: _env_list(
            "CORS_ORIGINS",
            "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173",
        )
    )


settings = Settings()
