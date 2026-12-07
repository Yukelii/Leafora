"""Sensor history, stored in a SQLite database file.

Each accepted ESP32 reading is saved as one row in a small SQLite file on the
server (the path comes from `SENSOR_DB_PATH`, default `backend/data/sensors.db`).
The file is created automatically and survives a restart. Only the newest
``history_limit`` rows are kept; older rows are removed.

Pass ``":memory:"`` as the path for tests, so no file is written.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from pathlib import Path
from threading import Lock

from app.schemas.sensor import SensorReading

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sensor_readings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id     TEXT    NOT NULL,
    soil_moisture REAL    NOT NULL,
    temperature   REAL    NOT NULL,
    humidity      REAL    NOT NULL,
    pressure      REAL,
    timestamp     TEXT    NOT NULL
)
"""


class SensorService:
    """Stores readings in SQLite and returns them as `SensorReading` objects."""

    def __init__(self, db_path: str | Path = ":memory:", history_limit: int = 200) -> None:
        self._limit = max(1, history_limit)
        self._lock = Lock()
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # One connection shared by all requests; the lock keeps access one at a time.
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def record(self, reading: SensorReading) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO sensor_readings "
                "(device_id, soil_moisture, temperature, humidity, pressure, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    reading.device_id,
                    reading.soil_moisture,
                    reading.temperature,
                    reading.humidity,
                    reading.pressure,
                    reading.timestamp.isoformat(),
                ),
            )
            # Keep only the newest `history_limit` rows.
            self._conn.execute(
                "DELETE FROM sensor_readings WHERE id NOT IN "
                "(SELECT id FROM sensor_readings ORDER BY id DESC LIMIT ?)",
                (self._limit,),
            )
            self._conn.commit()
        logger.info(
            "Sensor reading accepted: device=%s timestamp=%s",
            reading.device_id,
            reading.timestamp.isoformat(),
        )

    def _append_to_store(self, reading: SensorReading) -> None:
        """Add one line to the store. Called with the lock held.

        Saving is a convenience: if the disk refuses (permissions, full drive),
        the reading is still accepted and still visible through the API.
        """
        path = self._store_path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(reading.model_dump_json() + "\n")
        except OSError as exc:
            logger.warning("Could not save reading to %s: %s", path, exc)

    # -- reading -----------------------------------------------------------
    def latest(self) -> SensorReading | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return _to_reading(row) if row is not None else None

    def recent(self, limit: int = 20) -> list[SensorReading]:
        """The newest ``limit`` readings, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT ?",
                (max(0, limit),),
            ).fetchall()
        return [_to_reading(row) for row in reversed(rows)]

    def clear(self) -> None:
        """Empty the in-memory buffer. The saved file is deliberately untouched."""
        with self._lock:
            self._conn.execute("DELETE FROM sensor_readings")
            self._conn.commit()

    @property
    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM sensor_readings").fetchone()[0]


def _to_reading(row: sqlite3.Row) -> SensorReading:
    return SensorReading(
        device_id=row["device_id"],
        soil_moisture=row["soil_moisture"],
        temperature=row["temperature"],
        humidity=row["humidity"],
        pressure=row["pressure"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
    )


def is_stale(reading: SensorReading, max_age_seconds: int = 3600) -> bool:
    """True when a reading is older than ``max_age_seconds``."""
    age = (datetime.now(reading.timestamp.tzinfo) - reading.timestamp).total_seconds()
    return age > max_age_seconds
