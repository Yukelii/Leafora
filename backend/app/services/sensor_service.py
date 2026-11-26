"""Sensor processing.

The backend is intentionally stateless in production. A real deployment has no
place to keep the user's data, and the user's data belongs in the mobile app's
local SQLite database.

For development and for the live "latest reading" endpoint, readings are kept in
a small in-process ring buffer. This is marked DEVELOPMENT-ONLY: it is NOT the
production database.

When a store path is given, each accepted reading is also appended to a JSON
Lines file, and the file is read back on startup. That keeps the demo history
alive across restarts (and survives a laptop being closed overnight) without
adding a database dependency. The file is append-only by design: it is a
development log, not a table, so nothing rewrites or truncates it silently.
"""

from __future__ import annotations

import logging
from collections import deque
from datetime import datetime
from pathlib import Path
from threading import Lock

from app.schemas.sensor import SensorReading

logger = logging.getLogger(__name__)


class SensorService:
    """Keeps the most recent readings in memory, and mirrors them to a file."""

    def __init__(self, history_limit: int = 200, store_path: Path | None = None) -> None:
        self._readings: deque[SensorReading] = deque(maxlen=max(1, history_limit))
        self._lock = Lock()
        self._store_path = store_path
        if store_path is not None:
            self._load_store(store_path)

    # -- startup ------------------------------------------------------------
    def _load_store(self, path: Path) -> None:
        """Read back the readings saved by earlier runs.

        A half-written or hand-edited line must never stop the server from
        starting, so each line is parsed on its own and a bad one is skipped.
        """
        if not path.is_file():
            logger.info("No saved readings yet at %s", path)
            return

        loaded = 0
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        reading = SensorReading.model_validate_json(line)
                    except Exception:  # noqa: BLE001 - any bad line is just skipped
                        logger.warning(
                            "Skipping unreadable reading at %s line %d", path, line_number
                        )
                        continue
                    self._readings.append(reading)
                    loaded += 1
        except OSError as exc:
            logger.warning("Could not read saved readings from %s: %s", path, exc)
            return

        logger.info("Loaded %d saved sensor readings from %s", loaded, path)

    # -- writing ------------------------------------------------------------
    def record(self, reading: SensorReading) -> None:
        with self._lock:
            self._readings.append(reading)
            self._append_to_store(reading)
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
            return self._readings[-1] if self._readings else None

    def recent(self, limit: int = 20) -> list[SensorReading]:
        """Up to ``limit`` newest readings, oldest first."""
        with self._lock:
            return list(self._readings)[-limit:]

    def clear(self) -> None:
        """Empty the in-memory buffer. The saved file is deliberately untouched."""
        with self._lock:
            self._readings.clear()

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._readings)


def is_stale(reading: SensorReading, max_age_seconds: int = 3600) -> bool:
    """True when a reading is older than ``max_age_seconds``."""
    age = (datetime.now(reading.timestamp.tzinfo) - reading.timestamp).total_seconds()
    return age > max_age_seconds
