"""Read-only history endpoint: GET /api/sensors/history.

Returns the newest stored readings, oldest first, each with its plain-language
interpretation. Nothing is written here. The existing collection endpoints in
sensors.py are not changed.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_sensor_service, require_app_key
from app.decision.interpretation import reading_with_interpretation
from app.services.sensor_service import SensorService, is_stale

router = APIRouter(tags=["sensors"])


@router.get(
    "/sensors/history",
    summary="Recent sensor readings with a plain-language interpretation",
    dependencies=[Depends(require_app_key)],
    responses={401: {"description": "Missing or invalid API key"}},
)
def sensor_history(
    limit: int = Query(default=20, ge=1, le=100),
    service: SensorService = Depends(get_sensor_service),
) -> dict:
    """The newest ``limit`` readings, oldest first.

    Readings older than an hour are marked stale and every measurement in them
    is shown as Unavailable, so an old reading is never read as current.
    """
    now = datetime.now(timezone.utc)
    items = []
    for reading in service.recent(limit=limit):
        stale = is_stale(reading)
        items.append(reading_with_interpretation(reading, stale=stale))
    return {"count": len(items), "generated_at": now.isoformat(), "readings": items}
