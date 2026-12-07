"""Plain HTML pages for the browser.

`/readings` is a small screen for the demo: it shows the newest ESP32 readings
in a table, with a tiny soil-moisture line so you can see the trend at a glance.

It is a convenience page, not part of the API contract: /docs and /api/... stay
exactly as they are. Everything shown here comes from the same development
buffer the mobile app reads, so the numbers always agree.
"""

from __future__ import annotations

from datetime import datetime
from html import escape

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.services.sensor_service import SensorService, is_stale

router = APIRouter(tags=["pages"])

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="30">
<title>Leafora readings</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{
    margin: 0; padding: 1.25rem;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: #0f1a14; color: #e8f0ea;
  }}
  h1 {{ font-size: 1.15rem; margin: 0 0 .25rem; font-weight: 600; }}
  .sub {{ color: #9cb3a4; font-size: .85rem; margin-bottom: 1.25rem; }}
  .card {{
    background: #16241c; border: 1px solid #26392e; border-radius: .75rem;
    padding: 1rem; margin-bottom: 1rem;
  }}
  .row {{ display: flex; flex-wrap: wrap; gap: .75rem 1.75rem; }}
  .stat b {{ display: block; font-size: 1.35rem; font-variant-numeric: tabular-nums; }}
  .stat span {{ color: #9cb3a4; font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .9rem; }}
  th, td {{ padding: .45rem .5rem; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  thead th {{ color: #9cb3a4; font-weight: 500; border-bottom: 1px solid #26392e; }}
  tbody tr + tr td {{ border-top: 1px solid #1e2e26; }}
  td {{ font-variant-numeric: tabular-nums; }}
  .empty {{ color: #9cb3a4; }}
  .warn {{ color: #f5b942; }}
  svg {{ display: block; width: 100%; height: 80px; }}
  footer {{ color: #6f8a7c; font-size: .78rem; margin-top: 1rem; }}
</style>
</head>
<body>
<h1>Leafora readings</h1>
<div class="sub">Newest first &middot; refreshes every 30 s &middot; <a href="/docs" style="color:#8fd6ab">API docs</a></div>

<div class="card">
  <div class="row">{stats}</div>
</div>

<div class="card">
  {chart}
</div>

<div class="card">
  {table}
</div>

<footer>{count} reading(s) held &middot; file {store}</footer>
</body>
</html>
"""


def _fmt(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "&ndash;"
    return f"{value:.{digits}f}"


def _clock(timestamp: datetime) -> str:
    """Local time, short. The app stores UTC; the reader wants their own clock."""
    return timestamp.astimezone().strftime("%H:%M:%S")


def _sparkline(readings: list) -> str:
    """A small soil-moisture line. Drawn by hand so the page needs no scripts."""
    values = [reading.soil_moisture for reading in readings]
    if len(values) < 2:
        return '<p class="empty">Need two readings to draw a line yet.</p>'

    low, high = min(values), max(values)
    span = high - low or 1.0
    width, height, pad = 1000.0, 80.0, 6.0
    step = width / (len(values) - 1)
    points = " ".join(
        f"{index * step:.1f},{pad + (1 - (value - low) / span) * (height - 2 * pad):.1f}"
        for index, value in enumerate(values)
    )
    return (
        f'<svg viewBox="0 0 {width:.0f} {height:.0f}" preserveAspectRatio="none" '
        'role="img" aria-label="Soil moisture trend">'
        f'<polyline points="{points}" fill="none" stroke="#8fd6ab" '
        'stroke-width="3" stroke-linejoin="round" />'
        "</svg>"
        f'<p class="empty">Soil moisture, oldest to newest &middot; low {low:.1f} % '
        f'&middot; high {high:.1f} %</p>'
    )


def _table(readings: list) -> str:
    if not readings:
        return (
            '<p class="empty">No readings yet. Reset the ESP32, or post one to '
            '<code>POST /api/sensors</code>.</p>'
        )

    rows = []
    for reading in reversed(readings):
        rows.append(
            "<tr>"
            f"<td>{_clock(reading.timestamp)}</td>"
            f"<td>{_fmt(reading.soil_moisture)}</td>"
            f"<td>{_fmt(reading.temperature)}</td>"
            f"<td>{_fmt(reading.humidity)}</td>"
            f"<td>{_fmt(reading.pressure)}</td>"
            f"<td>{escape(reading.device_id)}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Time</th><th>Soil %</th><th>Temp &deg;C</th>"
        "<th>Humid %</th><th>hPa</th><th>Device</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _stats(readings: list) -> str:
    if not readings:
        return '<p class="empty">Waiting for the first reading.</p>'

    newest = readings[-1]
    stale = is_stale(newest)
    age_note = (
        ' <span class="warn">(older than an hour &mdash; is the board on?)</span>'
        if stale
        else ""
    )
    return "".join(
        [
            '<div class="stat"><b>', f"{newest.soil_moisture:.1f} %", "</b><span>Soil</span></div>",
            '<div class="stat"><b>', f"{newest.temperature:.1f} &deg;C", "</b><span>Temp</span></div>",
            '<div class="stat"><b>', f"{newest.humidity:.1f} %", "</b><span>Humid</span></div>",
            '<div class="stat"><b>', _clock(newest.timestamp), "</b><span>Last seen",
            age_note, "</span></div>",
        ]
    )


def render_readings_page(service: SensorService, store_path: str) -> str:
    readings = service.recent(limit=100)
    return _PAGE.format(
        stats=_stats(readings),
        chart=_sparkline(readings),
        table=_table(readings),
        count=service.count,
        store=escape(store_path),
    )


@router.get("/readings", response_class=HTMLResponse, include_in_schema=False)
def readings_page(request: Request) -> HTMLResponse:
    """Every reading the backend currently holds, newest first."""
    service: SensorService = request.app.state.sensor_service
    store_path = str(getattr(request.app.state, "sensor_store_label", "in memory only"))
    return HTMLResponse(
        render_readings_page(service, store_path),
        headers={"Cache-Control": "no-store"},
    )
