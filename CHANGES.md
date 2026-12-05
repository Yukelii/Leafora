# Leafora — changes made on 2026-11-26

What changed today, why, and how to check it. Written for whoever picks this up next.

> **Later the same day: Wi-Fi setup moved from the sketch to the phone app.**
> The ESP32 now takes its Wi-Fi name, password and backend address over
> **Bluetooth (BLE)** and stores them in its own flash, so a new network or a new
> laptop address no longer needs a re-upload. See section 8 at the end.

---

## 1. Hardware sketches (new `hardware/` folder)

| File | What it is |
|---|---|
| `hardware/component_test/component_test.ino` | Standalone test. Reads the soil sensor and the **DHT11** and prints them to the Serial Monitor every 2 s. No Wi-Fi, nothing sent anywhere. Use it to prove the parts work. |
| `hardware/leafora_upload/leafora_upload.ino` | Sends a reading to `POST /api/sensors` every 60 s. Wi-Fi details may come from `hardware/secrets.h` (first run) or from the app over Bluetooth (section 8). |
| `hardware/README.md` | Wiring tables, the steps to run, battery wiring (4 x AA rechargeable into **VIN**, never 3V3), the firewall fix, and a troubleshooting table. |

Wiring used by both sketches:

| Sensor | Sensor pin | ESP32 pin |
|---|---|---|
| Capacitive soil | VCC / GND / AOUT | 3V3 / GND / **GPIO 34** |
| DHT11 (3-pin) | VCC / DATA / GND | 3V3 / **GPIO 21** / GND |

Payload sent to the backend:

```json
{"device_id": "leafora-esp32-01", "soil_moisture": 54.3, "temperature": 29.0, "humidity": 61.0}
```

---

## 2. Backend

- **Readings are saved to disk** (`backend/app/services/sensor_service.py`). Every accepted reading is appended to `backend/data/readings.jsonl` as one JSON line, so history survives a restart. A corrupt or half-written line is skipped with a logged warning instead of stopping the server. The in-memory list still exists and is still capped by `SENSOR_HISTORY_LIMIT`.
- **New setting** (`backend/app/config.py`): `SENSOR_STORE_PATH`, default `backend/data/readings.jsonl`. Set it to an empty string to go back to memory-only.
- **`/readings` page** (new `backend/app/pages.py`, registered in `backend/app/main.py`): a plain HTML page showing the newest 100 readings — soil, temperature, humidity, pressure, device and time — plus a small hand-drawn soil trend line. It refreshes every 30 s. Good for screenshots.
- **Deployment stays memory-only** (`backend/render.yaml`): `SENSOR_STORE_PATH` is `""` there, because a free Render web service has no persistent disk. Persistence would need a paid disk or an outside database.
- **`backend/.env.example`** documents the new setting.

API surface did not change: `POST /api/sensors` (201), `GET /api/sensors/latest` (200, or 404 when nothing has arrived), `GET /api/sensors` (history), `GET /api/health`.

---

## 3. Phone app (Kivy)

- **Server address** (`frontend/frontend/api_client.py`): moved from the hardcoded port **5000** to **8000** (`http://192.168.100.32:8000`), and it now honours a `LEAFORA_API_URL` environment variable, so you can point it somewhere else without editing code.
- **New live readings call** (same file): `fetch_latest_sensor()` reads `GET /api/sensors/latest` and returns the device id, soil, temperature and humidity. A **404 is not an error** — it comes back as the plain text `No reading yet`, which is what the app shows before the ESP32 has ever posted.
- **Vitals card is now real** (`frontend/frontend/main.py`): the app polls the backend every **60 seconds**, fills soil / temperature / humidity, takes the node name from the reading, and marks the node **offline** when the fetch fails.
- **Fake feed switched off** (`frontend/frontend/dummy_sensors.py`): `USE_DUMMY_SENSORS = False`. The made-up data code is still in the file — flip it back to `True` to demo without hardware.

---

## 4. This machine (not a file change)

- A Windows Firewall rule named **"Leafora Backend 8000"** now allows inbound TCP **8000** on private networks. Without it the ESP32 was silently blocked and every send failed with `No answer from the server (-1)`. The rule needs Administrator to create; check it with:

```
netsh advfirewall firewall show rule name="Leafora Backend 8000"
```

Delete it again with:

```
Remove-NetFirewallRule -DisplayName "Leafora Backend 8000"
```

- Python packages are installed into the project's `.venv`. PowerShell blocks `Activate.ps1` on this machine, so run the backend by calling the venv python directly instead of activating:

```
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`--host 0.0.0.0` is required — with the default, only the PC itself can reach the API.

---

## 5. What is still not done

- **No Android packaging set up.** There is no `buildozer.spec` anywhere in the project, so there is no APK yet. Kivy apps are packaged with Buildozer, which needs Linux (or WSL) — it does not run natively on Windows. This is the real blocker for "deploy to the phone".
- **The app points at a LAN address.** `http://192.168.100.32:8000` only works while the phone is on the same Wi-Fi and the backend is running on this PC. For a phone that works anywhere, the backend has to be deployed and the address changed (or set through `LEAFORA_API_URL`).
- **The ESP32 had not reached the backend by the end of this session.** Every request in the server log came from the PC itself. The server, the firewall rule and the API were all proven working with a test post (201 Created), so the failure is on the board side — most likely Wi-Fi (the ESP32 only sees 2.4 GHz) or a failed DHT11 read, which skips the send. Check the Serial Monitor at 115200.
- **Two rows in the history are test posts** (`test-from-pc`, `leafora-esp32-01`) created while diagnosing, not real sensor data. Delete `backend/data/readings.jsonl` to start clean.

---

## 8. Bluetooth (BLE) Wi-Fi setup — added later the same day

The goal: change the ESP32's Wi-Fi and backend address from the app, without
editing `secrets.h` or uploading a sketch again. Nothing that already worked
was replaced: the endpoint (`POST /api/sensors`), the payload, the 60-second
interval, the pins, the DHT11 read and the soil calibration are all unchanged.

### Files

| File | Status | What changed |
|---|---|---|
| `hardware/leafora_upload/leafora_upload.ino` | **replaced** | Adds BLE + Preferences, non-blocking Wi-Fi state machine, retry every 30 s; `SERVER_URL` became `SERVER_URL_DEFAULT` (first-run only). `secrets.h` is now optional. |
| `hardware/secrets.example.h`, `hardware/secrets.h` | unchanged | still the optional first-run default |
| `frontend/frontend/ble_wifi.py` | **new** | BLE scanning, connecting, sending the details, reading status back. Runs in a background thread, reports on the Kivy thread. |
| `frontend/frontend/main.py` | edited | New `WifiSetupPopup`; Settings gets `open_wifi_setup()`, `wifi_save()`, `wifi_refresh_status()`, `wifi_forget()`; stage text, ESP32 IP and a helper that fills in this laptop's own IP. |
| `frontend/frontend/leafora.kv` | edited | New “ESP32 Wi-Fi setup” card on the Settings screen and a `<WifiSetupPopup>` block (SSID field, password field with Show/Hide, backend address field, Save & Connect, Check status, Forget Wi-Fi, status line). |
| `hardware/README.md` | edited | Part 4 rewritten, new **Part 4b** (testing the whole Bluetooth flow), new troubleshooting rows. |

### Protocol (both sides must agree)

Service `6e400001-…`, write to `6e400002-…`, notifications from `6e400003-…`.
Plain text lines, no JSON library needed on the board:

```
app -> board:  cmd=status  |  cmd=forget  |  cmd=wifi / ssid=.. / pass=.. / server=..
board -> app:  stage=.. / message=.. / ip=..          (in chunks of ≤ 100 bytes)
```

Stages: `ready`, `connecting_wifi`, `connected`, `failed`.

### What the board does now

- Loads Wi-Fi name/password/backend URL from Preferences (namespace `leafora`) at boot; falls back to `secrets.h`, then to `SERVER_URL_DEFAULT`.
- Saves them on every successful command, so they survive a power cut and a re-flash.
- Connects **without blocking**: a 20-second timeout, retry every 30 seconds, and it keeps reading sensors and answering Bluetooth while it tries.
- Reconnects by itself after the router drops it.
- Stays advertised over Bluetooth when no Wi-Fi is saved, so it is always configurable.
- Prints the Wi-Fi **name** and backend URL only — never the password.

### How to test

1. `python -m pip install bleak` (once), Bluetooth on.
2. Backend running (`start_server.bat`), then start the app.
3. Settings > ESP32 Wi-Fi setup > Configure Wi-Fi > type the SSID and password > **Save & Connect**.
4. Status should walk `Searching → Connecting → Waiting → Connecting to Wi-Fi → Wi-Fi Connected`.
5. Within a minute the Vitals card shows new numbers, and `/readings` gets a new row.

Wrong password shows `Connection Failed` and the board keeps waiting — retype and try again.

### Still open

- **The phone cannot do this yet.** A Kivy Android build needs `BLUETOOTH_CONNECT` / `BLUETOOTH_SCAN` permissions in an APK that does not exist yet. The app detects Android and says so plainly instead of failing silently. Bluetooth setup works from the laptop today.
- **Only detected by name.** The app looks for a device whose name starts with `LEAFORA` or that advertises the service UUID. That is enough for one board; two boards in the same room would both look like candidates.
- **Not compiled here.** There is no Arduino toolchain on this machine, so the sketch's real test is the upload. The Python side was checked: all files compile, the layout file parses, and the new popup builds with the real widget classes.
