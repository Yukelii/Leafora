# Connecting the ESP32 to Leafora

Step by step, from parts on the table to a reading the backend accepts.

The board talks to the backend over your home Wi-Fi, so the PC, the phone and
the ESP32 must all be on the same network.

---

## Part 1 - Parts and wiring

| Sensor | Sensor pin | ESP32 pin |
|---|---|---|
| Capacitive soil | VCC | 3V3 (never 5V) |
| Capacitive soil | GND | GND |
| Capacitive soil | AOUT | GPIO 34 |
| DHT11 (3-pin) | VCC / + | 3V3 |
| DHT11 (3-pin) | DATA / OUT / S | GPIO 21 |
| DHT11 (3-pin) | GND / - | GND |

GPIO 34 is input-only with no internal pull-up, which is exactly what an analog
sensor pin wants. Avoid GPIO 12, 15, 2 and 5 for the DHT11 - those are boot
pins and the board may fail to start with a sensor pulling on them.

---

## Part 2 - Check the parts first (no Wi-Fi)

1. Install the two libraries in Arduino IDE: **DHT sensor library** (Adafruit)
   and **Adafruit Unified Sensor**.
2. Open `hardware/component_test/component_test.ino`.
3. Tools > Board = **ESP32 Dev Module**, Tools > Port = the COM port that
   appeared when you plugged the board in.
4. Upload, then open **Serial Monitor at 115200 baud**.

A healthy result looks like this:

```
----- SOIL MOISTURE -----
Raw ADC: 2580
Soil Moisture: 3.3%
----- DHT11 SENSOR -----
Temperature: 29.4 C
Humidity: 68.0%
```

Write down your own two soil numbers: the raw value **in dry air** and the raw
value **in a glass of water**. Those become `SOIL_DRY_VALUE` and
`SOIL_WET_VALUE` in the upload sketch. The defaults (2600 / 1100) are only a
starting guess - every sensor differs.

If the DHT11 says `FAILED TO READ`, fix the DATA wire before going further.

---

## Part 3 - Start the backend on your PC

Run these from the **project root** (`Leafora`), not from inside `backend`.
The commands below work even when PowerShell blocks script activation
("running scripts is disabled on this system") - they call the venv's Python
directly instead of activating it.

```
cd C:\Users\tumag\OneDrive\Documents\leafora\Leafora
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

If you would rather activate the venv the normal way, allow it once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and then use
`.venv\Scripts\Activate.ps1`.

`--host 0.0.0.0` matters: with the default `127.0.0.1` the ESP32 can reach
nothing and you will chase a Wi-Fi problem that is not there.

Leave that terminal open - the backend stops the moment you close it.

Check it from the PC's own browser first: <http://localhost:8000/docs>
(interactive) or <http://localhost:8000/api/sensors/latest>.

To see the readings as a table and a small soil-moisture line, open
<http://localhost:8000/readings>. It shows the newest 100 readings, newest
first, and refreshes on its own every 30 seconds - handy to screenshot for
Lab Activity 1. Every accepted reading is also appended to
`backend/data/readings.jsonl`, so the history is still there after you restart
the backend.

Then find the PC's local IP address:

```
ipconfig
```

Look under the Wi-Fi adapter for **IPv4 Address**.
On this PC it is **192.168.18.9**, and the sketch is already set to it.
It changes whenever you join a different Wi-Fi router - edit the sketch and upload again.
If the router gives you a different address later, edit `SERVER_URL` in
the sketch and upload again.

---

## Part 4 - Point the sketch at your PC

**Your Wi-Fi name and password are no longer inside the sketch.**
They live in `hardware/secrets.h`, which git ignores, so your home
password never lands on GitHub.

First time only:

1. Copy `hardware/secrets.example.h` to `hardware/secrets.h`
2. Open `hardware/secrets.h` and type your real values:

```cpp
#define WIFI_SSID     "YOUR_WIFI_NAME"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
```

Then edit the server line in `hardware/leafora_upload/leafora_upload.ino`:

```cpp
const char* SERVER_URL = "http://192.168.18.9:8000";     // this PC - already set
const char* DEVICE_ID  = "leafora-esp32-01";
```

Use your **2.4 GHz** network name. Most ESP32 boards cannot see a 5 GHz-only
network at all, and the failure looks like a wrong password.

If you upload without `hardware/secrets.h`, the build stops with a clear
message telling you to create it - it will not fail silently.

---

## Part 5 - Upload and watch

Upload, open Serial Monitor at 115200. What you should see:

```
Wi-Fi connected. ESP32 IP: 192.168.1.57
----- READING -----
Soil raw ADC: 1240  |  Soil moisture: 90.7%
Temperature: 29.4 C  |  Humidity: 68.0%
POST http://192.168.1.10:8000/api/sensors
Body: {"device_id":"leafora-esp32-01","soil_moisture":90.7,"temperature":29.4,"humidity":68.0}
Backend replied 201 CREATED - reading stored.
```

And in the backend terminal, a line appears:

```
INFO app.services.sensor_service: Sensor reading accepted: device=leafora-esp32-01
```

That pair of lines is the whole connection. Nothing else to prove.

---

## Part 6 - See the readings in the phone app

The Vitals card now reads the real sensor instead of making numbers up:

1. In `frontend/frontend/dummy_sensors.py` the line is already
   `USE_DUMMY_SENSORS = False`, so live mode is on.
2. In `frontend/frontend/api_client.py`, `API_BASE_URL` is already set to
   `http://192.168.18.9:8000` - the same address as the sketch. If your
   router hands out a new address later, change it in **both** places.
3. Start the app from the `frontend/frontend` folder and do one plant scan.
4. The Vitals card refreshes **every minute** from `/api/sensors/latest`.

If the ESP32 is not sending, the card shows **No reading yet** (nothing has
arrived) or **Sensor node offline** (the backend could not be reached). Both
messages are honest - they are not errors in the app.

---

## Part 7 - Confirm the backend kept it

Open <http://localhost:8000/api/sensors/latest> in the browser. You should get:

```json
{"device_id":"leafora-esp32-01","timestamp":"...","reading":{...}}
```

A `404 NO_SENSOR_DATA` means nothing arrived yet.

---

## Part 8 - Running it from 4 AA batteries

Yes, 4 rechargeable AA cells work. Four NiMH cells give **4.8 V**, which is
enough for the board's own 3.3 V regulator to keep running.

**The rule: the battery goes into `VIN` (or the pin printed `5V`), never into
`3V3`.** 4.8 V pushed into the 3.3 V pin destroys the ESP32 and both sensors.

| From | To |
|---|---|
| Battery case **red (+)** | ESP32 **VIN** (or `5V`, whichever your board prints) |
| Battery case **black (-)** | ESP32 **GND** |
| ESP32 **3V3** | breadboard `+` rail (unchanged) |
| ESP32 **GND** | breadboard `-` rail (unchanged) |

The breadboard rails stay exactly as they are. The battery does **not** go on
the rail - it feeds the input side of the board, and the board's own 3.3 V
output keeps feeding the rail. Nothing else moves.

Add a **switch in the red wire** so you can turn it off, and put one
**470-1000 uF electrolytic capacitor between VIN and GND** (mind the polarity:
the striped leg is negative). Wi-Fi bursts draw short spikes and without that
capacitor the board browns out and reboots in the middle of a send.

Good practice:

* **Unplug the USB cable when running on batteries**, and run on USB when you
  upload. Do not leave both connected.
* NiMH cells are 1.2 V each, so fully charged they read about 5.5 V and empty
  about 4.0 V. Below roughly 4.4 V the regulator cannot hold 3.3 V and the
  board restarts in a loop - recharge at that point.
* Charge the four cells **outside** the circuit, all four together, same brand
  and same age. Never mix a charged cell with a flat one.
* Expected life with 60-second posting: about **6-10 hours** on 2000 mAh cells.
  The Wi-Fi transmit is the greedy part, not the sensors.
* If you need days instead of hours, the honest fix is a small DC-DC buck
  module set to 3.3 V feeding `3V3`, or light sleep between sends - not more
  AA cells.

---

## What the backend accepts, and why

The endpoint is strict: unknown fields are rejected, so a typo in the JSON
gives a 422 and the reading is thrown away.

| Field | Rule |
|---|---|
| `device_id` | text, 1-64 characters, not blank |
| `soil_moisture` | number 0-100 |
| `temperature` | number -40 to 85 |
| `humidity` | number 0-100 |
| `pressure` | optional, 300-1100 (the DHT11 has none, so send nothing) |
| `timestamp` | optional, must include a timezone; leave it out and the server stamps UTC |

The upload sketch sends only the first four fields and lets the server stamp
the time. That is why there is no clock module in the parts list.

---

## Troubleshooting

| What you see | What it means |
|---|---|
| `Wi-Fi FAILED` | Wrong name or password, or a 5 GHz-only network |
| `No answer from the server` | `SERVER_URL` IP is wrong, backend not running, or Windows Firewall is blocking port 8000 |
| `Backend replied HTTP 422` | A field was out of range or misspelled - read the reply, it names the field |
| `Backend replied HTTP 404` | The URL path is wrong; it must end in `/api/sensors` |
| Soil always 0% or 100% | Calibration numbers are off; redo Part 2 |
| Soil moisture jumps around | Leave the sensor in the soil for a while; the first readings are noisy |
| Board reboots every few seconds on battery | Battery too flat, or no capacitor across VIN and GND |
| Board dead after wiring the battery | Battery was connected to `3V3` instead of `VIN` |

Windows Firewall: the first time the backend listens, Windows asks whether to
allow Python. Choose **Private networks** and allow it. If you dismissed that
popup, allow Python in Windows Defender Firewall settings for private networks.

### Already done on this PC

A firewall rule named **Leafora Backend 8000** is already created here: it
allows inbound **TCP port 8000** on the **Private** profile. That is why the
ESP32 can reach the backend now.

To check it:

```
netsh advfirewall firewall show rule name="Leafora Backend 8000"
```

To remove it again later:

```
netsh advfirewall firewall delete rule name="Leafora Backend 8000"
```

Creating it needs an Administrator prompt. A normal terminal reports
`Access is denied` - that is Windows protecting a system setting, not a
mistake in the command.

One more thing the rule does not cover: if you ever switch the Wi-Fi network
from **Private** to **Public**, the rule stops applying. Keep the home network
set to Private.

---

## Notes for the group

* The backend keeps readings **in RAM only** (a development buffer, 200 readings,
  cleared on restart). It is not a database yet.
* Units are still "working assumptions" in `backend/app/schemas/sensor.py`.
  Now that the parts are known, those comments can be made final.
