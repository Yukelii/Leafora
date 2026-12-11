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

### Starting it next time (one click)

`start_server.bat` in the project root does that same `cd backend` and
`uvicorn` line for you. Just **double-click it** and keep its window open.
It runs from the project root, so it also works if the folder is moved or the
laptop is restarted. If it says `[ERROR] The virtual environment .venv was
not found`, run the three lines above once.

Two things to know:

- **The server must be running before the ESP32 sends.** If the window is
  closed, the board's readings bounce and it prints `No answer from the
  server (-1)` - that is not a broken board.
- **Restarting the laptop stops it.** After a restart, double-click
  `start_server.bat` again, before you open the app.

Check it is up with <http://localhost:8000/readings>. If the browser says the
page cannot be reached, the server is not running - start it again.

Check it from the PC's own browser first: <http://localhost:8000/docs>
(interactive) or <http://localhost:8000/api/sensors/latest>.

To see the readings as a table and a small soil-moisture line, open
<http://localhost:8000/readings>. It shows the newest 100 readings, newest
first, and refreshes on its own every 30 seconds - handy to screenshot for
Lab Activity 1. Every accepted reading is also appended to
`backend/data/readings.jsonl`, so the history is still there after you restart
the backend.

**You do NOT need to find the PC's IP any more.** The board asks the network
"where is the Leafora backend?" when it joins a Wi-Fi, and the backend on this
PC answers with its own address. That works on every new router or hotspot with
no edit and no re-upload. See Part 4d for what makes it work.

The old hand-typed address still exists as a fallback: if nothing answers the
question, the board uses whatever `SERVER_URL_DEFAULT` in the sketch says, and
you can still type one in the app. It is only needed on a network that blocks
device-to-device traffic (some campus Wi-Fi does).

---

## Part 4 - Point the sketch at your PC

**The Wi-Fi name and password no longer need to be in the sketch at all.**
The app can send them over Bluetooth (Part 4b). `hardware/secrets.h` is only a
first-run default, so a brand new board has something to try before the app
talks to it.

First time only (optional):

1. Copy `hardware/secrets.example.h` to **`hardware/leafora_upload/secrets.h`**
2. Open that file and type your real values:

```cpp
#define WIFI_SSID     "YOUR_WIFI_NAME"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
#define SENSOR_DEVICE_KEY "YOUR_DEVICE_KEY"
```

**The copy must sit inside `hardware/leafora_upload/`, next to
`leafora_upload.ino`.** Arduino only searches the sketch's own folder for
`#include "secrets.h"`. If the file is one folder up, the sketch still
compiles -- but every value falls back to empty, and the board prints
`WARNING: no SENSOR_DEVICE_KEY` while the backend answers **401**.
Both copies stay out of GitHub (see `.gitignore`).

No `secrets.h`? The board still builds and waits for the app to send Wi-Fi
details over Bluetooth.

`SENSOR_DEVICE_KEY` must be the same value as `SENSOR_API_KEYS` in
`backend/.env`. Without it the backend answers **401 Unauthorized** and the
reading is thrown away, so the board would look connected but send nothing.
The Serial Monitor prints `Backend replied 401 - device key missing or wrong`
when that happens.

The backend address is now **saved in the board's flash** (Preferences) and
can be changed from the app, so a new laptop IP no longer needs a new upload:

```cpp
const char* SERVER_URL_DEFAULT = "http://192.168.18.9:8000";   // first-run only
const char* DEVICE_ID          = "leafora-esp32-01";
```

Use your **2.4 GHz** network name. Most ESP32 boards cannot see a 5 GHz-only
network at all, and the failure looks like a wrong password.

---

## Part 4b - Change Wi-Fi from the app over Bluetooth (no upload)

The ESP32 advertises itself as **Leafora-ESP32**. The app's Settings screen has
a **Configure Wi-Fi** card that finds it, sends the new name and password, and
shows the board's answer.

**On the laptop**

1. Install the Bluetooth library once:

```
python -m pip install bleak
```

2. Turn Bluetooth ON. The board must be powered and within a few metres.
3. Start the backend (`start_server.bat`), then start the app.
4. Settings > **ESP32 Wi-Fi setup** > **Configure Wi-Fi**.
5. Type the Wi-Fi name, the password (tap **Show** to check it), and leave the
   **Backend address** as it is - the app fills in this laptop's own address.
6. Tap **Save & Connect**. The status line walks through:

```
Searching for ESP32 -> Connecting to ESP32 -> Waiting for Wi-Fi credentials
-> Connecting to Wi-Fi -> Wi-Fi Connected
```

7. The board saves the details in its own flash and starts posting readings
   within a minute. Pressing **Check status** later asks it again,
   **Forget Wi-Fi** erases the saved details.

**How to test the whole process**

| Test | What you should see |
|---|---|
| Correct name and password | `Wi-Fi Connected`, and the Vitals card numbers change within a minute |
| Wrong password | `Connection Failed` with a hint; the board keeps waiting, nothing is bricked |
| Board off or far away | `Connection Failed - ESP32 not found` after about 8 seconds |
| No Wi-Fi ever saved | the board stays advertised over Bluetooth and waits |
| Router restarted | the board notices, retries every 30 seconds by itself |
| Laptop IP changed | reopen the app; it fills in the new address, tap **Save & Connect** |
| Phone hotspot | **Wi-Fi joined**, then **Wi-Fi Connected** once the backend address is right |
| Right hotspot, wrong backend address | **Wi-Fi OK, server not reachable** plus the address it tried |

**The Wi-Fi password never reaches the backend.** It only travels over the
local Bluetooth link into the board's flash, and the sketch never prints it.

> **Phone note:** this needs an APK built with Bluetooth permissions, which
> this project does not have yet. On the phone the button says so instead of
> failing quietly - use the laptop for Wi-Fi setup for now.

---

## Part 4c - Switching to a phone hotspot (for the presentation)

A hotspot works and **you no longer have to change any address**. The board
joins the hotspot, asks the network where the backend is, and the backend on the
laptop answers with the laptop's new hotspot address by itself.

**1. The backend must be running before you connect.** Double-click
`start_server.bat` and leave its window open. It also opens UDP 8001 in the
firewall, which is the port that makes the automatic finding work. On a
*Public* network (Windows treats a hotspot as Public) run this once in
PowerShell **as Administrator** so nothing is blocked:

```
New-NetFirewallRule -DisplayName "Leafora Backend 8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Any
New-NetFirewallRule -DisplayName "Leafora Discovery 8001" -Direction Inbound -Protocol UDP -LocalPort 8001 -Action Allow -Profile Any
```

**2. In the app:** Settings > **Configure Wi-Fi**

| Field | What to type |
|---|---|
| Wi-Fi name (SSID) | the hotspot name **exactly** - set a simple one like `LeaforaTest` |
| Wi-Fi password | the hotspot password, at least 8 characters |
| Backend address | **leave it alone** - tap **Find backend** and it fills itself in |

Tap **Find backend**, then **Save & Connect**. The app remembers everything, so
the next time it is one tap.

**4. The board's answer tells you which half is wrong:**

| Status in the app | Meaning | Fix |
|---|---|---|
| `Wi-Fi joined` then `Wi-Fi Connected` | both halves work | nothing - readings arrive within a minute |
| `Connection Failed - Network name not found` | board cannot see the hotspot | same name, and 2.4 GHz hotspot only |
| `Connection Failed - Wrong password` | password mismatch | retype it, tap **Show** to check |
| `Wi-Fi OK, server not reachable` | hotspot fine, but no backend answered | the backend window must be open, and the firewall rules from step 1 must exist |

On `server not reachable`, tap **Find backend** in the popup. The board repeats
the search and reports the address it found; the app then uses that address for
the Vitals card as well. If it still finds nothing, the network is blocking
device-to-device traffic - then, and only then, type the address yourself.

**5. Going back to home Wi-Fi** is the same steps: the home name and password,
then **Find backend** again. Nothing else changes.

> **Hotspot tips:** iPhone: Settings > Personal Hotspot > **Maximize
> Compatibility ON** (that makes it 2.4 GHz). Android: Hotspot > **2.4 GHz**
> band. Keep the hotspot screen open - some phones stop it when idle, and the
> laptop may sleep too, which kills the backend.

---

## Part 4d - Why the address now fills itself in

Three small pieces make it work, and they must agree on one number:

| Piece | Where | What it does |
|---|---|---|
| The question | `leafora_upload.ino` | after joining Wi-Fi, broadcasts `LEAFORA-PROBE` to the whole network |
| The answer | `backend/app/net/discovery.py` | listens on UDP **8001** and replies with the HTTP port |
| The reading | both sides | the laptop's IP is taken from the reply packet, never typed |

That is why the backend prints its own address in the Serial Monitor as
`Discovery: backend found at http://...`, and why the app's Vitals card starts
working without you pasting an address anywhere.

If someone sets `DISCOVERY_PORT=` to an empty value in `backend/.env`, the
feature switches off and the old typed-address behaviour comes back.

---

## Part 5 - Upload and watch

Upload, open Serial Monitor at 115200. What you should see:

```
Wi-Fi connected. ESP32 IP: 192.168.1.57
Discovery: backend found at http://192.168.1.10:8000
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

**Bluetooth Wi-Fi setup**

| What you see | What it means |
|---|---|
| `Bluetooth library missing` | Run `python -m pip install bleak` |
| `ESP32 not found` | Board not powered, Bluetooth off, or more than a few metres away |
| Stuck on `Connecting to ESP32` | Another app is still connected to it; close it and press the board's reset |
| `Connection Failed` with a hint | Wrong password, or a 5 GHz-only network. Fix it and tap **Save & Connect** again - nothing is broken |
| Nothing happens on the phone | The phone build needs Bluetooth permissions; use the laptop |
| Works, then stops after hours | The board retries Wi-Fi every 30 seconds; check the router is on the 2.4 GHz band |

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
* Wi-Fi details live in the board's own flash (Preferences, namespace `leafora`).
  Re-flashing the sketch keeps them; the app can overwrite them any time.
* The BLE protocol is plain text lines (see `frontend/frontend/ble_wifi.py`).
  Adding a field later means adding one `key=value` line on both sides.
* **Never** printed by the board: the Wi-Fi password. Serial Monitor shows the
  Wi-Fi name and the backend URL only.
