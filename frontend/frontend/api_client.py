"""Bridge between the Kivy front end and the Flask back end.

Your groupmate only needs to match this contract:

    POST  {API_BASE_URL}/api/scan
    form-data: image=<jpg file>
    returns JSON, e.g.:
        {"diagnosis": "Early Blight", "confidence": 0.88}

Change API_BASE_URL to the IP of the PC/server running the backend
(phone and PC must be on the same Wi-Fi, e.g. http://192.168.1.10:8000).
You can also override it without editing this file, by setting the
LEAFORA_API_URL environment variable before launching the app.
"""
import os
import socket
import threading

from kivy.clock import Clock
from kivy.utils import platform


def _read_env_files():
    """Load settings the app needs from a plain .env file.

    Two places are tried, in order, and an already-set environment variable
    always wins: backend/.env (the same file the server reads, so the app key
    cannot drift out of sync) and a .env sitting next to this file. Without
    this the app sent an empty X-API-Key and every protected call answered 401.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.dirname(os.path.dirname(here)), 'backend', '.env'),
        os.path.join(here, '.env'),
    ]
    for path in candidates:
        try:
            with open(path, 'r', encoding='utf-8') as handle:
                for line in handle:
                    line = line.strip()
                    if not line or line.startswith('#') or '=' not in line:
                        continue
                    name, value = line.split('=', 1)
                    name = name.strip().lstrip('\ufeff')
                    if name:
                        os.environ.setdefault(name, value.strip().strip('"').strip("'"))
        except OSError:
            continue


_read_env_files()


def usable_lan_ip(ip):
    """Can another device on the Wi-Fi actually reach this address?

    Windows gives this laptop several IPv4 addresses and only one of them is on
    the real Wi-Fi. The rest belong to hidden virtual adapters: WSL (Hyper-V),
    Docker, a VPN tunnel, or a '169.254.' link-local one. They answer when tested
    on the laptop itself, so the mistake only shows up later, as a phone and an
    ESP32 that join the same Wi-Fi and then cannot reach the backend at all.
    Loopback and link-local are therefore always refused, and the caller falls
    back to the address the backend reports about itself (see discover_backend).
    """
    ip = (ip or '').strip()
    if not ip:
        return ''
    if ip.startswith('127.'):          # a loopback address never leaves the PC
        return ''
    if ip.startswith('169.254.'):      # link-local: a card that never got an address
        return ''
    return ip


def url_is_reachable_lan(url):
    """True when a saved backend URL points at an address other devices can reach.

    Used to throw away a remembered address that came from another Wi-Fi network
    or from a virtual card (WSL, Docker, VPN), instead of letting every request
    to the Vitals card fail against it.
    """
    from urllib.parse import urlsplit
    try:
        host = urlsplit((url or '').strip()).hostname or ''
    except ValueError:
        return False
    if not host:
        return False
    return bool(usable_lan_ip(host))


def _lan_ip():
    """This machine's LAN address, so the app follows the laptop when its IP changes."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.5)
        sock.connect(('8.8.8.8', 80))      # nothing is sent, this only picks the route
        ip = sock.getsockname()[0]
        sock.close()
        return usable_lan_ip(ip)
    except Exception:
        return ''


#: UDP port the backend answers "where are you?" probes on.
#: Must match DISCOVERY_PORT in backend/app/net/discovery.py.
DISCOVERY_PORT = 8001
DISCOVERY_PROBE = b"LEAFORA-PROBE"
DISCOVERY_REPLY = "LEAFORA-PORT="


def discover_backend(timeout=2.0):
    """Broadcast the probe and return 'http://<laptop>:<port>', or ''.

    The laptop's address changes with every Wi-Fi network. Instead of asking the
    user to read it off the laptop and type it in, the backend answers this
    probe with its port, and its IP comes from the reply packet itself.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(timeout)
            sock.sendto(DISCOVERY_PROBE, ('255.255.255.255', DISCOVERY_PORT))
            while True:
                data, addr = sock.recvfrom(256)
                text = data.decode('utf-8', 'ignore').strip()
                if not text.startswith(DISCOVERY_REPLY):
                    continue      # some other program talking on this port
                port = text[len(DISCOVERY_REPLY):].split()[0]
                return 'http://%s:%s' % (addr[0], port)
    except Exception:
        return ''


# LEAFORA_API_URL still wins when you set it; otherwise the backend is assumed to
# run on this PC, at the address the phone would use to reach it.
API_BASE_URL = os.environ.get("LEAFORA_API_URL") or \
    ("http://%s:8000" % (_lan_ip() or '127.0.0.1'))
SCAN_ENDPOINT = "/api/predict"
LATEST_SENSOR_ENDPOINT = "/api/sensors/latest"
HISTORY_SENSOR_ENDPOINT = "/api/sensors/history"
TIMEOUT = 30

# The key typed into Settings on this device (a phone build has no files to read).
_TYPED_KEY = ""


def _app_key():
    """The key the backend wants in the X-API-Key header.

    It comes from LEAFORA_API_KEY or APP_API_KEY (both in the environment or in
    backend/.env), from the key typed into Settings (set_app_key), or from the
    local app_key.txt next to this file. Those files are git-ignored, so the key
    is never published.
    """
    key = (os.environ.get("LEAFORA_API_KEY", "").strip()
           or os.environ.get("APP_API_KEY", "").strip())   # the server's own name
    if key:
        return key
    if _TYPED_KEY:
        return _TYPED_KEY
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_key.txt"),
                  encoding="utf-8") as f:
            return f.read().strip().lstrip("\ufeff").strip()
    except OSError:
        return ""


def set_app_key(key):
    """Use the key entered in Settings when none is configured on this device.

    A phone build ships no .env and no app_key.txt, so without this every
    protected call answered 401 and the Vitals card kept its starting numbers.
    An empty key clears it again.
    """
    global _TYPED_KEY
    _TYPED_KEY = (key or "").strip().lstrip("\ufeff").strip()
    return _TYPED_KEY


def _api_headers():
    """Headers for the backend calls that need an app key."""
    key = _app_key()
    return {"X-API-Key": key} if key else {}



def _to_scan_result(raw):
    """Turn the backend's /api/predict reply into the {diagnosis, confidence} shape the screens use."""
    # e.g. "Tomato___Early_blight" -> "Early blight"
    name = str(raw.get("predicted_class", "Unknown")).split("___", 1)[-1].replace("_", " ")
    return {
        "diagnosis": name,
        "confidence": raw.get("confidence"),
        "calibrated": bool(raw.get("calibrated", False)),
    }


def upload_scan(path, on_ok, on_err):
    """Send the captured photo in a background thread.

    on_ok(dict) / on_err(str) are always called back on the Kivy main thread,
    so they can safely touch widgets.
    """
    def work():
        try:
            import requests
            with open(path, "rb") as f:
                resp = requests.post(
                    API_BASE_URL + SCAN_ENDPOINT,
                    files={"image": (os.path.basename(path), f, "image/jpeg")},
                    headers=_api_headers(),
                    timeout=TIMEOUT,
                )
            resp.raise_for_status()
            data = _to_scan_result(resp.json())
            Clock.schedule_once(lambda dt: on_ok(data))
        except Exception as exc:  # network down, server error, bad JSON...
            msg = str(exc)
            Clock.schedule_once(lambda dt: on_err(msg))

    threading.Thread(target=work, daemon=True).start()


# ------------------------------------------------------------ live weather
# Open-Meteo is free and needs no API key.
# The place is set by you (LEAFORA_LAT and LEAFORA_LON), so no location lookup is made.
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_LAT = "14.4297"      # Imus, Cavite
DEFAULT_LON = "120.9367"

# The two names fetch_weather() actually uses. They fall back to the defaults
# above so the card works with no setup, and can be overridden from the
# environment (LEAFORA_LAT / LEAFORA_LON) without editing this file.
WEATHER_LAT = os.environ.get("LEAFORA_LAT", DEFAULT_LAT)
WEATHER_LON = os.environ.get("LEAFORA_LON", DEFAULT_LON)


def fetch_latest_sensor(on_ok, on_err):
    """Read the newest ESP32 reading from the backend.

    on_ok({'device_id': str, 'soil_moisture': float, 'temperature': float,
           'humidity': float}) or on_err(str), always on the Kivy main thread.
    A 404 is not a crash: it only means the ESP32 has not sent anything yet,
    so it arrives on_err as the plain text 'No reading yet'.
    """
    def work():
        try:
            import requests
            resp = requests.get(API_BASE_URL + LATEST_SENSOR_ENDPOINT,
                                headers=_api_headers(), timeout=10)
            if resp.status_code == 404:
                Clock.schedule_once(lambda dt: on_err("No reading yet"))
                return
            resp.raise_for_status()
            body = resp.json()
            reading = body.get("reading") or {}
            data = {
                "device_id": body.get("device_id") or reading.get("device_id") or "node",
                "soil_moisture": float(reading["soil_moisture"]),
                "temperature": float(reading["temperature"]),
                "humidity": float(reading["humidity"]),
            }
            Clock.schedule_once(lambda dt: on_ok(data))
        except Exception as exc:  # server down, bad JSON, wrong IP...
            msg = str(exc)
            Clock.schedule_once(lambda dt: on_err(msg))

    threading.Thread(target=work, daemon=True).start()


def fetch_sensor_history(on_ok, on_err, limit=20):
    """Read the newest readings, each with its interpretation.

    on_ok(list_of_readings) or on_err(str), always on the Kivy main thread.
    Each item is the dict the backend returns: values, per-measurement status
    and explanation, a suggestion, and a stale flag.
    """
    def work():
        try:
            import requests
            resp = requests.get(API_BASE_URL + HISTORY_SENSOR_ENDPOINT,
                                params={"limit": limit},
                                headers=_api_headers(), timeout=10)
            resp.raise_for_status()
            items = resp.json().get("readings") or []
            Clock.schedule_once(lambda dt: on_ok(items))
        except Exception as exc:
            msg = str(exc)
            Clock.schedule_once(lambda dt: on_err(msg))

    threading.Thread(target=work, daemon=True).start()


def fetch_weather(on_ok, on_err):
    """on_ok({'temp_c': float, 'code': int}) or on_err(str) on the Kivy main thread."""
    def work():
        try:
            if not WEATHER_LAT or not WEATHER_LON:
                raise RuntimeError("Weather place not set: set LEAFORA_LAT and LEAFORA_LON")
            import requests
            resp = requests.get(
                WEATHER_URL,
                params={"latitude": WEATHER_LAT, "longitude": WEATHER_LON,
                        "current": "temperature_2m,weather_code", "timezone": "auto"},
                timeout=15,
            )
            resp.raise_for_status()
            cur = resp.json()["current"]
            data = {"temp_c": float(cur["temperature_2m"]), "code": int(cur["weather_code"])}
            Clock.schedule_once(lambda dt: on_ok(data))
        except Exception as exc:
            msg = str(exc)
            Clock.schedule_once(lambda dt: on_err(msg))

    threading.Thread(target=work, daemon=True).start()