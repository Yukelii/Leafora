/*
  Leafora - Sensor Upload Sketch (with BLE Wi-Fi setup)

  WHAT IT DOES
    - Reads the capacitive soil sensor (GPIO 34) and the DHT11 (GPIO 21).
    - Sends one reading every 60 seconds to the existing backend:
          POST /api/sensors     (unchanged endpoint, unchanged payload)
    - Holds its own BLE service named "Leafora-ESP32" so the Kivy app can
      send a Wi-Fi name, a Wi-Fi password and (optionally) the backend URL
      WITHOUT re-uploading this sketch.

  WIRING (unchanged)
    Soil sensor: VCC -> 3V3, GND -> GND, AOUT -> GPIO 34
    DHT11      : VCC -> 3V3, DATA -> GPIO 21, GND -> GND

  LIBRARIES NEEDED
    1. DHT sensor library (Adafruit)
    2. Adafruit Unified Sensor
    BLE, Wi-Fi and Preferences ship with the ESP32 board package
    (Tools > Board > ESP32 Arduino > ESP32 Dev Module).

  WHERE THE SETTINGS LIVE NOW
    Wi-Fi name / password / backend URL are saved in the ESP32's own flash
    (Preferences library, namespace "leafora"). They survive restarts and a
    power cut. hardware/secrets.h is still used as the FIRST-RUN default, so a
    brand new board has something to try before the app configures it.
    Everything sent from the app overrides the sketch's values.

  PAYLOAD (must not change - the FastAPI backend validates exactly this)
    {"device_id":"leafora-esp32-01","soil_moisture":0,"temperature":0,"humidity":0}
*/

#include <WiFi.h>
#include <WiFiUdp.h>
#include <HTTPClient.h>
#include <DHT.h>
#include <Preferences.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

// ---------------- FIRST-RUN DEFAULTS ----------------
// Wi-Fi name/password and the device key from a git-ignored secrets.h.
// Optional: if it is missing the board still builds and waits for the app.
// The copy the Arduino IDE can actually see sits in this sketch folder, next to
// the .ino. The one in ../ (hardware/) is honoured too, if you keep only that.
#if __has_include("secrets.h")
  #include "secrets.h"
  #define HAVE_DEFAULT_WIFI 1
#elif __has_include("../secrets.h")
  #include "../secrets.h"
  #define HAVE_DEFAULT_WIFI 1
#else
  #define HAVE_DEFAULT_WIFI 0
  #warning "No secrets.h in the sketch folder - the board will wait for the app to send Wi-Fi details and will send no device key."
#endif

#ifndef WIFI_SSID
  #define WIFI_SSID ""
#endif
#ifndef WIFI_PASSWORD
  #define WIFI_PASSWORD ""
#endif

// Device key the backend expects in the X-Device-Key header.
// Set it in hardware/secrets.h so it never reaches GitHub.
#ifndef SENSOR_DEVICE_KEY
  #define SENSOR_DEVICE_KEY ""
#endif

// Backend address used when nothing has been saved yet. Saved in flash later,
// so a new laptop IP only needs an edit in the app, not a new upload.
const char* SERVER_URL_DEFAULT = "http://192.168.1.47:8000";

// ---------------- AUTOMATIC BACKEND FINDING ----------------
// The laptop's address changes with every Wi-Fi network, so nobody should have
// to type it. After joining a network the board shouts one broadcast packet,
// and the Leafora backend on the laptop answers with its HTTP port. The board
// reads the laptop's IP straight out of the reply packet, so it finds the
// backend again on a new network by itself.
// Must match DISCOVERY_PORT and the probe text in backend/app/net/discovery.py.
const unsigned int DISCOVERY_PORT = 8001;
const char* DISCOVERY_PROBE = "LEAFORA-PROBE";
const char* DISCOVERY_REPLY = "LEAFORA-PORT=";
const unsigned long DISCOVERY_WAIT_MS = 2500;   // how long to listen for an answer
const int DISCOVERY_TRIES = 3;                  // broadcast is not always seen first time

// Any name you like, 1-64 characters. Appears in the backend log.
const char* DEVICE_ID = "leafora-esp32-01";

// ---------------- PINS ----------------
#define SOIL_PIN 34
#define DHT_PIN 21
#define DHT_TYPE DHT11
DHT dht(DHT_PIN, DHT_TYPE);

// ---------------- SOIL CALIBRATION ----------------
// These are only DEFAULTS. The real values live in the board's flash and can be
// changed without re-uploading: open the Serial Monitor at 115200 baud, type
//     probe
// to see what the sensor really reports, hold the probe in dry air / in a glass
// of water, then type
//     cal <dry> <wet>
// for example  cal 2900 1200   -> saved, used from the next reading on.
// Type 'watch' first to see the raw number move once per second while you move
// the probe between air and water. Either order works: some sensors read HIGHER
// in water and some LOWER, and the formula copes with both.
#define SOIL_DRY_DEFAULT 3290   // raw ADC with the probe in dry soil  -> 0 to ~10%
#define SOIL_WET_DEFAULT 2790   // raw ADC with the probe dipped in water -> ~96%
// Measured on this board, live: dry air gave 3195, 3248, 3306, 3451 and 3686;
// wet soil settled around 3225, and the probe dipped in a glass of water gave
// 2810. So this probe reads LOWER the wetter it gets, and the whole useful span
// is barely 900 counts. The two ends below are the widest numbers actually seen,
// which leaves dry soil reading in the low single figures and water close to
// 100%. If the percentage still creeps, that is the sensor drifting and the fix
// is wiring (short leads, 3V3, away from the Wi-Fi antenna's power rail).
// The probe read about 3380-3450 in dry soil and 2810 sitting in a glass of
// water, so the real working span is only about 700 counts. Putting dry at 3560
// and wet at 2700 keeps dry soil reading around 11% and water clamped at 100%,
// without the percentage collapsing to 0 the moment the soil dries out.
// Bump this whenever the meaning of the saved dry/wet pair changes. Values
// saved by an older sketch are then ignored instead of quietly overriding the
// new defaults - that is exactly why an old pair kept forcing 0%.
#define CAL_VERSION 11
int soilDryValue = SOIL_DRY_DEFAULT;   // this number is 0%
int soilWetValue = SOIL_WET_DEFAULT;   // this number is 100%
// The formula works whichever end is bigger: a sensor that reads HIGHER in
// water and one that reads LOWER both give a rising percentage. What matters
// is only that dry and wet are far enough apart.

// 'watch' keeps printing the raw ADC every second, so you can dip the probe in
// water and see the number move right away instead of waiting 60 seconds.
bool watchSoil = false;
unsigned long lastWatchMs = 0;

// A reading this close to either end of the ADC range is the sensor talking
// about its wiring (AOUT floating or loose, no power, or 5V instead of 3V3),
// not about the soil. Real readings on this probe sit between 2810 (dipped in
// water) and 3260 (dry air), so anything this extreme is not a measurement.
#define SOIL_RAIL_HIGH 3980
#define SOIL_RAIL_LOW  20

// This probe's single reading jumps around by hundreds of counts. Sending every
// jump straight to the laptop made the chart leap from 0% to 99% on soil that
// never changed. Keeping the last few valid percentages and sending their
// median gives a number that tracks the soil instead of the noise.
const int SOIL_HISTORY = 5;
float soilHistory[SOIL_HISTORY];
int soilHistoryCount = 0;
int soilHistoryNext  = 0;

// A 5% deadband froze this chart. Dry soil sat on the same number for four
// readings in a row (47.4%, 47.4%, 47.4%) because each new median landed less
// than 5% away from the held value - so the number never moved even after the
// probe had been wiped dry. A deadband is only safe when it is smaller than
// the noise it is supposed to hide; 1.5% hides the last-bit jitter and still
// lets a real move through.
const float SOIL_DEADBAND = 1.5;   // percent
// Every new median is mixed into the held value instead of replacing it. Small
// moves (sensor noise) get the light weight below and barely show; a big move
// - the probe dipped in water, or dry soil - gets the heavy weight and lands
// in one or two readings. This is what keeps the number both steady and alive.
const float SOIL_WEIGHT_SMALL = 0.35;
const float SOIL_WEIGHT_BIG   = 0.80;
const float SOIL_BIG_MOVE     = 12.0;   // percent: above this it is real
float soilHeld = -1;               // last percentage actually reported
float lastTemperature = NAN;       // last good DHT11 temperature
float lastHumidity    = NAN;       // last good DHT11 humidity
float lastSoil        = -1;        // last good soil percentage

/** Remember one valid percentage and return the median of those remembered. */
float smoothedSoil(float pct) {
  soilHistory[soilHistoryNext] = pct;
  soilHistoryNext = (soilHistoryNext + 1) % SOIL_HISTORY;
  if (soilHistoryCount < SOIL_HISTORY) soilHistoryCount++;

  float sorted[SOIL_HISTORY];
  for (int i = 0; i < soilHistoryCount; i++) sorted[i] = soilHistory[i];
  for (int i = 1; i < soilHistoryCount; i++) {
    float v = sorted[i];
    int j = i - 1;
    while (j >= 0 && sorted[j] > v) {
      sorted[j + 1] = sorted[j];
      j--;
    }
    sorted[j + 1] = v;
  }
  float median = sorted[soilHistoryCount / 2];

  if (soilHeld < 0) {
    soilHeld = median;                 // first reading: take it as it is
    return soilHeld;
  }

  float diff = median - soilHeld;
  if (diff < 0) diff = -diff;
  if (diff < SOIL_DEADBAND) return soilHeld;       // jitter: hold what we had

  // Real changes move fast, noise moves slowly - never frozen either way.
  float w = (diff >= SOIL_BIG_MOVE) ? SOIL_WEIGHT_BIG : SOIL_WEIGHT_SMALL;
  soilHeld = soilHeld * (1.0 - w) + median * w;
  return soilHeld;
}

// ---------------- TIMING ----------------
const unsigned long SEND_INTERVAL_MS   = 60000;   // one reading per minute
const unsigned long WIFI_TIMEOUT_MS    = 20000;   // never block longer than this
const unsigned long WIFI_RETRY_MS      = 30000;   // wait between retries

// ---------------- BLE IDS (must match ble_wifi.py in the app) ----------------
#define BLE_DEVICE_NAME    "Leafora-ESP32"
#define SERVICE_UUID       "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
#define RX_CHAR_UUID       "6e400002-b5a3-f393-e0a9-e50e24dcca9e"   // app -> board
#define TX_CHAR_UUID       "6e400003-b5a3-f393-e0a9-e50e24dcca9e"   // board -> app
#define BLE_CHUNK           20          // biggest notification we send (bytes)
// 20 is the safe default: a phone that never asks for a bigger packet stays at
// the BLE default MTU of 23 bytes, so anything larger arrives cut in half and
// the app never sees the end of a message.

// ---------------- STATE ----------------
Preferences prefs;
WiFiUDP discoveryUdp;      // answers to the "where is the backend?" broadcast

String wifiSsid   = "";
String wifiPass   = "";
String serverUrl  = SERVER_URL_DEFAULT;

enum WifiState { WIFI_IDLE, WIFI_CONNECTING, WIFI_CONNECTED, WIFI_FAILED };
WifiState wifiState = WIFI_IDLE;
unsigned long wifiDeadline = 0;
unsigned long lastWifiRetry = 0;

unsigned long lastSend = 0;

BLEServer*         bleServer    = nullptr;
BLECharacteristic* txChar       = nullptr;
BLECharacteristic* rxChar       = nullptr;
bool               bleClientUp  = false;
String             rxBuffer     = "";      // accumulates app writes until blank line
String             lastStatus   = "";      // replayed when the app connects

// --------------------------------------------------
// SMALL HELPERS
// --------------------------------------------------

/** Remove "\r" and any JSON-ish quoting the app might add around a value. */
String cleanValue(String v) {
  v.replace("\r", "");
  v.trim();
  return v;
}

/** Split "key=value" and give back the value ("" when there is no "="). */
String valueOf(const String& line, const String& key) {
  if (!line.startsWith(key + "=")) return String();
  return cleanValue(line.substring(key.length() + 1));
}

/** Drop a trailing "/" so "http://ip:8000/" and "http://ip:8000" behave the same. */
String noTrailingSlash(String url) {
  while (url.endsWith("/")) url.remove(url.length() - 1);
  return url;
}

/**
  Plain-words reason for a failed join, so the app can say more than "failed".
  WL_NO_SSID_AVAIL almost always means a mistyped hotspot name or 5 GHz only.
*/
String wifiFailureReason() {
  switch (WiFi.status()) {
    case WL_NO_SSID_AVAIL:     return "Network name not found. Check the exact SSID (2.4 GHz only).";
    case WL_CONNECT_FAILED:    return "Wrong password for that network.";
    case WL_CONNECTION_LOST:   return "Connection lost while joining.";
    case WL_DISCONNECTED:      return "Could not join. Check the name and password.";
    default:                   return "Could not join. Check the name and password (2.4 GHz only).";
  }
}

/**
  Find the laptop that runs the backend, on whatever Wi-Fi we just joined.

  A broadcast packet goes out to the whole network; the backend answers with
  its HTTP port, and the laptop's IP is read from the reply's source address.
  No address is ever typed by a person, so changing Wi-Fi needs no edit at all.

  Returns the full base URL ("http://192.168.1.47:8000") or "" when no backend
  answered - then the saved address is used exactly as before.
*/
String discoverBackendUrl() {
  if (wifiState != WIFI_CONNECTED) return String();

  IPAddress broadcast = WiFi.broadcastIP();   // this network's "everyone" address

  for (int attempt = 0; attempt < DISCOVERY_TRIES; attempt++) {
    if (!discoveryUdp.begin(DISCOVERY_PORT)) {
      Serial.println("Discovery: could not open the UDP port.");
      return String();
    }

    discoveryUdp.beginPacket(broadcast, DISCOVERY_PORT);
    discoveryUdp.write((const uint8_t*)DISCOVERY_PROBE, strlen(DISCOVERY_PROBE));
    discoveryUdp.endPacket();

    unsigned long deadline = millis() + DISCOVERY_WAIT_MS;
    while (millis() < deadline) {
      int size = discoveryUdp.parsePacket();
      if (size <= 0) {
        delay(20);
        continue;
      }

      char buffer[64];
      int len = discoveryUdp.read(buffer, sizeof(buffer) - 1);
      if (len <= 0) continue;
      buffer[len] = '\0';

      String reply = String(buffer);
      reply.trim();
      if (!reply.startsWith(DISCOVERY_REPLY)) continue;   // another program, ignore

      // "LEAFORA-PORT=8000" -> "8000"
      String port = reply.substring(strlen(DISCOVERY_REPLY));
      port.trim();
      if (port.length() == 0) continue;

      IPAddress host = discoveryUdp.remoteIP();
      String url = "http://" + host.toString() + ":" + port;
      discoveryUdp.stop();
      return url;
    }

    discoveryUdp.stop();
  }

  return String();
}

/**
  Can this board actually reach the backend?
  Any HTTP answer counts as reachable (404 included - it only means no reading
  is stored yet), so a wrong laptop address really stands out.
  Returns true when something answered.
*/
bool serverReachable() {
  if (wifiState != WIFI_CONNECTED) return false;

  HTTPClient http;
  http.setTimeout(4000);
  if (!http.begin(serverUrl + "/api/sensors/latest")) return false;

  int code = http.GET();
  http.end();
  return code > 0;
}

// --------------------------------------------------
// BLE -> APP MESSAGES
//   stage=<token>\nmessage=<text>\nip=<ip or ->\n
//   Sent in chunks of at most BLE_CHUNK bytes; the last chunk ends with "\n".
//   The Wi-Fi password is NEVER part of any message.
// --------------------------------------------------

void sendStatus(const String& stage, const String& message, const String& ip) {
  // The board also reports the backend address it found, so the app can point
  // itself at the same laptop without the user copying an IP anywhere.
  String server = (wifiState == WIFI_CONNECTED) ? serverUrl : String("-");
  String payload = "stage=" + stage + "\nmessage=" + message + "\nip=" + ip +
                   "\nserver=" + server + "\n\n";
  lastStatus = payload;

  if (txChar == nullptr || !bleClientUp) return;

  writeStatus(payload);
}

/** Push one payload to the phone in pieces the phone can always receive. */
void writeStatus(const String& payload) {
  if (txChar == nullptr || !bleClientUp) return;

  size_t pos = 0;
  while (pos < payload.length()) {
    size_t len = payload.length() - pos;
    if (len > BLE_CHUNK) len = BLE_CHUNK;
    String chunk = payload.substring(pos, pos + len);
    txChar->setValue(chunk.c_str());
    txChar->notify();
    pos += len;
    delay(20);              // let the phone breathe between chunks
  }
}

/** Send the saved status again, for a phone that reconnected after the answer. */
void replayLastStatus() {
  if (lastStatus.length() > 0) writeStatus(lastStatus);
}

/** Short status line; the IP is only reported once Wi-Fi is really up. */
void sendState(const String& stage, const String& message) {
  String ip = (wifiState == WIFI_CONNECTED) ? WiFi.localIP().toString() : String("-");
  sendStatus(stage, message, ip);
}

// --------------------------------------------------
// SAVED CONFIGURATION
// --------------------------------------------------

// A pair is usable when both numbers are in range and they are far enough
// apart. Either order is fine: dry may be the bigger or the smaller number.
bool calibrationIsSane(int dry, int wet) {
  if (dry < 0 || wet < 0 || dry > 4095 || wet > 4095) return false;
  int span = (dry > wet) ? (dry - wet) : (wet - dry);
  return span >= 400;      // anything closer than this is noise, not a range
}

void loadConfig() {
  prefs.begin("leafora", true);
  wifiSsid  = prefs.getString("ssid", String());
  wifiPass  = prefs.getString("pass", String());
  serverUrl = prefs.getString("server", SERVER_URL_DEFAULT);

  int calVersion = prefs.getInt("calver", 0);
  soilDryValue = prefs.getInt("dry", SOIL_DRY_DEFAULT);
  soilWetValue = prefs.getInt("wet", SOIL_WET_DEFAULT);
  // Saved by an older sketch, out of range, or too close together: start again
  // from the defaults instead of letting a stale pair force every reading to 0%.
  if (calVersion != CAL_VERSION || !calibrationIsSane(soilDryValue, soilWetValue)) {
    soilDryValue = SOIL_DRY_DEFAULT;
    soilWetValue = SOIL_WET_DEFAULT;
  }

  prefs.end();

  // First boot on a fresh board: fall back to the sketch's own defaults.
  if (wifiSsid.length() == 0) {
    wifiSsid  = String(WIFI_SSID);
    wifiPass  = String(WIFI_PASSWORD);
  }
  serverUrl = noTrailingSlash(serverUrl);
  if (serverUrl.length() == 0) serverUrl = SERVER_URL_DEFAULT;
}

void saveConfig() {
  prefs.begin("leafora", false);
  prefs.putString("ssid", wifiSsid);
  prefs.putString("pass", wifiPass);
  prefs.putString("server", serverUrl);
  prefs.putInt("dry", soilDryValue);
  prefs.putInt("wet", soilWetValue);
  prefs.end();
}

void saveCalibration() {
  prefs.begin("leafora", false);
  prefs.putInt("dry", soilDryValue);
  prefs.putInt("wet", soilWetValue);
  prefs.putInt("calver", CAL_VERSION);
  prefs.end();
}

void forgetConfig() {
  prefs.begin("leafora", false);
  prefs.remove("ssid");
  prefs.remove("pass");
  prefs.remove("server");
  prefs.end();
  wifiSsid  = String();
  wifiPass  = String();
  serverUrl = SERVER_URL_DEFAULT;
}

// --------------------------------------------------
// WIFI - NON BLOCKING
// --------------------------------------------------

/** Kick off a connection attempt and return immediately. */
void startWifiConnect(bool fromUser) {
  if (wifiSsid.length() == 0) {
    wifiState = WIFI_IDLE;
    sendState("ready", "No Wi-Fi saved yet. Send one from the Leafora app.");
    return;
  }

  Serial.print("Wi-Fi: trying SSID ");
  Serial.println(wifiSsid);        // name only - the password is never printed
  Serial.print("Wi-Fi: backend ");
  Serial.println(serverUrl);

  // Set the state BEFORE dropping the old connection. WiFi.disconnect() runs
  // below, and the loop's lost-connection check would otherwise see the drop
  // while the old state still says CONNECTED - it then reported "failed"
  // mid-attempt, and the app hangs up on "failed" before the real answer.
  wifiState    = WIFI_CONNECTING;
  wifiDeadline = millis() + WIFI_TIMEOUT_MS;

  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.disconnect(true);
  delay(100);
  WiFi.begin(wifiSsid.c_str(), wifiPass.c_str());

  // The network name is safe to show and it makes a typo obvious at once.
  if (fromUser) sendState("connecting_wifi", "Joining \"" + wifiSsid + "\"...");
}

/** Called every loop; moves the state machine along without blocking. */
void serviceWifi() {
  if (wifiState == WIFI_CONNECTING) {
    if (WiFi.status() == WL_CONNECTED) {
      wifiState = WIFI_CONNECTED;
      Serial.print("Wi-Fi connected. ESP32 IP: ");
      Serial.println(WiFi.localIP());

      // Say "joined" first, then test the backend: on a phone hotspot the Wi-Fi
      // join can work perfectly while the laptop is at a new address.
      sendState("wifi_joined", "Joined \"" + wifiSsid + "\". Checking the backend...");

      // Find the laptop on THIS network before trying the saved address, so a
      // new Wi-Fi needs no typed address at all.
      String found = discoverBackendUrl();
      if (found.length() > 0) {
        if (found != serverUrl) {
          Serial.print("Discovery: backend found at ");
          Serial.println(found);
          serverUrl = found;
          saveConfig();                       // the app sees it too, from now on
        } else {
          Serial.println("Discovery: backend is where we expected.");
        }
      } else {
        Serial.print("Discovery: no answer, trying the saved address ");
        Serial.println(serverUrl);
      }

      if (serverReachable()) {
        sendState("connected", "Wi-Fi connected. Backend reachable.");
      } else {
        Serial.println("Backend NOT reachable - check that the backend is running and that this network lets devices talk.");
        sendState("server_unreachable",
                  "Joined the Wi-Fi, but nothing answered at " + serverUrl +
                  ". Open the Leafora app on the laptop, or check the Backend address.");
      }

      lastSend = millis() - SEND_INTERVAL_MS;   // send a reading right away
      return;
    }
    if (millis() > wifiDeadline) {
      wifiState     = WIFI_FAILED;
      lastWifiRetry = millis();
      String reason = wifiFailureReason();
      Serial.print("Wi-Fi FAILED: ");
      Serial.println(reason);
      sendState("failed", reason);
    }
    return;
  }

  // Lost the connection after being connected?
  if (wifiState == WIFI_CONNECTED && WiFi.status() != WL_CONNECTED) {
    wifiState     = WIFI_FAILED;
    lastWifiRetry = millis();
    Serial.println("Wi-Fi dropped. Will retry quietly.");
    sendState("failed", "Wi-Fi connection lost. Retrying...");
    return;
  }

  // Quietly try again, so no credentials means it keeps waiting for the app.
  if (wifiState == WIFI_FAILED && wifiSsid.length() > 0 &&
      millis() - lastWifiRetry > WIFI_RETRY_MS) {
    lastWifiRetry = millis();
    startWifiConnect(false);
  }
}

// --------------------------------------------------
// SENSOR READING
// --------------------------------------------------

float readSoilMoisture(int &rawOut) {
  // Median of 15 readings. A mean would still be pulled around by the odd
  // spike to 4095, and this sensor does spike. The middle value of a sorted
  // batch ignores those spikes instead of averaging them in.
  const int N = 15;
  int samples[N];
  int raw = 0;
  bool gotClean = false;

  // Some batches land pinned at 4095 for no reason - the sensor's own output
  // floats for a moment, usually while the Wi-Fi radio transmits. Taking one
  // batch threw the whole round away with "not measured", so nothing was
  // uploaded for that minute - which is what left gaps of two to four minutes
  // in the readings. Five batches are tried and the first clean one is used.
  for (int attempt = 0; attempt < 5; attempt++) {
    for (int i = 0; i < N; i++) {
      samples[i] = analogRead(SOIL_PIN);
      delay(8);
    }
    for (int i = 1; i < N; i++) {
      int v = samples[i];
      int j = i - 1;
      while (j >= 0 && samples[j] > v) {
        samples[j + 1] = samples[j];
        j--;
      }
      samples[j + 1] = v;
    }
    raw = samples[N / 2];
    if (raw < SOIL_RAIL_HIGH && raw > SOIL_RAIL_LOW) {
      gotClean = true;
      break;
    }
    delay(200);      // let whatever is disturbing the pin settle, then try again
  }
  rawOut = raw;

  // 0% at the dry number, 100% at the wet number, straight line in between.
  // This capacitive probe reads HIGHER in dry air and LOWER in wet soil, so the
  // dry value is the bigger number. The formula works either way round.
  // A reading sitting at either rail is the sensor talking about its wiring
  // (no power, or AOUT floating), not about the soil. Say that plainly rather
  // than turning it into a confident 0% or 100%.
  if (!gotClean) {
    Serial.println("SOIL SENSOR UNSTABLE: raw is pinned at a rail - check AOUT on GPIO 34, VCC on 3V3, GND on GND.");
    return -1;   // -1 means "not measured", and this round is not uploaded
  }

  float span = (float)(soilWetValue - soilDryValue);
  if (span == 0) span = 1;          // never divide by zero
  float pct = (float)(raw - soilDryValue) * 100.0 / span;
  return constrain(pct, 0, 100);
}

// Print the real ADC value plus the calibration in use, so the true cause of a
// stuck 0% is visible instead of guessed at.
void printSoilProbe() {
  int raw = 0;
  float soil = readSoilMoisture(raw);
  Serial.print("PROBE  raw ADC: ");
  Serial.print(raw);
  Serial.print("  |  moisture: ");
  if (soil < 0) Serial.print("not measured");
  else          Serial.print(soil, 1);
  Serial.print("%  |  dry=");
  Serial.print(soilDryValue);
  Serial.print(" wet=");
  Serial.println(soilWetValue);

  if (raw >= SOIL_RAIL_HIGH) {
    Serial.println("  WARNING: raw is pinned at the TOP - AOUT wire loose, or the sensor is fed from 5V.");
  } else if (raw <= SOIL_RAIL_LOW) {
    Serial.println("  WARNING: raw is ZERO - AOUT shorted to GND, or the sensor has no power.");
  } else if (soil < 0) {
    Serial.println("  NOTE: sensor pinned at a rail - this reading is skipped, not saved.");
  } else if (soil <= 0.5) {
    Serial.println("  NOTE: reading sits at the DRY end, so moisture shows 0%.");
    Serial.println("        If the probe is really in wet soil, type 'watch' to see the raw number move.");
  } else if (soil >= 99.5) {
    Serial.println("  NOTE: reading sits at the WET end, so moisture shows 100%.");
  }
}

// Commands typed straight into the Serial Monitor - no app, no re-upload.
void serviceSerial() {
  if (!Serial.available()) return;

  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  if (line.equalsIgnoreCase("probe")) {
    printSoilProbe();
    return;
  }

  if (line.equalsIgnoreCase("watch")) {
    watchSoil = !watchSoil;
    Serial.println(watchSoil ? "Watch ON - raw ADC every second. Type 'watch' again to stop."
                             : "Watch OFF.");
    return;
  }

  // "cal" with no numbers = the mistyped-command case; answer it, never guess.
  if (line.startsWith("cal") && line.indexOf(' ') < 0) {
    Serial.println("Usage: cal <dry> <wet>   e.g. cal 3900 1500   (0-4095)");
    return;
  }

  // "wet" learns the wet end from the real probe. One dip in a glass of water
  // replaces the guessed number at 100%, which is the only value that cannot be
  // worked out from dry soil alone.
  if (line.equalsIgnoreCase("wet")) {
    int raw = 0;
    float pct = readSoilMoisture(raw);
    if (pct < 0) {
      Serial.println("Sensor pinned at a rail - cannot learn from this. Check the AOUT wire on GPIO 34.");
      return;
    }
    soilWetValue = raw;
    if (!calibrationIsSane(soilDryValue, soilWetValue)) {
      soilWetValue = SOIL_WET_DEFAULT;
      Serial.println("That number is too close to the dry end to be a range. Calibration unchanged.");
      return;
    }
    saveCalibration();
    Serial.print("Wet point learned from the probe: ");
    Serial.println(soilWetValue);
    printSoilProbe();
    return;
  }

  if (line.startsWith("cal")) {
    int dry = 0, wet = 0;
    // Either order is accepted: some sensors read HIGHER in water, some LOWER.
    // The formula already copes with both, so only "the two numbers must differ"
    // is required here.
    if (sscanf(line.c_str() + 3, "%d %d", &dry, &wet) == 2 && calibrationIsSane(dry, wet)) {
      soilDryValue = dry;
      soilWetValue = wet;
      saveCalibration();
      Serial.print("Calibration saved: dry=");
      Serial.print(soilDryValue);
      Serial.print(" wet=");
      Serial.println(soilWetValue);
      printSoilProbe();
    } else {
      Serial.println("Usage: cal <dry> <wet>   e.g. cal 2900 1200  or  cal 1200 2900   (0-4095)");
    }
    return;
  }

  Serial.println("Unknown command. Try:  probe  |  watch  |  wet  |  cal <dry> <wet>");
}

// --------------------------------------------------
// UPLOAD - endpoint and payload are unchanged
// --------------------------------------------------

bool sendReading(float soil, float temp, float hum) {
  if (wifiState != WIFI_CONNECTED) return false;

  String body = "{";
  body += "\"device_id\":\"" + String(DEVICE_ID) + "\",";
  body += "\"soil_moisture\":" + String(soil, 1) + ",";
  body += "\"temperature\":" + String(temp, 1) + ",";
  body += "\"humidity\":" + String(hum, 1);
  body += "}";

  String url = serverUrl + "/api/sensors";

  HTTPClient http;
  http.begin(url);
  http.setTimeout(10000);
  http.addHeader("Content-Type", "application/json");
  if (strlen(SENSOR_DEVICE_KEY) > 0) {
    http.addHeader("X-Device-Key", SENSOR_DEVICE_KEY);
  } else {
    Serial.println("WARNING: no SENSOR_DEVICE_KEY - the backend will refuse this reading.");
  }

  Serial.print("POST ");
  Serial.println(url);
  int code = http.POST(body);

  if (code == 201) {
    Serial.println("Backend replied 201 CREATED - reading stored.");
    http.end();
    return true;
  }
  if (code == 401) {
    Serial.println("Backend replied 401 - device key missing or wrong. Check SENSOR_DEVICE_KEY in secrets.h");
  } else if (code > 0) {
    Serial.print("Backend replied HTTP ");
    Serial.println(code);
  } else {
    Serial.print("No answer from the server (");
    Serial.print(http.errorToString(code));
    Serial.println("). Is the backend running and the URL right?");
  }
  http.end();
  return false;
}

// --------------------------------------------------
// BLE COMMANDS FROM THE APP
//   cmd=status
//   cmd=wifi / ssid=.. / pass=.. / server=..
//   cmd=forget
// --------------------------------------------------

void handleCommand(const String& message) {
  String cmd;
  String ssid, pass, server;

  int start = 0;
  while (start < (int)message.length()) {
    int nl = message.indexOf('\n', start);
    if (nl < 0) nl = message.length();
    String line = message.substring(start, nl);

    if      (line.startsWith("cmd="))    cmd    = valueOf(line, "cmd");
    else if (line.startsWith("ssid="))   ssid   = valueOf(line, "ssid");
    else if (line.startsWith("pass="))   pass   = valueOf(line, "pass");
    else if (line.startsWith("server=")) server = valueOf(line, "server");

    start = nl + 1;
  }

  if (cmd == "status") {
    if (wifiState == WIFI_CONNECTED)
      sendState("connected", "Wi-Fi connected.");
    else if (wifiState == WIFI_CONNECTING)
      sendState("connecting_wifi", "Connecting to Wi-Fi...");
    else if (wifiState == WIFI_FAILED)
      sendState("failed", "The last Wi-Fi attempt failed.");
    else
      sendState("ready", "Waiting for Wi-Fi details.");
    return;
  }

  if (cmd == "forget") {
    forgetConfig();
    WiFi.disconnect(true);
    wifiState = WIFI_IDLE;
    Serial.println("Saved Wi-Fi details erased.");
    sendState("ready", "Saved Wi-Fi details erased. Send new ones.");
    return;
  }

  if (cmd == "find") {
    if (wifiState != WIFI_CONNECTED) {
      sendState("failed", "No Wi-Fi yet. Send the Wi-Fi details first.");
      return;
    }
    String found = discoverBackendUrl();
    if (found.length() > 0) {
      if (found != serverUrl) {
        serverUrl = found;
        saveConfig();
      }
      Serial.print("Discovery (asked by the app): ");
      Serial.println(serverUrl);
      sendState("found", "Backend at " + serverUrl);
    } else {
      sendState("server_unreachable",
                "No backend answered on this Wi-Fi. Is the backend running on the laptop?");
    }
    return;
  }

  if (cmd == "wifi") {
    if (ssid.length() == 0) {
      sendState("failed", "No Wi-Fi name received.");
      return;
    }
    wifiSsid = ssid;                  // never printed
    wifiPass = pass;
    if (server.length() > 0) serverUrl = noTrailingSlash(server);
    saveConfig();

    Serial.print("New Wi-Fi name received: ");
    Serial.println(wifiSsid);
    Serial.println("Backend URL: ");
    Serial.println(serverUrl);

    startWifiConnect(true);           // returns at once, result comes by BLE
    return;
  }

  sendState("failed", "Unknown command.");
}

// --------------------------------------------------
// BLE CALLBACKS
// --------------------------------------------------

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer* server) override {
    bleClientUp = true;
    Serial.println("BLE: app connected.");
    // The app may have missed the answer (it hung up, or the join finished
    // while nobody was connected). Replay the last status so it is not lost.
    replayLastStatus();
  }
  void onDisconnect(BLEServer* server) override {
    bleClientUp = false;
    Serial.println("BLE: app disconnected. Advertising again.");
    server->startAdvertising();          // stays reachable for re-configuration
  }
};

class RxCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic* c) override {
    std::string raw = c->getValue();        // std::string on the BLE stack
    String chunk = String(raw.c_str());
    if (chunk.length() == 0) return;

    chunk.replace("\r", "");
    rxBuffer += chunk;                      // keep newlines: they mark the end
    if (rxBuffer.length() > 1024) rxBuffer = "";   // runaway data guard

    // A command is complete at a blank line ("\n\n").
    int endMark;
    while ((endMark = rxBuffer.indexOf("\n\n")) >= 0) {
      String message = rxBuffer.substring(0, endMark);
      rxBuffer.remove(0, endMark + 2);
      if (message.length() > 0) handleCommand(message);
    }
  }
};

void setupBle() {
  BLEDevice::init(BLE_DEVICE_NAME);
  BLEDevice::setMTU(185);                   // room for longer notifications

  bleServer = BLEDevice::createServer();
  bleServer->setCallbacks(new ServerCallbacks());

  BLEService* service = bleServer->createService(SERVICE_UUID);

  txChar = service->createCharacteristic(
      TX_CHAR_UUID,
      BLECharacteristic::PROPERTY_NOTIFY | BLECharacteristic::PROPERTY_READ);
  txChar->addDescriptor(new BLE2902());

  rxChar = service->createCharacteristic(
      RX_CHAR_UUID,
      BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_WRITE_NR);
  rxChar->setCallbacks(new RxCallbacks());

  service->start();

  BLEAdvertising* adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(SERVICE_UUID);
  adv->setScanResponse(true);
  adv->setMinPreferred(0x06);
  adv->start();

  Serial.print("BLE ready. Look for device name: ");
  Serial.println(BLE_DEVICE_NAME);
}

// --------------------------------------------------
// SETUP
// --------------------------------------------------

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println();
  Serial.println("======================================");
  Serial.println("   LEAFORA - SENSOR UPLOAD (BLE setup)");
  Serial.println("======================================");

  pinMode(SOIL_PIN, INPUT);
  analogReadResolution(12);
  dht.begin();

  loadConfig();
  Serial.print("Saved Wi-Fi name: ");
  Serial.println(wifiSsid.length() ? wifiSsid : "(none yet)");
  Serial.print("Backend URL: ");
  Serial.println(serverUrl);

  setupBle();

  if (wifiSsid.length() > 0) {
    startWifiConnect(false);       // returns immediately
  } else {
    wifiState = WIFI_IDLE;
    sendState("ready", "Waiting for Wi-Fi details from the Leafora app.");
  }

  Serial.print("Soil calibration in use: dry=");
  Serial.print(soilDryValue);
  Serial.print(" wet=");
  Serial.println(soilWetValue);
  Serial.println("Type 'probe' for a live reading, 'watch' for raw every second, or 'cal <dry> <wet>'.");
  printSoilProbe();

  Serial.println("Reading sensors every 60 seconds.");
  Serial.println();
}

// --------------------------------------------------
// LOOP - nothing here blocks for long
// --------------------------------------------------

void loop() {
  serviceWifi();
  serviceSerial();

  // Cheap live readout for calibration - one short line, so it fits on screen.
  if (watchSoil && millis() - lastWatchMs >= 1000) {
    lastWatchMs = millis();
    int wraw = 0;
    float wsoil = readSoilMoisture(wraw);
    Serial.print("raw ");
    Serial.print(wraw);
    Serial.print("  ");
    if (wsoil < 0) Serial.println("%  (pinned at a rail - check wiring)");
    else {
      Serial.print(wsoil, 1);
      Serial.println("%");
    }
  }

  if (millis() - lastSend < SEND_INTERVAL_MS) {
    delay(50);
    return;
  }
  // Keep the readings on a fixed 60 second beat. Setting `lastSend = millis()`
  // here made every round push the next one later by the length of the whole
  // round - five soil batches, the DHT11 retries and the upload - so the gaps
  // crept out to 70-90 seconds, and a retry made it look like several minutes.
  // Moving the deadline forward instead holds one reading exactly a minute
  // apart, and if one round ever runs longer than a minute the grid catches up
  // in a single step rather than falling further and further behind.
  lastSend += SEND_INTERVAL_MS;
  if (millis() - lastSend >= SEND_INTERVAL_MS) lastSend = millis();

  int raw = 0;
  float soil = readSoilMoisture(raw);
  // One smoothed, drift-filtered number for this round, used for both the
  // Serial line and the upload so they can never disagree.
  float soilShown = (soil < 0) ? soil : smoothedSoil(soil);

  float temperature = dht.readTemperature();
  float humidity    = dht.readHumidity();

  // The DHT11 is slow and drops the odd read, especially on battery power. Two
  // more tries are made, and if it still fails the last good value is reused -
  // one bad DHT read must never stop the soil reading from being uploaded.
  if (isnan(temperature) || isnan(humidity)) {
    delay(1200);
    temperature = dht.readTemperature();
    humidity    = dht.readHumidity();
  }
  if (isnan(temperature) || isnan(humidity)) {
    delay(1200);
    temperature = dht.readTemperature();
    humidity    = dht.readHumidity();
  }
  if (!isnan(temperature) && !isnan(humidity)) {
    lastTemperature = temperature;
    lastHumidity    = humidity;
  } else if (!isnan(lastTemperature) && !isnan(lastHumidity)) {
    temperature = lastTemperature;
    humidity    = lastHumidity;
  }

  Serial.println("----- READING -----");
  Serial.print("Soil raw ADC: ");
  Serial.print(raw);
  Serial.print("  |  Soil moisture: ");
  if (soil < 0) Serial.print("not measured");
  else          Serial.print(soilShown, 1);
  Serial.print("%  |  dry=");
  Serial.print(soilDryValue);
  Serial.print(" wet=");
  Serial.println(soilWetValue);

  // A reading pinned at a rail is the wiring talking, not the soil. Sending it
  // would store a fake 0% or 100%, so the last good soil number is reused and
  // the round still goes out. Skipping the round is what left gaps of several
  // minutes in the readings, and a stale-but-real number is far more useful
  // than a hole in the chart.
  if (soil < 0) {
    if (lastSoil >= 0) {
      soil = lastSoil;
      Serial.println("  Soil unreadable - reusing the last good value. Check AOUT on GPIO 34, VCC on 3V3.");
    } else {
      Serial.println("  Soil unreadable and nothing good yet - nothing to send.");
      Serial.println();
      return;
    }
  } else {
    soil = soilShown;
    lastSoil = soil;
  }

  if (raw >= 4000) {
    Serial.println("  WARNING: raw at TOP of range - check the AOUT wire on GPIO 34 and power (3V3, not 5V).");
  } else if (raw <= 40) {
    Serial.println("  WARNING: raw at ZERO - check GND and VCC on the soil sensor.");
  }

  Serial.print("Temperature: ");
  Serial.print(temperature, 1);
  Serial.print(" C  |  Humidity: ");
  Serial.print(humidity, 1);
  Serial.println("%");

  if (wifiState == WIFI_CONNECTED) {
    bool ok = sendReading(soil, temperature, humidity);
    Serial.println(ok ? "Sent OK." : "Send failed - will retry next round.");
  } else {
    Serial.println("No Wi-Fi yet - reading kept locally, nothing sent.");
  }
  Serial.println();
}
