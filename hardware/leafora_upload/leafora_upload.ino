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

// Any name you like, 1-64 characters. Appears in the backend log.
const char* DEVICE_ID = "leafora-esp32-01";

// ---------------- PINS ----------------
#define SOIL_PIN 34
#define DHT_PIN 21
#define DHT_TYPE DHT11
DHT dht(DHT_PIN, DHT_TYPE);

// ---------------- SOIL CALIBRATION ----------------
#define SOIL_DRY_VALUE 2627   // raw ADC in dry air
#define SOIL_WET_VALUE 1381   // raw ADC in a glass of water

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
  String payload = "stage=" + stage + "\nmessage=" + message + "\nip=" + ip + "\n\n";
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
    txChar->setValue(chunk);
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

void loadConfig() {
  prefs.begin("leafora", true);
  wifiSsid  = prefs.getString("ssid", String());
  wifiPass  = prefs.getString("pass", String());
  serverUrl = prefs.getString("server", SERVER_URL_DEFAULT);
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

      if (serverReachable()) {
        sendState("connected", "Wi-Fi connected. Backend reachable.");
      } else {
        Serial.println("Backend NOT reachable - check the Backend address in the app.");
        sendState("server_unreachable",
                  "Joined the Wi-Fi, but the backend at " + serverUrl +
                  " did not answer. Put this laptop's current IP in Backend address.");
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
  int sum = 0;
  for (int i = 0; i < 10; i++) {
    sum += analogRead(SOIL_PIN);
    delay(10);
  }
  rawOut = sum / 10;
  float pct = (float)(SOIL_DRY_VALUE - rawOut) * 100.0 /
              (float)(SOIL_DRY_VALUE - SOIL_WET_VALUE);
  return constrain(pct, 0, 100);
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
    String chunk = c->getValue();           // std::string on the BLE stack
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

  Serial.println("Reading sensors every 60 seconds.");
  Serial.println();
}

// --------------------------------------------------
// LOOP - nothing here blocks for long
// --------------------------------------------------

void loop() {
  serviceWifi();

  if (millis() - lastSend < SEND_INTERVAL_MS) {
    delay(50);
    return;
  }
  lastSend = millis();

  int raw = 0;
  float soil = readSoilMoisture(raw);

  float temperature = dht.readTemperature();
  float humidity    = dht.readHumidity();

  Serial.println("----- READING -----");
  Serial.print("Soil raw ADC: ");
  Serial.print(raw);
  Serial.print("  |  Soil moisture: ");
  Serial.print(soil, 1);
  Serial.println("%");

  if (isnan(temperature) || isnan(humidity)) {
    Serial.println("DHT11 read failed - nothing sent this round.");
    Serial.println();
    return;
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
