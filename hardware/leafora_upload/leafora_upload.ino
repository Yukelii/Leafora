/*
  Leafora — Sensor Upload Sketch

  Purpose:
  Read the capacitive soil moisture sensor and the DHT11 (3-pin module),
  then send one reading to the Leafora backend every 60 seconds.

  The backend accepts it at:  POST /api/sensors
  and answers with HTTP 201 + JSON when the reading is stored.

  --------------------------------------------------
  WIRING (same as the component test)
  --------------------------------------------------

  Capacitive Soil Moisture Sensor:
    VCC  -> 3V3   (never 5V)
    GND  -> GND
    AOUT -> GPIO 34

  DHT11 (3-pin module):
    VCC  -> 3V3
    DATA -> GPIO 21
    GND  -> GND

  --------------------------------------------------
  LIBRARIES NEEDED
  --------------------------------------------------
    1. DHT sensor library by Adafruit
    2. Adafruit Unified Sensor
    (Wi-Fi and HTTP come with the ESP32 board package)

  --------------------------------------------------
  WHAT YOU MUST EDIT BELOW
  --------------------------------------------------
    WIFI_SSID / WIFI_PASSWORD  -> live in hardware/secrets.h, NOT here
                                  (copy secrets.example.h to secrets.h)
                                  so your password never reaches GitHub
    SERVER_URL                 -> http://<PC LAN IP>:8000
                                  run `ipconfig` on the PC and look for
                                  "IPv4 Address" under the Wi-Fi adapter
    SOIL_DRY_VALUE / SOIL_WET_VALUE -> your own calibration numbers
*/

#include <WiFi.h>
#include <HTTPClient.h>
#include <DHT.h>

// ---------------- NETWORK CONFIGURATION ----------------

// Wi-Fi name and password come from hardware/secrets.h, which git ignores.
// If that file is missing, the build stops here with a clear message.
#if __has_include("../../secrets.h")
  #include "../../secrets.h"
#elif __has_include("secrets.h")
  #include "secrets.h"
#else
  #error "Missing hardware/secrets.h - copy hardware/secrets.example.h to hardware/secrets.h and fill in your Wi-Fi name and password."
#endif

// Must match the network the PC is on, and must be 2.4 GHz.
// WIFI_SSID and WIFI_PASSWORD now come from secrets.h

// The PC running the backend. No trailing slash.
// This PC's Wi-Fi address is 192.168.18.9 (checked).
// Change networks again? Run `ipconfig` and edit this, then upload again.
const char* SERVER_URL = "http://192.168.18.9:8000";

// Any name you like, 1-64 characters. Appears in the backend log.
const char* DEVICE_ID = "leafora-esp32-01";

// ---------------- PIN CONFIGURATION ----------------

#define SOIL_PIN 34
#define DHT_PIN 21
#define DHT_TYPE DHT11

DHT dht(DHT_PIN, DHT_TYPE);

// ---------------- SOIL CALIBRATION ----------------

// Raw ADC value in dry air (about 2600 on a healthy sensor).
#define SOIL_DRY_VALUE 2627
// Raw ADC value in a glass of water (about 1100).
#define SOIL_WET_VALUE 1381

// ---------------- TIMING ----------------

// One reading per minute. The backend needs 3 readings within 24 hours
// before it can build its weather hint, and this is well inside that.
const unsigned long SEND_INTERVAL_MS = 60000;
unsigned long lastSend = 0;

// --------------------------------------------------
// HELPERS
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

void connectWiFi() {
  Serial.print("Connecting to Wi-Fi: ");
  Serial.println(WIFI_SSID);  // name only, the password is never printed

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 20000) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("Wi-Fi connected. ESP32 IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("Wi-Fi FAILED. Check the name, the password,");
    Serial.println("and that the network is 2.4 GHz (not 5 GHz).");
  }
}

// Returns true when the backend answered 201 (stored).
bool sendReading(float soil, float temp, float hum) {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Wi-Fi is down, reconnecting...");
    connectWiFi();
    if (WiFi.status() != WL_CONNECTED) return false;
  }

  // Build the JSON body. Only the fields the backend accepts:
  // no pressure (the DHT11 has none), no timestamp (the server adds UTC).
  String body = "{";
  body += "\"device_id\":\"" + String(DEVICE_ID) + "\",";
  body += "\"soil_moisture\":" + String(soil, 1) + ",";
  body += "\"temperature\":" + String(temp, 1) + ",";
  body += "\"humidity\":" + String(hum, 1);
  body += "}";

  String url = String(SERVER_URL) + "/api/sensors";

  HTTPClient http;
  http.begin(url);
  http.setTimeout(10000);
  http.addHeader("Content-Type", "application/json");

  Serial.print("POST ");
  Serial.println(url);
  Serial.print("Body: ");
  Serial.println(body);

  int code = http.POST(body);

  if (code == 201) {
    Serial.println("Backend replied 201 CREATED - reading stored.");
    Serial.println(http.getString());
    http.end();
    return true;
  }

  if (code > 0) {
    Serial.print("Backend replied HTTP ");
    Serial.print(code);
    Serial.print(" : ");
    Serial.println(http.getString());
  } else {
    Serial.print("No answer from the server (");
    Serial.print(http.errorToString(code));
    Serial.println("). Is the backend running and the IP correct?");
  }

  http.end();
  return false;
}

// --------------------------------------------------
// SETUP
// --------------------------------------------------

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println();
  Serial.println("======================================");
  Serial.println("   LEAFORA - SENSOR UPLOAD");
  Serial.println("======================================");

  pinMode(SOIL_PIN, INPUT);
  analogReadResolution(12);
  dht.begin();

  connectWiFi();

  Serial.println("First reading in a few seconds...");
  Serial.println();
}

// --------------------------------------------------
// LOOP
// --------------------------------------------------

void loop() {
  if (millis() - lastSend < SEND_INTERVAL_MS) {
    delay(500);
    return;
  }
  lastSend = millis();

  int raw = 0;
  float soil = readSoilMoisture(raw);

  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();

  Serial.println("----- READING -----");
  Serial.print("Soil raw ADC: ");
  Serial.print(raw);
  Serial.print("  |  Soil moisture: ");
  Serial.print(soil, 1);
  Serial.println("%");

  if (isnan(temperature) || isnan(humidity)) {
    Serial.println("DHT11 read failed - nothing sent this round.");
    Serial.println("Fix the DATA pin, then it will send next time.");
    Serial.println();
    return;
  }

  Serial.print("Temperature: ");
  Serial.print(temperature, 1);
  Serial.print(" C  |  Humidity: ");
  Serial.print(humidity, 1);
  Serial.println("%");

  bool ok = sendReading(soil, temperature, humidity);
  Serial.println(ok ? "Sent OK." : "Send failed - will retry next round.");
  Serial.println();
}
