
/*
  Leafora — Component Test Sketch (Standalone)

  Purpose:
  Test the ESP32, Capacitive Soil Moisture Sensor,
  and DHT11 Temperature and Humidity Sensor.

  This sketch does NOT connect to Wi-Fi.
  It does NOT send data to the Leafora backend.
  It only reads sensors and displays the results
  in the Arduino IDE Serial Monitor.

  --------------------------------------------------
  WIRING
  --------------------------------------------------

  Capacitive Soil Moisture Sensor:
    VCC  -> 3V3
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

  --------------------------------------------------
*/

#include <DHT.h>

// ---------------- PIN CONFIGURATION ----------------

#define SOIL_PIN 34
#define DHT_PIN 21
#define DHT_TYPE DHT11

// ---------------- SENSOR INITIALIZATION ----------------

DHT dht(DHT_PIN, DHT_TYPE);

// ---------------- SOIL CALIBRATION ----------------

// Replace these with your actual sensor readings.
#define SOIL_DRY_VALUE 2600
#define SOIL_WET_VALUE 1100

// ---------------- TIMING ----------------

const unsigned long PRINT_INTERVAL_MS = 2000;
unsigned long lastPrint = 0;

// --------------------------------------------------
// SETUP
// --------------------------------------------------

void setup() {

  Serial.begin(115200);
  delay(1000);

  Serial.println();
  Serial.println("======================================");
  Serial.println("   LEAFORA - COMPONENT TEST");
  Serial.println("======================================");

  // Soil moisture sensor
  pinMode(SOIL_PIN, INPUT);
  analogReadResolution(12);

  // DHT11 initialization
  dht.begin();

  Serial.println("Soil Moisture Sensor: Initialized");
  Serial.println("DHT11 Sensor: Initialized");

  Serial.println("--------------------------------------");
  Serial.println("Reading sensors...");
  Serial.println();
}

// --------------------------------------------------
// LOOP
// --------------------------------------------------

void loop() {

  if (millis() - lastPrint < PRINT_INTERVAL_MS) {
    return;
  }

  lastPrint = millis();

  // ================================================
  // 1. SOIL MOISTURE SENSOR
  // ================================================

  int rawSum = 0;

  // Average 10 readings to reduce noise
  for (int i = 0; i < 10; i++) {
    rawSum += analogRead(SOIL_PIN);
    delay(10);
  }

  int raw = rawSum / 10;

  // Convert raw ADC to moisture percentage
  float moisturePct =
    (float)(SOIL_DRY_VALUE - raw) * 100.0 /
    (float)(SOIL_DRY_VALUE - SOIL_WET_VALUE);

  // Limit percentage between 0 and 100
  moisturePct = constrain(moisturePct, 0, 100);

  Serial.println("----- SOIL MOISTURE -----");

  Serial.print("Raw ADC: ");
  Serial.println(raw);

  Serial.print("Soil Moisture: ");
  Serial.print(moisturePct, 1);
  Serial.println("%");


  // ================================================
  // 2. DHT11 TEMPERATURE AND HUMIDITY
  // ================================================

  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();

  Serial.println();
  Serial.println("----- DHT11 SENSOR -----");

  // Check if readings are valid
  if (isnan(temperature) || isnan(humidity)) {

    Serial.println("DHT11: FAILED TO READ");
    Serial.println("Check sensor wiring and connections.");

  } else {

    Serial.print("Temperature: ");
    Serial.print(temperature, 1);
    Serial.println(" C");

    Serial.print("Humidity: ");
    Serial.print(humidity, 1);
    Serial.println("%");
  }

  // ================================================
  // 3. END OF READING
  // ================================================

  Serial.println();
  Serial.println("======================================");
  Serial.println();
}
