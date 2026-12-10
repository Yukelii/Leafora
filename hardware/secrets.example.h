// Leafora — template for your private Wi-Fi settings.
//
// How to use it:
//   1. Copy this file to hardware/secrets.h
//   2. Replace the two values below with your own network name and password
//   3. Keep secrets.h out of GitHub (it is already listed in .gitignore)
//
// The network must be 2.4 GHz. The ESP32 cannot see 5 GHz-only networks.

#define WIFI_SSID     "your-wifi-name"
#define WIFI_PASSWORD "your-wifi-password"

// Device key the backend expects in the X-Device-Key header.
// Use the same value as SENSOR_API_KEYS in backend/.env.
#define SENSOR_DEVICE_KEY "your-device-key"
