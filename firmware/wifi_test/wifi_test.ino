// wifi_test: sends a fake {label, confidence} to receiver.py on the Mac.
// No microphone, no model: only checks Wi-Fi + token + receiver + whitelist.
#include <WiFi.h>
#include <HTTPClient.h>
#include "secrets.h"

// ---- Settings ----
const char* LABEL = "slack";        // "noise" is ignored by the receiver. Try "elly" only with SEND_ONCE = true.
const float CONFIDENCE = 0.99;
const bool  SEND_ONCE = true;      // true: send one request and stop
const unsigned long INTERVAL_MS = 5000;
// ------------------

bool sentOnce = false;

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Connecting to Wi-Fi");
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) {
    delay(500);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("\nConnected, board IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\nWi-Fi failed (wrong name/password, or 5 GHz only?)");
  }
}

void setup() {
  Serial.begin(115200);
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 3000) delay(10);   // wait for the USB serial monitor
  connectWifi();
}

void loop() {
  if (SEND_ONCE && sentOnce) { delay(1000); return; }
  if (WiFi.status() != WL_CONNECTED) {
    connectWifi();
    delay(2000);
    return;
  }

  String url = String("http://") + HOST_IP + ":" + HOST_PORT + "/api/command";
  String body = String("{\"label\":\"") + LABEL + "\",\"confidence\":" + String(CONFIDENCE, 2) + "}";

  HTTPClient http;
  http.setTimeout(3000);
  http.begin(url);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-EXS-Token", EXS_TOKEN);
  int code = http.POST(body);
  Serial.print("POST ");
  Serial.print(url);
  Serial.print("  ");
  Serial.print(body);
  Serial.print("  ->  ");
  Serial.println(code);            // 200 ok, 401 wrong token, 400 label not allowed, negative = network error
  if (code > 0) Serial.println(http.getString());
  http.end();
  if (code > 0) sentOnce = true;
  delay(INTERVAL_MS);
}