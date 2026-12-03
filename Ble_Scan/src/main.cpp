#include <WiFi.h>
#include "mqtt.h"
#include "ble_client.h"


void setup() {
  // pinMode(0, INPUT_PULLUP);
  // digitalWrite(0, LOW);
  // pinMode(2, INPUT_PULLUP);
  // digitalWrite(2, LOW);
  Serial.begin(115200);
  setup_mqtt();
  Serial.print("Setting up BLE client...");
  start_bluetooth_client();
  Serial.print("BLE client started...");

}

void loop() {
  // Kiểm tra và xử lý kết nối MQTT
  mqtt_loop();
  do_client_tasks();

}
