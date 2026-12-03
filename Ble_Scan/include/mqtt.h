#ifndef MQTT_H
#define MQTT_H

#include <Arduino.h>
#include <WiFi.h>

// Khai báo các biến được định nghĩa trong mqtt.cpp
extern const char* ssid;
extern const char* password;

extern const char* tcp_server;
extern const int tcp_port;

extern WiFiClient espClient;

extern String device_id;
extern String mac_address;
extern bool transmitting;
extern unsigned long start_time;
extern const int ledPin;

// Khai báo các hàm giao tiếp (giữ tên setup_mqtt và mqtt_loop để tương thích với main.cpp)
void setup_wifi();
void reconnect_tcp();
void send_rssi(String mac_address, int rssi);
void check_incoming_command();
void mqtt_loop();
void setup_mqtt();

#endif