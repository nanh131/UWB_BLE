#include "mqtt.h"
#include <WiFi.h>

// Cấu hình Wi-Fi
const char* ssid = "Rang Dong Lab_2G";
const char* password = "ktdt123456";

// Cấu hình TCP Server (Trỏ tới IP máy tính đang chạy code Python và cổng 5000)
const char* tcp_server = "192.168.31.190";
const int tcp_port = 5000;

// Đối tượng TCP Client
WiFiClient espClient;

// Thông tin thiết bị
String device_id = "ESP32_5";
String mac_address;
bool transmitting = false;
unsigned long start_time = 0;
const int ledPin = 12;

// Kết nối Wi-Fi
void setup_wifi() {
  Serial.println("Dang ket noi Wi-Fi...");
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nWi-Fi ket noi thanh cong!");
  Serial.print("ESP32 IP: ");
  Serial.println(WiFi.localIP());

  mac_address = WiFi.macAddress();
  Serial.print("MAC ESP32: ");
  Serial.println(mac_address);

  pinMode(ledPin, OUTPUT);
  digitalWrite(ledPin, LOW);
}

// Kết nối TCP tới máy tính
void reconnect_tcp() {
  while (WiFi.status() == WL_CONNECTED && !espClient.connected()) {
    Serial.print("Dang ket noi TCP den ");
    Serial.print(tcp_server);
    Serial.print(":");
    Serial.println(tcp_port);

    if (espClient.connect(tcp_server, tcp_port)) {
      Serial.println("TCP ket noi thanh cong!");
      espClient.setNoDelay(true); // Gửi gói tin ngay lập tức, không chờ gom bộ đệm
      digitalWrite(ledPin, HIGH);
    } else {
      Serial.println("TCP that bai! Thu lai sau 3 giay...");
      digitalWrite(ledPin, LOW);
      delay(3000);
    }
  }
}

// Gửi dữ liệu RSSI qua TCP
void send_rssi(String mac, int rssi) {
  if (!espClient.connected()) {
    Serial.println("Chua ket noi TCP, bo qua ban tin RSSI.");
    return;
  }

  String json_data = "{";
  json_data += "\"id\":\"" + device_id + "\",";
  json_data += "\"mac\":\"" + mac + "\",";
  json_data += "\"rssi\":" + String(rssi);
  json_data += "}";

  // Dùng println để gửi kèm ký tự xuống dòng '\n' giúp TCP Server tách gói tin nhanh chóng
  size_t sent = espClient.println(json_data);

  if (sent > 0) {
    Serial.println("Gui TCP thanh cong: " + json_data);
  } else {
    Serial.println("Gui TCP that bai: " + json_data);
  }
}

// Kiểm tra lệnh gửi từ TCP Server (nếu có)
void check_incoming_command() {
  while (espClient.available()) {
    String message = espClient.readStringUntil('\n');
    message.trim();

    if (message.length() > 0) {
      Serial.print("Nhan lenh TCP: ");
      Serial.println(message);

      if (message == "start") {
        Serial.println("Nhan lenh START!");
        transmitting = true;
        start_time = millis();

        digitalWrite(ledPin, LOW);
        delay(100);
        digitalWrite(ledPin, HIGH);
      }
    }
  }
}

// Vòng lặp duy trì kết nối (giữ tên mqtt_loop để không phải sửa main.cpp)
void mqtt_loop() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Wi-Fi mat ket noi!");
    digitalWrite(ledPin, LOW);
    return;
  }

  if (!espClient.connected()) {
    reconnect_tcp();
  }

  check_incoming_command();
}

// Khởi tạo kết nối (giữ tên setup_mqtt để không phải sửa main.cpp)
void setup_mqtt() {
  setup_wifi();
  reconnect_tcp();
}