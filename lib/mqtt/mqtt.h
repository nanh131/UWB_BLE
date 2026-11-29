#pragma once

#include <Arduino.h>

// Anh chup du lieu UWB khi ca 2 Anchor con duoc xem la hop le.
// timestampMs = thoi diem lay anh chup (millis), khong phai thoi diem tung phep do.
struct UwbMqttData {
    uint16_t anchor1ID;
    uint16_t anchor2ID;
    float distanceA1;
    float distanceA2;
    float rxPowerA1;
    float rxPowerA2;
    float x;
    float error;
    uint32_t timestampMs;
};

// Tao Queue va khoi dong Task_MQTT tren core 0.
// ssid, password, host, clientId, topic can ton tai trong suot qua trinh chay
// (nen truyen bang hang chuoi khai bao toan cuc).
bool mqttBegin(const char* ssid,
               const char* password,
               const char* host,
               uint16_t port,
               const char* clientId,
               const char* topic);

// Khong ket noi mang tai day: chi dua 1 ban ghi vao FreeRTOS Queue.
// Tra ve false neu Queue chua duoc tao hoac da day.
// Chi goi tu Task, khong goi tu ngat ISR.
bool mqttQueueUwb(const UwbMqttData& data);
