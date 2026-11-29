#include "MQTT.h"

#include <WiFi.h>
#include <PubSubClient.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>
#include <stdio.h>

namespace {
constexpr UBaseType_t MQTT_QUEUE_LENGTH = 32;

QueueHandle_t uwbQueue = nullptr;
WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);

const char* wifiSsid = nullptr;
const char* wifiPassword = nullptr;
const char* brokerHost = nullptr;
const char* mqttClientId = nullptr;
const char* mqttTopic = nullptr;
uint16_t brokerPort = 1883;

void Task_MQTT(void* parameter) {
    (void)parameter;

    WiFi.mode(WIFI_STA);
    WiFi.begin(wifiSsid, wifiPassword);

    mqttClient.setServer(brokerHost, brokerPort);
    mqttClient.setBufferSize(512);
    mqttClient.setSocketTimeout(10);

    uint32_t lastWifiRetry = millis();
    uint32_t lastMqttRetry = millis() - 3000UL;
    UwbMqttData data{};
    char payload[320];

    while (true) {
        const uint32_t now = millis();

        if (WiFi.status() != WL_CONNECTED) {
            if ((uint32_t)(now - lastWifiRetry) >= 5000UL) {
                lastWifiRetry = now;
                WiFi.reconnect();
            }
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        if (!mqttClient.connected()) {
            if ((uint32_t)(now - lastMqttRetry) >= 5000UL) {
                lastMqttRetry = now;
                if (mqttClient.connect(mqttClientId)) {
                    Serial.println("[MQTT] Connected");
                } else {
                    Serial.printf("[MQTT] Connect failed, state=%d\n", mqttClient.state());
                }
            }
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        mqttClient.loop();

        if (xQueueReceive(uwbQueue, &data, pdMS_TO_TICKS(20)) == pdTRUE) {
            const int length = snprintf(
                payload, sizeof(payload),
                "{\"tag\":\"T1\",\"a1_id\":%u,\"a1_m\":%.3f,\"a1_rx_dbm\":%.1f,"
                "\"a2_id\":%u,\"a2_m\":%.3f,\"a2_rx_dbm\":%.1f,"
                "\"x_m\":%.3f,\"error_m\":%.3f,\"timestamp_ms\":%lu}",
                (unsigned)data.anchor1ID,
                data.distanceA1,
                data.rxPowerA1,
                (unsigned)data.anchor2ID,
                data.distanceA2,
                data.rxPowerA2,
                data.x,
                data.error,
                (unsigned long)data.timestampMs
            );

            if (mqttClient.publish(mqttTopic, payload)) {
                Serial.printf("[MQTT] SENT: %s\n", payload);
            }
             else {
                Serial.println("[MQTT] Publish failed");
            }

            if (!mqttClient.publish(mqttTopic, payload)) {
                Serial.println("[MQTT] Publish failed");
            }
        }
    }
}
} // namespace

bool mqttBegin(const char* ssid,
               const char* password,
               const char* host,
               uint16_t port,
               const char* clientId,
               const char* topic) {
    if (uwbQueue != nullptr || !ssid || !password || !host || !clientId || !topic) {
        return false;
    }

    wifiSsid = ssid;
    wifiPassword = password;
    brokerHost = host;
    brokerPort = port;
    mqttClientId = clientId;
    mqttTopic = topic;

    uwbQueue = xQueueCreate(MQTT_QUEUE_LENGTH, sizeof(UwbMqttData));
    if (uwbQueue == nullptr) {
        Serial.println("[MQTT] Cannot create queue");
        return false;
    }

    BaseType_t created = xTaskCreatePinnedToCore(
        Task_MQTT, "Task_MQTT", 6144, nullptr, 1, nullptr, 0);

    if (created != pdPASS) {
        vQueueDelete(uwbQueue);
        uwbQueue = nullptr;
        Serial.println("[MQTT] Cannot create task");
        return false;
    }
    return true;
}

bool mqttQueueUwb(const UwbMqttData& data) {
    return (uwbQueue != nullptr) &&
           (xQueueSendToBack(uwbQueue, &data, 0) == pdTRUE);
}
