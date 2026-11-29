#include "app_config.h"
#if UWB_IS_TAG

#include "tag_tcp.h"
#include "UWB.h"
#include <WiFi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// RAW-v1: one interval-based UWB snapshot/500ms while Python capture is ON.
// One value per anchor: latest NEW range since the preceding snapshot, if any.
// Missing value => blank fields, never 0 or previously measured range.
// The UWB ranging loop NEVER calls WiFi nor waits for TCP.
namespace {
constexpr size_t CAPTURE_ID_SIZE = 21;
constexpr uint32_t ACK_TIMEOUT_MS = 2500;
constexpr uint32_t WIFI_RETRY_MS = 4000;
constexpr uint32_t TCP_RETRY_MS = 2000;

struct Snapshot {
  char captureId[CAPTURE_ID_SIZE];
  uint32_t bootId;
  uint32_t seq;
  uint32_t timeMs;
  float rangeM[4];
  float rxDbm[4];
  uint32_t ageMs[4];
  uint32_t measuredMs[4];
  uint32_t spanMs;
  uint8_t validCount;
  uint8_t validMask;
  uint8_t seenMask;
};
struct CaptureState {
  bool active = false;
  uint32_t epoch = 0;
  uint32_t startMs = 0;
  char id[CAPTURE_ID_SIZE] = {};
};

QueueHandle_t queueHandle = nullptr;
portMUX_TYPE stateMux = portMUX_INITIALIZER_UNLOCKED;
CaptureState sharedState;
uint32_t bootId = 0;
uint32_t seqCounter = 0;
uint32_t queueDrops = 0;
uint32_t pushed = 0;
uint32_t zeroAnchor = 0;
uint32_t oneAnchor = 0;
uint32_t twoAnchor = 0;
uint32_t threeAnchor = 0;
uint32_t fourAnchor = 0;

CaptureState readState() {
  CaptureState st;
  portENTER_CRITICAL(&stateMux);
  st = sharedState;
  portEXIT_CRITICAL(&stateMux);
  return st;
}

void changeCapture(const char* id, bool active) {
  portENTER_CRITICAL(&stateMux);
  sharedState.active = active;
  ++sharedState.epoch;
  sharedState.startMs = millis();
  if (active && id) {
    strncpy(sharedState.id, id, CAPTURE_ID_SIZE - 1);
    sharedState.id[CAPTURE_ID_SIZE - 1] = '\0';
  } else {
    sharedState.id[0] = '\0';
  }
  portEXIT_CRITICAL(&stateMux);
  if (queueHandle) xQueueReset(queueHandle);
}

void stopIfActive() {
  if (readState().active) changeCapture(nullptr, false);
}

bool idValid(const char* id) {
  if (!id) return false;
  size_t n = strlen(id);
  if (n < 1 || n >= CAPTURE_ID_SIZE) return false;
  for (size_t i = 0; i < n; ++i) {
    char c = id[i];
    if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
          (c >= '0' && c <= '9') || c == '_' || c == '-')) return false;
  }
  return true;
}

// Frame has exactly 26 CSV fields: DATA_RAW,... plus 4x distance/rx/age/measured.
bool buildWireLine(const Snapshot& s, char* dst, size_t cap) {
  int n = snprintf(dst, cap, "DATA_RAW,%s,%08lX,%lu,%s,%lu",
                   s.captureId, (unsigned long)s.bootId,
                   (unsigned long)s.seq, TAG_ID, (unsigned long)s.timeMs);
  if (n < 0 || (size_t)n >= cap) return false;
  for (int i = 0; i < 4; ++i) {
    int add;
    if (s.validMask & (1u << i)) {
      if (isfinite(s.rxDbm[i])) {
        add = snprintf(dst + n, cap - n, ",%.7g,%.6g,%lu,%lu",
                       (double)s.rangeM[i], (double)s.rxDbm[i],
                       (unsigned long)s.ageMs[i], (unsigned long)s.measuredMs[i]);
      } else {
        add = snprintf(dst + n, cap - n, ",%.7g,,%lu,%lu",
                       (double)s.rangeM[i],
                       (unsigned long)s.ageMs[i], (unsigned long)s.measuredMs[i]);
      }
    } else {
      add = snprintf(dst + n, cap - n, ",,,,");
    }
    if (add < 0 || (size_t)add >= cap - n) return false;
    n += add;
  }
  int add = snprintf(dst + n, cap - n, ",%lu,%u,%u,%u\n",
                     (unsigned long)s.spanMs, (unsigned)s.validCount,
                     (unsigned)s.validMask, (unsigned)s.seenMask);
  return add >= 0 && (size_t)add < cap - n;
}

void tcpWorker(void*) {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFiClient client;
  uint32_t lastWifiAttempt = millis();
  uint32_t lastTcpAttempt = 0;
  Snapshot inFlight{};
  bool pendingAck = false;
  uint32_t pendingAt = 0;
  char rxBuf[100] = {};
  size_t rxLen = 0;

  for (;;) {
    const uint32_t now = millis();
    if (WiFi.status() != WL_CONNECTED) {
      if (client.connected()) client.stop();
      stopIfActive();
      pendingAck = false;
      rxLen = 0;
      if (uint32_t(now - lastWifiAttempt) >= WIFI_RETRY_MS) {
        lastWifiAttempt = now;
        WiFi.disconnect();
        WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
        Serial.println("[TCP] WiFi reconnect...");
      }
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }
    if (!client.connected()) {
      stopIfActive(); // Stop session when disconnected: prevent mislabeling next grid.
      pendingAck = false;
      rxLen = 0;
      if (uint32_t(now - lastTcpAttempt) >= TCP_RETRY_MS) {
        lastTcpAttempt = now;
        Serial.printf("[TCP] Connect %s:%u\n", PC_IP, PC_PORT);
        if (client.connect(PC_IP, PC_PORT)) {
          client.setNoDelay(true);
          client.printf("HELLO_RAW,%08lX,%s,500\n", (unsigned long)bootId, TAG_ID);
          Serial.printf("[TCP] Connected to PC. IP=%s\n", WiFi.localIP().toString().c_str());
        }
      }
      vTaskDelay(pdMS_TO_TICKS(30));
      continue;
    }

    while (client.available() > 0) {
      char ch = (char)client.read();
      if (ch == '\r') continue;
      if (ch == '\n') {
        rxBuf[rxLen] = '\0';
        if (strncmp(rxBuf, "START_RAW,", 10) == 0) {
          const char* id = rxBuf + 10;
          if (idValid(id)) {
            changeCapture(id, true);
            pendingAck = false;
            client.printf("READY_RAW,%s,500\n", id);
            Serial.printf("[RAW] START id=%s interval=500ms\n", id);
          } else {
            client.print("ERROR,BAD_START_RAW\n");
          }
        } else if (strncmp(rxBuf, "STOP,", 5) == 0) {
          CaptureState st = readState();
          if (st.active && strcmp(st.id, rxBuf + 5) == 0) {
            changeCapture(nullptr, false);
            pendingAck = false;
            client.printf("STOPPED,%s\n", rxBuf + 5);
            Serial.printf("[RAW] STOP id=%s\n", rxBuf + 5);
          }
        } else if (strncmp(rxBuf, "ACK,", 4) == 0 && pendingAck) {
          char expected[64];
          snprintf(expected, sizeof(expected), "ACK,%s,%lu", inFlight.captureId,
                   (unsigned long)inFlight.seq);
          if (strcmp(rxBuf, expected) == 0) pendingAck = false;
        }
        rxLen = 0;
      } else if (rxLen < sizeof(rxBuf) - 1) {
        rxBuf[rxLen++] = ch;
      } else {
        rxLen = 0;
      }
    }

    if (pendingAck && uint32_t(now - pendingAt) > ACK_TIMEOUT_MS) {
      Serial.println("[TCP] ACK timeout, ending capture to protect labels");
      client.stop();
      stopIfActive();
      pendingAck = false;
      continue;
    }

    CaptureState st = readState();
    if (st.active && !pendingAck && xQueueReceive(queueHandle, &inFlight, 0) == pdTRUE) {
      if (strcmp(st.id, inFlight.captureId) != 0) continue;
      char wire[384];
      if (!buildWireLine(inFlight, wire, sizeof(wire))) {
        Serial.println("[TCP] ERROR serializing RAW frame");
        continue;
      }
      size_t len = strlen(wire);
      if (client.write((const uint8_t*)wire, len) == len) {
        pendingAck = true;
        pendingAt = millis();
      } else {
        client.stop();
        stopIfActive();
      }
    }
    vTaskDelay(pdMS_TO_TICKS(10));
  }
}
} // namespace

void tagTcpBegin() {
  bootId = esp_random();
  queueHandle = xQueueCreate(QUEUE_CAPACITY, sizeof(Snapshot));
  if (!queueHandle) {
    Serial.println("[FATAL] Failed to create RAW queue");
    return;
  }
  BaseType_t ok = xTaskCreatePinnedToCore(
      tcpWorker, "TcpRawSender", 8192, nullptr, 1, nullptr, 0);
  if (ok != pdPASS) Serial.println("[FATAL] Failed to start RAW TCP task");
  Serial.printf("[TAG] RAW boot=%08lX; waiting for START_RAW from PC\n",
                (unsigned long)bootId);
}

void tagTcpCapturePoll() {
  if (!queueHandle) return;
  static uint32_t observedEpoch = 0;
  static uint32_t lastTick = 0;
  static uint32_t observedCounters[4] = {};
  CaptureState st = readState();
  if (st.epoch != observedEpoch) {
    observedEpoch = st.epoch;
    lastTick = st.startMs;
    // Set baseline to counters at START: no pre-grid samples allowed.
    for (int i = 0; i < 4; ++i) {
      observedCounters[i] = 0;
      UwbAnchorData a;
      for (int j = 0; j < uwbGetAnchorCount(); ++j) {
        if (uwbGetAnchor(j, a) && a.shortAddress == ANCHOR_SHORT_IDS[i]) {
          observedCounters[i] = a.updateCounter;
          break;
        }
      }
    }
  }
  if (!st.active) return;
  const uint32_t now = millis();
  if (uint32_t(now - lastTick) < RAW_INTERVAL_MS) return;
  // When the CPU is late, skip missed ticks, never burst old samples.
  lastTick = now;

  Snapshot s{};
  strncpy(s.captureId, st.id, sizeof(s.captureId) - 1);
  s.bootId = bootId;
  s.timeMs = now;
  uint32_t minAge = UINT32_MAX, maxAge = 0;

  for (int i = 0; i < 4; ++i) {
    UwbAnchorData a{};
    bool found = false;
    for (int j = 0; j < uwbGetAnchorCount(); ++j) {
      if (uwbGetAnchor(j, a) && a.shortAddress == ANCHOR_SHORT_IDS[i]) {
        found = true;
        break;
      }
    }
    if (!found) continue;
    s.seenMask |= (1u << i);
    // Missing for this interval if anchor was found but it did NOT have a new range.
    if (!a.hasRange || a.updateCounter == observedCounters[i] ||
        !isfinite(a.distanceM)) continue;
    // Updating counters even if queue is full guarantees no stale reuse next tick.
    observedCounters[i] = a.updateCounter;
    if (int32_t(a.lastRangeMs - st.startMs) < 0) continue;
    const uint32_t age = uint32_t(now - a.lastRangeMs);
    s.rangeM[i] = a.distanceM;
    s.rxDbm[i] = a.rxPowerDbm;
    s.ageMs[i] = age;
    s.measuredMs[i] = a.lastRangeMs;
    s.validMask |= (1u << i);
    ++s.validCount;
    if (age < minAge) minAge = age;
    if (age > maxAge) maxAge = age;
  }
  s.spanMs = (s.validCount >= 2) ? (maxAge - minAge) : 0;

  CaptureState check = readState();
  if (!check.active || check.epoch != st.epoch) return;
  s.seq = ++seqCounter;
  switch (s.validCount) {
    case 0: ++zeroAnchor; break;
    case 1: ++oneAnchor; break;
    case 2: ++twoAnchor; break;
    case 3: ++threeAnchor; break;
    case 4: ++fourAnchor; break;
  }
  if (xQueueSend(queueHandle, &s, 0) == pdTRUE) {
    ++pushed;
  } else {
    ++queueDrops; // Sequence gaps in CSV reveal losses.
  }
}

void tagTcpStatusPoll() {
  static uint32_t previous = 0;
  uint32_t now = millis();
  if (uint32_t(now - previous) < 5000) return;
  previous = now;
  CaptureState st = readState();
  Serial.printf("[RAW] capture=%s seen=%u/4 interval=%lums sent_to_queue=%lu "
                "queue=%u drops=%lu counts_0_1_2_3_4=%lu/%lu/%lu/%lu/%lu\n",
                st.active ? st.id : "OFF", (unsigned)uwbGetAnchorCount(),
                (unsigned long)RAW_INTERVAL_MS, (unsigned long)pushed,
                queueHandle ? (unsigned)uxQueueMessagesWaiting(queueHandle) : 0,
                (unsigned long)queueDrops,
                (unsigned long)zeroAnchor, (unsigned long)oneAnchor,
                (unsigned long)twoAnchor, (unsigned long)threeAnchor,
                (unsigned long)fourAnchor);
}
#endif
