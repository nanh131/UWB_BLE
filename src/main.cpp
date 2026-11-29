#include <Arduino.h>
#include "app_config.h"
#include "UWB.h"
#include "tag_tcp.h"

static bool uwbReady = false;
static uint32_t lastAnchorLog = 0;

#if UWB_IS_TAG
static bool tcpStarted = false;
static uint32_t tagStartedMs = 0;
static uint32_t lastReportMs = 0;
static uint32_t lastUpdateCounter[4] = {};

// Bao cao nhung phep do THUC, khong phai so anchor da tung nhin thay.
// Call only in Arduino loop, same context as UWB callbacks.
static void printTagUwbDiagnostics() {
  const uint32_t now = millis();
  if (uint32_t(now - lastReportMs) < 5000) return;
  lastReportMs = now;

  uint8_t fresh = 0;
  Serial.printf("\n[UWB-DIAG] seen_ever=%u/4 library_active=%u tcp=%s\n",
                uwbGetAnchorCount(), uwbGetDeviceCount(),
                tcpStarted ? "ON" : "OFF");
  for (uint8_t i = 0; i < 4; ++i) {
    const uint16_t id = ANCHOR_SHORT_IDS[i];
    UwbAnchorData data;
    bool found = false;
    for (uint8_t j = 0; j < uwbGetAnchorCount(); ++j) {
      if (uwbGetAnchor(j, data) && data.shortAddress == id) {
        found = true;
        break;
      }
    }
    if (!found) {
      Serial.printf("  A%u [0x%04X] NEVER_SEEN\n", i + 1, id);
      continue;
    }
    const uint32_t delta = data.updateCounter - lastUpdateCounter[i];
    lastUpdateCounter[i] = data.updateCounter;
    if (!data.hasRange) {
      Serial.printf("  A%u [0x%04X] DISCOVERED_NO_RANGE new_5s=%lu\n",
                    i + 1, id, (unsigned long)delta);
      continue;
    }
    if (data.isFresh) ++fresh;
    Serial.printf("  A%u [0x%04X] %s range=%.3fm rx=%.1fdBm age=%lums new_5s=%lu\n",
                  i + 1, id, data.isFresh ? "FRESH" : "STALE",
                  data.distanceM, data.rxPowerDbm,
                  (unsigned long)(now - data.lastRangeMs), (unsigned long)delta);
  }
  Serial.printf("[UWB-DIAG] fresh=%u/4 (fresh<2000ms). RAW: PC receives a row every %lums while capturing.\n",
                fresh, (unsigned long)RAW_INTERVAL_MS);
}
#endif

void setup() {
  Serial.begin(115200);
  delay(800);
#if UWB_IS_TAG
  Serial.printf("\n[TAG] EUI=%s\n", TAG_EUI);
  uwbReady = uwbBeginTag(TAG_EUI);
  tagStartedMs = millis();
  if (uwbReady) {
#if TAG_TCP_ENABLE
    Serial.printf("[DIAG] UWB-only first %lu ms, then start WiFi/TCP.\n",
                  (unsigned long)TAG_TCP_START_DELAY_MS);
#else
    Serial.println("[DIAG] WiFi/TCP DISABLED for UWB isolation test.");
#endif
  }
#else
  const char* eui = ANCHOR_EUIS[UWB_ANCHOR_NUMBER - 1];
  Serial.printf("\n[ANCHOR %u] EUI=%s\n", UWB_ANCHOR_NUMBER, eui);
  uwbReady = uwbBeginAnchor(eui);
#endif
  if (!uwbReady) Serial.println("[FATAL] DW1000 init failed. Check power/SPI/IRQ.");
}

void loop() {
  if (!uwbReady) { delay(1000); return; }
  // UWB va callbacks luon chay tai day; TCP task chi xu ly WiFi va Queue.
  uwbLoop();
#if UWB_IS_TAG
  const uint32_t now = millis();
#if TAG_TCP_ENABLE
  if (!tcpStarted && uint32_t(now - tagStartedMs) >= TAG_TCP_START_DELAY_MS) {
    // Khoi dong TCP sau khi UWB co thoi gian discovery doc lap.
    Serial.println("[DIAG] Starting TCP now. Observe whether ranging quality changes.");
    tagTcpBegin();
    tcpStarted = true;
  }
#endif
  if (tcpStarted) {
    tagTcpCapturePoll();
    tagTcpStatusPoll();
  }
  printTagUwbDiagnostics();
#else
  uint32_t now = millis();
  if (uint32_t(now - lastAnchorLog) >= 3000) {
    lastAnchorLog = now;
    Serial.printf("[ANCHOR %u] Active peers=%u\n",
                  UWB_ANCHOR_NUMBER, uwbGetDeviceCount());
  }
#endif
}
