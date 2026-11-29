#include "UWB.h"
#include <SPI.h>
#include <DW1000Ranging.h>
#include <math.h>
#include <string.h>

namespace {
// Same GPIO connections as the user's original UWB.cpp.
constexpr uint8_t PIN_MISO = 33;
constexpr uint8_t PIN_MOSI = 13;
constexpr uint8_t PIN_CLK = 14;
constexpr uint8_t PIN_CS = 27;
constexpr uint8_t PIN_IRQ = 25;
constexpr uint8_t PIN_RST = 26;
constexpr uint8_t PIN_WAKEUP = 32;

constexpr uint16_t ANTENNA_DELAY = 16384; // Calibrate for actual hardware later.
constexpr uint16_t REPLY_DELAY_US = 7000;
constexpr uint32_t RANGE_MAX_AGE_MS = 2000;
// RAW captures every finite distance returned by the ranging library; no upper bound applied here.

// EUI is 23 visible chars (8 two-digit hex bytes plus seven colons).
char uwbAddress[24] = {0};
bool tagRole = false;

UwbAnchorData anchorData[UWB_MAX_ANCHORS];
uint8_t anchorCount = 0;

void wakeDW1000() {
    pinMode(PIN_WAKEUP, OUTPUT);
    digitalWrite(PIN_WAKEUP, LOW);
    delay(2);
    digitalWrite(PIN_WAKEUP, HIGH);
    delay(5);
    digitalWrite(PIN_WAKEUP, LOW);
    delay(5);
}

uint32_t readDeviceID() {
    byte data[LEN_DEV_ID] = {};
    DW1000.readBytes(DEV_ID, NO_SUB, data, LEN_DEV_ID);
    return uint32_t(data[0]) |
           (uint32_t(data[1]) << 8) |
           (uint32_t(data[2]) << 16) |
           (uint32_t(data[3]) << 24);
}

int findAnchorIndex(uint16_t id) {
    for (uint8_t i = 0; i < anchorCount; ++i) {
        if (anchorData[i].shortAddress == id) return i;
    }
    return -1;
}

int ensureAnchorIndex(uint16_t id) {
    const int existing = findAnchorIndex(id);
    if (existing >= 0) return existing;
    if (anchorCount >= UWB_MAX_ANCHORS) {
        Serial.printf("[UWB] Anchor list full; ignored ID=0x%04X\n", id);
        return -1;
    }
    const uint8_t index = anchorCount++;
    anchorData[index] = UwbAnchorData{};
    anchorData[index].shortAddress = id;
    return index;
}

void newRange() {
    if (!tagRole) return; // An Anchor measures the Tag; don't store it as another Anchor.
    DW1000Device* device = DW1000Ranging.getDistantDevice();
    if (!device) return;

    const float distanceM = device->getRange();
    // Khong loai mau 0, am hay rat lon tai firmware: giu de loc offline.
    // Gia tri NaN/Inf khong the bieu dien thanh so CSV nen bo qua.
    if (!isfinite(distanceM)) return;

    const int index = ensureAnchorIndex(device->getShortAddress());
    if (index < 0) return;

    auto& a = anchorData[index];
    a.distanceM = distanceM;
    a.rxPowerDbm = device->getRXPower();
    a.lastRangeMs = millis();
    ++a.updateCounter;
    a.hasRange = true;
}

void newDevice(DW1000Device* device) {
    if (!device) return;
    const uint16_t id = device->getShortAddress();
    Serial.printf("[UWB] New %s ID=0x%04X\n", tagRole ? "Anchor" : "Tag", id);
    if (tagRole) ensureAnchorIndex(id);
}

void inactiveDevice(DW1000Device* device) {
    if (!device) return;
    Serial.printf("[UWB] Inactive ID=0x%04X\n", device->getShortAddress());
    // Do not clear its last value: readers can detect staleness via isFresh.
}

bool initDW1000() {
    wakeDW1000();
    SPI.begin(PIN_CLK, PIN_MISO, PIN_MOSI, PIN_CS);
    DW1000Ranging.initCommunication(PIN_RST, PIN_CS, PIN_IRQ);

    const uint32_t id = readDeviceID();
    Serial.printf("[UWB] Device ID: 0x%08lX\n", static_cast<unsigned long>(id));
    if (id != 0xDECA0130UL) {
        Serial.println("[UWB] ERROR: no DW1000 device");
        return false;
    }

    DW1000.setAntennaDelay(ANTENNA_DELAY);
    DW1000Ranging.setReplyTime(REPLY_DELAY_US);
    DW1000Ranging.useRangeFilter(false); // Unfiltered data, useful for collecting samples.
    DW1000Ranging.attachNewRange(newRange);
    DW1000Ranging.attachInactiveDevice(inactiveDevice);
    return true;
}

bool startUwb(const char* eui, bool asTag) {
    if (!eui || strlen(eui) != 23) {
        Serial.println("[UWB] Invalid EUI: expected XX:XX:XX:XX:XX:XX:XX:XX");
        return false;
    }
    memcpy(uwbAddress, eui, sizeof(uwbAddress));
    tagRole = asTag;
    anchorCount = 0;
    for (auto& entry : anchorData) entry = UwbAnchorData{};

    if (!initDW1000()) return false;

    if (tagRole) {
        DW1000Ranging.attachNewDevice(newDevice);
        DW1000Ranging.startAsTag(uwbAddress, DW1000.MODE_LONGDATA_RANGE_ACCURACY, false);
    } else {
        DW1000Ranging.attachBlinkDevice(newDevice);
        DW1000Ranging.startAsAnchor(uwbAddress, DW1000.MODE_LONGDATA_RANGE_ACCURACY, false);
    }
    Serial.printf("[UWB] %s READY, EUI=%s\n", tagRole ? "TAG" : "ANCHOR", uwbAddress);
    return true;
}

bool getAnchorSnapshot(uint8_t index, UwbAnchorData& output) {
    if (!tagRole || index >= anchorCount) return false;
    output = anchorData[index];
    output.isFresh = output.hasRange &&
                     (uint32_t(millis() - output.lastRangeMs) < RANGE_MAX_AGE_MS);
    return true;
}
} // namespace

bool uwbBeginTag(const char* eui) { return startUwb(eui, true); }
bool uwbBeginAnchor(const char* eui) { return startUwb(eui, false); }
void uwbLoop() { DW1000Ranging.loop(); }
uint8_t uwbGetDeviceCount() { return DW1000Ranging.getNetworkDevicesNumber(); }
uint8_t uwbGetAnchorCount() { return tagRole ? anchorCount : 0; }
bool uwbGetAnchor(uint8_t index, UwbAnchorData& output) {
    return getAnchorSnapshot(index, output);
}
bool uwbGetAnchorById(uint16_t shortAddress, UwbAnchorData& output) {
    if (!tagRole) return false;
    const int index = findAnchorIndex(shortAddress);
    return index >= 0 && getAnchorSnapshot(uint8_t(index), output) && output.isFresh;
}
