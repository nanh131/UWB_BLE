#pragma once

#include <Arduino.h>
#include <math.h>

// A single Tag can track up to four Anchors.
static constexpr uint8_t UWB_MAX_ANCHORS = 4;

// Data captured from the most recent successful two-way ranging operation.
struct UwbAnchorData {
    uint16_t shortAddress = 0;
    float distanceM = NAN;
    float rxPowerDbm = NAN;
    uint32_t lastRangeMs = 0;
    uint32_t updateCounter = 0; // Incremented only on a NEW successful range
    bool hasRange = false;
    bool isFresh = false; // True only if updated within the freshness interval.
};

// Each board calls exactly one of these at startup.
bool uwbBeginTag(const char* eui);
bool uwbBeginAnchor(const char* eui);

// IMPORTANT: Call very frequently in loop / only one dedicated UWB task.
void uwbLoop();

// Current number of peers tracked by the underlying DW1000Ranging library.
uint8_t uwbGetDeviceCount();

// Number of distinct Anchor short addresses discovered since Tag started.
uint8_t uwbGetAnchorCount();

// Read one discovered anchor, index 0 .. uwbGetAnchorCount()-1.
// Returns false for out-of-range index or when running on an Anchor board.
// A returned row may be stale; check output.isFresh before using its range.
bool uwbGetAnchor(uint8_t index, UwbAnchorData& output);

// True when the specified Anchor has a recent valid ranging measurement.
bool uwbGetAnchorById(uint16_t shortAddress, UwbAnchorData& output);
