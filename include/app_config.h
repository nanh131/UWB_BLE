#pragma once
#include <Arduino.h>

// Nap UWB_IS_TAG = 1 cho TAG; = 0 cho ANCHOR.
#define UWB_IS_TAG 0
#define UWB_ANCHOR_NUMBER 4  // 1..4 (chi ap dung cho ANCHOR)

#if (UWB_IS_TAG != 0) && (UWB_IS_TAG != 1)
#error "UWB_IS_TAG must be 0 or 1"
#endif
#if (UWB_ANCHOR_NUMBER < 1) || (UWB_ANCHOR_NUMBER > 4)
#error "UWB_ANCHOR_NUMBER must be 1..4"
#endif

static constexpr char TAG_EUI[] = "7D:00:22:EA:82:60:3B:9C";
static constexpr char TAG_ID[] = "T1";
static const char* const ANCHOR_EUIS[4] = {
  "01:00:00:00:00:00:00:01",
  "02:00:00:00:00:00:00:02",
  "03:00:00:00:00:00:00:03",
  "04:00:00:00:00:00:00:04"
};
// IMPORTANT: kiem tra ID thuc te tren Serial monitor.
static constexpr uint16_t ANCHOR_SHORT_IDS[4] = {0x0001, 0x0002, 0x0003, 0x0004};

// Che do chuan doan: nap TAG voi TAG_TCP_ENABLE=0 de so sanh UWB thuần.
// TAG_TCP_ENABLE=1: UWB chay 20s truoc khi khoi dong Wi-Fi/TCP.
// Khong can nap lai 4 Anchor de chuyen che do nay.
#define TAG_TCP_ENABLE 1
static constexpr uint32_t TAG_TCP_START_DELAY_MS = 20000;

// Chi su dung tren TAG. PC va TAG phai cung mang LAN.
static constexpr char WIFI_SSID[] = "Rang Dong Lab_2G";
static constexpr char WIFI_PASSWORD[] = "ktdt123456";
static constexpr char PC_IP[] = "192.168.31.7"; // IPv4 cua PC, khong phai 127.0.0.1
static constexpr uint16_t PC_PORT = 9000;

// RAW: gui mot snapshot moi 500ms KHI PC dang START capture.
// KHONG doi UWB radio, antenna delay hay mode cua DW1000.
static constexpr uint32_t RAW_INTERVAL_MS = 500;
// Moi snapshot ghi 0..4 anchor da co phep do MOI trong chu ky.
// Python luu tat ca RAW, cot usable_ge2 danh dau mau co it nhat 2 anchor.
static constexpr uint8_t QUEUE_CAPACITY = 32;
