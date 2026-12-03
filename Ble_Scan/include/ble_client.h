#ifndef _BLE_CLIENT_H
#define _BLE_CLIENT_H
// Includes
#include <Arduino.h>
#include <NimBLEDevice.h>
#include <string.h>
// Include Header File
#include "mqtt.h"

// Externed Variables
static constexpr char SERVICE_UUID[] = "4fafc201-1fb5-459e-8fcc-c5c9c331914b";
// Defines
static BLEUUID SERVICE_UUID_OBJ(SERVICE_UUID);

// Typedefs

// Public Function Prototypes

/** 
 * @brief Start Bluetooth Client
 * 
 * @return void
 * 
 * @note This function is used to start Bluetooth Client
*/
void start_bluetooth_client();

void do_client_tasks();
void publish_rssi();

#endif