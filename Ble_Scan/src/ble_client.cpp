#include "ble_client.h"

/****************************************************************
 * Definitions and Constants
 ***************************************************************/
// static constexpr char DEVICE_NAME[]  = "Distance_Client";

/****************************************************************
 * Global Variables
 ***************************************************************/
static boolean doScan           = false;
static boolean toPublishRSSI    = false;
// static int     rssi_measurement = -9999;
static BLEAdvertisedDevice* myDevice;
// static BLEClient*           pClient;

/****************************************************************
 * Classes
 ***************************************************************/

class MyClientCallback : public BLEClientCallbacks 
{
    void onConnect(BLEClient* pclient) 
    {
        Serial.println("Client Connected");
    }
    
    void onDisconnect(BLEClient* pclient)
    {
        // connected = false;
        Serial.println("Client Disconnected");
    }
};

/**
 * Scan for BLE servers and find the first one that advertises the service we are looking for.
 */
class MyAdvertisedDeviceCallbacks: public NimBLEAdvertisedDeviceCallbacks 
{
 /**
   * Called for each advertising BLE server.
   */
  void onResult(BLEAdvertisedDevice* advertisedDevice) 
  {
    // Serial.print("BLE Advertised Device found: ");
    // Serial.println(advertisedDevice.toString().c_str());
    // We have found a device, let us now see if it contains the service we are looking for.
    if (advertisedDevice->haveRSSI()) 
    {
        // myDevice = new NimBLEAdvertisedDevice(advertisedDevice);
        myDevice = advertisedDevice;
        // Serial.print("BLE Advertised Device found: ");
        // Serial.println(myDevice->getAddress().toString().c_str());
        if(strncmp(myDevice->getAddress().toString().c_str(), "a4:c1",5) == 0)
        {
            // Serial.print("MAC Device:");
            // Serial.println(myDevice->getAddress().toString().c_str());
            // Serial.printf("Rssi: %d", myDevice->getRSSI());
            // Serial.printf("\n");
            // Mqtt_SendNumber(myDevice->getAddress().toString().c_str(),myDevice->getRSSI());
            send_rssi(myDevice->getAddress().toString().c_str(),myDevice->getRSSI());
        }
        // Mqtt_Send_Number(myDevice->getAddress().toString().c_str(),myDevice->getRSSI());
        // Send_Message(myDevice->getAddress().toString().c_str(),myDevice->getRSSI());
    } // Found our server
  } // onResult
}; // MyAdvertisedDeviceCallbacks

/****************************************************************
 * Function Definition
 ***************************************************************/

void start_bluetooth_client()
{
    BLEDevice::init("ESP32");
    // Retrieve a Scanner and set the callback we want to use to be informed when we
    // have detected a new device.  Specify that we want active scanning and start the
    // scan to run for 5 seconds.
    BLEScan* pBLEScan = BLEDevice::getScan();
    pBLEScan->setAdvertisedDeviceCallbacks(new MyAdvertisedDeviceCallbacks());
    pBLEScan->setInterval(1349);
    pBLEScan->setWindow(449);
    pBLEScan->setActiveScan(true);
    BLEScanResults foundDevices = pBLEScan->start(5, false);
    Serial.print("Devices found: ");
    Serial.println(foundDevices.getCount());
    pBLEScan->clearResults();
    doScan = true;
}


void do_client_tasks()
{
    static constexpr unsigned CLIENT_TASK_PERIOD_MS = 500;
    static unsigned long last_called = millis();

    if(millis() - last_called < CLIENT_TASK_PERIOD_MS)
    {
        return;
    }
    if(doScan)
    {
        BLEScanResults foundDevices = BLEDevice::getScan()->start(5, false);
        Serial.print("Devices found: ");
        Serial.println(foundDevices.getCount());
        BLEDevice::getScan()->clearResults();
        doScan = true;
    }
    
    last_called = millis();
}

void publish_rssi()
{
    constexpr unsigned RSSI_PUBLISH_PERIOD_MS = 500;
    unsigned long last_publish_ms    = millis();
    
    // if(toPublishRSSI && ((millis() - last_publish_ms) >= RSSI_PUBLISH_PERIOD_MS))
    // {
    //     // Serial.printf("Rssi: %d \n", rssi_measurement);
    //     // Serial.println(myDevice->getAddress().toString().c_str());
    //     last_publish_ms = millis();
    // }
    /**Turn on/off */
    if(Serial.available())
    {
        String user_cmd = Serial.readString();
        
        user_cmd.replace("\r", "");
        user_cmd.replace("\n", "");

        if(user_cmd == "start")
        {
            doScan = true;
        }
        else if (user_cmd == "end")
        {
            toPublishRSSI = false;
        }
    }
}