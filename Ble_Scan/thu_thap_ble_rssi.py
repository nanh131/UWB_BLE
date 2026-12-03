"""
Thu thập dữ liệu BLE RSSI từ MQTT và lưu thành CSV.

Cài thư viện:
    py -m pip install paho-mqtt

Chạy:
    py thu_thap_ble_rssi.py

Mặc định kết nối Mosquitto trên cùng máy (127.0.0.1:1883), topic sensor/rssi.
Nếu ESP32 kết nối vào Mosquitto trên laptop, hãy để laptop chạy broker và sửa MQTT_HOST
nếu cần. Nếu broker yêu cầu tài khoản, điền MQTT_USERNAME và MQTT_PASSWORD bên dưới.
Nhấn Ctrl+C để dừng; dữ liệu đã nhận sẽ được ghi vào file CSV.
"""

import csv
import json
import os
import signal
import sys
import threading
from datetime import datetime

try:
    import paho.mqtt.client as mqtt
except ImportError:
    print("Chưa có thư viện paho-mqtt.")
    print("Cài bằng lệnh: py -m pip install paho-mqtt")
    sys.exit(1)

# ===== Cấu hình =====
MQTT_HOST = "127.0.0.1"       # Broker chạy trên chính laptop
MQTT_PORT = 1883
MQTT_TOPIC = "sensor/rssi"
MQTT_USERNAME = ""            # Ví dụ: "bleuser" nếu Broker yêu cầu tài khoản
MQTT_PASSWORD = ""            # Mật khẩu MQTT tương ứng

OUTPUT_DIR = "du_lieu_ble"
# ====================

os.makedirs(OUTPUT_DIR, exist_ok=True)
started_at = datetime.now().strftime("%Y%m%d_%H%M%S")
CSV_PATH = os.path.join(OUTPUT_DIR, f"ble_rssi_{started_at}.csv")

CSV_FIELDS = ["timestamp", "device_id", "mac", "rssi", "topic", "payload_raw"]
file_lock = threading.Lock()
csv_file = open(CSV_PATH, "w", newline="", encoding="utf-8-sig")
writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
writer.writeheader()
csv_file.flush()


def on_connect(client, userdata, flags, reason_code, properties=None):
    # Paho MQTT v2 truyền reason_code; bản cũ có thể truyền số nguyên.
    try:
        connected = int(reason_code) == 0
    except (TypeError, ValueError):
        connected = str(reason_code).lower() in ("success", "0")
    if connected:
        print(f"\nĐã kết nối MQTT: {MQTT_HOST}:{MQTT_PORT}")
        client.subscribe(MQTT_TOPIC)
        print(f"Đang thu thập topic: {MQTT_TOPIC}")
        print(f"File CSV: {os.path.abspath(CSV_PATH)}")
        print("Nhấn Ctrl+C để dừng thu thập.\n")
    else:
        print(f"Kết nối MQTT thất bại: {reason_code}")


def on_message(client, userdata, message):
    received_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
    raw = message.payload.decode("utf-8", errors="replace").strip()

    device_id, mac, rssi = "", "", ""
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            device_id = data.get("id", data.get("device_id", ""))
            mac = data.get("mac", data.get("address", ""))
            value = data.get("rssi", "")
            rssi = value if isinstance(value, (int, float)) else str(value)
    except json.JSONDecodeError:
        # Vẫn lưu payload thô để không làm mất dữ liệu nếu tin nhắn không phải JSON.
        pass

    row = {
        "timestamp": received_at,
        "device_id": device_id,
        "mac": mac,
        "rssi": rssi,
        "topic": message.topic,
        "payload_raw": raw,
    }

    with file_lock:
        writer.writerow(row)
        csv_file.flush()

    print(f"[{received_at}] topic={message.topic} | id={device_id} | MAC={mac} | RSSI={rssi} dBm")


def main():
    # Callback API VERSION2 tương thích Paho MQTT 2.x.
    try:
        client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"ble_csv_collector_{started_at}",
        )
    except (AttributeError, TypeError):
        # Tương thích các bản paho-mqtt cũ.
        client = mqtt.Client(client_id=f"ble_csv_collector_{started_at}")

    if MQTT_USERNAME:
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)

    client.on_connect = on_connect
    client.on_message = on_message

    try:
        print(f"Đang kết nối {MQTT_HOST}:{MQTT_PORT} ...")
        client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
        client.loop_forever()
    except KeyboardInterrupt:
        print("\nĐã yêu cầu dừng thu thập.")
    except Exception as exc:
        print(f"\nKhông thể kết nối/duy trì MQTT: {exc}")
        print("Kiểm tra Mosquitto, địa chỉ/port, topic và thông tin đăng nhập.")
    finally:
        try:
            client.disconnect()
        except Exception:
            pass
        with file_lock:
            csv_file.flush()
            csv_file.close()
        print(f"Dữ liệu CSV đã lưu tại:\n{os.path.abspath(CSV_PATH)}")


if __name__ == "__main__":
    main()
