import csv
import json
import os
import threading
import time
from collections import Counter
from datetime import datetime

import paho.mqtt.client as mqtt

# ========================= CẤU HÌNH =========================
MQTT_HOST = "192.168.31.189"
MQTT_PORT = 1883
MQTT_TOPIC = "sensor/rssi"

OUTPUT_DIR = r"D:\Nam_Anh\Do_an_tot_nghiep\Ble_Scan\Ble_Scan\du_lieu_ble"
CSV_FILE = os.path.join(OUTPUT_DIR, "ble_dataset.csv")
COLLECT_SECONDS = 30
MIN_SAMPLES_WARNING = 10  # Chỉ là ngưỡng cảnh báo tham khảo

COLUMNS = [
    "session_id", "point_id", "x_m", "y_m", "receive_time",
    "scanner_id", "mac", "rssi"
]

# ========================= TẠO 80 ĐIỂM =========================
def make_points():
    coords = []
    # Cạnh dưới: (0,0) -> (2,0), gồm cả hai góc
    coords.extend((round(i * 0.1, 1), 0.0) for i in range(21))
    # Cạnh phải: (2,0.1) -> (2,2), không lặp góc dưới phải
    coords.extend((2.0, round(j * 0.1, 1)) for j in range(1, 21))
    # Cạnh trên: (1.9,2) -> (0,2), không lặp góc trên phải
    coords.extend((round(i * 0.1, 1), 2.0) for i in range(19, -1, -1))
    # Cạnh trái: (0,1.9) -> (0,0.1), không lặp hai góc
    coords.extend((0.0, round(j * 0.1, 1)) for j in range(19, 0, -1))
    return [
        {"index": i, "point_id": f"P{i:03d}", "x": x, "y": y}
        for i, (x, y) in enumerate(coords)
    ]

POINTS = make_points()

# ========================= TRẠNG THÁI DÙNG CHUNG =========================
state_lock = threading.RLock()
file_lock = threading.Lock()
print_lock = threading.Lock()

current_point_index = 0
capture_armed = False
session_id = None
session_started = False
session_start_time = None
session_timer = None
session_sample_count = 0
session_mac_counts = Counter()
current_session_point = None
mqtt_connected = False
csv_handle = None
csv_writer = None


def say(message=""):
    with print_lock:
        print(message, flush=True)


def new_session_id():
    return "S" + datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")


def ensure_csv():
    global csv_handle, csv_writer
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    exists_with_data = os.path.isfile(CSV_FILE) and os.path.getsize(CSV_FILE) > 0
    csv_handle = open(CSV_FILE, "a", newline="", encoding="utf-8-sig")
    csv_writer = csv.DictWriter(csv_handle, fieldnames=COLUMNS)
    if not exists_with_data:
        csv_writer.writeheader()
        csv_handle.flush()


def flush_csv():
    with file_lock:
        if csv_handle and not csv_handle.closed:
            csv_handle.flush()
            os.fsync(csv_handle.fileno())


def stop_session(reason="Đã hết thời gian thu"):
    global capture_armed, session_timer
    with state_lock:
        if not capture_armed:
            return
        capture_armed = False
        if session_timer is not None:
            session_timer.cancel()
            session_timer = None
        point = current_session_point
        sid = session_id
        count = session_sample_count
        mac_counts = session_mac_counts.copy()
    flush_csv()

    say("\n" + "=" * 58)
    say(f"{reason}.")
    if point is None or count == 0:
        say("Không có mẫu RSSI hợp lệ được lưu trong phiên này.")
    else:
        say(f"Điểm: {point['point_id']}  |  Tọa độ: ({point['x']:.1f}, {point['y']:.1f}) m")
        say(f"Session: {sid}  |  Tổng số mẫu: {count}")
        say("Số mẫu theo MAC:")
        for mac, n in sorted(mac_counts.items()):
            warning = "  <-- ÍT MẪU, nên kiểm tra" if n < MIN_SAMPLES_WARNING else ""
            say(f"  {mac}: {n}{warning}")
    say(f"File dữ liệu: {CSV_FILE}")
    say("ĐÃ LƯU — CÓ THỂ TẮT ESP32.")
    say("Sau khi di chuyển đến điểm kế tiếp, nhập 'next' để xác nhận chuyển điểm.")
    say("=" * 58 + "\n")


def begin_capture():
    global capture_armed, session_id, session_started, session_start_time
    global session_sample_count, session_mac_counts, current_session_point, session_timer
    with state_lock:
        if not mqtt_connected:
            say("Chưa kết nối được tới MQTT broker. Kiểm tra broker/mạng rồi thử lại.")
            return
        if capture_armed:
            say("Phiên thu hiện tại đang chạy hoặc đang chờ mẫu RSSI đầu tiên.")
            return
        point = POINTS[current_point_index]
        capture_armed = True
        session_id = new_session_id()
        session_started = False
        session_start_time = None
        session_sample_count = 0
        session_mac_counts = Counter()
        current_session_point = point
        session_timer = None
    say(f"Đã bật thu tại {point['point_id']} ({point['x']:.1f}, {point['y']:.1f}) m.")
    say("Đồng hồ 30 giây sẽ bắt đầu khi nhận được mẫu RSSI hợp lệ đầu tiên.")


def on_connect(client, userdata, flags, reason_code, properties):
    global mqtt_connected
    if reason_code == 0:
        mqtt_connected = True
        client.subscribe(MQTT_TOPIC, qos=0)
        say(f"Đã kết nối MQTT broker {MQTT_HOST}:{MQTT_PORT}, subscribe {MQTT_TOPIC}")
    else:
        mqtt_connected = False
        say(f"Kết nối MQTT thất bại: {reason_code}")


def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
    global mqtt_connected
    mqtt_connected = False
    say(f"MQTT bị ngắt kết nối (mã: {reason_code}). Paho sẽ thử kết nối lại nếu có thể.")


def on_message(client, userdata, msg):
    global session_started, session_start_time, session_timer
    global session_sample_count
    try:
        payload = json.loads(msg.payload.decode("utf-8"))
        scanner_id = str(payload.get("id", ""))
        mac = str(payload.get("mac", "")).strip().lower()
        rssi = int(payload["rssi"])
        if not mac:
            return
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return

    now = datetime.now().astimezone().isoformat(timespec="milliseconds")
    start_timer = False

    with state_lock:
        if not capture_armed or current_session_point is None:
            return
        if not session_started:
            session_started = True
            session_start_time = time.monotonic()
            session_timer = threading.Timer(COLLECT_SECONDS, stop_session)
            session_timer.daemon = True
            session_timer.start()
            start_timer = True
        point = current_session_point
        sid = session_id
        row = {
            "session_id": sid,
            "point_id": point["point_id"],
            "x_m": f"{point['x']:.1f}",
            "y_m": f"{point['y']:.1f}",
            "receive_time": now,
            "scanner_id": scanner_id,
            "mac": mac,
            "rssi": rssi,
        }
        # Ghi khi đang giữ khóa trạng thái để không ghi lẫn vào phiên/điểm khác.
        with file_lock:
            csv_writer.writerow(row)
            csv_handle.flush()
        session_sample_count += 1
        session_mac_counts[mac] += 1

    if start_timer:
        say(f"Đã nhận mẫu đầu tiên tại {point['point_id']}; bắt đầu tính {COLLECT_SECONDS} giây.")


def show_status():
    with state_lock:
        point = POINTS[current_point_index]
        armed = capture_armed
        started = session_started
        count = session_sample_count
        sid = session_id
        connected = mqtt_connected
    if armed and started:
        mode = f"ĐANG THU ({count} mẫu, session {sid})"
    elif armed:
        mode = "ĐÃ SẴN SÀNG, ĐANG CHỜ RSSI ĐẦU TIÊN"
    else:
        mode = "CHƯA THU / ĐÃ KẾT THÚC"
    say(f"MQTT: {'ĐÃ KẾT NỐI' if connected else 'CHƯA KẾT NỐI'} | Điểm: {point['point_id']} ({point['x']:.1f}, {point['y']:.1f}) m | {mode}")


def show_points():
    for p in POINTS:
        say(f"{p['point_id']}: x={p['x']:.1f} m, y={p['y']:.1f} m")


def select_next_point():
    global current_point_index
    with state_lock:
        if capture_armed:
            say("Chưa thể chuyển điểm: phiên thu đang chạy. Chờ đủ 30 giây hoặc nhập 'stop'.")
            return
        if current_point_index >= len(POINTS) - 1:
            say("Bạn đang ở điểm cuối P079. Đã hết 80 điểm; không tự quay về điểm đầu.")
            return
        current_point_index += 1
        point = POINTS[current_point_index]
    say(f"Đã xác nhận chuyển sang {point['point_id']} ({point['x']:.1f}, {point['y']:.1f}) m.")
    say("Hãy đặt ESP32 đúng vị trí, bật ESP32, rồi nhập 'start' để thu 30 giây.")


def select_point(index_text):
    global current_point_index
    try:
        index = int(index_text)
    except ValueError:
        say("Cú pháp: set <số thứ tự>, ví dụ: set 10")
        return
    if not 0 <= index < len(POINTS):
        say("Số thứ tự hợp lệ là từ 0 đến 79.")
        return
    with state_lock:
        if capture_armed:
            say("Không thể đổi điểm khi phiên thu đang chạy.")
            return
        current_point_index = index
        point = POINTS[index]
    say(f"Đã chọn {point['point_id']} ({point['x']:.1f}, {point['y']:.1f}) m.")


def main():
    global csv_handle
    if len(POINTS) != 80:
        raise RuntimeError(f"Lỗi tạo điểm: mong đợi 80 điểm, nhận {len(POINTS)}")

    ensure_csv()
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="BLE_CSV_COLLECTOR",
        protocol=mqtt.MQTTv311,
    )
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    say("=" * 58)
    say("CHƯƠNG TRÌNH THU THẬP RSSI BLE - 80 ĐIỂM")
    say(f"CSV: {CSV_FILE}")
    say(f"Thời gian mỗi điểm: {COLLECT_SECONDS} giây kể từ mẫu hợp lệ đầu tiên")
    say("Lệnh: start | status | next | set <0..79> | list | stop | quit")
    say("Quy trình: chọn điểm -> đặt/bật ESP32 -> start -> chờ lưu -> tắt/di chuyển -> next")
    say("=" * 58)

    try:
        client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
        client.loop_start()
        while True:
            try:
                command = input("\nBLE> ").strip()
            except EOFError:
                command = "quit"
            if not command:
                continue
            parts = command.split()
            cmd = parts[0].lower()
            if cmd == "start":
                begin_capture()
            elif cmd == "status":
                show_status()
            elif cmd == "next":
                select_next_point()
            elif cmd == "set":
                select_point(parts[1] if len(parts) > 1 else "")
            elif cmd == "list":
                show_points()
            elif cmd == "stop":
                stop_session("Bạn đã dừng phiên thu thủ công")
            elif cmd == "quit":
                with state_lock:
                    active = capture_armed
                if active:
                    stop_session("Đã dừng khi thoát chương trình")
                break
            else:
                say("Lệnh không hợp lệ. Dùng: start | status | next | set <0..79> | list | stop | quit")
    except OSError as exc:
        say(f"Không thể kết nối MQTT: {exc}")
        say("Hãy kiểm tra IP broker, cổng 1883 và bảo đảm máy tính cùng mạng với broker.")
    finally:
        try:
            client.loop_stop()
            client.disconnect()
        except Exception:
            pass
        flush_csv()
        if csv_handle and not csv_handle.closed:
            csv_handle.close()
        say("Đã đóng file CSV an toàn.")


if __name__ == "__main__":
    main()
