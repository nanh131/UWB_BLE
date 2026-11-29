# Python thu UWB + **toàn bộ** BLE nhận được theo từng mốc UWB

File: `collect_uwb_ble_toado.py` (Python >= 3.9; không cần thư viện ngoài).

## Nguyên tắc

- UWB ESP32 Tag dùng TCP **9000**, giao thức RAW-v1 `HELLO_RAW/START_RAW/READY_RAW/DATA_RAW/ACK` không đổi.
- BLE ESP32 Scanner dùng TCP **5000**, gửi **mỗi quan sát** bằng 1 dòng JSON: `{"id":"ESP32_5","mac":"a4:c1:38:cd:ef:44","rssi":-85}`. Không yêu cầu thành viên BLE sửa thuật toán quét.
- Python đợi UWB và BLE kết nối, BLE đã gửi ít nhất 1 RSSI, sau đó đợi `--warmup-seconds` (mặc định 5 giây).
- Trong thời gian **đang ghi**, Python nhận *tất cả* bản tin BLE, đưa vào bộ đệm. BLE được giữ nguyên từng lần quan sát, kể cả một MAC xuất hiện nhiều lần.
- Mỗi khi có snapshot UWB hợp lệ **>=3/4 Anchor**, Python đợi `--wait-ms` (mặc định 250 ms) để nhận nốt bản tin đang đến, rồi **lấy toàn bộ bản tin BLE trong bộ đệm**, ghi chúng vào file BLE theo timestamp và `frame_id` của UWB đó. Sau khi ghi, bộ đệm được làm rỗng.
- UWB dưới 3/4: không ghi **cả hai file**, vẫn ACK gói UWB; giữ BLE trong bộ đệm để ghi vào lần UWB hợp lệ kế tiếp.
- Nếu một lần UWB hợp lệ không có BLE nào mới: file BLE ghi một dòng `has_ble=0` cùng frame_id; không tạo RSSI giả.
- Ghi hai file CSV **riêng**. Cả hai có `frame_timestamp_utc`, `capture_id`, `frame_id`, `point_id`, `x_true_m`, `y_true_m`, `condition`. Mỗi quan sát BLE vẫn giữ `ble_received_utc` và `ble_delta_ms` để biết thời điểm thực tế PC nhận BLE.

**Cảnh báo quan trọng:** Một lần BLE quét thấy `40 devices` trong 5 giây không có nghĩa là có 40 tin RSSI đã đến trong 500 ms. Số `BLE_events` trong từng UWB frame **có thể khác 40**, vì chỉ gom các sự kiện từ sau lần ghi trước. Không phải bộ đệm "lấy 40 MAC mới nhất". Nếu muốn cứ mỗi dòng UWB phải có đủ đúng 40 MAC, cần quy tắc tạo mẫu khác (đợi hoàn tất lượt quét hoặc dùng cache 40 MAC) và xác định cách giải quyết MAC thiếu.

## Chạy trên Windows

1. Chép `collect_uwb_ble_toado.py` vào thư mục `scripts` của project UWB.
2. Đảm bảo máy tính và hai ESP32 cùng LAN, BLE kết nối TCP `IP_PC:5000`, UWB kết nối `IP_PC:9000`.
3. Mở CMD ở gốc project và chạy:

```cmd
python scripts/collect_uwb_ble_toado.py --point GOC --origin-id GOC01 --x 0 --y 0 --session S01 --condition LOS --samples 100 --warmup-seconds 5
```

Đổi điểm và điều kiện:

```cmd
python scripts/collect_uwb_ble_toado.py --point M01 --origin-id GOC01 --x 1.2 --y -0.7 --session S02 --condition NLOS --samples 100 --warmup-seconds 5
```

Mặc định xuất:

- `data/uwb_manual_all_ble.csv`
- `data/ble_manual_all_ble.csv`

Đổi tên mặc định để **không trộn với các file `uwb_manual.csv`/`ble_manual.csv` đã ghi bằng thuật toán BLE +/-250ms trước đây**. Có thể đổi bằng `--uwb-file`/`--ble-file`.

## Ví dụ

Giữa hai lần lưu UWB, Python nhận 40 MAC và 3 bản tin trùng MAC. Khi UWB hợp lệ, Python ghi **1 dòng UWB** và **43 dòng BLE** có cùng `frame_timestamp_utc`, `capture_id`, `frame_id`; đồng thời cột UWB `ble_event_count=43`, `ble_unique_mac_count=40`.

Nếu BLE quét rải rác, có thể chỉ có 2--5 MAC kể từ lần ghi UWB trước. Đó là đặc tính của chu kỳ quét, không phải Python bỏ bớt bản tin BLE. Phần BLE được gắn `frame_timestamp_utc` chung **để ghép mẫu sau này**, nhưng đó không phải thời điểm đo vật lý thực sự giống UWB; hãy dùng `ble_received_utc` hoặc `ble_delta_ms` khi đánh giá mức độ đồng bộ.

## Kiểm tra

Trong log, quan sát `BLE_events=...` và `unique_MAC=...` ở dòng `[SAVED]`.

Nếu `BLE_events=0` liên tục, kiểm tra `[BLE] Connected` và JSON được gửi tới TCP 5000.

Mẫu hợp lệ UWB chỉ được tính sau warmup. Kết nối ngắt thì dừng ghi và warmup lại. Các bản tin BLE chưa được ghép vào UWB hợp lệ khi kết thúc sẽ không xuất hiện trong CSV BLE có timestamp chung.
