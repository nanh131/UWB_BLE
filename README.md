# Thu RAW UWB 4 Anchor / 1 Tag — TCP 500 ms — lưới 441 giao điểm

Đây là **bản sửa trực tiếp từ project UWB 4 Anchor + TCP thu 3/4**. Giữ nguyên SPI, mode `DW1000.MODE_LONGDATA_RANGE_ACCURACY`, `REPLY_DELAY_US=7000`, `ANTENNA_DELAY=16384` (chưa hiệu chuẩn), thư viện `DW1000Ranging` và logic phát hiện Anchor.

**Quan trọng:** Bản này tạo ra các **snapshot RAW chưa lọc** 2 Hz (500 ms) chứ **không phải** toàn bộ từng giao dịch TWR. Một Anchor có thể đo nhiều lần trong 500 ms; snapshot ghi **phép đo mới nhất** trong cửa sổ đó. Không làm mượt / Median / Kalman, không điền giá trị thiếu. Như firmware trước, thư viện ranging vẫn tạo khoảng cách từ tín hiệu UWB; số CSV không phải timestamp TX/RX phần cứng chưa xử lý.

## 1. Thay đổi so với bản cũ

- Trên Tag, mỗi **500 ms**, khi Python gửi `START_RAW`, luôn tạo 1 snapshot (bao gồm 0/4, 1/4, 2/4, 3/4, 4/4 Anchor).
- Không đợi tối thiểu 2 hoặc 4 Anchor. **Dữ liệu 2–4 Anchor đều được giữ**, RAW cũng lưu 0–1 Anchor để chẩn đoán tỷ lệ mất tín hiệu.
- `valid_mask` và `valid_count` phản ánh Anchor có **phép đo mới từ lần snapshot trước**. Anchor chưa cập nhật => cột khoảng cách/RX/timestamp **rỗng**, không dùng lại giá trị cũ. `seen_mask` là Anchor từng được Tag nhìn thấy.
- Giữ lại giá trị khoảng cách hữu hạn bất thường, kể cả 0, âm, >15 m (nếu thư viện ranging trả về). Chỉ giá trị NaN/Inf bị loại tại `UWB.cpp` vì không phải giá trị số hữu hạn. Chưa hiệu chuẩn Antenna Delay.
- `usable_ge2=1` trong CSV khi `valid_count>=2`. **Đây chỉ là cờ sơ bộ**, không phải bảo đảm mẫu tốt hoặc đủ train ML.
- TCP vẫn có Queue, `boot_id`, `seq`, xác nhận ACK sau khi Python ghi và flush/fsync. Kết nối đứt thì phiên dừng ở Tag; người dùng phải kiểm tra log và nhãn trước khi đo lại. Không bảo đảm không mất mẫu khi mạng/nguồn bị lỗi; kiểm tra `seq` gap/`drops`.
- `--mode grid` gán P001..P441 trên lưới giao điểm 10 cm: P001=(0,0), P021=(2,0), P022=(0,0.1), P441=(2,2). Python **không thể biết Tag đang đặt đúng giao điểm hay không**: bạn phải tự đánh dấu/đặt đúng.
- `--mode debug` yêu cầu mã `TEST01`, `DEBUG01`..., cột tọa độ để trống để không vô tình train trên tọa độ giả.

## 2. Cài đặt trên Windows / PlatformIO

1. Giải nén ZIP. Mở **thư mục chứa `platformio.ini`** trong VS Code/PlatformIO.
2. Sử dụng **đúng thư viện `DW1000Ranging` và `DW1000` đã chạy thành công** trong project cũ. Thư viện bên thứ ba này không nằm trong ZIP. Không cài hai bản bị trùng.
3. Trong `include/app_config.h`, để `#define UWB_IS_TAG 1`, `#define TAG_TCP_ENABLE 1`; chỉnh `WIFI_SSID`, `WIFI_PASSWORD`, `PC_IP` (IPv4 Windows từ `ipconfig`, ví dụ 192.168.1.2) và `PC_PORT=9000`. `TAG_TCP_START_DELAY_MS=20000` để UWB có 20 giây phát hiện Anchor trước Wi-Fi/TCP.
4. **Chỉ cần nạp lại Tag**. **Không cần nạp lại 4 Anchor** đang hoạt động ổn định (firmware Anchor cũ và mới cùng chế độ UWB).
5. Cấp nguồn ổn định cho 4 Anchor và Tag. Mở PowerShell tại thư mục project. Cho phép kết nối Python TCP port `9000` trên Windows Firewall mạng Private.
6. Chạy script Python mới `scripts/collect_raw.py` (chỉ cần Python 3.9+; không cần cài thêm pip).

## 3. Lệnh thu thử RAW (không có tọa độ chuẩn)

Bạn đang đặt Anchor lung tung trên bàn thì dùng DEBUG và file riêng:

```powershell
python scripts/collect_raw.py --mode debug --point TEST01 --session S01 --samples 100 --file data/uwb_debug_raw.csv
```

Hoặc thu theo thời gian **60 giây sau READY** (~120 snapshot nếu không mất mẫu):

```powershell
python scripts/collect_raw.py --mode debug --point TEST01 --session S02 --seconds 60 --file data/uwb_debug_raw.csv
```

## 4. Lệnh thu ở giao điểm thật

Đặt tâm anten Tag tại P001=(0,0) theo hệ tọa độ đã đánh dấu, giữ nguyên hướng/độ cao, sau đó:

```powershell
python scripts/collect_raw.py --mode grid --point P001 --session S01 --samples 240
```

Chuyển sang P002=(0.1,0) **sau khi chương trình kết thúc**:

```powershell
python scripts/collect_raw.py --mode grid --point P002 --session S01 --samples 240
```

File mặc định: `data/uwb_raw_500ms.csv`. Không ghi nối vào `uwb_partial_441.csv`, `uwb_giao_diem_10cm.csv` cũ vì schema không tương thích. Để thu 2 phiên, chạy thêm `--session S02` và giữ nguyên tọa độ.

## 5. CSV và chất lượng

- `received_utc`: thời gian Windows nhận bản ghi, không dùng thay thời gian đo trên Tag.
- `tag_ms`: thời gian snapshot từ `millis()` của ESP32.
- `a1_m`, ..., `a4_m`: khoảng cách UWB đo mới nhất trong khoảng 500ms tương ứng; nếu Anchor không cập nhật: **ô trống**.
- `a1_rx_dbm`...: công suất thu; cũng có thể rỗng nếu thư viện trả RX không hữu hạn.
- `a1_age_ms`, `a1_measured_ms`...: tuổi và timestamp của phép đo so với snapshot (đơn vị ms).
- `span_ms`: độ chênh tuổi giữa Anchor mới sớm nhất và muộn nhất; khi `<2` Anchor thì bằng 0.
- `valid_count`: 0..4; `valid_mask`: bit0..bit3 tương ứng A1..A4; `seen_mask`: Anchor đã được phát hiện bất kỳ lúc nào từ khi boot.
- `usable_ge2`: 1 nếu có ít nhất 2 Anchor có khoảng cách mới; 0 nếu không. **Không phải là đánh giá chính xác / đủ tin cậy.**
- `label_type`: `GRID_ASSIGNED` là tọa độ do lệnh Python gán theo mã Pxxx; `DEBUG_UNLABELED` là đo thử chưa có tọa độ.
- `boot_id`, `seq`, `capture_id`, `session_id` giúp phát hiện reset/mất dòng và tách các phiên.

Kiểm tra thống kê mà không sửa RAW:

```powershell
python scripts/check_raw.py data/uwb_raw_500ms.csv
```

Đầu ra đếm tỉ lệ 0/4..4/4, số hàng `usable_ge2`, khoảng trống seq, thống kê từng Anchor và từng điểm.

## 6. Điều cần biết

- Mỗi 500ms là **chu kỳ mục tiêu trên Tag**; độ trễ mạng/queue và tải CPU có thể gây jitter hoặc rơi snapshot. Không cam kết chính xác 2 Hz tuyệt đối. Kiểm tra `tag_ms` và `seq`.
- Trong một chu kỳ, Anchor nào không có phép đo mới thì để trống, **dù có một giá trị cũ rất gần**. Nhờ vậy ML không nhầm dữ liệu cũ thành mẫu mới.
- Chưa lọc Kalman/Median; chưa hiệu chuẩn Antenna Delay. Dữ liệu có thể có sai số đo lớn hoặc NLOS. Sau này tạo bản CLEAN riêng từ RAW, tuyệt đối không ghi đè CSV gốc.
- Khi lưu DEBUG, không trộn với dữ liệu train. Khi train, dựa vào `label_type`, `valid_count`, kiểm tra sai số và `session_id` để chọn dữ liệu.
- Giá trị `usable_ge2=1` không có nghĩa hai khoảng cách xác định duy nhất một tọa độ 2D. Nên phân tích riêng 2/4, 3/4, 4/4 và dành phiên/điểm độc lập để đánh giá.

## 7. Trạng thái kiểm thử

Đã chạy unit tests Python và mô phỏng TCP/ACK với snapshot 0/4, 2/4, 4/4; kiểm tra cú pháp mã Tag theo stub C++. **Chưa biên dịch với đúng thư viện DW1000 của bạn trên PlatformIO/chưa kiểm chứng thực tế phần cứng**. Hãy thử 30–100 snapshot ở chế độ DEBUG, quan sát khoảng 500ms giữa các `tag_ms`, số mẫu `valid_count>=2`, số lần reset và log queue drops.
