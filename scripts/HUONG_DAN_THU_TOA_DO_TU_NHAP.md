# Huong dan thu UWB + BLE voi toa do tu nhap

## Muc tieu
- **Khong con luoi 2m x 2m**; point_id chi la nhan (M01, M02, GOC, BAN3...), khong dung de tinh toa do.
- Ban chon mot goc toa do vat ly co dinh, dat `--origin-id` (vi du GOC01), va tu do x, y (met) tu goc do. X/Y co the am, lon hon 2m.
- Giu UWB RAW-v1 qua TCP 9000, ACK sau ghi; BLE qua TCP 5000 dang duoc board cua nhom su dung.
- Chinh sach luu: UWB co **it nhat 3/4 anchor hop le** moi ghi 1 dong UWB va cac BLE event gan thoi diem UWB do. BLE 2/4 khong kich hoat ghi.
- Ghi hai file CSV rieng: `data/uwb_manual.csv` va `data/ble_manual.csv`.
- Hai file dung chung `capture_id`, `frame_id`, `frame_timestamp_utc`, `origin_id`, `point_id`, `x_true_m`, `y_true_m`, `condition` theo tung snapshot UWB hop le.
- `--condition LOS` hoac `NLOS` duoc nguoi do chon cho ca phien, khong tu suy ra theo anchor.

## Cai dat
1. Chep `collect_uwb_ble_toado.py` vao thu muc `scripts` cua project.
2. PC va hai ESP32 can cung mang. PC phai cho phep inbound TCP 9000 va 5000.
3. UWB board su dung TCP port 9000. BLE board trong cac file ban gui dang su dung TCP port 5000 va gui JSON tung dong co `id`, `mac`, `rssi`. Python nay ho tro truc tiep dinh dang do. Chinh `tcp_server` tren ESP32 BLE thanh IP PC hien tai.
4. Mo Python truoc khi hai board ket noi. Khong can cai thu vien Python ngoai.

## Vi du chay trong CMD / PowerShell tai thu muc project

Do goc (0,0):

```powershell
python scripts/collect_uwb_ble_toado.py --point GOC --origin-id GOC01 --x 0 --y 0 --session S01 --condition LOS --samples 100
```

Do diem tuy y (+0.5,+0.3):

```powershell
python scripts/collect_uwb_ble_toado.py --point M01 --origin-id GOC01 --x 0.5 --y 0.3 --session S01 --condition LOS --samples 100
```

Do diem ngoai vung 2m, NLOS:

```powershell
python scripts/collect_uwb_ble_toado.py --point M05 --origin-id GOC01 --x -1.5 --y 3.75 --session S02 --condition NLOS --samples 100
```

Neu team BLE da doi sang port 9001 thi them `--ble-port 9001`.

## De y
- Trong moi lan chay, **toa do va dieu kien LOS/NLOS la nhan co dinh**. Di chuyen tag hay BLE scanner giua chừng ma khong dung phien thi nhan bi sai. Do diem moi: dung collector va chay lenh moi.
- `--samples 100` dem 100 snapshot UWB >=3 anchor **duoc ghi**, khong dem 100 lan nhan.
- `frame_timestamp_utc` la thoi diem PC nhan dong UWB; BLE duoc ghep neu thoi diem PC nhan cach UWB <=250ms. Day la **dong bo theo thoi diem nhan**, khong phai dong bo vi tri thoi diem do sat nhau tren 2 board.
- Moi BLE event hop le trong cua so thoi gian duoc ghi thanh mot dong. Neu khong co BLE hop le, luu 1 dong `has_ble=0` de van co frame tuong ung. Doc theo cap `capture_id` + `frame_id`.
- `ble_received_utc`, `ble_delta_ms`, `uwb_received_utc` giup kiem tra do lech du lieu.
- `ble_raw` va `uwb_raw` dang ghi lien tuc vao file, khong co rollback dong thoi 2 CSV neu PC mat dien giua hai thao tac ghi. UWB ACK duoc gui sau khi ghi ca hai; co the kiem tra cap frame khi tien xu ly.
- Neu file cu co header khac, chuong trinh bao loi thay vi ghi nham cot. Dung ten file moi voi `--uwb-file`/`--ble-file` neu can.
