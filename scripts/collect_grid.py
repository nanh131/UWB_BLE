#!/usr/bin/env python3
"""Windows/Linux stdlib TCP receiver: operator-labeled 4-anchor UWB CSV.

Wire protocol:
  Python -> TAG: START,<capture_id>\n
  TAG -> Python: DATA,<capture_id>,<boot_hex>,<seq>,<tag_id>,<tag_ms>,
                 <a1_m>,<a1_rx>,<a1_age_ms>,<a1_measured_ms>, ... a4 ...,<span_ms>\n
  Python -> TAG: ACK,<capture_id>,<seq>\n (after fsync to CSV)
  Python -> TAG: STOP,<capture_id>\n
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import math
import os
import re
from pathlib import Path
import socket
import time
import uuid


# Luoi 2.0 m x 2.0 m, vach ke cach nhau 0.10 m.
# Lay mau tai GIAO DIEM vach: 21 diem/truc -> 441 diem.
# P001=(0,0), P021=(2,0), P022=(0,0.1), P441=(2,2).
ROOM_SIZE_M = 2.0
GRID_STEP_M = 0.10
GRID_SIDE = int(round(ROOM_SIZE_M / GRID_STEP_M)) + 1  # 21 giao diem moi truc
GRID_TOTAL = GRID_SIDE * GRID_SIDE


def grid_point_coordinates(point_id: str) -> tuple[float, float]:
    """Toa do GIAO DIEM tu P001..P441; X tang truoc, sau do Y."""
    m = re.fullmatch(r"P(\d{3})", point_id.upper())
    if not m:
        raise ValueError("Grid ID phai co dang P001..P441")
    index = int(m.group(1))
    if not 1 <= index <= GRID_TOTAL:
        raise ValueError(f"Grid ID ngoai pham vi P001..P{GRID_TOTAL:03d}")
    col = (index - 1) % GRID_SIDE
    row = (index - 1) // GRID_SIDE
    return round(col * GRID_STEP_M, 3), round(row * GRID_STEP_M, 3)


def resolve_point_labels(options):
    """Tu dien toa do grid 10cm, hoac kiem tra toa do nguoi dung nhap."""
    options.point = options.point.upper()
    if re.fullmatch(r"P\d{3}", options.point):
        x, y = grid_point_coordinates(options.point)
        if options.x is not None and abs(options.x - x) > 1e-6:
            raise ValueError(f"{options.point} co X={x:.2f}m; ban nhap X={options.x:.3f}m. Khong ghi nhan sai.")
        if options.y is not None and abs(options.y - y) > 1e-6:
            raise ValueError(f"{options.point} co Y={y:.2f}m; ban nhap Y={options.y:.3f}m. Khong ghi nhan sai.")
        options.x, options.y = x, y
    else:
        # Ho tro diem thuc nghiem ngoai luoi voi ID khac Pxxx (vd: TEST01).
        if options.x is None or options.y is None:
            raise ValueError("Diem ngoai luoi P001..P441 can nhap ca --x va --y")
    if not all(math.isfinite(v) and 0 <= v <= ROOM_SIZE_M for v in (options.x, options.y)):
        raise ValueError("Toa do phai huu han va nam trong khoang 0..2m")
    return options


CSV_COLUMNS = [
    "received_utc", "session_id", "point_id", "x_true_m", "y_true_m",
    "capture_id", "boot_id", "seq", "tag_id", "tag_ms",
]
for _i in range(1, 5):
    CSV_COLUMNS += [
        f"a{_i}_m", f"a{_i}_rx_dbm", f"a{_i}_age_ms", f"a{_i}_measured_ms",
    ]
CSV_COLUMNS += ["span_ms"]


class BadFrame(ValueError):
    pass


def parse_data_line(line: str, capture_id: str) -> dict:
    fields = line.strip().split(",")
    if len(fields) != 23 or fields[0] != "DATA":
        raise BadFrame(f"expected 23 DATA fields, found {len(fields)}")
    if fields[1] != capture_id:
        raise BadFrame("capture ID mismatch; likely stale data from previous grid")
    try:
        boot_id = fields[2].upper()
        if len(boot_id) != 8 or any(c not in "0123456789ABCDEF" for c in boot_id):
            raise ValueError("bad boot ID")
        seq = int(fields[3]); tag_ms = int(fields[5]); span_ms = int(fields[22])
        if not (0 < seq <= 0xFFFFFFFF and 0 <= tag_ms <= 0xFFFFFFFF):
            raise ValueError("bad seq or timestamp")
        if not (0 <= span_ms <= 650):
            raise ValueError("bad span")
        tag = fields[4]
        if not tag or len(tag) > 16 or not tag.isalnum():
            raise ValueError("bad tag id")
        result = {"capture_id": capture_id, "boot_id": boot_id, "seq": seq,
                  "tag_id": tag, "tag_ms": tag_ms, "span_ms": span_ms}
        ages = []
        for i in range(4):
            first = 6 + i * 4
            d, rx, age, measured = fields[first:first + 4]
            d = float(d); rx = float(rx); age = int(age); measured = int(measured)
            if not math.isfinite(d) or not math.isfinite(rx) or not (0 < d <= 15):
                raise ValueError(f"invalid distance/RX on anchor {i+1}")
            if not (0 <= age <= 900 and 0 <= measured <= 0xFFFFFFFF):
                raise ValueError(f"invalid age/time on anchor {i+1}")
            if (tag_ms - measured) & 0xFFFFFFFF != age:
                raise ValueError(f"timestamp / age mismatch on anchor {i+1}")
            j = i + 1
            result.update({f"a{j}_m": d, f"a{j}_rx_dbm": rx,
                           f"a{j}_age_ms": age, f"a{j}_measured_ms": measured})
            ages.append(age)
        if max(ages) - min(ages) != span_ms:
            raise ValueError("span mismatch")
        return result
    except (ValueError, IndexError) as exc:
        raise BadFrame(str(exc)) from exc


def read_existing_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CSV_COLUMNS:
            raise ValueError("Existing CSV columns differ from this script; select another file")
        keys = set()
        for row in reader:
            pid = row["point_id"].upper()
            if re.fullmatch(r"P\d{3}", pid):
                expected_x, expected_y = grid_point_coordinates(pid)
                try:
                    actual_x, actual_y = float(row["x_true_m"]), float(row["y_true_m"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"CSV da co nhan toa do khong hop le cho {pid}") from exc
                if abs(actual_x - expected_x) > 1e-6 or abs(actual_y - expected_y) > 1e-6:
                    raise ValueError(
                        f"CSV cu co {pid}=({actual_x},{actual_y}) nhung luoi giao diem "
                        f"yeu cau ({expected_x},{expected_y}). Dung mot file CSV MOI "
                        "de khong tron nhan tam o va giao diem."
                    )
            keys.add((row["boot_id"], int(row["seq"])))
        return keys


def append_one(writer, output_file, parsed: dict, options):
    row = {
        "received_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "session_id": options.session, "point_id": options.point,
        "x_true_m": options.x, "y_true_m": options.y,
        **parsed,
    }
    writer.writerow(row)
    # ACK only after row has been flushed to local disk. No network/broker ACK ambiguity.
    output_file.flush()
    os.fsync(output_file.fileno())


def collect(options):
    resolve_point_labels(options)
    out = Path(options.file)
    out.parent.mkdir(parents=True, exist_ok=True)
    known = read_existing_keys(out)
    capture_id = uuid.uuid4().hex[:16].upper()
    collected = 0
    last_seq_by_boot: dict[str, int] = {}
    deadline = time.monotonic() + options.timeout
    print(f"[GRID] {options.point} | x={options.x:.3f}m y={options.y:.3f}m "
          f"| session={options.session} | target={options.samples}")
    print("[IMPORTANT] Keep TAG stationary throughout acquisition; do NOT move early.")
    with out.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if f.tell() == 0:
            writer.writeheader(); f.flush(); os.fsync(f.fileno())
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((options.bind, options.port))
            listener.listen(1)
            listener.settimeout(1)
            print(f"[TCP] Listening on {options.bind}:{options.port}. Waiting for ESP32 TAG...")
            while collected < options.samples and time.monotonic() < deadline:
                try:
                    conn, addr = listener.accept()
                except socket.timeout:
                    continue
                with conn:
                    print(f"[TCP] TAG connected: {addr[0]}:{addr[1]}")
                    conn.settimeout(1)
                    conn.sendall(f"START,{capture_id}\n".encode("ascii"))
                    received = b""
                    connected = True
                    while connected and collected < options.samples and time.monotonic() < deadline:
                        try:
                            chunk = conn.recv(4096)
                        except socket.timeout:
                            continue
                        except OSError:
                            break
                        if not chunk:
                            break
                        received += chunk
                        if len(received) > 10000:
                            print("[WARN] Oversized input; disconnect")
                            break
                        while b"\n" in received:
                            binary, received = received.split(b"\n", 1)
                            line = binary.decode("ascii", errors="replace").strip()
                            if line.startswith("HELLO,"):
                                print(f"[TAG] {line}")
                                continue
                            if line == f"READY,{capture_id}":
                                print("[TAG] Ready; accepting NEW 4/4 UWB measurements")
                                continue
                            if not line.startswith("DATA,"):
                                continue
                            try:
                                parsed = parse_data_line(line, capture_id)
                            except BadFrame as exc:
                                print(f"[REJECT] {exc}: {line[:90]}")
                                continue  # no ACK => the TAG closes this session after timeout
                            key = (parsed["boot_id"], parsed["seq"])
                            if key not in known:
                                try:
                                    append_one(writer, f, parsed, options)
                                except OSError as exc:
                                    raise RuntimeError(f"CSV WRITE ERROR (not ACKed): {exc}") from exc
                                known.add(key)
                                collected += 1
                                old_seq = last_seq_by_boot.get(parsed["boot_id"])
                                if old_seq is not None and parsed["seq"] > old_seq + 1:
                                    print(f"[WARN] Detected seq gap: {old_seq} -> {parsed['seq']}")
                                last_seq_by_boot[parsed["boot_id"]] = parsed["seq"]
                                if collected <= 3 or collected % 10 == 0 or collected == options.samples:
                                    print(f"[SAVED] {collected}/{options.samples} "
                                          f"seq={parsed['seq']} span={parsed['span_ms']}ms "
                                          f"age={[parsed[f'a{i}_age_ms'] for i in range(1,5)]}")
                            # ACK duplicates too; neither duplicate nor malformed line creates an extra row.
                            try:
                                conn.sendall(f"ACK,{capture_id},{parsed['seq']}\n".encode("ascii"))
                            except OSError:
                                connected = False
                                break
                            if collected >= options.samples:
                                try:
                                    conn.sendall(f"STOP,{capture_id}\n".encode("ascii"))
                                except OSError:
                                    pass
                                break
                    if collected < options.samples:
                        print(f"[TCP] Disconnected, got {collected}/{options.samples}; waiting to reconnect")
    if collected != options.samples:
        print(f"[INCOMPLETE] {collected}/{options.samples} samples. CSV data already saved: {out}")
        return 2
    print(f"[DONE] {collected} valid samples saved -> {out}")
    print("[NEXT] Move TAG to the next intersection point; choose its corresponding Pxxx ID")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Capture labeled NEW UWB 4-anchor snapshots to CSV")
    ap.add_argument("--point", required=True, help="P001..P441: automatically use 10cm-grid INTERSECTION coordinates")
    ap.add_argument("--x", type=float, help="optional; verified against the P001..P441 intersection grid")
    ap.add_argument("--y", type=float, help="optional; verified against the P001..P441 intersection grid")
    ap.add_argument("--session", required=True, help="independent measurement session, e.g. S01")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--file", default="data/uwb_giao_diem_10cm.csv")
    ap.add_argument("--bind", default="0.0.0.0", help="TCP listening IP; leave as 0.0.0.0")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--timeout", type=int, default=900, help="overall timeout in seconds")
    options = ap.parse_args()
    if options.samples < 1 or options.timeout < 1 or options.port < 1 or options.port > 65535:
        ap.error("--samples, --timeout and --port must be positive, valid values")
    try:
        raise SystemExit(collect(options))
    except KeyboardInterrupt:
        print("\n[STOP] Interrupted; received samples remain saved")
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"[ERROR] {exc}")


if __name__ == "__main__":
    main()
