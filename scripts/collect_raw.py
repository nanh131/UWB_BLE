#!/usr/bin/env python3
"""UWB RAW-v1 TCP receiver; stdlib only (Windows/Linux).

Tag emits one 500-ms snapshot even if 0, 1, 2, 3, or 4 anchors have a new range.
No filtering, interpolation, imputation or stale-value substitution is performed.
One row is one snapshot (the latest new range per anchor in its window),
NOT each DW1000 two-way-ranging transaction.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import socket
import time
import uuid

SIDE = 21
STEP_M = 0.1
TOTAL = SIDE * SIDE
CSV_COLUMNS = [
    "received_utc", "label_type", "session_id", "point_id", "x_true_m", "y_true_m",
    "capture_id", "boot_id", "seq", "tag_id", "tag_ms",
]
for i in range(1, 5):
    CSV_COLUMNS += [f"a{i}_m", f"a{i}_rx_dbm", f"a{i}_age_ms", f"a{i}_measured_ms"]
CSV_COLUMNS += ["span_ms", "valid_count", "valid_mask", "seen_mask", "usable_ge2"]


class BadFrame(ValueError):
    pass


def grid_point_coordinates(point_id: str) -> tuple[float, float]:
    match = re.fullmatch(r"P(\d{3})", point_id.upper())
    if not match or not (1 <= int(match.group(1)) <= TOTAL):
        raise ValueError("Point ID phai tu P001 den P441 (21x21 giao diem 10 cm)")
    n = int(match.group(1)) - 1
    return round((n % SIDE) * STEP_M, 3), round((n // SIDE) * STEP_M, 3)


def validate_labels(opt) -> None:
    opt.point = opt.point.upper()
    opt.session = opt.session.upper()
    if not re.fullmatch(r"[A-Z0-9_-]{1,30}", opt.session):
        raise ValueError("Session ID chi gom chu, so, _ va -")
    if opt.mode == "grid":
        x, y = grid_point_coordinates(opt.point)
        if opt.x is not None and abs(opt.x - x) > 1e-6:
            raise ValueError("X khong khop voi toa do giao diem")
        if opt.y is not None and abs(opt.y - y) > 1e-6:
            raise ValueError("Y khong khop voi toa do giao diem")
        opt.x, opt.y, opt.label_type = x, y, "GRID_ASSIGNED"
    elif opt.mode == "debug":
        if not re.fullmatch(r"(?:TEST|DEBUG)[A-Z0-9_-]{0,25}", opt.point):
            raise ValueError("DEBUG: dat ten diem TEST01 hay DEBUG01, KHONG dung P001")
        if opt.x is not None or opt.y is not None:
            raise ValueError("DEBUG khong duoc gan toa do x/y gia. Bo --x va --y")
        opt.x, opt.y, opt.label_type = "", "", "DEBUG_UNLABELED"
    else:
        raise ValueError("--mode phai la debug hoac grid")


def parse_data_line(line: str, capture_id: str) -> dict:
    f = line.strip().split(",")
    if len(f) != 26 or f[0] != "DATA_RAW":
        raise BadFrame(f"Frame RAW-v1 khong hop le (can 26 cot; nhan {len(f)})")
    if f[1] != capture_id:
        raise BadFrame("Capture ID cu / khong khop: co the du lieu o grid truoc")
    try:
        boot = f[2].upper()
        if not re.fullmatch(r"[0-9A-F]{8}", boot):
            raise ValueError("Boot ID khong hop le")
        seq, tag_ms = int(f[3]), int(f[5])
        if not (1 <= seq <= 0xFFFFFFFF and 0 <= tag_ms <= 0xFFFFFFFF):
            raise ValueError("Seq/timestamp khong hop le")
        tag_id = f[4]
        if not re.fullmatch(r"[A-Za-z0-9]{1,16}", tag_id):
            raise ValueError("Tag ID khong hop le")
        count, mask, seen = int(f[23]), int(f[24]), int(f[25])
        span = int(f[22])
        if not (0 <= count <= 4 and 0 <= mask <= 15 and 0 <= seen <= 15):
            raise ValueError("Mask/count khong hop le")
        if mask & (~seen & 15):
            raise ValueError("Valid bit khong co trong seen mask")
        if not 0 <= span <= 0xFFFFFFFF:
            raise ValueError("Span khong hop le")
        result = {
            "capture_id": capture_id, "boot_id": boot, "seq": seq,
            "tag_id": tag_id, "tag_ms": tag_ms,
            "span_ms": span, "valid_count": count, "valid_mask": mask,
            "seen_mask": seen, "usable_ge2": int(count >= 2),
        }
        ages = []
        computed_mask = 0
        for i in range(4):
            d, rx, age, measured = f[6 + i * 4:10 + i * 4]
            k = i + 1
            if not any((d, rx, age, measured)):
                result.update({f"a{k}_m": "", f"a{k}_rx_dbm": "",
                               f"a{k}_age_ms": "", f"a{k}_measured_ms": ""})
                continue
            if not (d and age and measured):
                raise ValueError(f"A{k}: thieu range/age/timestamp")
            dist = float(d)
            rx_val = float(rx) if rx else ""
            a = int(age)
            t = int(measured)
            if not math.isfinite(dist) or (rx != "" and not math.isfinite(rx_val)):
                raise ValueError(f"A{k}: not finite")
            if not (0 <= a <= 0xFFFFFFFF and 0 <= t <= 0xFFFFFFFF):
                raise ValueError(f"A{k}: negative/overflow timestamps")
            if ((tag_ms - t) & 0xFFFFFFFF) != a:
                raise ValueError(f"A{k}: timestamp and age mismatch")
            result.update({f"a{k}_m": dist, f"a{k}_rx_dbm": rx_val,
                           f"a{k}_age_ms": a, f"a{k}_measured_ms": t})
            ages.append(a)
            computed_mask |= 1 << i
        if computed_mask != mask or len(ages) != count:
            raise ValueError("Valid mask/count khong khop cot gia tri")
        calc_span = (max(ages) - min(ages)) if len(ages) >= 2 else 0
        if calc_span != span:
            raise ValueError("Span khong khop timestamp")
        return result
    except (ValueError, IndexError) as exc:
        raise BadFrame(str(exc)) from exc


def read_existing_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames != CSV_COLUMNS:
            raise ValueError("File CSV cu khac schema RAW; chon --file KHAC de tranh tron du lieu")
        keys = set()
        for row in reader:
            if row["label_type"] == "GRID_ASSIGNED":
                x, y = grid_point_coordinates(row["point_id"])
                if abs(float(row["x_true_m"]) - x) > 1e-6 or abs(float(row["y_true_m"]) - y) > 1e-6:
                    raise ValueError("CSV co toa do nhan sai: dung file RAW moi")
            if row["label_type"] == "DEBUG_UNLABELED":
                if row["x_true_m"] or row["y_true_m"]:
                    raise ValueError("Diem DEBUG khong duoc co nhan toa do")
            keys.add((row["boot_id"], int(row["seq"])))
        return keys


def append_one(writer, fp, parsed: dict, opt) -> None:
    row = {
        "received_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "label_type": opt.label_type, "session_id": opt.session, "point_id": opt.point,
        "x_true_m": opt.x, "y_true_m": opt.y, **parsed,
    }
    writer.writerow(row)
    fp.flush()
    os.fsync(fp.fileno())  # ACK only after durable write


def collect(opt) -> int:
    validate_labels(opt)
    out = Path(opt.file)
    out.parent.mkdir(parents=True, exist_ok=True)
    known = read_existing_keys(out)
    capture_id = uuid.uuid4().hex[:16].upper()
    counters = [0] * 5
    saved = 0
    seq_per_boot: dict[str, int] = {}
    overall_deadline = time.monotonic() + opt.timeout
    session_end = None
    ready_received = False
    print(f"[RAW] mode={opt.mode} point={opt.point} session={opt.session} "
          f"x={opt.x} y={opt.y} target={opt.samples if opt.samples else str(opt.seconds) + 's'}")
    print("[RAW] Moi 500ms mot snapshot (0..4 anchor). 0/1 van luu RAW; cot usable_ge2=1 neu >=2.")
    print("[NOTE] Khong di chuyen Tag khi phien thu dang chay; dung --mode debug neu chua do toa do.")
    with out.open("a", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_COLUMNS)
        if fp.tell() == 0:
            writer.writeheader()
            fp.flush(); os.fsync(fp.fileno())
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((opt.bind, opt.port))
            listener.listen(1)
            listener.settimeout(0.5)
            print(f"[TCP] Listening {opt.bind}:{opt.port} | waiting for ESP32 Tag...")
            while time.monotonic() < overall_deadline:
                if opt.samples and saved >= opt.samples:
                    break
                if session_end is not None and time.monotonic() >= session_end:
                    break
                try:
                    sock, addr = listener.accept()
                except socket.timeout:
                    continue
                with sock:
                    sock.settimeout(0.5)
                    print(f"[TCP] Connected from {addr[0]}:{addr[1]}")
                    sock.sendall(f"START_RAW,{capture_id}\n".encode("ascii"))
                    recvbuf = b""
                    while time.monotonic() < overall_deadline:
                        if opt.samples and saved >= opt.samples:
                            break
                        if session_end is not None and time.monotonic() >= session_end:
                            break
                        try:
                            chunk = sock.recv(4096)
                        except socket.timeout:
                            continue
                        except OSError:
                            break
                        if not chunk:
                            break
                        recvbuf += chunk
                        if len(recvbuf) > 10000:
                            print("[ERROR] RX buffer oversized; abort client")
                            break
                        while b"\n" in recvbuf:
                            raw, recvbuf = recvbuf.split(b"\n", 1)
                            line = raw.decode("ascii", errors="replace").strip()
                            if line.startswith("HELLO_RAW,"):
                                print(f"[TAG] {line}")
                                continue
                            if line == f"READY_RAW,{capture_id},500":
                                ready_received = True
                                if opt.seconds and session_end is None:
                                    session_end = time.monotonic() + opt.seconds
                                print("[TAG] READY: capture started")
                                continue
                            if line.startswith("ERROR,"):
                                print(f"[ERROR] Tag: {line}")
                                continue
                            if not line.startswith("DATA_RAW,"):
                                continue
                            try:
                                parsed = parse_data_line(line, capture_id)
                            except BadFrame as exc:
                                print(f"[REJECT] {exc}: {line[:100]}")
                                continue
                            key = (parsed["boot_id"], parsed["seq"])
                            if key not in known:
                                append_one(writer, fp, parsed, opt)
                                saved += 1
                                known.add(key)
                                count = parsed["valid_count"]
                                counters[count] += 1
                                prev = seq_per_boot.get(parsed["boot_id"])
                                if prev is not None and parsed["seq"] > prev + 1:
                                    print(f"[WARN] Gap: {prev}->{parsed['seq']} "
                                          f"({parsed['seq'] - prev - 1} tick(s) missing)")
                                seq_per_boot[parsed["boot_id"]] = parsed["seq"]
                                if saved <= 3 or saved % 10 == 0:
                                    print(f"[SAVED] {saved} valid={count}/4 "
                                          f"mask={parsed['valid_mask']} seq={parsed['seq']}")
                            # ACK duplicates as well as fresh rows, after commit.
                            try:
                                sock.sendall(f"ACK,{capture_id},{parsed['seq']}\n".encode("ascii"))
                            except OSError:
                                break
                            if (opt.samples and saved >= opt.samples) or (
                                    session_end is not None and time.monotonic() >= session_end):
                                break
                        if (opt.samples and saved >= opt.samples) or (
                                session_end is not None and time.monotonic() >= session_end):
                            break
                    try:
                        sock.sendall(f"STOP,{capture_id}\n".encode("ascii"))
                    except OSError:
                        pass
                    if not (opt.samples and saved >= opt.samples):
                        print(f"[TCP] Capture connection ended, saved={saved}")
    ge2 = counters[2] + counters[3] + counters[4]
    print(f"[DONE] saved={saved} -> {out}")
    print(f"[QUALITY] counts 0/1/2/3/4 = {counters}; usable_ge2={ge2}/{saved}")
    if not ready_received or saved == 0:
        print("[INCOMPLETE] Khong nhan duoc snapshot tu TAG")
        return 2
    if opt.samples and saved < opt.samples:
        print(f"[INCOMPLETE] only {saved}/{opt.samples} snapshots")
        return 2
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="UWB RAW snapshot logger every 500ms; 0..4 anchors")
    ap.add_argument("--mode", choices=("debug", "grid"), required=True,
                    help="debug: khong nhan toa do; grid: nhan P001..P441 chinh xac")
    ap.add_argument("--point", required=True, help="TEST01 for debug, P001..P441 for grid")
    ap.add_argument("--session", required=True, help="S01/S02 hoac DEBUG01")
    ap.add_argument("--x", type=float, help="grid only: optional verification")
    ap.add_argument("--y", type=float, help="grid only: optional verification")
    duration = ap.add_mutually_exclusive_group()
    duration.add_argument("--samples", type=int, help="number of RAW snapshots to capture")
    duration.add_argument("--seconds", type=float, help="capture duration in seconds after READY")
    ap.add_argument("--file", default="data/uwb_raw_500ms.csv")
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--timeout", type=float, default=900, help="max total wall time")
    opt = ap.parse_args()
    if opt.samples is None and opt.seconds is None:
        opt.samples = 100
    if (opt.samples is not None and opt.samples < 1) or (opt.seconds is not None and opt.seconds <= 0):
        ap.error("--samples/--seconds must be positive")
    if opt.timeout <= 0 or not (1 <= opt.port <= 65535):
        ap.error("--timeout and --port must be valid")
    try:
        raise SystemExit(collect(opt))
    except KeyboardInterrupt:
        print("\n[STOP] Keyboard interrupted; rows already saved in CSV")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"[ERROR] {exc}")


if __name__ == "__main__":
    main()
