#!/usr/bin/env python3
"""Collect UWB RAW-v1 (TCP 9000) and BLE RSSI (TCP 9001) into TWO synced CSVs.

Design:
- UWB >=3/4 valid anchors is the ONLY trigger for writing a UWB frame.
- BLE is buffered continuously; write each BLE observation matching a valid UWB frame.
- Each UWB frame and its BLE observations have the exact same frame_timestamp_utc,
  capture_id and frame_id. Individual actual PC reception time is also retained.
- If there is no matching BLE, write one marker row (has_ble=0) so the frame
  appears in both CSV files.
- UWB RAW-v1 ACK is sent for ALL syntactically valid frames (including <3) so
  old UWB firmware will not keep resending rejected frames.
- The two ESP32 millis() counters must NOT be treated as synchronized clocks.

Dependencies: Python standard library only (3.9+). No MQTT.
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import queue
import re
import socket
import threading
import time
import uuid

GRID_SIDE = 21
GRID_STEP_M = 0.1
MAC_PATTERN = re.compile(r"(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\Z")

COMMON = [
    "frame_timestamp_utc", "capture_id", "frame_id", "session_id", "point_id",
    "x_true_m", "y_true_m", "label_type", "condition",
]
UWB_FIELDS = COMMON + [
    "uwb_received_utc", "boot_id", "seq", "tag_id", "tag_ms",
]
for i in range(1, 5):
    UWB_FIELDS += [f"a{i}_m", f"a{i}_rx_dbm", f"a{i}_age_ms", f"a{i}_measured_ms"]
UWB_FIELDS += ["span_ms", "valid_count", "valid_mask", "seen_mask", "usable_ge2", "ble_event_count", "ble_unique_mac_count"]
BLE_FIELDS = COMMON + [
    "has_ble", "ble_received_utc", "ble_delta_ms", "scanner_id", "ble_boot_id",
    "ble_board_ms", "mac", "rssi",
]


class BadFrame(ValueError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def grid_coords(point: str) -> tuple[float, float]:
    m = re.fullmatch(r"P(\d{3})", point)
    if not m or not (1 <= int(m.group(1)) <= GRID_SIDE ** 2):
        raise ValueError("--mode grid requires --point P001..P441")
    idx = int(m.group(1)) - 1
    return round((idx % GRID_SIDE) * GRID_STEP_M, 3), round((idx // GRID_SIDE) * GRID_STEP_M, 3)


def validate_options(opt) -> None:
    opt.point = opt.point.upper()
    opt.session = opt.session.upper()
    if not re.fullmatch(r"[A-Z0-9_-]{1,30}", opt.session):
        raise ValueError("--session: only letters, digits, _ and - (max 30 chars)")
    if not re.fullmatch(r"[A-Z0-9_-]{1,30}", opt.point):
        raise ValueError("--point: only letters, digits, _ and - (max 30 chars)")
    if (opt.x is None) != (opt.y is None):
        raise ValueError("To enter coordinates, supply BOTH --x and --y")
    if opt.x is not None:
        if not all(math.isfinite(v) and 0 <= v <= 2.0 for v in (opt.x, opt.y)):
            raise ValueError("Coordinates must be within 0.0..2.0 meters; adjust the validation for other room sizes")
    if opt.mode == "manual":
        if opt.x is None:
            raise ValueError("--mode manual requires --x and --y")
        opt.label_type = "MANUAL_COORDINATES"
    elif opt.mode == "grid":
        if opt.x is not None:
            # User-specified measured coordinates take precedence over the legacy grid numbering.
            opt.label_type = "MANUAL_COORDINATES"
        else:
            opt.x, opt.y = grid_coords(opt.point)
            opt.label_type = "GRID_ASSIGNED"
    else:  # debug
        if opt.x is not None:
            raise ValueError("--mode debug cannot use --x/--y; use --mode manual")
        opt.x, opt.y, opt.label_type = "", "", "DEBUG_UNLABELED"
    if opt.uwb_port == opt.ble_port or not (1 <= opt.uwb_port <= 65535 and 1 <= opt.ble_port <= 65535):
        raise ValueError("UWB and BLE must use two different valid TCP ports")
    if opt.max_gap_ms < 0 or opt.wait_ms < opt.max_gap_ms:
        raise ValueError("Use 0 <= --max-gap-ms <= --wait-ms so near-future BLE data is not lost")
    if opt.timeout <= 0:
        raise ValueError("--timeout must be positive")
    if opt.samples is not None and opt.samples <= 0:
        raise ValueError("--samples must be positive")
    if opt.seconds is not None and opt.seconds <= 0:
        raise ValueError("--seconds must be positive")
    if Path(opt.uwb_file).resolve() == Path(opt.ble_file).resolve():
        raise ValueError("UWB and BLE CSV output paths must be different")


def parse_uwb(line: str, capture_id: str) -> dict:
    """Retain validation of existing 26-field UWB RAW-v1 protocol."""
    f = line.strip().split(",")
    if len(f) != 26 or f[0] != "DATA_RAW":
        raise BadFrame(f"DATA_RAW expects 26 fields; got {len(f)}")
    if f[1] != capture_id:
        raise BadFrame("UWB capture_id mismatch")
    try:
        boot_id = f[2].upper()
        if not re.fullmatch(r"[0-9A-F]{8}", boot_id):
            raise ValueError("invalid boot_id")
        seq, tag_ms = int(f[3]), int(f[5])
        if not (1 <= seq <= 0xFFFFFFFF and 0 <= tag_ms <= 0xFFFFFFFF):
            raise ValueError("invalid seq/tag_ms")
        tag_id = f[4]
        if not re.fullmatch(r"[A-Za-z0-9]{1,16}", tag_id):
            raise ValueError("invalid tag_id")
        span, count, mask, seen = (int(f[i]) for i in (22, 23, 24, 25))
        if not (0 <= span <= 0xFFFFFFFF and 0 <= count <= 4 and 0 <= mask <= 15 and 0 <= seen <= 15):
            raise ValueError("invalid range metadata")
        if mask & (~seen & 15):
            raise ValueError("valid_mask is not a subset of seen_mask")
        result = {
            "boot_id": boot_id, "seq": seq, "tag_id": tag_id, "tag_ms": tag_ms,
            "span_ms": span, "valid_count": count, "valid_mask": mask,
            "seen_mask": seen, "usable_ge2": int(count >= 2),
        }
        ages = []
        actual_mask = 0
        for i in range(4):
            d, rx, age, measured = f[6 + i * 4:10 + i * 4]
            k = i + 1
            if not any((d, rx, age, measured)):
                result.update({f"a{k}_m": "", f"a{k}_rx_dbm": "", f"a{k}_age_ms": "", f"a{k}_measured_ms": ""})
                continue
            if not (d and age and measured):
                raise ValueError(f"A{k}: incomplete range / age / measured_ms")
            dist = float(d)
            rx_power = float(rx) if rx else ""
            age_i, measured_i = int(age), int(measured)
            if not math.isfinite(dist) or dist < 0 or (rx and not math.isfinite(rx_power)):
                raise ValueError(f"A{k}: invalid range or RX power")
            if not (0 <= age_i <= 0xFFFFFFFF and 0 <= measured_i <= 0xFFFFFFFF):
                raise ValueError(f"A{k}: invalid millisecond time")
            if ((tag_ms - measured_i) & 0xFFFFFFFF) != age_i:
                raise ValueError(f"A{k}: tag_ms / measured_ms / age_ms mismatch")
            result.update({f"a{k}_m": dist, f"a{k}_rx_dbm": rx_power,
                           f"a{k}_age_ms": age_i, f"a{k}_measured_ms": measured_i})
            ages.append(age_i)
            actual_mask |= 1 << i
        if actual_mask != mask or len(ages) != count:
            raise ValueError("UWB valid_count / valid_mask inconsistent")
        if (max(ages) - min(ages) if len(ages) >= 2 else 0) != span:
            raise ValueError("UWB span_ms inconsistent")
        return result
    except (ValueError, IndexError) as exc:
        raise BadFrame(str(exc)) from exc


def parse_ble(line: str, capture_id: str) -> dict:
    """BLE bridge wire format (unchanged): DATA_BLE,cap,boot,board,ble_ms,mac,rssi."""
    f = line.strip().split(",")
    if len(f) != 7 or f[0] != "DATA_BLE":
        raise BadFrame(f"DATA_BLE expects 7 fields; got {len(f)}")
    if f[1] != capture_id:
        raise BadFrame("BLE capture_id mismatch")
    boot, board, ms, mac, rssi = f[2:7]
    if not re.fullmatch(r"[0-9A-Fa-f]{8}", boot):
        raise BadFrame("invalid BLE boot ID")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", board):
        raise BadFrame("invalid BLE board ID")
    if not MAC_PATTERN.fullmatch(mac):
        raise BadFrame("invalid BLE MAC")
    try:
        ms_i, rssi_i = int(ms), int(rssi)
    except ValueError as exc:
        raise BadFrame("invalid BLE timestamp/RSSI") from exc
    if not (0 <= ms_i <= 0xFFFFFFFF and -150 <= rssi_i <= 0):
        raise BadFrame("BLE timestamp/RSSI out of range")
    return {"ble_boot_id": boot.upper(), "scanner_id": board,
            "ble_board_ms": ms_i, "mac": mac.upper(), "rssi": rssi_i}


@dataclass
class Event:
    kind: str
    data: dict | str
    mono_ns: int = 0
    received_utc: str = ""
    connection: object | None = None


class LockedSocket:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.lock = threading.Lock()

    def send(self, line: str) -> bool:
        try:
            with self.lock:
                self.sock.sendall((line + "\n").encode("ascii"))
            return True
        except OSError:
            return False


class TcpReceiver(threading.Thread):
    def __init__(self, kind: str, host: str, port: int, capture_id: str,
                 event_queue: queue.Queue, stop: threading.Event):
        super().__init__(daemon=True, name=f"{kind}-TCP")
        self.kind, self.host, self.port = kind, host, port
        self.capture_id, self.q, self.stop = capture_id, event_queue, stop
        self.client: LockedSocket | None = None
        self.error: str | None = None
        self.ready = threading.Event()

    def run(self):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((self.host, self.port))
                listener.listen(2)
                listener.settimeout(0.3)
                self.ready.set()
                print(f"[{self.kind}] Listening {self.host}:{self.port}", flush=True)
                while not self.stop.is_set():
                    try:
                        sock, addr = listener.accept()
                    except socket.timeout:
                        continue
                    with sock:
                        self.client = LockedSocket(sock)
                        sock.settimeout(0.3)
                        print(f"[{self.kind}] Connected {addr[0]}:{addr[1]}", flush=True)
                        self.client.send(f"START_{'RAW' if self.kind == 'UWB' else 'BLE'},{self.capture_id}")
                        self._read(sock, self.client)
                        self.client = None
                        print(f"[{self.kind}] Disconnected", flush=True)
        except OSError as exc:
            self.error = str(exc)
            print(f"[{self.kind}] ERROR {exc}", flush=True)
            self.stop.set()
            self.ready.set()

    def _read(self, sock: socket.socket, conn: LockedSocket):
        remaining = b""
        while not self.stop.is_set():
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            remaining += chunk
            if len(remaining) > 65536:
                print(f"[{self.kind}] Buffer overflow, disconnect client", flush=True)
                break
            while b"\n" in remaining:
                line, remaining = remaining.split(b"\n", 1)
                mono_ns = time.monotonic_ns()
                # Timestamp on receiving a COMPLETE line at this PC, not the ESP32 clock.
                pc_received_utc = utc_now()
                line = line.decode("ascii", errors="replace").strip()
                if not line:
                    continue
                if self.kind == "UWB":
                    if line.startswith(("HELLO_RAW,", "READY_RAW,", "ERROR,")):
                        self.q.put(Event("UWB_STATUS", line))
                    elif line.startswith("DATA_RAW,"):
                        try:
                            data = parse_uwb(line, self.capture_id)
                        except BadFrame as exc:
                            print(f"[UWB REJECT] {exc}", flush=True)
                            continue
                        self.q.put(Event("UWB", data, mono_ns, pc_received_utc, conn))
                else:
                    if line.startswith(("HELLO_BLE,", "READY_BLE,")):
                        self.q.put(Event("BLE_STATUS", line))
                    elif line.startswith("DATA_BLE,"):
                        try:
                            data = parse_ble(line, self.capture_id)
                        except BadFrame as exc:
                            print(f"[BLE REJECT] {exc}", flush=True)
                            continue
                        self.q.put(Event("BLE", data, mono_ns, pc_received_utc))


def read_csv_keys(path: Path, expected: list[str], fields: list[str]) -> set[tuple[str, str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames != expected:
            raise ValueError(f"{path}: CSV columns differ; use a new output filename")
        if fields:
            return {(row[fields[0]], row[fields[1]], row[fields[2]]) for row in reader}
    return set()


def run(opt) -> int:
    validate_options(opt)
    uwb_path, ble_path = Path(opt.uwb_file), Path(opt.ble_file)
    for path in (uwb_path, ble_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    known_uwb = read_csv_keys(uwb_path, UWB_FIELDS, ["capture_id", "boot_id", "seq"])
    # Do not mix a matching existing UWB CSV with an incompatible BLE file.
    read_csv_keys(ble_path, BLE_FIELDS, [])
    cap = uuid.uuid4().hex[:16].upper()
    stop = threading.Event()
    event_queue: queue.Queue[Event] = queue.Queue()
    uwb_server = TcpReceiver("UWB", opt.bind, opt.uwb_port, cap, event_queue, stop)
    ble_server = TcpReceiver("BLE", opt.bind, opt.ble_port, cap, event_queue, stop)
    ble_buffer: deque[Event] = deque()
    pending: dict[tuple[str, str, str], Event] = {}
    counted: set[tuple[str, str, str]] = set()
    saved = 0
    skipped = 0
    missing_ble = 0
    started = False
    start_sec: float | None = None
    wait_ns, window_ns = opt.wait_ms * 1_000_000, opt.max_gap_ms * 1_000_000
    deadline = time.monotonic() + opt.timeout

    def ack(event: Event):
        event.connection.send(f"ACK,{cap},{event.data['seq']}")

    def save(event: Event, uwb_writer, ble_writer, uwb_fp, ble_fp):
        nonlocal saved, missing_ble
        # Buffer is ordered by BLE receipt. Event is kept in exactly one matched frame.
        matches: list[Event] = []
        unmatched: deque[Event] = deque()
        for b in ble_buffer:
            delta = b.mono_ns - event.mono_ns
            if abs(delta) <= window_ns:
                matches.append(b)
            elif delta > window_ns:
                unmatched.append(b)
            # packets before the window are discarded; they cannot match future UWB frames
        ble_buffer.clear()
        ble_buffer.extend(unmatched)
        common = dict(
            frame_timestamp_utc=event.received_utc,
            capture_id=cap,
            frame_id=f"{event.data['boot_id']}_{event.data['seq']}",
            session_id=opt.session, point_id=opt.point,
            x_true_m=opt.x, y_true_m=opt.y,
            label_type=opt.label_type, condition=opt.condition,
        )
        # BLE first. ACK UWB only after both outputs are durably committed.
        if matches:
            for b in matches:
                b_data = b.data
                ble_writer.writerow({
                    **common, "has_ble": 1, "ble_received_utc": b.received_utc,
                    "ble_delta_ms": round((b.mono_ns - event.mono_ns) / 1_000_000, 2),
                    **b_data,
                })
        else:
            missing_ble += 1
            ble_writer.writerow({**common, "has_ble": 0})
        ble_fp.flush()
        os.fsync(ble_fp.fileno())
        uwb_writer.writerow({
            **common, "uwb_received_utc": event.received_utc,
            **event.data, "ble_event_count": len(matches),
            "ble_unique_mac_count": len({b.data['mac'] for b in matches}),
        })
        uwb_fp.flush()
        os.fsync(uwb_fp.fileno())
        known_uwb.add((cap, event.data["boot_id"], str(event.data["seq"])))
        saved += 1
        ack(event)
        if saved <= 3 or saved % 10 == 0:
            print(f"[SAVED] {saved} UWB={event.data['valid_count']}/4 BLE_events={len(matches)} "
                  f"unique_MAC={len({b.data['mac'] for b in matches})} "
                  f"seq={event.data['seq']} UTC={event.received_utc}", flush=True)

    print(f"[SESSION] capture={cap} point={opt.point} session={opt.session} "
          f"coord=({opt.x},{opt.y}) type={opt.label_type} condition={opt.condition}", flush=True)
    print(f"[RULE] UWB >=3/4 to save BOTH CSVs; BLE buffered continuously; "
          f"BLE window +/-{opt.max_gap_ms}ms; wait={opt.wait_ms}ms", flush=True)
    print(f"[FILES] {uwb_path} + {ble_path}", flush=True)
    with uwb_path.open("a", encoding="utf-8", newline="") as uwb_fp, \
            ble_path.open("a", encoding="utf-8", newline="") as ble_fp:
        uwb_writer = csv.DictWriter(uwb_fp, fieldnames=UWB_FIELDS)
        ble_writer = csv.DictWriter(ble_fp, fieldnames=BLE_FIELDS)
        if uwb_fp.tell() == 0:
            uwb_writer.writeheader()
            uwb_fp.flush()
            os.fsync(uwb_fp.fileno())
        if ble_fp.tell() == 0:
            ble_writer.writeheader()
            ble_fp.flush()
            os.fsync(ble_fp.fileno())
        uwb_server.start()
        ble_server.start()
        try:
            while time.monotonic() < deadline and not stop.is_set():
                if uwb_server.error or ble_server.error:
                    break
                event: Event | None
                try:
                    event = event_queue.get(timeout=0.03)
                except queue.Empty:
                    event = None
                if event:
                    if event.kind == "UWB_STATUS":
                        print(f"[UWB] {event.data}", flush=True)
                        if event.data == f"READY_RAW,{cap},500":
                            started = True
                            if opt.seconds is not None and start_sec is None:
                                start_sec = time.monotonic()
                    elif event.kind == "BLE_STATUS":
                        print(f"[BLE] {event.data}", flush=True)
                    elif event.kind == "BLE":
                        ble_buffer.append(event)
                    elif event.kind == "UWB":
                        key = (cap, event.data["boot_id"], str(event.data["seq"]))
                        if key in known_uwb or key in counted:
                            # For duplicated packets, ACK only after original committed.
                            if key in known_uwb or event.data["valid_count"] < 3:
                                ack(event)
                        elif event.data["valid_count"] < 3:
                            counted.add(key)
                            skipped += 1
                            ack(event)  # Must ACK invalid-count snapshots to free UWB queue.
                            if skipped <= 3 or skipped % 20 == 0:
                                print(f"[SKIP] seq={event.data['seq']} UWB={event.data['valid_count']}/4", flush=True)
                        else:
                            counted.add(key)
                            pending[key] = event
                now_ns = time.monotonic_ns()
                ready_keys = [k for k, ev in pending.items() if now_ns - ev.mono_ns >= wait_ns]
                ready_keys.sort(key=lambda k: pending[k].mono_ns)
                for key in ready_keys:
                    if opt.samples is not None and saved >= opt.samples:
                        break
                    save(pending.pop(key), uwb_writer, ble_writer, uwb_fp, ble_fp)
                # Bound memory: discard BLE readings older than any plausible future snapshot.
                # Keep recent data if UWB is temporarily unavailable.
                min_ns = now_ns - (wait_ns + window_ns + 5_000_000_000)
                while ble_buffer and ble_buffer[0].mono_ns < min_ns:
                    ble_buffer.popleft()
                while len(ble_buffer) > 10000:
                    ble_buffer.popleft()
                if opt.samples is not None and saved >= opt.samples:
                    break
                if start_sec is not None and opt.seconds is not None and time.monotonic() - start_sec >= opt.seconds:
                    break
            # Commit already-buffered UWB frames, including on time-based stop.
            if not stop.is_set() and (opt.samples is None or saved < opt.samples):
                for key, ev in sorted(pending.items(), key=lambda kv: kv[1].mono_ns):
                    if opt.samples is not None and saved >= opt.samples:
                        break
                    save(ev, uwb_writer, ble_writer, uwb_fp, ble_fp)
        finally:
            if uwb_server.client:
                uwb_server.client.send(f"STOP,{cap}")
            stop.set()
            uwb_server.join(timeout=1.0)
            ble_server.join(timeout=1.0)
    print(f"[DONE] saved_valid_uwb_frames={saved}; skipped_under_3={skipped}; "
          f"frames_with_no_ble={missing_ble}", flush=True)
    print(f"[DONE] UWB CSV: {uwb_path}", flush=True)
    print(f"[DONE] BLE CSV: {ble_path}", flush=True)
    if uwb_server.error or ble_server.error:
        return 2
    if not started or saved == 0:
        print("[INCOMPLETE] UWB READY_RAW / valid snapshot missing", flush=True)
        return 2
    if opt.samples is not None and saved < opt.samples:
        print(f"[INCOMPLETE] {saved}/{opt.samples} saved UWB snapshots", flush=True)
        return 2
    return 0


def main():
    ap = argparse.ArgumentParser(description="Two synchronized CSV outputs: UWB (>=3/4) + BLE (up to 40+ MAC)")
    ap.add_argument("--mode", choices=("manual", "grid", "debug"), required=True,
                    help="manual: user-specified x/y; grid: legacy grid or x/y override; debug: no coordinate labels")
    ap.add_argument("--point", required=True, help="Point label, e.g. P168")
    ap.add_argument("--session", required=True, help="Session label, e.g. S01")
    ap.add_argument("--x", type=float, help="True X coordinate in meters (user-selected)")
    ap.add_argument("--y", type=float, help="True Y coordinate in meters (user-selected)")
    ap.add_argument("--condition", choices=("LOS", "NLOS"), required=True,
                    help="Manual label for ALL snapshots in this capture")
    dur = ap.add_mutually_exclusive_group()
    dur.add_argument("--samples", type=int, help="Number of saved UWB frames (>=3 valid anchors)")
    dur.add_argument("--seconds", type=float, help="Collect for N seconds after UWB READY")
    ap.add_argument("--uwb-port", type=int, default=9000)
    ap.add_argument("--ble-port", type=int, default=9001)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--uwb-file", default="data/uwb_sync.csv")
    ap.add_argument("--ble-file", default="data/ble_sync.csv")
    ap.add_argument("--max-gap-ms", type=int, default=250,
                    help="BLE PC arrival must be within +/- this many milliseconds of UWB (default 250)")
    ap.add_argument("--wait-ms", type=int, default=250,
                    help="Wait after UWB arrival to include later BLE events (>=max-gap-ms; default 250)")
    ap.add_argument("--timeout", type=float, default=900,
                    help="Overall safety timeout seconds")
    opt = ap.parse_args()
    if opt.samples is None and opt.seconds is None:
        opt.samples = 100
    try:
        raise SystemExit(run(opt))
    except KeyboardInterrupt:
        print("\n[STOP] Ctrl+C; previously committed rows remain on disk", flush=True)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"[ERROR] {exc}")


if __name__ == "__main__":
    main()
