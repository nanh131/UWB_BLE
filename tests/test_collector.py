import csv
import importlib.util
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "collect_grid.py"
spec = importlib.util.spec_from_file_location("collect_grid", MODULE_PATH)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


def frame(capture, seq, ts=1500):
    # 4 measurements arrive at 1230, 1290, 1350, 1410 ms
    parts = ["DATA", capture, "ABCDEF12", str(seq), "T1", str(ts)]
    for measured, d, rx in zip((1230, 1290, 1350, 1410), (1.1, 2.2, 3.3, 4.4), (-91, -92, -93, -94)):
        parts += [f"{d:.4f}", f"{rx:.2f}", str(ts - measured), str(measured)]
    parts += ["180"]
    return ",".join(parts) + "\n"


class CollectorTest(unittest.TestCase):
    def test_10cm_grid_coordinates(self):
        expected = {"P001": (0.0, 0.0), "P002": (0.1, 0.0),
                    "P020": (1.9, 0.0), "P021": (2.0, 0.0),
                    "P022": (0.0, 0.1), "P441": (2.0, 2.0)}
        for pid, coords in expected.items():
            self.assertEqual(collector.grid_point_coordinates(pid), coords)
        for invalid in ("P000", "P442", "P999", "P1"):
            with self.assertRaises(ValueError):
                collector.grid_point_coordinates(invalid)

    def test_auto_label_and_wrong_manual_label_rejected(self):
        from types import SimpleNamespace
        opts = SimpleNamespace(point="P002", x=None, y=None)
        collector.resolve_point_labels(opts)
        self.assertEqual((opts.x, opts.y), (0.1, 0.0))
        opts = SimpleNamespace(point="P002", x=0.3, y=0.0)
        with self.assertRaises(ValueError):
            collector.resolve_point_labels(opts)

    def test_old_cell_center_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "old.csv"
            with p.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=collector.CSV_COLUMNS)
                writer.writeheader()
                writer.writerow({"point_id": "P001", "x_true_m": "0.05", "y_true_m": "0.05",
                                 "boot_id": "ABCDEF12", "seq": 1})
            with self.assertRaisesRegex(ValueError, "khong tron nhan"):
                collector.read_existing_keys(p)

    def test_all_441_points_unique_and_on_intersections(self):
        points = [collector.grid_point_coordinates(f"P{i:03d}") for i in range(1, 442)]
        self.assertEqual(len(set(points)), 441)
        self.assertEqual(points[0], (0, 0))
        self.assertEqual(points[-1], (2.0, 2.0))
        for x, y in points:
            self.assertEqual(round(x * 10), x * 10)
            self.assertEqual(round(y * 10), y * 10)

    def test_parse_valid_and_invalid(self):
        row = collector.parse_data_line(frame("SESSION1", 8), "SESSION1")
        self.assertEqual(row["a3_m"], 3.3)
        self.assertEqual(row["a1_age_ms"], 270)
        with self.assertRaises(collector.BadFrame):
            collector.parse_data_line(frame("OLD", 8), "NEW")
        with self.assertRaises(collector.BadFrame):
            collector.parse_data_line(frame("SESSION1", 8).replace("1.1000", "nan"), "SESSION1")
        with self.assertRaises(collector.BadFrame):
            collector.parse_data_line(frame("SESSION1", 8).replace(",270,1230", ",2,1230"), "SESSION1")

    def test_e2e_two_rows_ack_and_stop(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "data.csv"
            with socket.socket() as tmp:
                tmp.bind(("127.0.0.1", 0))
                port = tmp.getsockname()[1]
            opts = SimpleNamespace(file=str(out), point="P01", x=0.1, y=0.3,
                                   session="S01", samples=2, bind="127.0.0.1",
                                   port=port, timeout=8)
            result = []
            t = threading.Thread(target=lambda: result.append(collector.collect(opts)), daemon=True)
            t.start()
            client = socket.socket()
            for i in range(40):
                try:
                    client.connect(("127.0.0.1", port))
                    break
                except ConnectionRefusedError:
                    time.sleep(.05)
            else:
                self.fail("server did not bind")
            with client:
                client.settimeout(3)
                sent = client.recv(100).decode()
                self.assertTrue(sent.startswith("START,"))
                capture = sent.split(",")[1].strip()
                client.sendall(f"HELLO,ABCDEF12,T1\nREADY,{capture}\n".encode())
                # Duplicate first frame must be ACKed but not added to CSV twice.
                client.sendall(frame(capture, 10).encode())
                self.assertIn(f"ACK,{capture},10", client.recv(200).decode())
                client.sendall(frame(capture, 10).encode())
                self.assertIn(f"ACK,{capture},10", client.recv(200).decode())
                client.sendall(frame(capture, 11).encode())
                last = client.recv(250).decode()
                if "STOP," not in last:
                    last += client.recv(250).decode()
                self.assertIn(f"ACK,{capture},11", last)
                self.assertIn(f"STOP,{capture}", last)
            t.join(timeout=4)
            self.assertFalse(t.is_alive())
            self.assertEqual(result, [0])
            with out.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["x_true_m"], "0.1")
            self.assertEqual(rows[0]["a4_m"], "4.4")
            self.assertEqual(rows[1]["seq"], "11")


if __name__ == "__main__":
    unittest.main()
