#!/usr/bin/env python3
"""Small standard-library quality summary for UWB RAW CSV; never edits source data."""
import argparse
import collections
import csv
from pathlib import Path
import statistics


def inspect_csv(path: Path):
    by_count = collections.Counter()
    by_point = collections.Counter()
    by_anchor = [[], [], [], []]
    missing = [0, 0, 0, 0]
    strange = [0, 0, 0, 0]
    time_gaps = []
    boot_last = {}
    seq_gap = 0
    total = 0
    debug_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as fp:
        rows = csv.DictReader(fp)
        if not rows.fieldnames or "valid_count" not in rows.fieldnames or "usable_ge2" not in rows.fieldnames:
            raise ValueError("Not a compatible RAW 500ms CSV")
        for row in rows:
            total += 1
            count = int(row["valid_count"])
            by_count[count] += 1
            by_point[(row["point_id"], row["session_id"])] += 1
            if row["label_type"] == "DEBUG_UNLABELED":
                debug_rows += 1
            key = (row["boot_id"], row["capture_id"])
            stamp = int(row["tag_ms"])
            seq = int(row["seq"])
            prev = boot_last.get(key)
            if prev is not None:
                prev_seq, prev_ms = prev
                if seq > prev_seq + 1:
                    seq_gap += seq - prev_seq - 1
                if seq > prev_seq:
                    time_gaps.append((stamp - prev_ms) & 0xFFFFFFFF)
            boot_last[key] = (seq, stamp)
            for i in range(4):
                s = row[f"a{i+1}_m"]
                if s == "":
                    missing[i] += 1
                else:
                    dist = float(s)
                    by_anchor[i].append(dist)
                    if dist <= 0 or dist > 15:
                        strange[i] += 1
    print(f"Total RAW: {total}; grid-labeled: {total-debug_rows}; DEBUG unlabeled: {debug_rows}")
    print("Anchor count per snapshot:")
    for count in range(5):
        print(f"  {count}/4: {by_count[count]} ({by_count[count]/total*100 if total else 0:.1f}%)")
    usable = by_count[2] + by_count[3] + by_count[4]
    print(f">=2 anchors (candidate for later ML filtering): {usable}/{total}")
    print(f"Sequence gaps (potential missing snapshots): {seq_gap}")
    if time_gaps:
        print(f"Recorded tick gap median: {statistics.median(time_gaps):.1f}ms; "
              f"max: {max(time_gaps)}ms (ideal ~500ms)")
    for i in range(4):
        ds = by_anchor[i]
        print(f"A{i+1}: present={len(ds)} missing={missing[i]} suspicious(<=0m or >15m)={strange[i]}"
              + (f" median={statistics.median(ds):.3f}m stdev={statistics.stdev(ds):.3f}m"
                 if len(ds) >= 2 else ""))
    print("Point/session counts:")
    for (pid, session), number in sorted(by_point.items()):
        print(f"  {pid}/{session}: {number}")
    print("NOTE: 'usable>=2' is only a preliminary marker, not a quality guarantee.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="?", default="data/uwb_raw_500ms.csv")
    args = p.parse_args()
    try:
        inspect_csv(Path(args.file))
    except (ValueError, OSError) as err:
        raise SystemExit(f"[ERROR] {err}")
