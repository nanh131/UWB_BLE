#!/usr/bin/env python3
"""No-dependency basic QA report for the ML acquisition CSV (no filtering)."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def main():
    p = argparse.ArgumentParser(description="Quick 4-anchor dataset quality report")
    p.add_argument("file", help="CSV created by collect_grid.py")
    args = p.parse_args()
    groups = defaultdict(list)
    with Path(args.file).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            groups[(row["point_id"], row["session_id"], row["x_true_m"], row["y_true_m"])].append(row)
    if not groups:
        print("CSV has no samples")
        return
    print("Point / session        N    Range std(m): A1 A2 A3 A4   worst age(ms)   avg span(ms)")
    print("-" * 94)
    for (point, session, x, y), rows in sorted(groups.items()):
        values = [[float(row[f"a{i}_m"]) for row in rows] for i in range(1, 5)]
        sd = [stdev(v) if len(v) > 1 else 0 for v in values]
        worst = max(int(row[f"a{i}_age_ms"]) for row in rows for i in range(1, 5))
        span = mean(int(row["span_ms"]) for row in rows)
        print(f"{point:7s} {session:8s} {len(rows):5d}    "
              f"{' '.join(f'{v:.3f}' for v in sd)}     {worst:4d}           {span:6.1f}")
    unique_points = {key[0] for key in groups}
    grid_points = {p for p in unique_points if p.startswith("P") and len(p) == 4
                   and p[1:].isdigit() and 1 <= int(p[1:]) <= 441}
    total_rows = sum(len(v) for v in groups.values())
    print(f"\nTong mau: {total_rows} | Diem grid da do: {len(grid_points)}/441 "
          f"| Phien do: {len(groups)}")
    print("\nLuu y: Do lech chuan cao la dau hieu can dieu tra nhieu/vat can/do nong, "
          "khong tu dong xoa mau de tranh thieu lech dataset.")


if __name__ == "__main__":
    main()
