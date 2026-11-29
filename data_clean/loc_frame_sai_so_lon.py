"""
loc_frame_sai_so_lon.py
=======================
Lọc bỏ các frame UWB có sai số vị trí lớn, kết hợp hai phương pháp:
  1. Hampel Filter  : lọc nhiễu cục bộ trên từng khoảng cách anchor (a1_m ... a4_m)
  2. gt_error_m     : sai số khoảng cách Euclidean giữa vị trí ước lượng và vị trí thực

Ngưỡng loại bỏ: gt_error_m > 0.5 m  HOẶC  bất kỳ anchor nào bị Hampel flag = True

Output:
  - uwb_all_labeled.csv    : Toàn bộ dữ liệu gốc + các cột nhãn (x_est, y_est, gt_error_m,
                             hampel flags, bad_frame)
  - uwb_clean_0_5m.csv     : Chỉ giữ lại frame SẠCH (bad_frame == False)
"""

import pandas as pd
import numpy as np
from scipy.optimize import least_squares

# ─────────────────────────────────────────────────────────────────────────────
# CẤU HÌNH
# ─────────────────────────────────────────────────────────────────────────────
INPUT_FILE     = "uwb_manual_all_ble.csv"
OUT_LABELED    = "uwb_all_labeled.csv"        # file gốc + cột nhãn
OUT_CLEAN      = "uwb_clean_0_5m.csv"         # chỉ frame sạch
GT_ERROR_THRESHOLD = 0.5                      # ngưỡng sai số (mét)
MIN_ANCHOR_COUNT   = 3                        # số anchor tối thiểu (3 hoặc 4)
HAMPEL_WINDOW  = 7                            # cửa sổ Hampel (số frame)
HAMPEL_SIGMA   = 3.0                          # số sigma
HAMPEL_MIN_PER = 3                            # min_periods
HAMPEL_MIN_THR = 0.25                         # ngưỡng tuyệt đối tối thiểu (mét)
DIST_COLS      = ["a1_m", "a2_m", "a3_m", "a4_m"]

# ─────────────────────────────────────────────────────────────────────────────
# HÀM HAMPEL FILTER
# ─────────────────────────────────────────────────────────────────────────────
def hampel_flags(series, window=7, n_sigma=3.0, min_periods=3, min_threshold=0.0):
    """Trả về boolean Series: True = điểm bất thường (outlier)."""
    s = pd.to_numeric(series, errors="coerce")
    med     = s.rolling(window=window, center=True, min_periods=min_periods).median()
    abs_dev = (s - med).abs()
    mad     = abs_dev.rolling(window=window, center=True, min_periods=min_periods).median()
    threshold = np.maximum(n_sigma * 1.4826 * mad, min_threshold)
    return ((abs_dev > threshold) & s.notna() & med.notna()).fillna(False)

# ─────────────────────────────────────────────────────────────────────────────
# BƯỚC 1: ĐỌC DỮ LIỆU
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("BƯỚC 1: Đọc dữ liệu")
print("=" * 60)

uwb = pd.read_csv(INPUT_FILE)
print(f"  Tổng số frame đọc được : {len(uwb):,}")

# Giữ chỉ dòng có nhãn tọa độ thực và frame_id / point_id hợp lệ
uwb_labeled = uwb.dropna(subset=["x_true_m", "y_true_m", "point_id", "frame_id"]).copy()
uwb_labeled = uwb_labeled.reset_index(drop=False)   # giữ index gốc trong cột "index"
print(f"  Frame có tọa độ thực   : {len(uwb_labeled):,}")

# ─────────────────────────────────────────────────────────────────────────────
# BƯỚC 1b: LỌC ANCHOR — chỉ giữ frame có đủ từ MIN_ANCHOR_COUNT anchor trở lên
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nBƯỚC 1b: Lọc frame có valid_count < {MIN_ANCHOR_COUNT} anchor")

# Dùng cột valid_count nếu có, nếu không thì tự đếm từ a1_m..a4_m
if "valid_count" in uwb_labeled.columns:
    uwb_labeled["_anchor_count"] = pd.to_numeric(uwb_labeled["valid_count"], errors="coerce").fillna(0).astype(int)
else:
    uwb_labeled["_anchor_count"] = uwb_labeled[DIST_COLS].notna().sum(axis=1)

n_before = len(uwb_labeled)
anchor_bad_mask  = uwb_labeled["_anchor_count"] < MIN_ANCHOR_COUNT
n_anchor_dropped = anchor_bad_mask.sum()

uwb_labeled["too_few_anchors"] = anchor_bad_mask

print(f"  Phân bố số anchor:")
for cnt, grp in uwb_labeled.groupby("_anchor_count"):
    print(f"    valid_count = {cnt} : {len(grp):,} frame  {'← BỊ LOẠI' if cnt < MIN_ANCHOR_COUNT else '← giữ lại'}")
print(f"  Tổng frame bị loại do < {MIN_ANCHOR_COUNT} anchor: {n_anchor_dropped:,} / {n_before:,}")

# ─────────────────────────────────────────────────────────────────────────────
# BƯỚC 2: HAMPEL FILTER TRÊN TỪNG ANCHOR THEO point_id
# ─────────────────────────────────────────────────────────────────────────────
print("\nBƯỚC 2: Áp dụng Hampel Filter trên a1_m … a4_m")

uwb_labeled["_ts"]  = pd.to_datetime(uwb_labeled["frame_timestamp_utc"], errors="coerce", utc=True)
uwb_labeled["_row"] = np.arange(len(uwb_labeled))

for col in DIST_COLS:
    flag_col  = f"{col}_hampel_flag"
    med5_col  = f"{col}_median5"
    uwb_labeled[flag_col] = False
    uwb_labeled[med5_col] = np.nan

    for _, grp in uwb_labeled.groupby("point_id", sort=False):
        idx    = grp.sort_values(["_ts", "seq", "_row"], na_position="last").index
        values = uwb_labeled.loc[idx, col]

        flags = hampel_flags(
            values.reset_index(drop=True),
            window=HAMPEL_WINDOW,
            n_sigma=HAMPEL_SIGMA,
            min_periods=HAMPEL_MIN_PER,
            min_threshold=HAMPEL_MIN_THR,
        ).to_numpy()
        meds = (values.reset_index(drop=True)
                      .rolling(HAMPEL_WINDOW, center=True, min_periods=HAMPEL_MIN_PER)
                      .median()
                      .to_numpy())

        uwb_labeled.loc[idx, flag_col] = flags
        uwb_labeled.loc[idx, med5_col] = meds

# Cột tóm tắt: frame bị Hampel flag trên ít nhất 1 anchor
hampel_flag_cols = [f"{c}_hampel_flag" for c in DIST_COLS]
uwb_labeled["any_hampel_flag"] = uwb_labeled[hampel_flag_cols].any(axis=1)

flagged_hampel = uwb_labeled["any_hampel_flag"].sum()
print(f"  Frame bị Hampel flag (ít nhất 1 anchor) : {flagged_hampel:,}")

# ─────────────────────────────────────────────────────────────────────────────
# BƯỚC 3: ƯỚC LƯỢNG TOẠ ĐỘ ANCHOR-FREE & TÍNH gt_error_m
# ─────────────────────────────────────────────────────────────────────────────
print("\nBƯỚC 3: Ước lượng toạ độ Anchor-Free & tính gt_error_m")

# 3a. Tìm toạ độ 4 anchor bằng bình phương tối thiểu phi tuyến
point_meds = (uwb_labeled
              .groupby(["point_id", "x_true_m", "y_true_m"])[DIST_COLS]
              .median()
              .reset_index())

anchor_coords = []
for col in DIST_COLS:
    sub = point_meds.dropna(subset=[col])
    sub = sub[sub[col] < 15.0]      # loại khoảng cách vô lý khi định vị anchor
    sol = least_squares(
        lambda p: (np.sqrt((sub["x_true_m"] - p[0])**2 +
                           (sub["y_true_m"] - p[1])**2 + p[2]**2)
                   - sub[col].values),
        x0=[0.0, 0.0, 1.0],
        loss="soft_l1",
    )
    anchor_coords.append([sol.x[0], sol.x[1], abs(sol.x[2])])

anchor_coords = np.array(anchor_coords)
print("  Toạ độ 4 Anchor ước lượng:")
for i, c in enumerate(anchor_coords, 1):
    print(f"    A{i}: X={c[0]:.3f} m, Y={c[1]:.3f} m, dZ={c[2]:.3f} m")

# 3b. Tính (x_est, y_est) cho từng frame
def calc_frame_pos(row):
    dists     = [row[c] for c in DIST_COLS]
    valid_idx = [i for i, d in enumerate(dists) if pd.notna(d) and d > 0]
    if len(valid_idx) < 3:
        return pd.Series([np.nan, np.nan], index=["x_est", "y_est"])
    a_sub = anchor_coords[valid_idx]
    d_sub = np.array([dists[i] for i in valid_idx])
    sol = least_squares(
        lambda xy: (np.sqrt((xy[0] - a_sub[:, 0])**2 +
                            (xy[1] - a_sub[:, 1])**2 +
                            a_sub[:, 2]**2)
                    - d_sub),
        x0=[0.0, 0.0],
        loss="linear",
    )
    return pd.Series(sol.x, index=["x_est", "y_est"])

print("  Đang tính toạ độ từng frame (có thể mất vài giây) …")
uwb_labeled[["x_est", "y_est"]] = uwb_labeled.apply(calc_frame_pos, axis=1)

uwb_labeled["gt_error_m"] = np.sqrt(
    (uwb_labeled["x_est"] - uwb_labeled["x_true_m"])**2 +
    (uwb_labeled["y_est"] - uwb_labeled["y_true_m"])**2
)
print(f"  gt_error_m — Min: {uwb_labeled['gt_error_m'].min():.3f} m  "
      f"Max: {uwb_labeled['gt_error_m'].max():.3f} m  "
      f"Trung vị: {uwb_labeled['gt_error_m'].median():.3f} m")

# ─────────────────────────────────────────────────────────────────────────────
# BƯỚC 4: GÁN NHÃN bad_frame
#   Điều kiện loại bỏ (OR):
#     (A) too_few_anchors  : valid_count < MIN_ANCHOR_COUNT
#     (B) any_hampel_flag  : ít nhất 1 anchor bị Hampel flag
#     (C) gt_error_m > GT_ERROR_THRESHOLD
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nBƯỚC 4: Gán nhãn bad_frame")
print(f"  Điều kiện loại bỏ (OR):")
print(f"    (A) valid_count < {MIN_ANCHOR_COUNT} anchor")
print(f"    (B) Hampel flag trên bất kỳ anchor nào")
print(f"    (C) gt_error_m > {GT_ERROR_THRESHOLD} m")

cond_a = uwb_labeled["too_few_anchors"]
cond_b = uwb_labeled["any_hampel_flag"]
cond_c = uwb_labeled["gt_error_m"] > GT_ERROR_THRESHOLD

uwb_labeled["bad_frame"] = cond_a | cond_b | cond_c

n_bad   = uwb_labeled["bad_frame"].sum()
n_good  = (~uwb_labeled["bad_frame"]).sum()
pct_bad = 100 * n_bad / len(uwb_labeled)

print(f"\n  Frame bị loại (bad)  : {n_bad:,}  ({pct_bad:.1f}%)")
print(f"  Frame giữ lại (clean): {n_good:,}  ({100 - pct_bad:.1f}%)")

# Phân tích lý do từng điều kiện (có thể giao nhau)
print(f"\n  Số frame vi phạm từng điều kiện (có thể đếm trùng):")
print(f"    (A) Thiếu anchor (< {MIN_ANCHOR_COUNT})          : {cond_a.sum():,}")
print(f"    (B) Hampel flag                   : {cond_b.sum():,}")
print(f"    (C) gt_error > {GT_ERROR_THRESHOLD}m             : {cond_c.sum():,}")
print(f"    Chỉ A (không B, không C)          : {(cond_a & ~cond_b & ~cond_c).sum():,}")
print(f"    Chỉ B (không A, không C)          : {(~cond_a & cond_b & ~cond_c).sum():,}")
print(f"    Chỉ C (không A, không B)          : {(~cond_a & ~cond_b & cond_c).sum():,}")
print(f"    Kết hợp ≥ 2 điều kiện             : {n_bad - (cond_a & ~cond_b & ~cond_c).sum() - (~cond_a & cond_b & ~cond_c).sum() - (~cond_a & ~cond_b & cond_c).sum():,}")

# ─────────────────────────────────────────────────────────────────────────────
# BƯỚC 5: XUẤT FILE
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nBƯỚC 5: Xuất file")

# -- File 1: Toàn bộ + nhãn (bỏ cột tạm)
drop_tmp = ["_ts", "_row", "_anchor_count"]
out_all  = uwb_labeled.drop(columns=[c for c in drop_tmp if c in uwb_labeled.columns])
out_all.to_csv(OUT_LABELED, index=False)
print(f"  ✔ {OUT_LABELED}  ({len(out_all):,} dòng, có cột bad_frame / gt_error_m)")

# -- File 2: Chỉ frame sạch
uwb_clean = out_all[~out_all["bad_frame"]].reset_index(drop=True)
uwb_clean.to_csv(OUT_CLEAN, index=False)
print(f"  ✔ {OUT_CLEAN}   ({len(uwb_clean):,} dòng sạch)")

# ─────────────────────────────────────────────────────────────────────────────
# BƯỚC 6: THỐNG KÊ CHI TIẾT THEO point_id
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nBƯỚC 6: Thống kê theo điểm đo (top 15 điểm bị loại nhiều nhất)")

stats = (uwb_labeled.groupby("point_id")
         .agg(
             total   =("bad_frame", "count"),
             bad     =("bad_frame", "sum"),
             error_med=("gt_error_m", "median"),
             error_max=("gt_error_m", "max"),
         )
         .assign(pct_bad=lambda d: 100 * d["bad"] / d["total"])
         .sort_values("bad", ascending=False))

print(stats.head(15).to_string())

print("\n✅ Hoàn tất! Kiểm tra hai file output:")
print(f"   • {OUT_LABELED}")
print(f"   • {OUT_CLEAN}")
