"""
ve_bieu_do_sau_loc.py
=====================
Vẽ sơ đồ 4 panel sau khi lọc dữ liệu UWB:
  1A. Mặt phẳng 2D TRƯỚC khi lọc — phân biệt frame bình thường / nhảy vọt
  1B. Sai số từng frame (thang Log) + các ngưỡng cắt
  2A. Mặt phẳng 2D SAU khi loại bỏ frame sai số > 1.0m
  2B. Mặt phẳng 2D SAU khi loại bỏ frame sai số > 0.5m (kết quả lọc chặt)
"""

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

matplotlib.rcParams["font.family"] = "DejaVu Sans"

# ─────────────────────────────────────────────────────────────────────────────
# CẤU HÌNH
# ─────────────────────────────────────────────────────────────────────────────
INPUT_LABELED = "uwb_all_labeled.csv"
OUTPUT_FIG    = "bieu_do_4panel_sau_loc.png"

THRESH_EXTREME = 10.0   # ngưỡng "nhảy vọt" (m)
THRESH_COARSE  = 1.0    # ngưỡng lọc thô (m)
THRESH_FINE    = 0.5    # ngưỡng lọc chặt (m)

# ─────────────────────────────────────────────────────────────────────────────
# ĐỌC DỮ LIỆU
# ─────────────────────────────────────────────────────────────────────────────
print("Đọc dữ liệu …")
df = pd.read_csv(INPUT_LABELED)

# Chỉ làm việc với frame có x_est / y_est tính được
df_valid = df.dropna(subset=["x_est", "y_est", "gt_error_m"]).copy()
df_valid = df_valid.reset_index(drop=True)

# Tạo mask theo ngưỡng
mask_extreme  = df_valid["gt_error_m"] > THRESH_EXTREME          # nhảy vọt lớn
mask_mid      = (df_valid["gt_error_m"] > THRESH_COARSE) & ~mask_extreme  # lệch vừa
mask_fine_bad = (df_valid["gt_error_m"] > THRESH_FINE) & ~mask_extreme    # lệch nhỏ
mask_normal   = df_valid["gt_error_m"] <= THRESH_FINE             # sạch

n_total   = len(df_valid)
n_extreme = mask_extreme.sum()
n_mid     = mask_mid.sum()
n_fine_bad = mask_fine_bad.sum()
n_clean_1m  = (df_valid["gt_error_m"] <= THRESH_COARSE).sum()
n_clean_05m = mask_normal.sum()

# Điểm đo thực (unique)
true_pts = df_valid.groupby("point_id")[["x_true_m", "y_true_m"]].first().reset_index()
n_pts_total  = len(true_pts)

# Điểm đo còn lại sau lọc 1m và 0.5m
pts_1m  = df_valid[df_valid["gt_error_m"] <= THRESH_COARSE]["point_id"].unique()
pts_05m = df_valid[mask_normal]["point_id"].unique()

print(f"  Tổng frame hợp lệ : {n_total:,}")
print(f"  Nhảy vọt > 10m    : {n_extreme:,}")
print(f"  Lệch 1m - 10m     : {n_mid:,}")
print(f"  Lệch 0.5m - 1m    : {(mask_fine_bad & ~mask_mid).sum():,}")
print(f"  Sạch <= 0.5m      : {n_clean_05m:,}")

# ─────────────────────────────────────────────────────────────────────────────
# VẼ
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 13))
fig.suptitle(
    "Phân tích dữ liệu UWB: Trước và Sau khi Lọc Frame Sai Số Lớn",
    fontsize=14, fontweight="bold", y=1.01
)

# ═══════════════════════════════════════════════════════════════════════════
# 1A — Mặt phẳng 2D TRƯỚC khi lọc
# ═══════════════════════════════════════════════════════════════════════════
ax = axes[0, 0]

df_ok  = df_valid[~mask_extreme]
df_ext = df_valid[mask_extreme]

ax.scatter(df_ok["x_est"],  df_ok["y_est"],
           c="#1f77b4", s=10, alpha=0.35, label=f"Frame trong phạm vi ≤{THRESH_EXTREME}m ({len(df_ok):,} frames)")
ax.scatter(df_ext["x_est"], df_ext["y_est"],
           c="crimson", marker="x", s=90, linewidths=2,
           label=f"Frame nhảy vọt >{THRESH_EXTREME}m ({n_extreme} frames)")

for _, r in df_ext.iterrows():
    ax.annotate(
        f"{r['frame_id']} ({r['gt_error_m']:.0f}m)",
        (r["x_est"], r["y_est"]),
        fontsize=7, xytext=(5, 3), textcoords="offset points",
        color="darkred", fontweight="bold"
    )

ax.set_title(
    f"1A. Mặt phẳng tọa độ 2D TRƯỚC khi lọc\n"
    f"(Phát hiện {n_extreme} Frame nhảy vọt từ "
    f"{df_ext['gt_error_m'].min():.2f}m tới {df_ext['gt_error_m'].max():.2f}m)",
    fontsize=10, fontweight="bold"
)
ax.set_xlabel("Tọa độ X ước lượng (m)", fontsize=9)
ax.set_ylabel("Tọa độ Y ước lượng (m)", fontsize=9)
ax.legend(fontsize=8, loc="lower left")
ax.grid(True, linestyle="--", alpha=0.4)

# ═══════════════════════════════════════════════════════════════════════════
# 1B — Sai số từng frame (thang Log)
# ═══════════════════════════════════════════════════════════════════════════
ax = axes[0, 1]

idx_all = np.arange(n_total)
mask_mid_full = (df_valid["gt_error_m"] > THRESH_COARSE) & (df_valid["gt_error_m"] <= THRESH_EXTREME)
mask_band     = (df_valid["gt_error_m"] > THRESH_FINE)   & (df_valid["gt_error_m"] <= THRESH_COARSE)

ax.plot(idx_all, df_valid["gt_error_m"],
        color="gray", alpha=0.5, linewidth=0.7, label="Sai số từng Frame")
ax.scatter(idx_all[mask_extreme], df_valid.loc[mask_extreme, "gt_error_m"],
           color="crimson", s=55, zorder=5,
           label=f"{n_extreme} Frame nhảy vọt >{THRESH_EXTREME}m (tối đa {df_valid['gt_error_m'].max():.1f}m)")
ax.scatter(idx_all[mask_mid_full], df_valid.loc[mask_mid_full, "gt_error_m"],
           color="darkorange", s=30, zorder=4,
           label=f"{mask_mid_full.sum()} Frame lệch {THRESH_COARSE}m–{THRESH_EXTREME}m")
ax.scatter(idx_all[mask_band], df_valid.loc[mask_band, "gt_error_m"],
           color="gold", s=18, zorder=3,
           label=f"{mask_band.sum()} Frame lệch vùng biên ({THRESH_FINE}m–{THRESH_COARSE}m)")

ax.axhline(THRESH_EXTREME, color="crimson",    linestyle="--", linewidth=1.5,
           label=f"Ngưỡng vọt {THRESH_EXTREME}m")
ax.axhline(THRESH_COARSE,  color="darkorange", linestyle="-.", linewidth=1.4,
           label=f"Ngưỡng lọc {THRESH_COARSE}m (Giữ {n_clean_1m:,} điểm đo)")
ax.axhline(THRESH_FINE,    color="forestgreen", linestyle=":",  linewidth=1.8,
           label=f"Ngưỡng lọc chặt {THRESH_FINE}m ({n_clean_05m:,} frames)")

ax.set_yscale("log")
ax.set_title(
    f"1B. Sai số vị trí của {n_total:,} Frame trên trục Logarit\n"
    f"& Các phân tầng ngưỡng cắt bỏ Frame sai số lớn",
    fontsize=10, fontweight="bold"
)
ax.set_xlabel(f"Chỉ số Frame (0 → {n_total - 1})", fontsize=9)
ax.set_ylabel("Sai số khoảng cách vị trí (m – Thang Log)", fontsize=9)
ax.legend(fontsize=7.5, loc="upper right")
ax.grid(True, linestyle="--", alpha=0.4)

# ═══════════════════════════════════════════════════════════════════════════
# 2A — 2D SAU khi loại bỏ sai số > 1.0m
# ═══════════════════════════════════════════════════════════════════════════
ax = axes[1, 0]

df_1m      = df_valid[df_valid["gt_error_m"] <= THRESH_COARSE]
true_1m    = true_pts[true_pts["point_id"].isin(pts_1m)]
n_pts_1m   = len(true_1m)

ax.scatter(true_1m["x_true_m"], true_1m["y_true_m"],
           c="black", s=55, marker="s", alpha=0.85, label=f"Tọa độ thực ({n_pts_1m} điểm đo)")
ax.scatter(df_1m["x_est"], df_1m["y_est"],
           c="#2ca0a0", s=12, alpha=0.4, label=f"Tọa độ sau lọc ≤{THRESH_COARSE}m ({len(df_1m):,} frames)")

ax.set_xlim(-2.8, 3.2)
ax.set_ylim(-2.8, 3.2)
ax.set_title(
    f"2A. Mặt phẳng 2D SAU KHI loại bỏ Frame sai số >{THRESH_COARSE}m\n"
    f"(Đã xóa {n_total - n_clean_1m} Frame lỗi, giữ lại {n_clean_1m:,} Frame & bảo toàn đủ {n_pts_1m}/{n_pts_total} điểm đo)",
    fontsize=10, fontweight="bold"
)
ax.set_xlabel("Tọa độ X (m)", fontsize=9)
ax.set_ylabel("Tọa độ Y (m)", fontsize=9)
ax.legend(fontsize=8, loc="upper left")
ax.grid(True, linestyle="--", alpha=0.4)

# ═══════════════════════════════════════════════════════════════════════════
# 2B — 2D SAU khi loại bỏ sai số > 0.5m (lọc chặt nhất)
# ═══════════════════════════════════════════════════════════════════════════
ax = axes[1, 1]

df_05m     = df_valid[mask_normal]
true_05m   = true_pts[true_pts["point_id"].isin(pts_05m)]
n_pts_05m  = len(true_05m)

ax.scatter(true_05m["x_true_m"], true_05m["y_true_m"],
           c="black", s=55, marker="s", alpha=0.85, label=f"Tọa độ thực ({n_pts_05m} điểm đo)")
ax.scatter(df_05m["x_est"], df_05m["y_est"],
           c="#2563d4", s=12, alpha=0.4, label=f"Tọa độ sau lọc chặt ≤{THRESH_FINE}m ({len(df_05m):,} frames)")

ax.set_xlim(-2.8, 3.2)
ax.set_ylim(-2.8, 3.2)
ax.set_title(
    f"2B. Mặt phẳng 2D SAU KHI loại bỏ Frame sai số >{THRESH_FINE}m (50cm)\n"
    f"(Đã xóa {n_total - n_clean_05m} Frame, giữ lại {n_clean_05m:,} Frame hội tụ sát lưới tọa độ)",
    fontsize=10, fontweight="bold"
)
ax.set_xlabel("Tọa độ X (m)", fontsize=9)
ax.set_ylabel("Tọa độ Y (m)", fontsize=9)
ax.legend(fontsize=8, loc="upper left")
ax.grid(True, linestyle="--", alpha=0.4)

# ─────────────────────────────────────────────────────────────────────────────
# LƯU FILE
# ─────────────────────────────────────────────────────────────────────────────
plt.tight_layout()
plt.savefig(OUTPUT_FIG, dpi=160, bbox_inches="tight")
plt.close()
print(f"\n✅ Đã lưu: {OUTPUT_FIG}")
