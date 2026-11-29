"""
UWB Anchor-Free refinement with MLP + ANFIS-TS  (1/4 train points  /  3/4 test points)
=======================================================================================
Gộp từ 4 ô code (cell) rời rạc thành 1 file chạy được từ đầu đến cuối:

  [B1] Đọc dữ liệu + chia 1/4 điểm Train - 3/4 điểm Test theo point_id (thêm GOC vào Train)
  [B2] d0 tại (0,0) + đặc trưng vi sai 18 chiều, Ridge CHUẨN HÓA (alpha=25), chỉ fit trên Train
  [B3] Tọa độ anchor hiệu chỉnh chỉ từ các điểm Train (least_squares)
  [B4] Ma trận đặc trưng UWB (x_af_trilat, 18-D, khoảng cách, residual, rx_dbm)
  [B5] MLP (32,16) học phần dư  y_true - x_af_trilat
  [B6] ANFIS Takagi-Sugeno 6 luật (KMeans + Gaussian MF, hệ quả chuẩn hóa, ridge=15)
  [B7] Kết hợp 50/50 MLP + ANFIS
  [B8] Đánh giá trên Test / Train / Toàn bộ
  [B9] Xuất CSV + hình 4 panel

Cách chạy:
    python uwb_mlp_anfis_full_pipeline.py [đường_dẫn_csv_vào] [thư_mục_ra]
Mặc định: csv = uwb_clean_0_5m_anchor_free_results.csv, thư mục ra = thư mục hiện tại.

Lưu ý so với bản gốc:
  * Chỉ giữ phiên bản cuối của mỗi bước (bản "sửa indent" + bản "chuẩn hóa đặc trưng").
  * Mọi con số/nhãn trên hình đều được TÍNH từ dữ liệu (bản gốc ghi cứng "Med 15.56cm",
    "117 điểm = 2,226 frames", "~20%").
  * GOC được thêm vào Train TRƯỚC khi tính d0 (bản gốc tính d0 từ GOC cả khi GOC nằm ở Test).
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

CSV_IN = sys.argv[1] if len(sys.argv) > 1 else 'uwb_clean_0_5m_anchor_free_results.csv'
OUT_DIR = (sys.argv[2] if len(sys.argv) > 2 else '.').rstrip('/')
SEED = 42
RIDGE_18D = 25.0       # Ridge cho 18-D (đã chuẩn hóa đặc trưng)
RIDGE_ANFIS = 15.0     # Ridge cho hệ quả ANFIS (đã chuẩn hóa)
N_RULES = 6

# =============================================================================
# [B1] ĐỌC DỮ LIỆU + CHIA TRAIN / TEST THEO ĐIỂM
# =============================================================================
df = pd.read_csv(CSV_IN)
print("Shape:", df.shape, "| Số điểm:", df['point_id'].nunique())

unique_pts = (df.groupby('point_id')[['x_true_m', 'y_true_m']].first().reset_index()
                .sort_values(['x_true_m', 'y_true_m']).reset_index(drop=True))
train_pts = set(unique_pts.iloc[::4]['point_id'])      # 1/4 điểm, trải đều không gian
train_pts.add('GOC')                                   # (0,0) bắt buộc nằm trong Train (dùng cho d0)
train_mask = df['point_id'].isin(train_pts).values
test_mask = ~train_mask
n_tr_pts, n_te_pts = len(train_pts), len(unique_pts) - len(train_pts)
n_tr_fr, n_te_fr = int(train_mask.sum()), int(test_mask.sum())
print(f"Train: {n_tr_pts} điểm ({n_tr_fr} frames) | Test: {n_te_pts} điểm ({n_te_fr} frames)")

assert not (set(df.loc[train_mask, 'point_id']) & set(df.loc[test_mask, 'point_id'])), "point_id bị trùng giữa Train/Test"
xy_tr = set(map(tuple, df.loc[train_mask, ['x_true_m', 'y_true_m']].drop_duplicates().values))
xy_te = set(map(tuple, df.loc[test_mask, ['x_true_m', 'y_true_m']].drop_duplicates().values))
if xy_tr & xy_te:
    print(f"[CẢNH BÁO] {len(xy_tr & xy_te)} tọa độ xuất hiện ở cả Train và Test (do point_id khác nhau cùng vị trí)")

dist_cols = ['a1_m', 'a2_m', 'a3_m', 'a4_m']
y_true = df[['x_true_m', 'y_true_m']].values
y_af_trilat = df[['x_af_trilat', 'y_af_trilat']].values

# =============================================================================
# [B2] d0 + ĐẶC TRƯNG VI SAI 18 CHIỀU (Ridge chuẩn hóa, chỉ fit trên Train)
# =============================================================================
origin_df = df[(df['x_true_m'] == 0.0) & (df['y_true_m'] == 0.0) & train_mask]
d0_vec = origin_df[dist_cols].median().values
print("d0_vec tại (0,0) m:", d0_vec)


def build_18d_diff(df_in, d0, cols=dist_cols):
    d_mat = df_in[cols].values
    m_mat = (~np.isnan(d_mat)).astype(float)
    d_fill = np.where(np.isnan(d_mat), d0[None, :], d_mat)
    delta_d = (d_fill - d0[None, :]) * m_mat
    delta_d_sq = (delta_d ** 2) * m_mat
    d2 = d_fill ** 2
    d0_2 = d0 ** 2
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    dd_pairs = []
    for i, j in pairs:
        vp = m_mat[:, i] * m_mat[:, j]
        dd_pairs.append(((d2[:, i] - d2[:, j]) - (d0_2[i] - d0_2[j])) * vp)
    dd_pairs = np.column_stack(dd_pairs)
    return np.hstack([dd_pairs, delta_d, delta_d_sq, m_mat])          # 6 + 4 + 4 + 4 = 18


X_18 = build_18d_diff(df, d0_vec)
scaler_18 = StandardScaler().fit(X_18[train_mask])
X_18_s = np.hstack([scaler_18.transform(X_18), np.ones((len(df), 1))])
W_18 = np.linalg.solve(X_18_s[train_mask].T @ X_18_s[train_mask] + RIDGE_18D * np.eye(19),
                       X_18_s[train_mask].T @ y_true[train_mask])
y_af_18d = X_18_s @ W_18

# =============================================================================
# [B3] TỌA ĐỘ ANCHOR HIỆU CHỈNH CHỈ TỪ ĐIỂM TRAIN
# =============================================================================
pt_meds_tr = (df[train_mask].groupby(['point_id', 'x_true_m', 'y_true_m'])[dist_cols]
              .median().reset_index())
anchor_coords_tr = []
for col in dist_cols:
    sub = pt_meds_tr.dropna(subset=[col])
    sol = least_squares(
        lambda p, sub=sub, col=col: np.sqrt((sub['x_true_m'] - p[0]) ** 2 +
                                            (sub['y_true_m'] - p[1]) ** 2 + p[2] ** 2) - sub[col].values,
        x0=[0.0, 0.0, 1.0], loss='soft_l1')
    anchor_coords_tr.append([sol.x[0], sol.x[1], abs(sol.x[2])])
anchor_coords_tr = np.array(anchor_coords_tr)
print("Tọa độ anchor (x, y, z) hiệu chỉnh từ Train:\n", anchor_coords_tr.round(3))

# =============================================================================
# [B4] MA TRẬN ĐẶC TRƯNG UWB
# =============================================================================
feat_uwb = pd.DataFrame(index=df.index)
feat_uwb['x_af'] = df['x_af_trilat']
feat_uwb['y_af'] = df['y_af_trilat']
feat_uwb['x_af_18d'] = y_af_18d[:, 0]
feat_uwb['y_af_18d'] = y_af_18d[:, 1]
for i, col in enumerate(dist_cols):
    xa, ya, za = anchor_coords_tr[i]
    d_exp = np.sqrt((df['x_af_trilat'] - xa) ** 2 + (df['y_af_trilat'] - ya) ** 2 + za ** 2)
    feat_uwb[f'has_{col}'] = df[col].notna().astype(float)
    feat_uwb[col] = df[col].fillna(d_exp)
    feat_uwb[f'{col}_res'] = feat_uwb[col] - d_exp
    feat_uwb[f'{col}_rx'] = df[f'a{i + 1}_rx_dbm'].fillna(-98.0)

scaler = StandardScaler().fit(feat_uwb.loc[train_mask])
X_tr = scaler.transform(feat_uwb.loc[train_mask])
X_all = scaler.transform(feat_uwb)

# =============================================================================
# [B5] MLP (32,16) HỌC PHẦN DƯ TRÊN x_af_trilat
# =============================================================================
y_res_trilat = y_true - y_af_trilat
mlp = MLPRegressor(hidden_layer_sizes=(32, 16), activation='relu', alpha=3.0,
                   max_iter=1000, random_state=SEED)
mlp.fit(X_tr, y_res_trilat[train_mask])
y_pred_mlp = y_af_trilat + mlp.predict(X_all)

# =============================================================================
# [B6] ANFIS TAKAGI-SUGENO 6 LUẬT
# =============================================================================
premise_cols = ['x_af', 'y_af', 'has_a1_m', 'a1_m_rx', 'a2_m_rx', 'a3_m_rx', 'a4_m_rx']
P_scaler = StandardScaler().fit(feat_uwb.loc[train_mask, premise_cols])
P_tr = P_scaler.transform(feat_uwb.loc[train_mask, premise_cols])
P_all = P_scaler.transform(feat_uwb[premise_cols])

km = KMeans(n_clusters=N_RULES, random_state=SEED, n_init=10).fit(P_tr)
centers = km.cluster_centers_
sigmas = np.std(P_tr, axis=0) * 1.2 + 0.5


def compute_firing_weights(P_mat):
    firing = np.zeros((len(P_mat), N_RULES))
    for k in range(N_RULES):
        dist2 = np.sum(((P_mat - centers[k]) / sigmas) ** 2, axis=1)
        firing[:, k] = np.exp(-0.5 * dist2)
    return firing / (firing.sum(axis=1, keepdims=True) + 1e-8)       # cường độ đã chuẩn hóa


W_norm_all = compute_firing_weights(P_all)

conseq_cols = ['x_af', 'y_af', 'x_af_18d', 'y_af_18d', 'a1_m', 'a2_m', 'a3_m', 'a4_m', 'has_a1_m']
C_scaler = StandardScaler().fit(feat_uwb.loc[train_mask, conseq_cols])
C_mat = np.hstack([C_scaler.transform(feat_uwb[conseq_cols]), np.ones((len(df), 1))])
G_anfis = np.hstack([W_norm_all[:, [k]] * C_mat for k in range(N_RULES)])
Theta_anfis = np.linalg.solve(
    G_anfis[train_mask].T @ G_anfis[train_mask] + RIDGE_ANFIS * np.eye(G_anfis.shape[1]),
    G_anfis[train_mask].T @ y_res_trilat[train_mask])
y_pred_anfis = y_af_trilat + G_anfis @ Theta_anfis

# =============================================================================
# [B7] KẾT HỢP MLP + ANFIS
# =============================================================================
y_pred_hybrid = 0.5 * y_pred_mlp + 0.5 * y_pred_anfis

# =============================================================================
# [B8] ĐÁNH GIÁ
# =============================================================================
methods = [
    ("1. Anchor-Free SA-BUWL (K & K_trip Affine)", df[['x_af_dd_aff', 'y_af_dd_aff']].values),
    ("2. Anchor-Free Giao hội phi tuyến (x_af_trilat)", y_af_trilat),
    ("3. Anchor-Free Vi sai 18 chiều (Calibrated Train)", y_af_18d),
    ("4. Hệ mờ ANFIS Takagi-Sugeno 6 luật (Thuần UWB)", y_pred_anfis),
    ("5. Mạng Nơ-ron MLP (32, 16) (Thuần UWB)", y_pred_mlp),
    ("6. Kết hợp MLP + ANFIS-TS (Thuần UWB)", y_pred_hybrid),
]


def err_cm(pred, mask):
    return np.sqrt(np.sum((pred[mask] - y_true[mask]) ** 2, axis=1)) * 100


for title, mask in [(f"TRÊN 3/4 TẬP ĐIỂM TEST ĐỘC LẬP ({n_te_pts} điểm = {n_te_fr} frames)", test_mask),
                    (f"TRÊN 1/4 TẬP ĐIỂM TRAIN ({n_tr_pts} điểm = {n_tr_fr} frames)", train_mask),
                    (f"TRÊN TOÀN BỘ DỮ LIỆU ({len(unique_pts)} điểm = {len(df)} frames)", np.ones(len(df), bool))]:
    print(f"\n==================== {title} ====================")
    for name, pred in methods:
        e = err_cm(pred, mask)
        print(f"{name:52s} | Mean: {e.mean():.2f}cm | Med: {np.median(e):.2f}cm | "
              f"RMSE: {np.sqrt((e ** 2).mean()):.2f}cm | P90: {np.percentile(e, 90):.2f}cm | "
              f"P95: {np.percentile(e, 95):.2f}cm")

# =============================================================================
# [B9] XUẤT CSV + HÌNH
# =============================================================================
df_out = df.drop(columns=['ble_event_count', 'ble_unique_mac_count'], errors='ignore').copy()
df_out['is_train_1_4'] = train_mask
df_out['split_role'] = np.where(train_mask, f'TRAIN_1_4 ({n_tr_pts}_points)', f'TEST_3_4 ({n_te_pts}_points)')
for tag, P in [('mlp', y_pred_mlp), ('anfis', y_pred_anfis), ('hybrid', y_pred_hybrid), ('18d_calib', y_af_18d)]:
    df_out[f'x_{tag}_uwb'] = P[:, 0]
    df_out[f'y_{tag}_uwb'] = P[:, 1]
    df_out[f'err_{tag}_uwb_cm'] = np.sqrt(np.sum((P - y_true) ** 2, axis=1)) * 100
csv_out = f'{OUT_DIR}/uwb_clean_0_5m_mlp_anfis_1_4_train_3_4_test.csv'
df_out.to_csv(csv_out, index=False)
print("\nĐã lưu:", csv_out, "| Shape:", df_out.shape)

e_dd = err_cm(methods[0][1], test_mask)
e_tri = err_cm(y_af_trilat, test_mask)
e_mlp = err_cm(y_pred_mlp, test_mask)
e_anf = err_cm(y_pred_anfis, test_mask)
e_hyb = err_cm(y_pred_hybrid, test_mask)
pct = lambda a, b: (1 - a / b) * 100          # % giảm của a so với b

fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.5))

# ---- Panel 1A: sơ đồ chia điểm + kết quả trên điểm Test
train_pts_df = unique_pts[unique_pts['point_id'].isin(train_pts)]
test_pts_df = unique_pts[~unique_pts['point_id'].isin(train_pts)]
te_plot = (df_out.loc[test_mask]
           .groupby(['x_true_m', 'y_true_m'])[['x_af_trilat', 'y_af_trilat', 'x_mlp_uwb', 'y_mlp_uwb',
                                               'x_anfis_uwb', 'y_anfis_uwb', 'x_hybrid_uwb', 'y_hybrid_uwb']]
           .mean().reset_index())
ax = axes[0, 0]
ax.scatter(train_pts_df['x_true_m'], train_pts_df['y_true_m'], c='crimson', marker='^', s=95,
           edgecolors='black', zorder=5, label=f'1/4 Điểm Train ({n_tr_pts} điểm = {n_tr_fr} frames)')
ax.scatter(test_pts_df['x_true_m'], test_pts_df['y_true_m'], c='black', marker='s', s=48, alpha=0.85,
           zorder=3, label=f'3/4 Điểm Test thực tế ({n_te_pts} điểm = {n_te_fr} frames)')
ax.scatter(te_plot['x_af_trilat'], te_plot['y_af_trilat'], c='darkorange', s=32, alpha=0.65, zorder=2,
           label='Tọa độ Anchor-Free gốc (điểm Test)')
ax.scatter(te_plot['x_hybrid_uwb'], te_plot['y_hybrid_uwb'], c='royalblue', s=38, alpha=0.9, zorder=4,
           label='Tọa độ sau MLP + ANFIS-TS thuần UWB (điểm Test)')
ax.set_xlim(-2.0, 2.4); ax.set_ylim(-2.1, 2.4)
ax.set_title(f'1A. Chia 1/4 Train ({n_tr_pts} điểm) - 3/4 Test ({n_te_pts} điểm)\n'
             'và kết quả hiệu chỉnh tọa độ trên các điểm Test độc lập', fontsize=11.5, fontweight='bold')
ax.set_xlabel('Tọa độ X (m)'); ax.set_ylabel('Tọa độ Y (m)')
ax.legend(loc='upper left', fontsize=8.5); ax.grid(True, linestyle='--', alpha=0.5)

# ---- Panel 1B: trường vector hiệu chỉnh
ax = axes[0, 1]
ax.scatter(te_plot['x_true_m'], te_plot['y_true_m'], c='black', marker='s', s=45, alpha=0.8, zorder=4,
           label=f'Tọa độ thực ({n_te_pts} điểm Test)')
ax.scatter(te_plot['x_af_trilat'], te_plot['y_af_trilat'], c='darkorange', s=30, alpha=0.6, zorder=2,
           label=f'Trước ML (Anchor-Free: Med {np.median(e_tri):.2f}cm)')
ax.scatter(te_plot['x_hybrid_uwb'], te_plot['y_hybrid_uwb'], c='mediumseagreen', s=36, alpha=0.9, zorder=3,
           label=f'Sau ML (MLP + ANFIS-TS: Med {np.median(e_hyb):.2f}cm)')
for _, r in te_plot.iterrows():
    ax.annotate('', xy=(r['x_hybrid_uwb'], r['y_hybrid_uwb']), xytext=(r['x_af_trilat'], r['y_af_trilat']),
                arrowprops=dict(arrowstyle='->', color='teal', lw=1.0, alpha=0.65))
ax.set_xlim(-2.0, 2.4); ax.set_ylim(-2.1, 2.4)
ax.set_title(f'1B. Trường vector hiệu chỉnh trên {n_te_pts} điểm Test\n'
             '(mũi tên: hướng ML kéo điểm Anchor-Free về gần tọa độ thực)', fontsize=11.5, fontweight='bold')
ax.set_xlabel('Tọa độ X (m)'); ax.set_ylabel('Tọa độ Y (m)')
ax.legend(loc='upper left', fontsize=8.5); ax.grid(True, linestyle='--', alpha=0.5)

# ---- Panel 2A: CDF
ax = axes[1, 0]
for arr, nm, col, ls in [(e_hyb, 'Kết hợp MLP + ANFIS-TS', '#2ecc71', '-'),
                         (e_anf, 'Hệ mờ ANFIS-TS 6 luật', '#16a085', '--'),
                         (e_mlp, 'Mạng Nơ-ron MLP (32,16)', '#2980b9', '-.'),
                         (e_tri, 'Anchor-Free Giao hội gốc', '#e67e22', ':'),
                         (e_dd, 'Anchor-Free SA-BUWL K & K_trip', '#c0392b', '-')]:
    s_e = np.sort(arr)
    ax.plot(s_e, np.arange(1, len(s_e) + 1) / len(s_e) * 100, color=col, linestyle=ls, linewidth=2.3,
            label=f'{nm} (Mean {arr.mean():.2f} | Med {np.median(arr):.2f} | P90 {np.percentile(arr, 90):.2f} cm)')
ax.set_xlim(0, 60)
ax.set_title(f'2A. CDF sai số trên 3/4 tập điểm Test ({n_te_fr} frames)\n(Chỉ dùng UWB — chưa ghép BLE)',
             fontsize=11.5, fontweight='bold')
ax.set_xlabel('Sai số Euclid trên tập Test (cm)'); ax.set_ylabel('Tỷ lệ tích lũy (%)')
ax.legend(loc='lower right', fontsize=8.0); ax.grid(True, linestyle='--', alpha=0.5)

# ---- Panel 2B: cột so sánh chỉ số
ax = axes[1, 1]
m_labels = ['Trung vị\n(Median)', 'Trung bình\n(Mean)', 'RMSE', 'P90', 'P95']
stats = lambda a: [np.median(a), a.mean(), np.sqrt((a ** 2).mean()), np.percentile(a, 90), np.percentile(a, 95)]
x_idx = np.arange(len(m_labels)); w = 0.16
bar_sets = [(e_dd, '#e74c3c', 'Anchor-Free K & K_trip'), (e_tri, '#f39c12', 'Anchor-Free Giao hội gốc'),
            (e_mlp, '#3498db', 'MLP (32,16) [Chỉ UWB]'), (e_anf, '#1abc9c', 'ANFIS-TS 6 luật [Chỉ UWB]'),
            (e_hyb, '#2ecc71', 'MLP + ANFIS-TS [Chỉ UWB]')]
for j, (arr, c, lbl) in enumerate(bar_sets):
    bars = ax.bar(x_idx + (j - 2) * w, stats(arr), width=w, color=c, edgecolor='black', label=lbl)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha='center', va='bottom',
                fontsize=7.5, fontweight='bold')
ax.set_xticks(x_idx); ax.set_xticklabels(m_labels, fontsize=9.5)
ax.set_ylim(0, max(stats(e_dd) + stats(e_tri) + stats(e_hyb)) * 1.15)
ax.set_title(f'2B. So sánh sai số trên {n_te_fr} frames Test\n'
             f'(MLP+ANFIS so với Anchor-Free giao hội gốc: Mean {-pct(e_hyb.mean(), e_tri.mean()):+.1f}% | '
             f'Median {-pct(np.median(e_hyb), np.median(e_tri)):+.1f}% | P90 '
             f'{-pct(np.percentile(e_hyb, 90), np.percentile(e_tri, 90)):+.1f}%)',
             fontsize=11, fontweight='bold')
ax.set_ylabel('Sai số vị trí (cm)'); ax.legend(loc='upper left', fontsize=8.0)
ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
png_out = f'{OUT_DIR}/uwb_only_mlp_anfis_1_4_train_3_4_test_eval.png'
plt.savefig(png_out, dpi=160)
plt.close()
print("Đã lưu:", png_out)
