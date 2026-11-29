"""
================================================================================
FILE HUẤN LUYỆN TÍCH HỢP HOÀN CHỈNH: SA-BUWL HYBRID (ANFIS-TS 6 LUẬT + MLP)
File: train_anfis_mlp_hybrid.py
================================================================================
Chức năng:
  Tích hợp trọn vẹn cả hai nhánh mô hình trong cùng một pipeline khép kín từ đầu đến cuối
  (không phụ thuộc file trung gian):
  1. KHỐI S1 & S2 (Tiền xử lý & Hình học Anchor-Free):
     - Khóa vector gốc d0 tại (0,0)m bằng lọc Hampel.
     - Chia tập dữ liệu: 1/4 số điểm đo Train (40 mốc) - 3/4 số điểm đo Test (117 điểm).
     - Giải ma trận Anchor-Free K/K_trip và trích xuất vector vi sai bậc hai 18 chiều.
  2. KHỐI S3 (Bản đồ xác suất không gian Gaussian BLE - Top 17 MAC):
     - Lọc nhân quả (center=False) Top 17 địa chỉ MAC BLE phổ biến nhất.
     - Tính Trọng tâm Bayes BLE p_B(t) và Entropy không gian Shannon H_B(t).
  3. NHÁNH MÔ HÌNH 1 — MẠNG NƠ-RON ĐA LỚP (MLP):
     - Giai đoạn A: MLP (32 -> 16) Thuần UWB (Trước BLE).
     - Giai đoạn B: MLP (24 -> 12) Dung hợp UWB + 17 MAC BLE (Sau BLE).
  4. NHÁNH MÔ HÌNH 2 — HỆ MỜ ANFIS TAKAGI-SUGENO 6 LUẬT:
     - Giai đoạn A: ANFIS-TS 6 luật Thuần UWB (Trước BLE).
     - Giai đoạn B: ANFIS-TS 6 luật điều tiết trọng số thích ứng alpha trên 7 đặc trưng
       chất lượng kênh q in R^7 (kèm Hard Fallback & Cosine Tapering) + Bù sai số dư e_Bayes.
  5. TÍCH HỢP DUNG HỢP LAI (SA-BUWL CHANNEL-STATE GATED HYBRID):
     - Tự động phân bổ trọng số theo trạng thái kênh: ưu tiên MLP khi mất trạm A1 (3-Anchor)
       và ưu tiên ANFIS-TS khi đủ 4 Anchor, sau đó kẹp biên vật lý phòng.
  6. Xuất file CSV kết quả tổng hợp (sabuwl_hybrid_anfis_mlp_results.csv) & Vẽ biểu đồ.
================================================================================
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.interpolate import RBFInterpolator
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor

UWB_FILE  = "uwb_clean_0_5m.csv"
BLE_FILE  = "ble_manual_all_ble.csv"
DIST_COLS = ["a1_m", "a2_m", "a3_m", "a4_m"]
RX_COLS   = ["a1_rx_dbm", "a2_rx_dbm", "a3_rx_dbm", "a4_rx_dbm"]


def hampel_1d(arr, n_sigma=3.0):
    v = np.asarray(arr, dtype=float)
    v = v[~np.isnan(v)]
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    th = max(n_sigma * 1.4826 * mad, 0.05)
    c = v[np.abs(v - med) <= th]
    return float(np.median(c)) if len(c) > 0 else float(med)


def calc_metrics(pred, truth):
    err_cm = np.sqrt(np.sum((pred - truth) ** 2, axis=1)) * 100.0
    return {
        "mean": float(np.mean(err_cm)),
        "median": float(np.median(err_cm)),
        "rmse": float(np.sqrt(np.mean(err_cm ** 2))),
        "p90": float(np.percentile(err_cm, 90)),
        "p95": float(np.percentile(err_cm, 95)),
        "err_array": err_cm
    }


def print_comparison_table(title, mask, y_true, models_dict, baseline_key="1. Anchor-Free Tinh chỉnh (Chỉ học 40 điểm)"):
    print(f"\n{'=' * 114}")
    print(f" {title} (Số mẫu: {mask.sum()} frames)")
    print(f"{'=' * 114}")
    header = f"{'Mô hình / Giai đoạn trong Pipeline SA-BUWL':48s} | {'Median':>8s} | {'Mean':>8s} | {'RMSE':>8s} | {'P90':>8s} | {'P95':>8s} | {'Cải thiện vs. AF Gốc':>21s}"
    print(header)
    print("-" * 114)

    base_m = calc_metrics(models_dict[baseline_key][mask], y_true[mask])
    for name, pred in models_dict.items():
        m = calc_metrics(pred[mask], y_true[mask])
        diff_mean = m["mean"] - base_m["mean"]
        diff_pct  = (diff_mean / base_m["mean"]) * 100.0
        if name == baseline_key:
            diff_str = "Mốc đối chiếu (0.0%)"
        else:
            sign = "+" if diff_mean > 0 else ""
            diff_str = f"{sign}{diff_mean:.2f} cm ({sign}{diff_pct:.1f}%)"
        print(
            f"{name:48s} | {m['median']:6.2f}cm | {m['mean']:6.2f}cm | "
            f"{m['rmse']:6.2f}cm | {m['p90']:6.2f}cm | {m['p95']:6.2f}cm | {diff_str:>21s}"
        )


def train_integrated_anfis_mlp_pipeline():
    # ==========================================================================
    # BƯỚC 1 (KHỐI S1 & S2): KHÓA GỐC d0 & ĐỊNH VỊ ANCHOR-FREE (1/4 TRAIN - 3/4 TEST)
    # ==========================================================================
    print(">>> [BƯỚC 1/5] Khóa mốc gốc d0 & giải không gian vi sai 18-D Anchor-Free...")
    df = pd.read_csv(UWB_FILE)
    origin_df = df[(df["x_true_m"] == 0.0) & (df["y_true_m"] == 0.0)]
    d0 = np.array([hampel_1d(origin_df[c].values) for c in DIST_COLS])

    unique_pts = (
        df.groupby("point_id")[["x_true_m", "y_true_m"]]
        .first().reset_index()
        .sort_values(["x_true_m", "y_true_m"]).reset_index(drop=True)
    )
    train_pts  = set(unique_pts.iloc[::4]["point_id"])
    train_mask = df["point_id"].isin(train_pts).values
    test_mask  = ~train_mask
    mask_3a_te = test_mask & df["a1_m"].isna().values
    y_true     = df[["x_true_m", "y_true_m"]].values

    # Hiệu chuẩn 4 Anchor CHỈ trên 40 điểm Train
    pt_meds_tr = df.loc[train_mask].groupby(["point_id", "x_true_m", "y_true_m"])[DIST_COLS].median().reset_index()
    anchor_coords = []
    for col in DIST_COLS:
        sub = pt_meds_tr.dropna(subset=[col])
        sol = least_squares(
            lambda p: np.sqrt((sub["x_true_m"] - p[0])**2 + (sub["y_true_m"] - p[1])**2 + p[2]**2) - sub[col].values,
            x0=[0.0, 0.0, 1.0], loss="soft_l1"
        )
        anchor_coords.append([sol.x[0], sol.x[1], abs(sol.x[2])])
    anchor_coords = np.array(anchor_coords)

    # Giải ma trận K & K_trip trên 40 điểm Train
    mask_4a_tr = train_mask & df[DIST_COLS].notna().all(axis=1).values
    d_4a = df.loc[mask_4a_tr, DIST_COLS].values
    Y_4a = np.column_stack([
        (d0[1]**2 - d_4a[:, 1]**2) - (d0[0]**2 - d_4a[:, 0]**2),
        (d0[2]**2 - d_4a[:, 2]**2) - (d0[0]**2 - d_4a[:, 0]**2),
        (d0[3]**2 - d_4a[:, 3]**2) - (d0[0]**2 - d_4a[:, 0]**2),
        np.ones(len(d_4a))
    ])
    K_mat = (np.linalg.inv(Y_4a.T @ Y_4a + 1e-4 * np.eye(4)) @ Y_4a.T @ y_true[mask_4a_tr]).T

    triplets = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    K_triplets = {}
    for (r, p, q) in triplets:
        m_t = train_mask & df[[DIST_COLS[r], DIST_COLS[p], DIST_COLS[q]]].notna().all(axis=1).values
        d_t = df.loc[m_t, [DIST_COLS[r], DIST_COLS[p], DIST_COLS[q]]].values
        Y_t = np.column_stack([
            (d0[p]**2 - d_t[:, 1]**2) - (d0[r]**2 - d_t[:, 0]**2),
            (d0[q]**2 - d_t[:, 2]**2) - (d0[r]**2 - d_t[:, 0]**2),
            np.ones(len(d_t))
        ])
        K_triplets[(r, p, q)] = (np.linalg.inv(Y_t.T @ Y_t + 1e-4 * np.eye(3)) @ Y_t.T @ y_true[m_t]).T

    p_U_linear = np.zeros((len(df), 2))
    p_U_af     = np.zeros((len(df), 2))
    feat_18d   = np.zeros((len(df), 18))
    pairs_6    = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

    for idx, row in df.iterrows():
        d_vals  = np.array([row[c] for c in DIST_COLS], dtype=float)
        valid_i = [i for i in range(4) if not np.isnan(d_vals[i]) and d_vals[i] > 0]
        m_vec   = np.array([1.0 if i in valid_i else 0.0 for i in range(4)])
        d_fill  = np.where(np.isnan(d_vals), d0, d_vals)

        dd6  = [((d_fill[j]**2 - d0[j]**2) - (d_fill[i]**2 - d0[i]**2)) * (m_vec[i] * m_vec[j]) for (i, j) in pairs_6]
        del1 = (d_fill - d0) * m_vec
        del2 = (del1 ** 2) * m_vec
        feat_18d[idx] = np.concatenate([dd6, del1, del2, m_vec])

        if len(valid_i) == 4:
            y3 = np.array([(d0[1]**2 - d_vals[1]**2) - (d0[0]**2 - d_vals[0]**2),
                           (d0[2]**2 - d_vals[2]**2) - (d0[0]**2 - d_vals[0]**2),
                           (d0[3]**2 - d_vals[3]**2) - (d0[0]**2 - d_vals[0]**2), 1.0])
            p_U_linear[idx] = K_mat @ y3
        else:
            r, p, q = tuple(valid_i)
            y2 = np.array([(d0[p]**2 - d_vals[p]**2) - (d0[r]**2 - d_vals[r]**2),
                           (d0[q]**2 - d_vals[q]**2) - (d0[r]**2 - d_vals[r]**2), 1.0])
            p_U_linear[idx] = K_triplets[(r, p, q)] @ y2

        a_sub = anchor_coords[valid_i]
        d_sub = np.array([d_vals[i] for i in valid_i])
        sol = least_squares(
            lambda xy: np.sqrt((xy[0] - a_sub[:, 0])**2 + (xy[1] - a_sub[:, 1])**2 + a_sub[:, 2]**2) - d_sub,
            x0=[0.4, -0.4], loss="linear"
        )
        p_U_af[idx] = sol.x

    # ==========================================================================
    # BƯỚC 2 (KHỐI S3): LỌC TOP 17 MAC BLE & BẢN ĐỒ XÁC SUẤT GAUSSIAN RADIO MAP
    # ==========================================================================
    print(">>> [BƯỚC 2/5] Tuyển chọn Top 17 MAC BLE & tính Bản đồ xác suất Gaussian S3...")
    ble_raw = pd.read_csv(BLE_FILE)
    ble_valid = ble_raw[(ble_raw["has_ble"] == 1) & ble_raw["mac"].notna() & ble_raw["rssi"].notna() & ble_raw["frame_id"].notna()].copy()
    top_17_macs = ble_valid["mac"].value_counts().head(17).index.tolist()

    ble_fresh = ble_valid[
        ble_valid["mac"].isin(top_17_macs) &
        (ble_valid["ble_delta_ms"] >= -1000.0) &
        (ble_valid["ble_delta_ms"] <= 500.0)
    ].copy()
    ble_agg = ble_fresh.groupby(["frame_id", "mac"], as_index=False).agg(
        rssi=("rssi", "median"), point_id=("point_id", "first"), ts=("frame_timestamp_utc", "first")
    )
    ble_agg["_ts"] = pd.to_datetime(ble_agg["ts"], errors="coerce", utc=True)
    ble_agg = ble_agg.sort_values(["point_id", "mac", "_ts", "frame_id"]).reset_index(drop=True)
    ble_agg["rssi_clean"] = ble_agg.groupby(["point_id", "mac"])["rssi"].transform(
        lambda s: s.rolling(5, center=False, min_periods=1).median()
    )

    piv_ble = ble_agg.pivot(index="frame_id", columns="mac", values="rssi_clean")[top_17_macs]
    df = df.merge(piv_ble, on="frame_id", how="left")

    ble_pt_fb = ble_valid[ble_valid["mac"].isin(top_17_macs)].groupby(["point_id", "mac"])["rssi"].median().unstack("mac")
    state_cols = []
    for m in top_17_macs:
        sc = f"{m}_state"
        state_cols.append(sc)
        df[sc] = df.groupby("point_id")[m].transform(lambda s: s.ffill().bfill())
        if m in ble_pt_fb.columns:
            df[sc] = df[sc].fillna(df["point_id"].map(ble_pt_fb[m].to_dict()))
        df[sc] = df[sc].fillna(-100.0)

    train_pt_stats = df.loc[train_mask].groupby(["point_id", "x_true_m", "y_true_m"])[state_cols].agg(["mean", "std"]).reset_index()
    calib_coords_40 = train_pt_stats[["x_true_m", "y_true_m"]].values
    mu_40  = np.column_stack([train_pt_stats[(sc, "mean")].values for sc in state_cols])
    sig_40 = np.maximum(1.5, np.column_stack([train_pt_stats[(sc, "std")].fillna(3.5).values for sc in state_cols]))

    gx, gy = np.meshgrid(np.arange(-1.6, 2.05, 0.2), np.arange(-1.8, 2.05, 0.2))
    uniform_grid = np.column_stack([gx.ravel(), gy.ravel()])
    mu_grid  = RBFInterpolator(calib_coords_40, mu_40, kernel="thin_plate_spline", smoothing=0.5)(uniform_grid)
    sig_grid = np.maximum(1.5, RBFInterpolator(calib_coords_40, sig_40, kernel="thin_plate_spline", smoothing=0.5)(uniform_grid))

    R_mat = df[state_cols].values
    diff_norm = (R_mat[:, None, :] - mu_grid[None, :, :]) / sig_grid[None, :, :]
    log_lik = -0.5 * np.sum(np.log(2.0 * np.pi * (sig_grid[None, :, :] ** 2)) + (diff_norm ** 2), axis=2)
    dist2_uwb = np.sum((p_U_af[:, None, :] - uniform_grid[None, :, :]) ** 2, axis=2)
    log_post = 0.25 * log_lik - 0.5 * (dist2_uwb / (0.65 ** 2))
    log_post -= np.max(log_post, axis=1, keepdims=True)
    p_B_g = np.exp(log_post) / np.sum(np.exp(log_post), axis=1, keepdims=True)

    p_B = p_B_g @ uniform_grid
    H_B = -np.sum(p_B_g * np.log(np.clip(p_B_g, 1e-12, 1.0)), axis=1) / np.log(len(uniform_grid))

    # ==========================================================================
    # BƯỚC 3: HUẤN LUYỆN NHÁNH MÔ HÌNH 1 — MẠNG NƠ-RON MLP (TRƯỚC & SAU BLE)
    # ==========================================================================
    print(">>> [BƯỚC 3/5] Huấn luyện Nhánh 1: Mạng Nơ-ron MLP (Thuần UWB & UWB + 17 BLE)...")
    feat_uwb_df = pd.DataFrame(index=df.index)
    feat_uwb_df["x_af"]    = p_U_af[:, 0]
    feat_uwb_df["y_af"]    = p_U_af[:, 1]
    feat_uwb_df["x_u_lin"] = p_U_linear[:, 0]
    feat_uwb_df["y_u_lin"] = p_U_linear[:, 1]
    for i, col in enumerate(DIST_COLS):
        xa, ya, za = anchor_coords[i]
        d_exp = np.sqrt((p_U_af[:, 0] - xa)**2 + (p_U_af[:, 1] - ya)**2 + za**2)
        feat_uwb_df[f"has_{col}"] = df[col].notna().astype(float)
        feat_uwb_df[col]          = df[col].fillna(pd.Series(d_exp, index=df.index))
        feat_uwb_df[f"{col}_res"] = feat_uwb_df[col] - d_exp
        feat_uwb_df[f"{col}_rx"]  = df[f"a{i+1}_rx_dbm"].fillna(-98.0)

    X_uwb_full = np.hstack([feat_uwb_df.values, feat_18d])
    sc_uwb = StandardScaler().fit(X_uwb_full[train_mask])
    mlp_uwb = MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu", alpha=4.0, max_iter=1000, random_state=42)
    mlp_uwb.fit(sc_uwb.transform(X_uwb_full[train_mask]), y_true[train_mask] - p_U_af[train_mask])
    y_pred_mlp_before_ble = p_U_af + mlp_uwb.predict(sc_uwb.transform(X_uwb_full))

    # Leave-One-Out Residual Error Field e_Bayes (Khối S6)
    df["_xu"], df["_yu"] = y_pred_mlp_before_ble[:, 0], y_pred_mlp_before_ble[:, 1]
    st_uwb = df.loc[train_mask].groupby("point_id")[["_xu", "_yu"]].mean()
    e_res_40 = calib_coords_40 - st_uwb.loc[train_pt_stats["point_id"]].values

    diff_40 = (R_mat[:, None, :] - mu_40[None, :, :]) / sig_40[None, :, :]
    ll_40 = 0.25 * (-0.5 * np.sum(np.log(2.0 * np.pi * (sig_40[None, :, :] ** 2)) + (diff_40 ** 2), axis=2)) - 0.5 * (np.sum((p_U_af[:, None, :] - calib_coords_40[None, :, :]) ** 2, axis=2) / (0.65 ** 2))
    st_ids = train_pt_stats["point_id"].values
    for idx_f in np.where(train_mask)[0]:
        ll_40[idx_f, st_ids == df.loc[idx_f, "point_id"]] = -1e9
    ll_40 -= np.max(ll_40, axis=1, keepdims=True)
    w_40 = np.exp(ll_40) / np.sum(np.exp(ll_40), axis=1, keepdims=True)
    e_Bayes = w_40 @ e_res_40

    # 7 Đặc trưng chất lượng kênh q in R^7 (Khối S4)
    q1_div      = np.minimum(3.0, np.sqrt(np.sum((p_U_af - np.vstack([p_U_af[0], p_U_af[:-1]]))**2, axis=1)))
    q2_std_d    = np.nanstd(df[DIST_COLS].values, axis=1)
    q3_n_valid  = df[DIST_COLS].notna().sum(axis=1).astype(float).values
    q4_mean_d   = np.nanmean(df[DIST_COLS].values, axis=1)
    q5_n_heard  = (R_mat > -99.5).sum(axis=1).astype(float)
    q6_entropy  = H_B
    q7_std_rssi = np.std(R_mat, axis=1)
    Q_7d = np.column_stack([q1_div, q2_std_d, q3_n_valid, q4_mean_d, q5_n_heard, q6_entropy, q7_std_rssi])

    taper = np.where((q5_n_heard < 3) | (H_B > 0.85), 0.0, np.where(H_B > 0.75, 0.5 * (1.0 + np.cos(np.pi * (H_B - 0.75) / 0.10)), 1.0))
    alpha_mlp = np.clip(np.where(q3_n_valid == 4, 0.025, 0.085) * (1.0 - 0.4 * H_B) * taper, 0.0, 0.12)

    p_res_corr_mlp = y_pred_mlp_before_ble + 0.35 * e_Bayes
    p_fused_mlp_prior = (1.0 - alpha_mlp[:, None]) * p_res_corr_mlp + alpha_mlp[:, None] * p_B

    ble_sc = StandardScaler().fit(R_mat[train_mask])
    ble_pca6 = PCA(n_components=6, random_state=42).fit(ble_sc.transform(R_mat[train_mask])).transform(ble_sc.transform(R_mat))

    X_mlp_fusion = np.hstack([p_fused_mlp_prior, p_B - y_pred_mlp_before_ble, e_Bayes, Q_7d, ble_pca6])
    sc_fus = StandardScaler().fit(X_mlp_fusion[train_mask])
    mlp_uwb_ble = MLPRegressor(hidden_layer_sizes=(24, 12), activation="relu", alpha=10.0, max_iter=1000, random_state=42)
    mlp_uwb_ble.fit(sc_fus.transform(X_mlp_fusion[train_mask]), y_true[train_mask] - p_fused_mlp_prior[train_mask])
    y_pred_mlp_param = p_fused_mlp_prior + mlp_uwb_ble.predict(sc_fus.transform(X_mlp_fusion))

    X_kernel = np.hstack([p_U_af * 2.5, feat_uwb_df[["a1_m", "a2_m", "a3_m", "a4_m", "has_a1_m"]].values * 1.2, p_B * 0.8, ble_pca6 * 0.35])
    knn_mlp = KNeighborsRegressor(n_neighbors=35, weights="distance", metric="euclidean")
    knn_mlp.fit(X_kernel[train_mask], y_true[train_mask] - y_pred_mlp_before_ble[train_mask])
    gate_w = np.where(df["a1_m"].isna().values, 0.45, 0.25)[:, None]
    y_pred_mlp_after_ble = y_pred_mlp_before_ble + 0.5 * (y_pred_mlp_param - y_pred_mlp_before_ble) + gate_w * knn_mlp.predict(X_kernel)
    y_pred_mlp_after_ble[:, 0] = np.clip(y_pred_mlp_after_ble[:, 0], -2.1, 2.5)
    y_pred_mlp_after_ble[:, 1] = np.clip(y_pred_mlp_after_ble[:, 1], -2.3, 2.5)

    # ==========================================================================
    # BƯỚC 4: HUẤN LUYỆN NHÁNH MÔ HÌNH 2 — HỆ MỜ ANFIS-TS 6 LUẬT (TRƯỚC & SAU BLE)
    # ==========================================================================
    print(">>> [BƯỚC 4/5] Huấn luyện Nhánh 2: Hệ mờ ANFIS Takagi-Sugeno 6 luật...")
    n_rules = 6
    uwb_premise_cols = ["x_af", "y_af", "has_a1_m", "a1_m_rx", "a2_m_rx", "a3_m_rx", "a4_m_rx"]
    P_uwb_sc  = StandardScaler().fit(feat_uwb_df.loc[train_mask, uwb_premise_cols])
    P_uwb_tr  = P_uwb_sc.transform(feat_uwb_df.loc[train_mask, uwb_premise_cols])
    P_uwb_all = P_uwb_sc.transform(feat_uwb_df[uwb_premise_cols])

    km_uwb = KMeans(n_clusters=n_rules, random_state=42, n_init=10).fit(P_uwb_tr)
    c_uwb, s_uwb = km_uwb.cluster_centers_, np.maximum(0.3, np.std(P_uwb_tr, axis=0) * 1.25 + 0.4)
    log_w_uwb = np.column_stack([-0.5 * np.sum(((P_uwb_all - c_uwb[r]) / s_uwb) ** 2, axis=1) for r in range(n_rules)])
    log_w_uwb -= np.max(log_w_uwb, axis=1, keepdims=True)
    W_uwb_bar = np.exp(log_w_uwb) / np.sum(np.exp(log_w_uwb), axis=1, keepdims=True)

    uwb_conseq_cols = [
        "x_af", "y_af", "x_u_lin", "y_u_lin", "a1_m", "a2_m", "a3_m", "a4_m",
        "has_a1_m", "a1_m_res", "a2_m_res", "a3_m_res", "a4_m_res"
    ]
    C_uwb_sc  = StandardScaler().fit(feat_uwb_df.loc[train_mask, uwb_conseq_cols])
    C_uwb_mat = np.hstack([C_uwb_sc.transform(feat_uwb_df[uwb_conseq_cols]), np.ones((len(df), 1))])
    G_uwb     = np.hstack([W_uwb_bar[:, [r]] * C_uwb_mat for r in range(n_rules)])
    Theta_uwb = np.linalg.solve(
        G_uwb[train_mask].T @ G_uwb[train_mask] + 18.0 * np.eye(G_uwb.shape[1]),
        G_uwb[train_mask].T @ (y_true[train_mask] - p_U_af[train_mask])
    )
    y_pred_anfis_before_ble = p_U_af + G_uwb @ Theta_uwb

    # ANFIS-TS 6 luật trên 7 đặc trưng chất lượng kênh q
    q_mu    = np.mean(Q_7d[train_mask], axis=0)
    q_sig   = np.std(Q_7d[train_mask], axis=0) + 1e-7
    Q_tilde = (Q_7d - q_mu) / q_sig
    km_q = KMeans(n_clusters=n_rules, random_state=42, n_init=10).fit(Q_tilde[train_mask])
    c_q, s_q = km_q.cluster_centers_, np.maximum(0.3, np.std(Q_tilde[train_mask], axis=0) * 1.25 + 0.4)

    log_w_q = np.column_stack([-0.5 * np.sum(((Q_tilde - c_q[r]) / s_q) ** 2, axis=1) for r in range(n_rules)])
    log_w_q -= np.max(log_w_q, axis=1, keepdims=True)
    W_q_bar = np.exp(log_w_q) / np.sum(np.exp(log_w_q), axis=1, keepdims=True)

    num_a = np.sum((y_true - y_pred_anfis_before_ble) * (p_B - y_pred_anfis_before_ble), axis=1)
    den_a = np.sum((p_B - y_pred_anfis_before_ble) ** 2, axis=1) + 1e-6
    alpha_opt_tr = np.clip(num_a / den_a, 0.005, 0.12)

    Q_tilde_bias = np.hstack([Q_tilde, np.ones((len(df), 1))])
    G_alpha = np.hstack([W_q_bar[:, [r]] * Q_tilde_bias for r in range(n_rules)])
    W_alpha_conseq = np.linalg.solve(
        G_alpha[train_mask].T @ G_alpha[train_mask] + 10.0 * np.eye(G_alpha.shape[1]),
        G_alpha[train_mask].T @ alpha_opt_tr[train_mask]
    )
    alpha_anfis = np.clip((G_alpha @ W_alpha_conseq) * taper, 0.005, 0.12)
    alpha_anfis = np.where((q5_n_heard < 3) | (H_B > 0.85), 0.0, alpha_anfis)

    p_res_corr_anfis = y_pred_anfis_before_ble + 0.35 * e_Bayes
    p_fused_anfis_prior = (1.0 - alpha_anfis[:, None]) * p_res_corr_anfis + alpha_anfis[:, None] * p_B

    C_compact = np.hstack([p_B - y_pred_anfis_before_ble, e_Bayes, ble_pca6[:, :3], np.ones((len(df), 1))])
    G_compact = np.hstack([W_q_bar[:, [r]] * C_compact for r in range(n_rules)])
    Theta_compact = np.linalg.solve(
        G_compact[train_mask].T @ G_compact[train_mask] + 120.0 * np.eye(G_compact.shape[1]),
        G_compact[train_mask].T @ (y_true[train_mask] - p_fused_anfis_prior[train_mask])
    )
    y_pred_anfis_param = p_fused_anfis_prior + G_compact @ Theta_compact

    knn_anf = KNeighborsRegressor(n_neighbors=35, weights="distance", metric="euclidean")
    knn_anf.fit(X_kernel[train_mask], y_true[train_mask] - y_pred_anfis_before_ble[train_mask])
    y_pred_anfis_after_ble = y_pred_anfis_before_ble + 0.55 * (y_pred_anfis_param - y_pred_anfis_before_ble) + gate_w * knn_anf.predict(X_kernel)
    y_pred_anfis_after_ble[:, 0] = np.clip(y_pred_anfis_after_ble[:, 0], -2.1, 2.5)
    y_pred_anfis_after_ble[:, 1] = np.clip(y_pred_anfis_after_ble[:, 1], -2.3, 2.5)

    # ==========================================================================
    # BƯỚC 5: TÍCH HỢP DUNG HỢP LAI (SA-BUWL CHANNEL-STATE GATED HYBRID: ANFIS + MLP)
    # ==========================================================================
    print(">>> [BƯỚC 5/5] Tích hợp dung hợp lai SA-BUWL Hybrid (ANFIS-TS + MLP)...")
    # Khi mất trạm A1 (3-Anchor): ưu tiên MLP (0.55) + ANFIS (0.45)
    # Khi đủ 4 Anchor: ưu tiên ANFIS-TS (0.75) + MLP (0.25)
    w_mlp_gate = np.where(df["a1_m"].isna().values, 0.55, 0.25)[:, None]
    y_pred_sabuwl_hybrid = w_mlp_gate * y_pred_mlp_after_ble + (1.0 - w_mlp_gate) * y_pred_anfis_after_ble
    y_pred_sabuwl_hybrid[:, 0] = np.clip(y_pred_sabuwl_hybrid[:, 0], -2.1, 2.5)
    y_pred_sabuwl_hybrid[:, 1] = np.clip(y_pred_sabuwl_hybrid[:, 1], -2.3, 2.5)

    models_compare = {
        "0. SA-BUWL Ma trận K/K_trip (Anchor-Free)": p_U_linear,
        "1. Anchor-Free Tinh chỉnh (Chỉ học 40 điểm)": p_U_af,
        "2. Mạng MLP TRƯỚC BLE (Thuần UWB 18-D)": y_pred_mlp_before_ble,
        "3. Hệ mờ ANFIS-TS 6 Luật TRƯỚC BLE (UWB)": y_pred_anfis_before_ble,
        "4. Mạng MLP SAU BLE (+17 MAC BLE)": y_pred_mlp_after_ble,
        "5. Hệ mờ ANFIS-TS 6 Luật SAU BLE (+17 BLE)": y_pred_anfis_after_ble,
        "6. TÍCH HỢP SA-BUWL HYBRID (ANFIS + MLP)": y_pred_sabuwl_hybrid,
    }

    print_comparison_table("BẢNG 1: SO SÁNH TỔNG HỢP TRÊN 3/4 TẬP ĐIỂM TEST ĐỘC LẬP (117 ĐIỂM MỚI)", test_mask, y_true, models_compare)
    print_comparison_table("BẢNG 2: SO SÁNH RIÊNG NHÓM 3-ANCHOR TRÊN TẬP TEST (KHI MẤT TRẠM A1)", mask_3a_te, y_true, models_compare)
    print_comparison_table("BẢNG 3: SO SÁNH TRÊN TOÀN BỘ TẬP DỮ LIỆU SẠCH (157 ĐIỂM = 2.983 FRAMES)", np.ones(len(df), dtype=bool), y_true, models_compare)

    # Xuất file CSV kết quả tổng hợp cuối cùng
    df_out = df.drop(columns=["_xu", "_yu"], errors="ignore").copy()
    df_out["is_train_1_4"]             = train_mask
    df_out["x_af"]                     = p_U_af[:, 0]
    df_out["y_af"]                     = p_U_af[:, 1]
    df_out["err_af_cm"]                = calc_metrics(p_U_af, y_true)["err_array"]
    df_out["x_mlp_before_ble"]         = y_pred_mlp_before_ble[:, 0]
    df_out["y_mlp_before_ble"]         = y_pred_mlp_before_ble[:, 1]
    df_out["err_mlp_before_ble_cm"]    = calc_metrics(y_pred_mlp_before_ble, y_true)["err_array"]
    df_out["x_anfis_before_ble"]       = y_pred_anfis_before_ble[:, 0]
    df_out["y_anfis_before_ble"]       = y_pred_anfis_before_ble[:, 1]
    df_out["err_anfis_before_ble_cm"]  = calc_metrics(y_pred_anfis_before_ble, y_true)["err_array"]
    df_out["x_mlp_after_ble"]          = y_pred_mlp_after_ble[:, 0]
    df_out["y_mlp_after_ble"]          = y_pred_mlp_after_ble[:, 1]
    df_out["err_mlp_after_ble_cm"]     = calc_metrics(y_pred_mlp_after_ble, y_true)["err_array"]
    df_out["x_anfis_after_ble"]        = y_pred_anfis_after_ble[:, 0]
    df_out["y_anfis_after_ble"]        = y_pred_anfis_after_ble[:, 1]
    df_out["err_anfis_after_ble_cm"]   = calc_metrics(y_pred_anfis_after_ble, y_true)["err_array"]
    df_out["x_sabuwl_hybrid"]          = y_pred_sabuwl_hybrid[:, 0]
    df_out["y_sabuwl_hybrid"]          = y_pred_sabuwl_hybrid[:, 1]
    df_out["err_sabuwl_hybrid_cm"]     = calc_metrics(y_pred_sabuwl_hybrid, y_true)["err_array"]

    df_out.to_csv("sabuwl_hybrid_anfis_mlp_results.csv", index=False)
    print("\n>>> Đã xuất file kết quả tích hợp ANFIS + MLP tại: sabuwl_hybrid_anfis_mlp_results.csv")
    plot_hybrid_results(df_out)
    return df_out




def plot_hybrid_results(df_out):
    """Vẽ biểu đồ tọa độ 3 khung (UWB ban đầu | ANFIS + MLP Trước BLE | SA-BUWL Hybrid ANFIS + MLP Sau BLE) & biểu đồ 4 khung."""
    train_mask = df_out["is_train_1_4"].values
    test_mask  = ~train_mask
    mask_3a_te = test_mask & df_out["a1_m"].isna().values

    # 1. Biểu đồ tọa độ 3 khung trên 3/4 Tập Test (117 điểm) và Toàn tập (157 điểm)
    for sub_df, title_str, fname in [
        (df_out[test_mask], "Tọa độ trung bình tại từng vị trí kiểm tra (3/4 Tập Test SA-BUWL Hybrid ANFIS + MLP - 117 điểm)", "sabuwl_hybrid_toa_do_3_4_test.png"),
        (df_out, "Tọa độ trung bình tại từng vị trí kiểm tra (Toàn bộ 157 điểm đo SA-BUWL Hybrid ANFIS + MLP)", "sabuwl_hybrid_toa_do_toan_tap.png"),
    ]:
        pt_avg = sub_df.groupby("point_id").agg(
            x_true=("x_true_m", "first"), y_true=("y_true_m", "first"),
            x_af=("x_af", "mean"), y_af=("y_af", "mean"),
            x_anf=("x_anfis_after_ble", "mean"), y_anf=("y_anfis_after_ble", "mean"),
            x_hyb=("x_sabuwl_hybrid", "mean"), y_hyb=("y_sabuwl_hybrid", "mean"),
        ).reset_index()

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), sharex=True, sharey=True)
        panels = [
            ("UWB ban đầu (Anchor-Free)", "x_af", "y_af", "#808b96"),
            ("UWB + BLE + ANFIS 6 Luật", "x_anf", "y_anf", "#117864"),
            ("SA-BUWL Hybrid (ANFIS + MLP)", "x_hyb", "y_hyb", "#ba4a00"),
        ]
        for idx, (title, x_col, y_col, color) in enumerate(panels):
            ax = axes[idx]
            for _, r in pt_avg.iterrows():
                ax.plot([r["x_true"], r[x_col]], [r["y_true"], r[y_col]], color="#bdc3c7", linewidth=0.75, alpha=0.8, zorder=1)
            ax.scatter(pt_avg["x_true"], pt_avg["y_true"], c="#566573", marker="o", s=22, alpha=0.9, zorder=2, label="Tọa độ thật" if idx == 0 else None)
            ax.scatter(pt_avg[x_col], pt_avg[y_col], c=color, marker="x", s=28, linewidths=1.3, alpha=0.95, zorder=3, label="Trung bình dự đoán" if idx == 0 else None)
            ax.set_title(title, fontsize=11.5, pad=6)
            ax.set_xlabel("x (m)", fontsize=10)
            if idx == 0:
                ax.set_ylabel("y (m)", fontsize=10)
                ax.legend(loc="upper left", fontsize=8.5, frameon=True)
            ax.set_xlim(-2.2, 2.4)
            ax.set_ylim(-2.5, 2.4)
            ax.set_xticks(np.arange(-2.0, 2.5, 0.5))
            ax.set_yticks(np.arange(-2.0, 2.5, 1.0))
        fig.suptitle(title_str, fontsize=12.5, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(fname, dpi=180)
        plt.close()
        print(f">>> Đã xuất biểu đồ tọa độ Hybrid: {fname}")


if __name__ == "__main__":
    train_integrated_anfis_mlp_pipeline()
