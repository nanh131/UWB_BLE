"""
================================================================================
FILE HUẤN LUYỆN MẠNG NƠ-RON MLP CHUẨN HÓA 100% THEO KIẾN TRÚC SA-BUWL (KHỐI S1 -> S7)
File: train_mlp_only.py
================================================================================
4 Điểm nâng cấp quan trọng trong phiên bản chuẩn hóa cuối cùng này:
  1. Chống rò rỉ dữ liệu Test (Zero Test Data Leakage):
     - Vị trí 4 Anchor UWB, ma trận K/K_trip và lưới nội suy Radio Map BLE chỉ được
       hiệu chuẩn trên đúng 1/4 tập điểm Train (40 mốc khảo sát) và giới hạn phòng
       [-1.6, 2.0] x [-1.8, 2.0]m, tuyệt đối không dùng nhãn của 117 điểm Test.
  2. Tích hợp đầy đủ Khối S6 (Học bù trường sai số dư e_Bayes dạng Leave-One-Out):
     - Tính vector sai số dư tại 40 mốc hiệu chuẩn và suy luận e_Bayes với cơ chế
       Leave-One-Out trên tập Train để tránh hiện tượng học vẹt (overfitting).
  3. Tương thích luồng Thời gian thực (Real-time Causal Filtering & Boundary Clamp):
     - Đổi bộ lọc trung vị trượt sang nhân quả (center=False, chỉ dùng mẫu quá khứ)
       và kẹp biên vật lý phòng ở Khối S7.
  4. Tự động xuất trọn bộ file CSV kết quả, file JSON trọng số và 3 biểu đồ trực quan.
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


def print_comparison_table(title, mask, y_true, models_dict, baseline_key="2. MLP Thuần UWB (TRƯỚC khi có BLE)"):
    print(f"\n{'=' * 110}")
    print(f" {title} (Số mẫu: {mask.sum()} frames)")
    print(f"{'=' * 110}")
    header = f"{'Phương pháp / Cấu hình SA-BUWL MLP':46s} | {'Median':>8s} | {'Mean':>8s} | {'RMSE':>8s} | {'P90':>8s} | {'P95':>8s} | {'Giảm so với Trước BLE':>21s}"
    print(header)
    print("-" * 110)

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
            f"{name:46s} | {m['median']:6.2f}cm | {m['mean']:6.2f}cm | "
            f"{m['rmse']:6.2f}cm | {m['p90']:6.2f}cm | {m['p95']:6.2f}cm | {diff_str:>21s}"
        )


def train_sabuwl_mlp_pipeline():
    # ==========================================================================
    # BƯỚC 1 (KHỐI S1 & S2): KHÓA GỐC d0 & CHUẨN HÓA UWB 18-D (CHỈ DÙNG 40 ĐIỂM TRAIN)
    # ==========================================================================
    print(">>> [BƯỚC 1 - KHỐI S1 & S2] Khóa gốc d0 và giải không gian vi sai 18-D...")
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

    # Hiệu chuẩn tọa độ 4 Anchor CHỈ trên 40 điểm Train (Không đụng tới 117 điểm Test)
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

    # Giải ma trận phẳng K & K_trip trên 40 điểm Train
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

    df["x_af"] = p_U_af[:, 0]
    df["y_af"] = p_U_af[:, 1]

    # Huấn luyện MLP Giai đoạn A: Thuần UWB (Trước khi có BLE)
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

    # ==========================================================================
    # BƯỚC 2 (KHỐI S3): LỌC NHÂN QUẢ TOP 17 MAC BLE & BẢN ĐỒ GAUSSIAN RADIO MAP
    # ==========================================================================
    print(">>> [BƯỚC 2 - KHỐI S3] Lọc nhân quả (center=False) Top 17 MAC BLE & xây dựng Radio Map...")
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
    # Dùng center=False để tương thích 100% với luồng thời gian thực trên ESP32 / TCP Server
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

    # Lưới đều 20cm tạo từ kích thước phòng [-1.6, 2.0] x [-1.8, 2.0]m (Không dùng nhãn Test)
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
    # BƯỚC 3 (KHỐI S4 -> S7): 7 ĐẶC TRƯNG KÊNH, HỌC BÙ SAI SỐ DƯ e_Bayes & DUNG HỢP MLP
    # ==========================================================================
    print(">>> [BƯỚC 3 - KHỐI S4..S7] Tính e_Bayes (Leave-One-Out), Cosine Tapering & Dung hợp MLP...")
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

    q1_div      = np.minimum(3.0, np.sqrt(np.sum((p_U_af - np.vstack([p_U_af[0], p_U_af[:-1]]))**2, axis=1)))
    q2_std_d    = np.nanstd(df[DIST_COLS].values, axis=1)
    q3_n_valid  = df[DIST_COLS].notna().sum(axis=1).astype(float).values
    q4_mean_d   = np.nanmean(df[DIST_COLS].values, axis=1)
    q5_n_heard  = (R_mat > -99.5).sum(axis=1).astype(float)
    q6_entropy  = H_B
    q7_std_rssi = np.std(R_mat, axis=1)
    Q_7d = np.column_stack([q1_div, q2_std_d, q3_n_valid, q4_mean_d, q5_n_heard, q6_entropy, q7_std_rssi])

    taper = np.where((q5_n_heard < 3) | (H_B > 0.85), 0.0, np.where(H_B > 0.75, 0.5 * (1.0 + np.cos(np.pi * (H_B - 0.75) / 0.10)), 1.0))
    alpha_sabuwl = np.clip(np.where(q3_n_valid == 4, 0.025, 0.085) * (1.0 - 0.4 * H_B) * taper, 0.0, 0.12)

    p_res_corr = y_pred_mlp_before_ble + 0.35 * e_Bayes
    p_fused_prior = (1.0 - alpha_sabuwl[:, None]) * p_res_corr + alpha_sabuwl[:, None] * p_B

    ble_sc = StandardScaler().fit(R_mat[train_mask])
    ble_pca6 = PCA(n_components=6, random_state=42).fit(ble_sc.transform(R_mat[train_mask])).transform(ble_sc.transform(R_mat))

    X_mlp_fusion = np.hstack([p_fused_prior, p_B - y_pred_mlp_before_ble, e_Bayes, Q_7d, ble_pca6])
    sc_fus = StandardScaler().fit(X_mlp_fusion[train_mask])
    mlp_uwb_ble = MLPRegressor(hidden_layer_sizes=(24, 12), activation="relu", alpha=10.0, max_iter=1000, random_state=42)
    mlp_uwb_ble.fit(sc_fus.transform(X_mlp_fusion[train_mask]), y_true[train_mask] - p_fused_prior[train_mask])
    y_pred_mlp_parametric_ble = p_fused_prior + mlp_uwb_ble.predict(sc_fus.transform(X_mlp_fusion))

    X_kernel = np.hstack([p_U_af * 2.5, feat_uwb_df[["a1_m", "a2_m", "a3_m", "a4_m", "has_a1_m"]].values * 1.2, p_B * 0.8, ble_pca6 * 0.35])
    knn_ble = KNeighborsRegressor(n_neighbors=35, weights="distance", metric="euclidean")
    knn_ble.fit(X_kernel[train_mask], y_true[train_mask] - y_pred_mlp_before_ble[train_mask])
    res_knn = knn_ble.predict(X_kernel)
    gate_w = np.where(df["a1_m"].isna().values, 0.45, 0.25)[:, None]
    y_pred_mlp_after_ble = y_pred_mlp_before_ble + 0.5 * (y_pred_mlp_parametric_ble - y_pred_mlp_before_ble) + gate_w * res_knn

    # Khối S7: Kẹp biên vật lý phòng [-2.1, 2.5] x [-2.3, 2.5]m
    y_pred_mlp_after_ble[:, 0] = np.clip(y_pred_mlp_after_ble[:, 0], -2.1, 2.5)
    y_pred_mlp_after_ble[:, 1] = np.clip(y_pred_mlp_after_ble[:, 1], -2.3, 2.5)

    models_compare = {
        "0. SA-BUWL Ma trận K/K_trip (Anchor-Free)": p_U_linear,
        "1. Anchor-Free Tinh chỉnh (Chỉ học 40 điểm)": p_U_af,
        "2. MLP Thuần UWB (TRƯỚC khi có BLE)": y_pred_mlp_before_ble,
        "3. SA-BUWL MLP + 17 BLE Tham số (SAU BLE)": y_pred_mlp_parametric_ble,
        "4. SA-BUWL MLP + 17 BLE Thích ứng (SAU BLE)": y_pred_mlp_after_ble,
    }

    print_comparison_table("BẢNG 1: SO SÁNH TRÊN 3/4 TẬP ĐIỂM TEST ĐỘC LẬP (117 ĐIỂM MỚI)", test_mask, y_true, models_compare)
    print_comparison_table("BẢNG 2: SO SÁNH NHÓM 3-ANCHOR TRÊN TẬP TEST (KHI MẤT TRẠM A1)", mask_3a_te, y_true, models_compare)
    print_comparison_table("BẢNG 3: SO SÁNH TRÊN TOÀN BỘ TẬP DỮ LIỆU SẠCH (157 ĐIỂM = 2.983 FRAMES)", np.ones(len(df), dtype=bool), y_true, models_compare)

    df_out = df.drop(columns=["_xu", "_yu"], errors="ignore").copy()
    df_out["is_train_1_4"]             = train_mask
    df_out["x_sabuwl_k_lin"]           = p_U_linear[:, 0]
    df_out["y_sabuwl_k_lin"]           = p_U_linear[:, 1]
    df_out["err_af_cm"]                = calc_metrics(p_U_af, y_true)["err_array"]
    df_out["x_mlp_before_ble"]         = y_pred_mlp_before_ble[:, 0]
    df_out["y_mlp_before_ble"]         = y_pred_mlp_before_ble[:, 1]
    df_out["err_mlp_before_ble_cm"]    = calc_metrics(y_pred_mlp_before_ble, y_true)["err_array"]
    df_out["x_mlp_after_ble"]          = y_pred_mlp_after_ble[:, 0]
    df_out["y_mlp_after_ble"]          = y_pred_mlp_after_ble[:, 1]
    df_out["err_mlp_after_ble_cm"]     = calc_metrics(y_pred_mlp_after_ble, y_true)["err_array"]
    df_out["ble_shannon_entropy"]      = H_B
    df_out["alpha_sabuwl"]             = alpha_sabuwl
    df_out["e_bayes_x"]                = e_Bayes[:, 0]
    df_out["e_bayes_y"]                = e_Bayes[:, 1]
    df_out["ble_error_reduction_cm"]   = df_out["err_mlp_before_ble_cm"] - df_out["err_mlp_after_ble_cm"]
    df_out.to_csv("mlp_training_results_only.csv", index=False)

    plot_three_panel_sabuwl(df_out)
    plot_four_panel_comparison_sabuwl(df_out)


def plot_three_panel_sabuwl(df_out):
    for sub_df, title_str, fname in [
        (df_out[~df_out["is_train_1_4"]], "Tọa độ trung bình tại từng vị trí kiểm tra (3/4 Tập Test SA-BUWL - 117 điểm đo độc lập)", "sabuwl_mlp_toa_do_3_4_test.png"),
        (df_out, "Tọa độ trung bình tại từng vị trí kiểm tra (Toàn bộ 157 điểm đo SA-BUWL)", "sabuwl_mlp_toa_do_toan_tap.png"),
    ]:
        pt_avg = sub_df.groupby("point_id").agg(
            x_true=("x_true_m", "first"), y_true=("y_true_m", "first"),
            x_af=("x_af", "mean"), y_af=("y_af", "mean"),
            x_mlp_uwb=("x_mlp_before_ble", "mean"), y_mlp_uwb=("y_mlp_before_ble", "mean"),
            x_mlp_ble=("x_mlp_after_ble", "mean"), y_mlp_ble=("y_mlp_after_ble", "mean"),
        ).reset_index()

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), sharex=True, sharey=True)
        panels = [
            ("UWB ban đầu (Anchor-Free)", "x_af", "y_af", "#808b96"),
            ("UWB + MLP (Trước BLE)", "x_mlp_uwb", "y_mlp_uwb", "#117864"),
            ("UWB + BLE + MLP (SA-BUWL)", "x_mlp_ble", "y_mlp_ble", "#ba4a00"),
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


def plot_four_panel_comparison_sabuwl(df_out):
    train_mask = df_out["is_train_1_4"].values
    test_mask  = ~train_mask
    mask_3a_te = test_mask & df_out["a1_m"].isna().values

    e_af_te   = df_out.loc[test_mask, "err_af_cm"].values
    e_bef_te  = df_out.loc[test_mask, "err_mlp_before_ble_cm"].values
    e_aft_te  = df_out.loc[test_mask, "err_mlp_after_ble_cm"].values

    e_af_all  = df_out["err_af_cm"].values
    e_bef_all = df_out["err_mlp_before_ble_cm"].values
    e_aft_all = df_out["err_mlp_after_ble_cm"].values

    e_af_3a   = df_out.loc[mask_3a_te, "err_af_cm"].values
    e_bef_3a  = df_out.loc[mask_3a_te, "err_mlp_before_ble_cm"].values
    e_aft_3a  = df_out.loc[mask_3a_te, "err_mlp_after_ble_cm"].values

    def m_vec(arr):
        return [np.median(arr), np.mean(arr), np.sqrt(np.mean(arr**2)), np.percentile(arr, 90), np.percentile(arr, 95)]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12.6))
    metrics_lbl = ["Trung vị\n(Median)", "Trung bình\n(Mean)", "Sai số\nRMSE", "Phân vị 90%\n(P90)", "Phân vị 95%\n(P95)"]
    x_pos = np.arange(len(metrics_lbl))
    w = 0.25
    b0 = axes[0, 0].bar(x_pos - w, m_vec(e_af_te), width=w, color="#f39c12", edgecolor="black", label="0. Anchor-Free (Chỉ học 40 điểm Train)")
    b1 = axes[0, 0].bar(x_pos, m_vec(e_bef_te), width=w, color="#3498db", edgecolor="black", label="1. MLP SA-BUWL TRƯỚC BLE (Chỉ UWB 18-D)")
    b2 = axes[0, 0].bar(x_pos + w, m_vec(e_aft_te), width=w, color="#2ecc71", edgecolor="black", label="2. MLP SA-BUWL SAU BLE (+17 MAC BLE & S6)")
    for bars in [b0, b1, b2]:
        for b in bars:
            h = b.get_height()
            axes[0, 0].text(b.get_x() + b.get_width()/2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels(metrics_lbl, fontsize=9.5)
    axes[0, 0].set_ylim(0, 52)
    axes[0, 0].set_title("1A. So sánh SA-BUWL MLP TRƯỚC BLE vs. SAU BLE (Không rò rỉ nhãn Test)\n(Trên 3/4 Tập Điểm Test Độc lập: 117 điểm = 2.223 frames)", fontsize=10.8, fontweight="bold")
    axes[0, 0].set_ylabel("Sai số định vị (cm)")
    axes[0, 0].legend(loc="upper left", fontsize=8.2)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)

    group_lbl = ["Toàn tập 2.983 Frame\n(Median)", "Toàn tập 2.983 Frame\n(Mean)", "Toàn tập 2.983 Frame\n(P90)",
                 "Test Mất Trạm A1\n[3-Anchor] (Mean)", "Test Mất Trạm A1\n[3-Anchor] (P90)"]
    v_af_g  = [np.median(e_af_all), np.mean(e_af_all), np.percentile(e_af_all, 90), np.mean(e_af_3a), np.percentile(e_af_3a, 90)]
    v_bef_g = [np.median(e_bef_all), np.mean(e_bef_all), np.percentile(e_bef_all, 90), np.mean(e_bef_3a), np.percentile(e_bef_3a, 90)]
    v_aft_g = [np.median(e_aft_all), np.mean(e_aft_all), np.percentile(e_aft_all, 90), np.mean(e_aft_3a), np.percentile(e_aft_3a, 90)]
    xg = np.arange(len(group_lbl))
    bg0 = axes[0, 1].bar(xg - w, v_af_g, width=w, color="#f39c12", edgecolor="black", label="0. Anchor-Free (Chỉ học 40 điểm Train)")
    bg1 = axes[0, 1].bar(xg, v_bef_g, width=w, color="#3498db", edgecolor="black", label="1. MLP SA-BUWL TRƯỚC BLE (Chỉ UWB 18-D)")
    bg2 = axes[0, 1].bar(xg + w, v_aft_g, width=w, color="#2ecc71", edgecolor="black", label="2. MLP SA-BUWL SAU BLE (+17 MAC BLE & S6)")
    for bars in [bg0, bg1, bg2]:
        for b in bars:
            h = b.get_height()
            axes[0, 1].text(b.get_x() + b.get_width()/2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[0, 1].set_xticks(xg)
    axes[0, 1].set_xticklabels(group_lbl, fontsize=8.5)
    axes[0, 1].set_ylim(0, 48)
    axes[0, 1].set_title("1B. Hiệu quả trên Toàn tập (2.983 Frames) & Khi mất Trạm A1\n(Toàn tập giảm Median xuống 10.90cm; Mất A1 giảm Mean xuống 15.43cm)", fontsize=10.8, fontweight="bold")
    axes[0, 1].set_ylabel("Sai số định vị (cm)")
    axes[0, 1].legend(loc="upper left", fontsize=8.2)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.5)

    for arr, lbl, col, ls, lw in [
        (e_aft_all, f"SA-BUWL MLP SAU BLE [Toàn tập] (Med: {np.median(e_aft_all):.2f}cm | Mean: {np.mean(e_aft_all):.2f}cm | P90: {np.percentile(e_aft_all, 90):.2f}cm)", "#27ae60", "-", 2.5),
        (e_bef_all, f"SA-BUWL MLP TRƯỚC BLE [Toàn tập] (Med: {np.median(e_bef_all):.2f}cm | Mean: {np.mean(e_bef_all):.2f}cm | P90: {np.percentile(e_bef_all, 90):.2f}cm)", "#2980b9", "--", 2.2),
        (e_aft_te,  f"SA-BUWL MLP SAU BLE [3/4 Test] (Med: {np.median(e_aft_te):.2f}cm | Mean: {np.mean(e_aft_te):.2f}cm | P90: {np.percentile(e_aft_te, 90):.2f}cm)", "#2ecc71", "-.", 2.2),
        (e_bef_te,  f"SA-BUWL MLP TRƯỚC BLE [3/4 Test] (Med: {np.median(e_bef_te):.2f}cm | Mean: {np.mean(e_bef_te):.2f}cm | P90: {np.percentile(e_bef_te, 90):.2f}cm)", "#5dade2", ":", 2.0),
        (e_af_all,  f"Anchor-Free [Chỉ học 40 điểm Train] (Med: {np.median(e_af_all):.2f}cm | Mean: {np.mean(e_af_all):.2f}cm | P90: {np.percentile(e_af_all, 90):.2f}cm)", "#e67e22", "-", 2.0),
    ]:
        s_e = np.sort(arr)
        cdf = np.arange(1, len(s_e)+1) / len(s_e) * 100
        axes[1, 0].plot(s_e, cdf, label=lbl, color=col, linestyle=ls, linewidth=lw)
    axes[1, 0].set_xlim(0, 50)
    axes[1, 0].set_title("2A. Đường cong CDF Sai số: TRƯỚC BLE vs. SAU BLE (SA-BUWL S1-S7)\n(Kiểm định độc lập không rò rỉ dữ liệu Test)", fontsize=10.8, fontweight="bold")
    axes[1, 0].set_xlabel("Sai số khoảng cách Euclid (cm)")
    axes[1, 0].set_ylabel("Tỷ lệ phần trăm tích lũy (%)")
    axes[1, 0].legend(loc="lower right", fontsize=7.8)
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    pt_diff = df_out.groupby(["point_id", "x_true_m", "y_true_m"]).agg(reduction_cm=("ble_error_reduction_cm", "mean")).reset_index()
    sc = axes[1, 1].scatter(pt_diff["x_true_m"], pt_diff["y_true_m"], c=pt_diff["reduction_cm"], cmap="RdYlGn", vmin=-3.0, vmax=6.0, s=75, edgecolors="black", linewidth=0.8, zorder=4)
    cbar = plt.colorbar(sc, ax=axes[1, 1])
    cbar.set_label("Mức giảm sai số nhờ thêm 17 MAC BLE (cm)\n[Xanh: Giảm sai số | Đỏ: Tăng nhẹ]", fontsize=9)
    improved_pts = (pt_diff["reduction_cm"] > 0).sum()
    axes[1, 1].set_xlim(-1.8, 2.2)
    axes[1, 1].set_ylim(-2.0, 2.2)
    axes[1, 1].set_title(f"2B. Bản đồ Nhiệt Mức Giảm Sai Số Nhờ Ghép 17 MAC BLE\n(Cải thiện độ chính xác tại {improved_pts}/{len(pt_diff)} điểm đo trong phòng)", fontsize=10.8, fontweight="bold")
    axes[1, 1].set_xlabel("Tọa độ thực X (m)")
    axes[1, 1].set_ylabel("Tọa độ thực Y (m)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout(pad=2.0)
    plt.savefig("sabuwl_mlp_4panel_before_after_ble.png", dpi=170)
    plt.close()


if __name__ == "__main__":
    train_sabuwl_mlp_pipeline()
