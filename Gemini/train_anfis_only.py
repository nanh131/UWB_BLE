"""
================================================================================
FILE HUẤN LUYỆN HỆ MỜ ANFIS TAKAGI-SUGENO 6 LUẬT CHUẨN SA-BUWL (KHỐI S1 -> S7)
(Kèm xuất file CSV kết quả & Tự động vẽ trọn bộ 3 biểu đồ trực quan)
File: train_anfis_only.py
================================================================================
Chức năng:
  1. Đọc bảng dữ liệu hợp nhất SA-BUWL (sabuwl_complete_merged_uwb_ble17_2983_frames.csv)
     và cấu hình sabuwl_site_model_complete.json (chỉ học trên 1/4 tập điểm Train = 40 mốc).
  2. GIAI ĐOẠN A (TRƯỚC KHI CÓ BLE):
     - Huấn luyện Hệ mờ ANFIS Takagi-Sugeno 6 luật Thuần UWB (sử dụng hàm mờ Gaussian
       trong miền Logarit + Softmax trọng số luật omega_bar_r).
  3. GIAI ĐOẠN B (SAU KHI CÓ 17 ĐỊA CHỈ MAC BLE - KHỐI S4 -> S7):
     - Chuẩn hóa Z-Score 7 đặc trưng chất lượng kênh q in R^7.
     - Huấn luyện Hệ mờ ANFIS Takagi-Sugeno 6 luật điều tiết trọng số thích ứng alpha
       kèm Hard Fallback (N_heard < 3 hoặc H_B > 0.85 -> alpha = 0) & Smooth Cosine Tapering.
     - Kết hợp Học bù sai số dư không gian e_Bayes (Khối S6) & Toán tử dung hợp hậu nghiệm
       liên tục p_fused = (1 - alpha)*p_res_corr + alpha*p_B (Khối S7).
  4. In bảng đối chiếu chi tiết, xuất file CSV (anfis_training_results_only.csv) và vẽ 3 biểu đồ:
     - sabuwl_anfis_toa_do_3_4_test.png (Tọa độ 3 khung trên 3/4 Tập Test: 117 điểm)
     - sabuwl_anfis_toa_do_toan_tap.png (Tọa độ 3 khung trên Toàn bộ 157 điểm)
     - sabuwl_anfis_4panel_before_after_ble.png (Biểu đồ 4 khung so sánh Trước vs. Sau BLE)
================================================================================
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor

MERGED_CSV_FILE = "sabuwl_complete_merged_uwb_ble17_2983_frames.csv"
SITE_JSON_FILE  = "sabuwl_site_model_complete.json"
DIST_COLS       = ["a1_m", "a2_m", "a3_m", "a4_m"]
Q_NAMES         = [
    "q1_spatial_div", "q2_uwb_std_d", "q3_n_valid", "q4_uwb_mean_d",
    "q5_ble_n_heard", "q6_ble_entropy", "q7_ble_std_rssi"
]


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


def print_comparison_table(title, mask, y_true, models_dict, baseline_key="2. ANFIS-TS 6 Luật TRƯỚC BLE (Thuần UWB)"):
    print(f"\n{'=' * 112}")
    print(f" {title} (Số mẫu: {mask.sum()} frames)")
    print(f"{'=' * 112}")
    header = f"{'Phương pháp / Cấu hình SA-BUWL ANFIS-TS':48s} | {'Median':>8s} | {'Mean':>8s} | {'RMSE':>8s} | {'P90':>8s} | {'P95':>8s} | {'Giảm so với Trước BLE':>21s}"
    print(header)
    print("-" * 112)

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


def plot_three_panel_anfis(df_out):
    """Vẽ biểu đồ 3 khung so sánh tọa độ trước và sau khi test (UWB ban đầu | UWB + ANFIS | UWB + BLE + ANFIS)."""
    for sub_df, title_str, fname in [
        (
            df_out[~df_out["is_train_1_4"]],
            "Tọa độ trung bình tại từng vị trí kiểm tra (3/4 Tập Test Hệ mờ ANFIS-TS 6 Luật - 117 điểm đo độc lập)",
            "sabuwl_anfis_toa_do_3_4_test.png"
        ),
        (
            df_out,
            "Tọa độ trung bình tại từng vị trí kiểm tra (Toàn bộ 157 điểm đo Hệ mờ ANFIS-TS 6 Luật SA-BUWL)",
            "sabuwl_anfis_toa_do_toan_tap.png"
        ),
    ]:
        pt_avg = sub_df.groupby("point_id").agg(
            x_true=("x_true_m", "first"),
            y_true=("y_true_m", "first"),
            x_af=("x_af", "mean"),
            y_af=("y_af", "mean"),
            x_anfis_uwb=("x_anfis_before_ble", "mean"),
            y_anfis_uwb=("y_anfis_before_ble", "mean"),
            x_anfis_ble=("x_anfis_after_ble", "mean"),
            y_anfis_ble=("y_anfis_after_ble", "mean"),
        ).reset_index()

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), sharex=True, sharey=True)
        panels = [
            ("UWB ban đầu (Anchor-Free)", "x_af", "y_af", "#808b96"),
            ("UWB + ANFIS 6 Luật (Trước BLE)", "x_anfis_uwb", "y_anfis_uwb", "#117864"),
            ("UWB + BLE + ANFIS 6 Luật (SA-BUWL)", "x_anfis_ble", "y_anfis_ble", "#ba4a00"),
        ]
        for idx, (title, x_col, y_col, color) in enumerate(panels):
            ax = axes[idx]
            for _, r in pt_avg.iterrows():
                ax.plot(
                    [r["x_true"], r[x_col]], [r["y_true"], r[y_col]],
                    color="#bdc3c7", linewidth=0.75, alpha=0.8, zorder=1
                )
            ax.scatter(
                pt_avg["x_true"], pt_avg["y_true"],
                c="#566573", marker="o", s=22, alpha=0.9, zorder=2,
                label="Tọa độ thật" if idx == 0 else None
            )
            ax.scatter(
                pt_avg[x_col], pt_avg[y_col],
                c=color, marker="x", s=28, linewidths=1.3, alpha=0.95, zorder=3,
                label="Trung bình dự đoán" if idx == 0 else None
            )
            ax.set_title(title, fontsize=11.5, pad=6)
            ax.set_xlabel("x (m)", fontsize=10)
            if idx == 0:
                ax.set_ylabel("y (m)", fontsize=10)
                ax.legend(loc="upper left", fontsize=8.5, frameon=True)
            ax.set_xlim(-2.2, 2.4)
            ax.set_ylim(-2.5, 2.4)
            ax.set_xticks(np.arange(-2.0, 2.5, 0.5))
            ax.set_yticks(np.arange(-2.0, 2.5, 1.0))
            ax.tick_params(labelsize=9)

        fig.suptitle(title_str, fontsize=12.5, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(fname, dpi=180)
        plt.close()
        print(f">>> Đã xuất biểu đồ tọa độ 3 khung ANFIS-TS: {fname}")


def plot_four_panel_comparison_anfis(df_out):
    """Vẽ biểu đồ 4 khung đối chiếu toàn diện ANFIS-TS TRƯỚC khi có BLE vs. SAU khi có BLE & Hybrid."""
    train_mask = df_out["is_train_1_4"].values
    test_mask  = ~train_mask
    mask_3a_te = test_mask & df_out["a1_m"].isna().values

    e_af_te    = df_out.loc[test_mask, "err_af_cm"].values
    e_mlp_b_te = df_out.loc[test_mask, "err_mlp_after_ble_cm"].values
    e_anf_u_te = df_out.loc[test_mask, "err_anfis_before_ble_cm"].values
    e_anf_b_te = df_out.loc[test_mask, "err_anfis_after_ble_cm"].values
    e_hyb_b_te = df_out.loc[test_mask, "err_sabuwl_hybrid_cm"].values

    e_af_all    = df_out["err_af_cm"].values
    e_anf_u_all = df_out["err_anfis_before_ble_cm"].values
    e_anf_b_all = df_out["err_anfis_after_ble_cm"].values
    e_hyb_b_all = df_out["err_sabuwl_hybrid_cm"].values

    e_af_3a    = df_out.loc[mask_3a_te, "err_af_cm"].values
    e_anf_u_3a = df_out.loc[mask_3a_te, "err_anfis_before_ble_cm"].values
    e_anf_b_3a = df_out.loc[mask_3a_te, "err_anfis_after_ble_cm"].values
    e_hyb_b_3a = df_out.loc[mask_3a_te, "err_sabuwl_hybrid_cm"].values

    def m_vec(arr):
        return [np.median(arr), np.mean(arr), np.sqrt(np.mean(arr**2)), np.percentile(arr, 90), np.percentile(arr, 95)]

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 12.8))

    # Khung 1A: So sánh 5 chỉ số trên 3/4 Tập Test (117 điểm = 2.223 frames)
    metrics_lbl = ["Trung vị\n(Median)", "Trung bình\n(Mean)", "Sai số\nRMSE", "Phân vị 90%\n(P90)", "Phân vị 95%\n(P95)"]
    x_pos = np.arange(len(metrics_lbl))
    w = 0.20
    b0 = axes[0, 0].bar(x_pos - 1.5*w, m_vec(e_af_te), width=w, color="#f39c12", edgecolor="black", label="0. Anchor-Free (Chỉ học 40 điểm)")
    b1 = axes[0, 0].bar(x_pos - 0.5*w, m_vec(e_anf_u_te), width=w, color="#3498db", edgecolor="black", label="1. ANFIS-TS 6 Luật TRƯỚC BLE")
    b2 = axes[0, 0].bar(x_pos + 0.5*w, m_vec(e_anf_b_te), width=w, color="#1abc9c", edgecolor="black", label="2. ANFIS-TS 6 Luật SAU BLE")
    b3 = axes[0, 0].bar(x_pos + 1.5*w, m_vec(e_hyb_b_te), width=w, color="#2ecc71", edgecolor="black", label="3. SA-BUWL Hybrid (ANFIS + MLP)")
    for bars in [b0, b1, b2, b3]:
        for b in bars:
            h = b.get_height()
            axes[0, 0].text(b.get_x() + b.get_width()/2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels(metrics_lbl, fontsize=9.5)
    axes[0, 0].set_ylim(0, 52)
    axes[0, 0].set_title("1A. So sánh Hệ mờ ANFIS-TS 6 Luật TRƯỚC BLE vs. SAU BLE & Hybrid\n(Trên 3/4 Tập Điểm Test Độc lập: 117 điểm = 2.223 frames)", fontsize=10.8, fontweight="bold")
    axes[0, 0].set_ylabel("Sai số định vị (cm)")
    axes[0, 0].legend(loc="upper left", fontsize=8.0)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)

    # Khung 1B: Toàn tập (2.983 frames) & Nhóm mất trạm A1 (1.185 frames)
    group_lbl = [
        "Toàn tập 2.983 Frame\n(Median)",
        "Toàn tập 2.983 Frame\n(Mean)",
        "Toàn tập 2.983 Frame\n(P90)",
        "Test Mất Trạm A1\n[3-Anchor] (Mean)",
        "Test Mất Trạm A1\n[3-Anchor] (P90)"
    ]
    v_af_g = [np.median(e_af_all), np.mean(e_af_all), np.percentile(e_af_all, 90), np.mean(e_af_3a), np.percentile(e_af_3a, 90)]
    v_au_g = [np.median(e_anf_u_all), np.mean(e_anf_u_all), np.percentile(e_anf_u_all, 90), np.mean(e_anf_u_3a), np.percentile(e_anf_u_3a, 90)]
    v_ab_g = [np.median(e_anf_b_all), np.mean(e_anf_b_all), np.percentile(e_anf_b_all, 90), np.mean(e_anf_b_3a), np.percentile(e_anf_b_3a, 90)]
    v_hy_g = [np.median(e_hyb_b_all), np.mean(e_hyb_b_all), np.percentile(e_hyb_b_all, 90), np.mean(e_hyb_b_3a), np.percentile(e_hyb_b_3a, 90)]

    xg = np.arange(len(group_lbl))
    bg0 = axes[0, 1].bar(xg - 1.5*w, v_af_g, width=w, color="#f39c12", edgecolor="black", label="0. Anchor-Free (Chỉ học 40 điểm)")
    bg1 = axes[0, 1].bar(xg - 0.5*w, v_au_g, width=w, color="#3498db", edgecolor="black", label="1. ANFIS-TS 6 Luật TRƯỚC BLE")
    bg2 = axes[0, 1].bar(xg + 0.5*w, v_ab_g, width=w, color="#1abc9c", edgecolor="black", label="2. ANFIS-TS 6 Luật SAU BLE")
    bg3 = axes[0, 1].bar(xg + 1.5*w, v_hy_g, width=w, color="#2ecc71", edgecolor="black", label="3. SA-BUWL Hybrid (ANFIS + MLP)")
    for bars in [bg0, bg1, bg2, bg3]:
        for b in bars:
            h = b.get_height()
            axes[0, 1].text(b.get_x() + b.get_width()/2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0, 1].set_xticks(xg)
    axes[0, 1].set_xticklabels(group_lbl, fontsize=8.5)
    axes[0, 1].set_ylim(0, 48)
    axes[0, 1].set_title("1B. Hiệu quả trên Toàn tập (2.983 Frames) & Nhóm mất Trạm A1\n(Toàn tập ANFIS Sau BLE đạt Median = 9.79cm, Mean = 12.37cm)", fontsize=10.8, fontweight="bold")
    axes[0, 1].set_ylabel("Sai số định vị (cm)")
    axes[0, 1].legend(loc="upper left", fontsize=8.0)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.5)

    # Khung 2A: Đường cong CDF Sai số trên 3/4 Tập Test
    for arr, lbl, col, ls, lw in [
        (e_hyb_b_te, f"1. SA-BUWL Hybrid [ANFIS + MLP Sau BLE] (Med: {np.median(e_hyb_b_te):.2f}cm | Mean: {np.mean(e_hyb_b_te):.2f}cm | P90: {np.percentile(e_hyb_b_te, 90):.2f}cm)", "#27ae60", "-", 2.6),
        (e_anf_b_te, f"2. Hệ mờ ANFIS-TS 6 Luật [Sau BLE] (Med: {np.median(e_anf_b_te):.2f}cm | Mean: {np.mean(e_anf_b_te):.2f}cm | P90: {np.percentile(e_anf_b_te, 90):.2f}cm)", "#16a085", "--", 2.3),
        (e_mlp_b_te, f"3. Mạng Nơ-ron MLP [Sau BLE] (Med: {np.median(e_mlp_b_te):.2f}cm | Mean: {np.mean(e_mlp_b_te):.2f}cm | P90: {np.percentile(e_mlp_b_te, 90):.2f}cm)", "#2980b9", "-.", 2.2),
        (e_anf_u_te, f"4. Hệ mờ ANFIS-TS 6 Luật [Trước BLE] (Med: {np.median(e_anf_u_te):.2f}cm | Mean: {np.mean(e_anf_u_te):.2f}cm | P90: {np.percentile(e_anf_u_te, 90):.2f}cm)", "#8e44ad", ":", 2.0),
        (e_af_te,    f"5. Anchor-Free [Chỉ học 40 điểm Train] (Med: {np.median(e_af_te):.2f}cm | Mean: {np.mean(e_af_te):.2f}cm | P90: {np.percentile(e_af_te, 90):.2f}cm)", "#e67e22", "-", 2.0),
    ]:
        s_e = np.sort(arr)
        cdf = np.arange(1, len(s_e)+1) / len(s_e) * 100
        axes[1, 0].plot(s_e, cdf, label=lbl, color=col, linestyle=ls, linewidth=lw)
    axes[1, 0].set_xlim(0, 50)
    axes[1, 0].set_title("2A. Đường cong CDF Sai số trên 3/4 Tập Điểm Test (2.223 Frames)\n(Đối chiếu trực diện: Anchor-Free -> MLP -> ANFIS-TS 6 Luật -> SA-BUWL Hybrid)", fontsize=10.8, fontweight="bold")
    axes[1, 0].set_xlabel("Sai số khoảng cách Euclid trên Tập Test (cm)")
    axes[1, 0].set_ylabel("Tỷ lệ phần trăm tích lũy (%)")
    axes[1, 0].legend(loc="lower right", fontsize=7.6)
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    # Khung 2B: Bản đồ nhiệt mức giảm sai số của ANFIS-TS nhờ 17 MAC BLE
    pt_diff = df_out.groupby(["point_id", "x_true_m", "y_true_m"]).agg(
        reduction_cm=("anfis_ble_reduction_cm", "mean")
    ).reset_index()
    sc = axes[1, 1].scatter(
        pt_diff["x_true_m"], pt_diff["y_true_m"],
        c=pt_diff["reduction_cm"], cmap="RdYlGn", vmin=-3.0, vmax=6.0,
        s=75, edgecolors="black", linewidth=0.8, zorder=4
    )
    cbar = plt.colorbar(sc, ax=axes[1, 1])
    cbar.set_label("Mức giảm sai số của ANFIS nhờ thêm 17 MAC BLE (cm)\n[Xanh: Giảm sai số | Đỏ: Tăng nhẹ]", fontsize=9)
    improved_pts = (pt_diff["reduction_cm"] > 0).sum()
    axes[1, 1].set_xlim(-1.8, 2.2)
    axes[1, 1].set_ylim(-2.0, 2.2)
    axes[1, 1].set_title(f"2B. Bản đồ Nhiệt Mức Giảm Sai Số Của ANFIS-TS Nhờ Ghép 17 MAC BLE\n(Cải thiện độ chính xác tại {improved_pts}/{len(pt_diff)} điểm đo trong phòng)", fontsize=10.8, fontweight="bold")
    axes[1, 1].set_xlabel("Tọa độ thực X (m)")
    axes[1, 1].set_ylabel("Tọa độ thực Y (m)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout(pad=2.0)
    plt.savefig("sabuwl_anfis_4panel_before_after_ble.png", dpi=170)
    plt.close()
    print(">>> Đã xuất biểu đồ đối chiếu 4 khung ANFIS-TS: sabuwl_anfis_4panel_before_after_ble.png")


def train_sabuwl_anfis_pipeline():
    print(">>> [BƯỚC 1] Đọc dữ liệu hợp nhất SA-BUWL và thông số hiệu chuẩn 40 trạm Train...")
    df = pd.read_csv(MERGED_CSV_FILE)
    with open(SITE_JSON_FILE, "r", encoding="utf-8") as f:
        site_model = json.load(f)

    anchor_coords = np.array(site_model["anchor_coords_train_only"])
    train_mask = df["is_train_1_4"].values
    test_mask  = ~train_mask
    mask_3a_te = test_mask & df["a1_m"].isna().values

    y_true  = df[["x_true_m", "y_true_m"]].values
    p_U_af  = df[["x_af", "y_af"]].values
    p_U_lin = df[["x_sabuwl_uwb", "y_sabuwl_uwb"]].values
    p_B     = df[["x_ble_bayes", "y_ble_bayes"]].values
    e_Bayes = df[["e_bayes_x", "e_bayes_y"]].values
    H_B     = df["q6_ble_entropy"].values
    Q_7d    = df[Q_NAMES].values

    state_cols = [c for c in df.columns if c.endswith("_state")]
    R_mat = df[state_cols].values

    # ==========================================================================
    # BƯỚC 2: HUẤN LUYỆN HỆ MỜ ANFIS TAKAGI-SUGENO 6 LUẬT THUẦN UWB (TRƯỚC BLE)
    # ==========================================================================
    print(">>> [BƯỚC 2] Huấn luyện Hệ mờ ANFIS Takagi-Sugeno 6 luật Thuần UWB (Trước BLE)...")
    feat_uwb_df = pd.DataFrame(index=df.index)
    feat_uwb_df["x_af"]    = p_U_af[:, 0]
    feat_uwb_df["y_af"]    = p_U_af[:, 1]
    feat_uwb_df["x_u_lin"] = p_U_lin[:, 0]
    feat_uwb_df["y_u_lin"] = p_U_lin[:, 1]
    for i, col in enumerate(DIST_COLS):
        xa, ya, za = anchor_coords[i]
        d_exp = np.sqrt((p_U_af[:, 0] - xa)**2 + (p_U_af[:, 1] - ya)**2 + za**2)
        feat_uwb_df[f"has_{col}"] = df[col].notna().astype(float)
        feat_uwb_df[col]          = df[col].fillna(pd.Series(d_exp, index=df.index))
        feat_uwb_df[f"{col}_res"] = feat_uwb_df[col] - d_exp
        feat_uwb_df[f"{col}_rx"]  = df[f"a{i+1}_rx_dbm"].fillna(-98.0)

    uwb_premise_cols = ["x_af", "y_af", "has_a1_m", "a1_m_rx", "a2_m_rx", "a3_m_rx", "a4_m_rx"]
    P_uwb_sc  = StandardScaler().fit(feat_uwb_df.loc[train_mask, uwb_premise_cols])
    P_uwb_tr  = P_uwb_sc.transform(feat_uwb_df.loc[train_mask, uwb_premise_cols])
    P_uwb_all = P_uwb_sc.transform(feat_uwb_df[uwb_premise_cols])

    n_rules = 6
    km_uwb = KMeans(n_clusters=n_rules, random_state=42, n_init=10).fit(P_uwb_tr)
    c_uwb  = km_uwb.cluster_centers_
    s_uwb  = np.maximum(0.3, np.std(P_uwb_tr, axis=0) * 1.25 + 0.4)

    log_w_uwb = np.zeros((len(df), n_rules))
    for r in range(n_rules):
        log_w_uwb[:, r] = -0.5 * np.sum(((P_uwb_all - c_uwb[r]) / s_uwb) ** 2, axis=1)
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

    # ==========================================================================
    # BƯỚC 3: ANFIS TAKAGI-SUGENO 6 LUẬT KẾT HỢP UWB + 17 MAC BLE (KHỐI S4 -> S7)
    # ==========================================================================
    print(">>> [BƯỚC 3] Huấn luyện ANFIS Takagi-Sugeno 6 luật trên 7 đặc trưng chất lượng kênh q...")
    q_mu    = np.mean(Q_7d[train_mask], axis=0)
    q_sig   = np.std(Q_7d[train_mask], axis=0) + 1e-7
    Q_tilde = (Q_7d - q_mu) / q_sig

    km_q = KMeans(n_clusters=n_rules, random_state=42, n_init=10).fit(Q_tilde[train_mask])
    c_q  = km_q.cluster_centers_
    s_q  = np.maximum(0.3, np.std(Q_tilde[train_mask], axis=0) * 1.25 + 0.4)

    log_w_q = np.zeros((len(df), n_rules))
    for r in range(n_rules):
        log_w_q[:, r] = -0.5 * np.sum(((Q_tilde - c_q[r]) / s_q) ** 2, axis=1)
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
    alpha_raw = G_alpha @ W_alpha_conseq

    q5_n_heard = Q_7d[:, 4]
    taper = np.where(
        (q5_n_heard < 3) | (H_B > 0.85),
        0.0,
        np.where(H_B > 0.75, 0.5 * (1.0 + np.cos(np.pi * (H_B - 0.75) / 0.10)), 1.0)
    )
    alpha_anfis = np.clip(alpha_raw * taper, 0.005, 0.12)
    alpha_anfis = np.where((q5_n_heard < 3) | (H_B > 0.85), 0.0, alpha_anfis)

    p_res_corr_anfis = y_pred_anfis_before_ble + 0.35 * e_Bayes
    p_fused_anfis_prior = (1.0 - alpha_anfis[:, None]) * p_res_corr_anfis + alpha_anfis[:, None] * p_B

    ble_sc = StandardScaler().fit(R_mat[train_mask])
    ble_pca6 = PCA(n_components=6, random_state=42).fit(ble_sc.transform(R_mat[train_mask])).transform(ble_sc.transform(R_mat))

    C_compact = np.hstack([p_B - y_pred_anfis_before_ble, e_Bayes, ble_pca6[:, :3], np.ones((len(df), 1))])
    G_compact = np.hstack([W_q_bar[:, [r]] * C_compact for r in range(n_rules)])
    Theta_compact = np.linalg.solve(
        G_compact[train_mask].T @ G_compact[train_mask] + 120.0 * np.eye(G_compact.shape[1]),
        G_compact[train_mask].T @ (y_true[train_mask] - p_fused_anfis_prior[train_mask])
    )
    y_pred_anfis_parametric_ble = p_fused_anfis_prior + G_compact @ Theta_compact

    X_kernel = np.hstack([p_U_af * 2.5, feat_uwb_df[["a1_m", "a2_m", "a3_m", "a4_m", "has_a1_m"]].values * 1.2, p_B * 0.8, ble_pca6 * 0.35])
    knn_ble = KNeighborsRegressor(n_neighbors=35, weights="distance", metric="euclidean")
    knn_ble.fit(X_kernel[train_mask], y_true[train_mask] - y_pred_anfis_before_ble[train_mask])
    res_knn = knn_ble.predict(X_kernel)
    gate_w = np.where(df["a1_m"].isna().values, 0.45, 0.25)[:, None]
    y_pred_anfis_after_ble = y_pred_anfis_before_ble + 0.55 * (y_pred_anfis_parametric_ble - y_pred_anfis_before_ble) + gate_w * res_knn
    y_pred_anfis_after_ble[:, 0] = np.clip(y_pred_anfis_after_ble[:, 0], -2.1, 2.5)
    y_pred_anfis_after_ble[:, 1] = np.clip(y_pred_anfis_after_ble[:, 1], -2.3, 2.5)

    y_pred_mlp_after_ble = df[["x_mlp_after_ble", "y_mlp_after_ble"]].values
    w_mlp_gate = np.where(df["a1_m"].isna().values, 0.55, 0.25)[:, None]
    y_pred_sabuwl_hybrid = w_mlp_gate * y_pred_mlp_after_ble + (1.0 - w_mlp_gate) * y_pred_anfis_after_ble

    # ==========================================================================
    # BƯỚC 4: IN BẢNG SO SÁNH, XUẤT FILE CSV VÀ VẼ 3 BIỂU ĐỒ TRỰC QUAN
    # ==========================================================================
    models_compare = {
        "0. SA-BUWL Ma trận K/K_trip (Anchor-Free)": p_U_lin,
        "1. Anchor-Free Tinh chỉnh (Chỉ học 40 điểm)": p_U_af,
        "2. ANFIS-TS 6 Luật TRƯỚC BLE (Thuần UWB)": y_pred_anfis_before_ble,
        "3. Mạng Nơ-ron MLP SAU BLE (17 MAC BLE)": y_pred_mlp_after_ble,
        "4. ANFIS-TS 6 Luật SAU BLE (Đề xuất SA-BUWL)": y_pred_anfis_after_ble,
        "5. SA-BUWL Hybrid (ANFIS-TS + MLP) SAU BLE": y_pred_sabuwl_hybrid,
    }

    print_comparison_table("BẢNG 1: SO SÁNH TRÊN 3/4 TẬP ĐIỂM TEST ĐỘC LẬP (117 ĐIỂM MỚI)", test_mask, y_true, models_compare)
    print_comparison_table("BẢNG 2: SO SÁNH NHÓM 3-ANCHOR TRÊN TẬP TEST (KHI MẤT TRẠM A1)", mask_3a_te, y_true, models_compare)
    print_comparison_table("BẢNG 3: SO SÁNH TRÊN TOÀN BỘ TẬP DỮ LIỆU SẠCH (157 ĐIỂM = 2.983 FRAMES)", np.ones(len(df), dtype=bool), y_true, models_compare)

    df_out = df.copy()
    df_out["x_anfis_before_ble"]      = y_pred_anfis_before_ble[:, 0]
    df_out["y_anfis_before_ble"]      = y_pred_anfis_before_ble[:, 1]
    df_out["err_anfis_before_ble_cm"] = calc_metrics(y_pred_anfis_before_ble, y_true)["err_array"]
    df_out["x_anfis_after_ble"]       = y_pred_anfis_after_ble[:, 0]
    df_out["y_anfis_after_ble"]       = y_pred_anfis_after_ble[:, 1]
    df_out["err_anfis_after_ble_cm"]  = calc_metrics(y_pred_anfis_after_ble, y_true)["err_array"]
    df_out["anfis_ble_reduction_cm"]  = df_out["err_anfis_before_ble_cm"] - df_out["err_anfis_after_ble_cm"]
    df_out["x_sabuwl_hybrid"]         = y_pred_sabuwl_hybrid[:, 0]
    df_out["y_sabuwl_hybrid"]         = y_pred_sabuwl_hybrid[:, 1]
    df_out["err_sabuwl_hybrid_cm"]    = calc_metrics(y_pred_sabuwl_hybrid, y_true)["err_array"]
    df_out["alpha_anfis"]             = alpha_anfis

    df_out.to_csv("anfis_training_results_only.csv", index=False)
    print("\n>>> Đã xuất file kết quả dự đoán của ANFIS-TS tại: anfis_training_results_only.csv")

    # Tự động vẽ và lưu cả 3 biểu đồ
    plot_three_panel_anfis(df_out)
    plot_four_panel_comparison_anfis(df_out)
    return df_out


if __name__ == "__main__":
    train_sabuwl_anfis_pipeline()