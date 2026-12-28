# -*- coding: utf-8 -*-
"""
04_generate_outputs.py
功能：讀取清洗後資料與模型評估結果，產出 5 張可供簡報直接使用的 300 DPI 高解析度繁體中文圖表：
1. fig1_hardware_spike_proof.png：電表斷訊 0 kWh 與恢復後累積回補暴衝（4,336 kWh）硬體實證圖
2. fig2_zero_kwh_breakdown.png：成果一：19,146 筆 0 kWh 紀錄真實狀態拆解圖
3. fig3_model_ap_comparison.png：成果二：經驗規則 vs 三種機器學習模型 AP 與固定門檻指標比較圖
4. fig4_top3_patrol_coverage.png：成果三：每次只挑 3 棟大樓優先巡查之超標事件涵蓋率比較圖
5. fig5_patrol_card_preview.png：應用輸出：真實時間點《園區大樓每日機電巡檢優先表》視覺化卡片（含事後誤報核對）
"""

import json
import os
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
TABLE_DIR = os.path.join(BASE_DIR, "results", "tables")
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

COLOR_DARK_TEAL = "#134E4A"
COLOR_MAIN_TEAL = "#0F766E"
COLOR_CARD_BG = "#ECFDF5"
COLOR_WARN_BG = "#FEF2F2"
COLOR_ALERT_RED = "#B91C1C"
COLOR_AMBER = "#B45309"


def plot_fig1_hardware_proof(panel_df: pd.DataFrame) -> None:
    """圖 1：Bull_office_Sally 斷訊 0 kWh 與恢復後 4,336 kWh 累積回補暴衝實證。"""
    sub = panel_df[
        (panel_df["building_id"] == "Bull_office_Sally")
        & (panel_df["timestamp"] >= "2017-11-25 06:00:00")
        & (panel_df["timestamp"] <= "2017-11-28 12:00:00")
    ].copy()
    sub["timestamp"] = pd.to_datetime(sub["timestamp"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.2]})
    fig.patch.set_facecolor("white")

    ax1.plot(sub["timestamp"], sub["raw_kwh"], color=COLOR_ALERT_RED, linewidth=2.0, marker="o", markersize=3.5)
    spike_row = sub.loc[sub["raw_kwh"].idxmax()]
    ax1.annotate(
        f"通訊恢復瞬間回補暴衝：{spike_row['raw_kwh']:.0f} kWh\n（約等於斷線 40 小時累積用電一次灌入！）",
        xy=(spike_row["timestamp"], spike_row["raw_kwh"]),
        xytext=(spike_row["timestamp"] - pd.Timedelta(hours=36), 3100),
        arrowprops=dict(arrowstyle="->", color=COLOR_ALERT_RED, lw=1.6),
        fontsize=10.5,
        fontweight="bold",
        color=COLOR_ALERT_RED,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor=COLOR_ALERT_RED, lw=1),
    )
    ax1.set_ylabel("原始讀值 (kWh)", fontsize=11, fontweight="bold", color="#1E293B")
    ax1.set_title("硬體異常實證：0 kWh 不是大樓關機，而是閘道器斷訊（以 Sally 辦公樓為例）", fontsize=14, fontweight="bold", color=COLOR_DARK_TEAL, pad=12)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(sub["timestamp"], sub["raw_kwh"], color="#94A3B8", linestyle="--", linewidth=1.4, label="原始讀值（斷線期間誤記為 0 kWh）")
    ax2.plot(sub["timestamp"], sub["clean_kwh"], color=COLOR_MAIN_TEAL, linewidth=2.4, marker="o", markersize=3.5, label="清洗後有效讀值（0 kWh 與暴衝轉為缺漏待查）")
    ax2.axvspan(pd.Timestamp("2017-11-25 20:00:00"), pd.Timestamp("2017-11-27 11:00:00"), color="#FEE2E2", alpha=0.45, label="假性 0 kWh 斷訊區間（共 40 小時）")
    ax2.set_ylim(-15, 220)
    ax2.set_ylabel("正常尺度放大 (kWh)", fontsize=11, fontweight="bold", color="#1E293B")
    ax2.set_xlabel("時間（2017 年 11 月）", fontsize=11, fontweight="bold", color="#1E293B")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=9.5, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_hardware_spike_proof.png"), dpi=300)
    plt.close(fig)


def plot_fig2_zero_breakdown(zero_df: pd.DataFrame) -> None:
    """圖 2：成果一：19,146 筆 0 kWh 紀錄拆解橫條圖（留足左側標籤邊界並避免缺字符號）。"""
    fig = plt.figure(figsize=(11.8, 5.5), facecolor="white")
    ax = fig.add_axes([0.23, 0.14, 0.41, 0.71])
    ax_card = fig.add_axes([0.66, 0.14, 0.31, 0.71])

    labels = [
        "長期連續歸零 (超過48h)\n電表長期離線或停用待查",
        "短暫通訊瞬斷 (48h以內)\n前後皆為正常負載",
        "恢復後緊接回補暴衝\n鐵證：斷訊時大樓仍在耗電",
    ]
    pcts = [
        float(zero_df.iloc[2]["占全部0_kWh比例(%)"]),
        float(zero_df.iloc[1]["占全部0_kWh比例(%)"]),
        float(zero_df.iloc[0]["占全部0_kWh比例(%)"]),
    ]
    cnts = [
        int(zero_df.iloc[2]["筆數"]),
        int(zero_df.iloc[1]["筆數"]),
        int(zero_df.iloc[0]["筆數"]),
    ]
    colors = ["#475569", COLOR_MAIN_TEAL, COLOR_ALERT_RED]

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, pcts, height=0.50, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_xlim(0, 80)
    ax.set_xlabel("占全部 0 kWh 紀錄比例 (%)", fontsize=11, color="#475569")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, pct, cnt in zip(bars, pcts, cnts):
        ax.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%（{cnt:,} 筆）",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
        )

    ax_card.axis("off")
    rect = plt.Rectangle((0.02, 0.04), 0.96, 0.92, facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=1.5, transform=ax_card.transAxes)
    ax_card.add_patch(rect)
    direct_glitch_pct = pcts[1] + pcts[2]
    direct_glitch_cnt = cnts[1] + cnts[2]
    total_z = sum(cnts)

    ax_card.text(0.08, 0.72, f"{direct_glitch_pct:.1f}%", fontsize=38, fontweight="bold", color=COLOR_ALERT_RED, transform=ax_card.transAxes)
    ax_card.text(
        0.08,
        0.42,
        f"共 {direct_glitch_cnt:,} 筆 0 kWh 紀錄\n可直接由前後時序證實為\n「閘道器掉包或斷訊回補」！",
        fontsize=12,
        fontweight="bold",
        color="#1E293B",
        linespacing=1.45,
        transform=ax_card.transAxes,
    )
    ax_card.text(
        0.08,
        0.13,
        f"分母：{total_z:,} 筆 0 kWh（17 棟正常基載皆 5 kWh 以上）\n其餘 54.2% 為跨日長期離線，亦須交由人工確認。",
        fontsize=9.8,
        color="#475569",
        linespacing=1.45,
        transform=ax_card.transAxes,
    )

    fig.suptitle("成果一：看到 0 kWh 不能直接寫「已關機節能」，近半數為明確通訊瞬斷", fontsize=15, fontweight="bold", color=COLOR_DARK_TEAL, y=0.95)
    plt.savefig(os.path.join(FIG_DIR, "fig2_zero_kwh_breakdown.png"), dpi=300)
    plt.close(fig)


def plot_fig3_model_comparison(comp_df: pd.DataFrame, meta_json: dict) -> None:
    """圖 3：成果二：測試集平均精確率 AP 與固定門檻指標比較圖（明確設定表格欄寬防裁切）。"""
    fig = plt.figure(figsize=(11.8, 5.6), facecolor="white")
    ax = fig.add_axes([0.08, 0.13, 0.44, 0.71])
    ax_right = fig.add_axes([0.55, 0.10, 0.42, 0.76])

    short_names = ["簡單經驗規則", "邏輯迴歸", "隨機森林", "梯度提升樹"]
    aps = comp_df["測試集_AP"].values
    bar_colors = ["#64748B", "#0D9488", "#0F766E", COLOR_DARK_TEAL]

    x = np.arange(len(short_names))
    bars = ax.bar(x, aps, width=0.52, color=bar_colors)
    ax.axhline(meta_json["random_ap_baseline"], color=COLOR_ALERT_RED, linestyle="--", linewidth=1.3, label=f"亂猜基準 AP ({meta_json['random_ap_baseline']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_ylim(0, max(aps) * 1.18)
    ax.set_ylabel("平均精確率 AP（測試集，越高越好）", fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_title("未來 3 小時高耗電超標排序能力 (AP)", fontsize=12.5, fontweight="bold", color=COLOR_DARK_TEAL, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=9.5)

    for bar, val in zip(bars, aps):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=12, fontweight="bold", color="#0F172A")

    ax_right.axis("off")
    rule_row = comp_df.iloc[0]
    gbr_row = comp_df.iloc[3]

    table_data = [
        ["固定門檻後評估指標", "經驗規則", "梯度提升樹"],
        ["提醒精確率 (Precision)", f"{rule_row['測試集_精確率_Precision(%)']:.1f}%", f"{gbr_row['測試集_精確率_Precision(%)']:.1f}%"],
        ["超標召回率 (Recall)", f"{rule_row['測試集_召回率_Recall(%)']:.1f}%", f"{gbr_row['測試集_召回率_Recall(%)']:.1f}%"],
        ["綜合表現 (F1-score)", f"{rule_row['測試集_F1']:.3f}", f"{gbr_row['測試集_F1']:.3f}"],
    ]
    tbl = ax_right.table(
        cellText=table_data[1:],
        colLabels=table_data[0],
        colWidths=[0.48, 0.26, 0.26],
        bbox=[0.0, 0.46, 1.0, 0.48],
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r == 0:
            cell.set_facecolor(COLOR_DARK_TEAL)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#F8FAFC" if r % 2 == 1 else "white")
            if c == 2:
                cell.get_text().set_weight("bold")
                cell.get_text().set_color(COLOR_DARK_TEAL)

    warn_rect = plt.Rectangle((0.0, 0.13), 1.0, 0.27, facecolor=COLOR_WARN_BG, edgecolor="#FECACA", linewidth=1.5, transform=ax_right.transAxes)
    ax_right.add_patch(warn_rect)
    fp_rate = 100.0 - float(gbr_row["測試集_精確率_Precision(%)"])
    ax_right.text(
        0.04,
        0.265,
        f"使用界線：最佳模型精確率 {gbr_row['測試集_精確率_Precision(%)']:.1f}%（仍有約 {fp_rate:.0f}% 誤報），\n所以只能提醒機電人員優先巡查，絕對不能自動切斷空調！",
        fontsize=10.5,
        fontweight="bold",
        color=COLOR_ALERT_RED,
        va="center",
        linespacing=1.45,
        transform=ax_right.transAxes,
    )

    ci_l, ci_h = meta_json["ap_diff_gbr_vs_rule_ci95"]
    ax_right.text(
        0.0,
        0.03,
        f"註：AP 差距 95% 信賴區間 +{ci_l:.3f} ~ +{ci_h:.3f}（以天為區塊重抽 300 次）。",
        fontsize=9.5,
        color="#475569",
        transform=ax_right.transAxes,
    )

    fig.suptitle("成果二：結合歷史負載與氣溫變化，梯度提升樹顯著優於簡單經驗規則", fontsize=15, fontweight="bold", color=COLOR_DARK_TEAL, y=0.95)
    plt.savefig(os.path.join(FIG_DIR, "fig3_model_ap_comparison.png"), dpi=300)
    plt.close(fig)


def plot_fig4_topk_coverage(topk_df: pd.DataFrame, meta_json: dict) -> None:
    """圖 4：成果三：每次只挑 3 棟優先巡查之涵蓋率比較（雙行 X 軸標籤避免重疊）。"""
    fig = plt.figure(figsize=(11.5, 5.5), facecolor="white")
    ax = fig.add_axes([0.08, 0.15, 0.50, 0.69])
    ax_card = fig.add_axes([0.61, 0.15, 0.36, 0.69])

    x_labels = ["隨機\n挑 3 棟", "簡單經驗規則\n挑 3 棟", "隨機森林\n挑 3 棟", "梯度提升樹\n挑 3 棟"]
    covs = topk_df["超標涵蓋率(%)"].values
    cnts = topk_df["涵蓋未來3小時超標次數"].values
    colors = ["#94A3B8", "#64748B", "#0F766E", COLOR_DARK_TEAL]

    x = np.arange(len(x_labels))
    bars = ax.bar(x, covs, width=0.50, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10.8, fontweight="bold", color="#1E293B")
    ax.set_ylim(0, 82)
    ax.set_ylabel("未來 3 小時超標事件涵蓋率 (%)", fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_title(f"測試期間 {meta_json['n_test_eval_hours']:,} 個整點，每次只挑前 3 棟巡查", fontsize=12.5, fontweight="bold", color=COLOR_DARK_TEAL, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, val, c in zip(bars, covs, cnts):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%\n({c:,}次)", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#0F172A")

    ax_card.axis("off")
    rect = plt.Rectangle((0.02, 0.04), 0.96, 0.92, facecolor=COLOR_CARD_BG, edgecolor="#A7F3D0", linewidth=1.5, transform=ax_card.transAxes)
    ax_card.add_patch(rect)

    rule_hits = int(cnts[1])
    gbr_hits = int(cnts[3])
    extra_hits = gbr_hits - rule_hits
    diff_pct = float(covs[3] - covs[1])
    total_ev = int(meta_json["total_test_surge_events"])

    ax_card.text(0.08, 0.73, f"+{extra_hits:,} 次預警", fontsize=30, fontweight="bold", color=COLOR_DARK_TEAL, transform=ax_card.transAxes)
    ax_card.text(
        0.08,
        0.42,
        f"全測試期 {total_ev:,} 次超標事件中：\n• 簡單規則挑 3 棟抓到 {rule_hits:,} 次 ({covs[1]:.1f}%)\n• 梯度提升樹挑 3 棟抓到 {gbr_hits:,} 次 ({covs[3]:.1f}%)",
        fontsize=11.2,
        fontweight="bold",
        color="#1E293B",
        linespacing=1.5,
        transform=ax_card.transAxes,
    )
    ax_card.text(
        0.08,
        0.13,
        f"實務結論：氣溫驟升時模型能提前抓出空調負載爬升，\n比只看當下負載比例的簡單規則多攔截 {diff_pct:.1f} 個百分點。",
        fontsize=9.8,
        color="#065F46",
        linespacing=1.45,
        transform=ax_card.transAxes,
    )

    fig.suptitle("成果三：人力受限只巡 3 棟樓時，機器學習模型涵蓋近 68% 即將超標事件", fontsize=15, fontweight="bold", color=COLOR_DARK_TEAL, y=0.95)
    plt.savefig(os.path.join(FIG_DIR, "fig4_top3_patrol_coverage.png"), dpi=300)
    plt.close(fig)


def plot_fig5_patrol_card(card_df: pd.DataFrame, meta_json: dict) -> None:
    """圖 5：真實時間點《園區大樓每日機電巡檢優先表》輸出視覺化（致敬範例第 10 頁）。"""
    fig, ax = plt.subplots(figsize=(12.5, 7.6), facecolor="white")
    ax.axis("off")

    ts_str = meta_json["example_timestamp"]
    temp_c = meta_json["example_outdoor_temp_c"]
    ax.text(
        0.0,
        0.965,
        f"應用實際輸出：園區 17 棟辦公樓機電巡檢優先表（{ts_str}，戶外氣溫 {temp_c}°C）",
        fontsize=15,
        fontweight="bold",
        color=COLOR_DARK_TEAL,
        transform=ax.transAxes,
    )

    disp_cols = ["大樓代號", "當下電表讀值", "高耗電警戒線", "系統狀態判讀", "建議處置", "未來3小時超標風險", "事後真實核對"]
    cell_text = card_df[disp_cols].values.tolist()
    col_widths = [0.09, 0.11, 0.11, 0.21, 0.15, 0.13, 0.20]

    tbl = ax.table(cellText=cell_text, colLabels=disp_cols, colWidths=col_widths, bbox=[0.0, 0.09, 1.0, 0.84], cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)

    fp_blds = []
    hit_blds = []
    for _, row in card_df.iterrows():
        if row["建議處置"] == "優先巡查 ★":
            if "誤報" in row["事後真實核對"]:
                fp_blds.append(row["大樓代號"])
            elif "命中" in row["事後真實核對"]:
                hit_blds.append(row["大樓代號"])

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r == 0:
            cell.set_facecolor(COLOR_DARK_TEAL)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            row_action = card_df.iloc[r - 1]["建議處置"]
            row_post = card_df.iloc[r - 1]["事後真實核對"]
            if row_action == "優先巡查 ★":
                cell.set_facecolor("#ECFDF5")
                if c == 4:
                    cell.get_text().set_weight("bold")
                    cell.get_text().set_color(COLOR_DARK_TEAL)
                if c == 6 and "誤報" in row_post:
                    cell.get_text().set_color(COLOR_ALERT_RED)
                    cell.get_text().set_weight("bold")
            elif "超標" in card_df.iloc[r - 1]["未來3小時超標風險"]:
                cell.set_facecolor("#FFFBEB")
                if c in (4, 5):
                    cell.get_text().set_color(COLOR_AMBER)
                    cell.get_text().set_weight("bold")
            elif "無法計算" in card_df.iloc[r - 1]["未來3小時超標風險"]:
                cell.set_facecolor("#FEF2F2")
                if c in (3, 4):
                    cell.get_text().set_color(COLOR_ALERT_RED)
                    cell.get_text().set_weight("bold")
            else:
                cell.set_facecolor("white" if r % 2 == 1 else "#F8FAFC")

    hit_str = "、".join(hit_blds) if hit_blds else "無"
    fp_str = "、".join(fp_blds) if fp_blds else "無"
    ax.text(
        0.0,
        0.025,
        f"事後核對：優先巡查 ★ 的 3 棟中，{hit_str} 在未來 3 小時內確實突破高耗電警戒線（命中）；但 {fp_str} 未超標，屬於誤報（只作巡查建議、不自動斷電）。",
        fontsize=10.8,
        fontweight="bold",
        color=COLOR_ALERT_RED,
        transform=ax.transAxes,
    )

    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_patrol_card_preview.png"), dpi=300)
    plt.close(fig)


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)

    panel_df = pd.read_csv(os.path.join(PROC_DIR, "bull_office_cleaned.csv"))
    zero_df = pd.read_csv(os.path.join(TABLE_DIR, "zero_kwh_breakdown.csv"))
    comp_df = pd.read_csv(os.path.join(TABLE_DIR, "model_comparison.csv"))
    topk_df = pd.read_csv(os.path.join(TABLE_DIR, "topk_patrol_coverage.csv"))
    card_df = pd.read_csv(os.path.join(TABLE_DIR, "patrol_priority_card_example.csv"))
    with open(os.path.join(TABLE_DIR, "evaluation_metadata.json"), "r", encoding="utf-8") as f:
        meta_json = json.load(f)

    plot_fig1_hardware_proof(panel_df)
    plot_fig2_zero_breakdown(zero_df)
    plot_fig3_model_comparison(comp_df, meta_json)
    plot_fig4_topk_coverage(topk_df, meta_json)
    plot_fig5_patrol_card(card_df, meta_json)

    print("=== 5 張高解析度簡報圖表（300 DPI）已全數重新輸出並修正版面 ===")


if __name__ == "__main__":
    main()
