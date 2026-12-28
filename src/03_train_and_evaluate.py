# -*- coding: utf-8 -*-
"""
03_train_and_evaluate.py
功能：嚴格依時間先後切分訓練集、驗證集、測試集，比較「簡單經驗規則（Baseline）」與三種機器學習模型。
預測任務：針對「當下正常運作（未超標且讀值有效）」的辦公大樓，預測「未來 3 小時內是否會突破高耗電警戒線」。
同時評估實務資源限制：「機電人員每次只能優先巡查前 3 棟大樓（Top-3）」之超標事件涵蓋率，
並輸出一份真實測試時間點之《園區大樓每日機電巡檢優先表》（含事後真實核對與誤報標註）。
"""

import os

os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
TABLE_DIR = os.path.join(BASE_DIR, "results", "tables")


def build_features(panel_df: pd.DataFrame) -> pd.DataFrame:
    """逐棟建立嚴格僅使用過去與當下資訊之時序與氣象特徵（零未來洩漏）。"""
    panel_df = panel_df.copy()
    panel_df["timestamp"] = pd.to_datetime(panel_df["timestamp"])
    panel_df = panel_df.sort_values(["building_id", "timestamp"]).reset_index(drop=True)

    blds = sorted(panel_df["building_id"].unique())
    b_map = {b: idx for idx, b in enumerate(blds)}

    frames = []
    for b, grp in panel_df.groupby("building_id", sort=True):
        g = grp.sort_values("timestamp").copy()
        s = g["clean_kwh"]
        th = g["alarm_threshold_kwh"]

        is_alarm = (s > th).astype(float)
        is_alarm[s.isna()] = np.nan

        # 預測目標：未來 3 小時內（t+1, t+2, t+3）任一小時突破警戒門檻
        f1 = is_alarm.shift(-1)
        f2 = is_alarm.shift(-2)
        f3 = is_alarm.shift(-3)
        fut_any = pd.concat([f1, f2, f3], axis=1).max(axis=1, skipna=True)
        fut_max_kwh = pd.concat([s.shift(-1), s.shift(-2), s.shift(-3)], axis=1).max(axis=1, skipna=True)

        norm_s = s / th
        g["b_idx"] = b_map[b]
        g["log_sqm"] = np.log1p(g["sqm"])
        g["curr_alarm"] = is_alarm
        g["target_3h"] = fut_any
        g["future_3h_max_kwh"] = fut_max_kwh

        # 歷史用電特徵（全數僅看 t 與 t 以前）
        g["load_ratio_curr"] = norm_s
        g["load_ratio_lag1"] = norm_s.shift(1)
        g["load_ratio_lag2"] = norm_s.shift(2)
        g["load_ratio_lag24"] = norm_s.shift(24)
        g["load_diff_1h"] = norm_s - norm_s.shift(1)
        g["load_mean_6h"] = norm_s.rolling(6, min_periods=1).mean()
        g["load_max_6h"] = norm_s.rolling(6, min_periods=1).max()
        g["load_mean_24h"] = norm_s.rolling(24, min_periods=1).mean()
        g["alarm_cnt_6h"] = is_alarm.rolling(6, min_periods=1).sum()
        g["alarm_cnt_24h"] = is_alarm.rolling(24, min_periods=1).sum()
        g["alarm_lag24"] = is_alarm.shift(24)
        g["valid_cnt_24h"] = s.notna().rolling(24, min_periods=1).sum()

        # 氣象與時間週期特徵（全數僅看 t 與 t 以前）
        temp = g["airTemperature"]
        g["temp_diff_3h"] = temp - temp.shift(3)
        g["temp_max_24h"] = temp.rolling(24, min_periods=1).max()
        g["hour"] = g["timestamp"].dt.hour
        g["dayofweek"] = g["timestamp"].dt.dayofweek
        g["is_weekend"] = (g["dayofweek"] >= 5).astype(int)

        frames.append(g)

    return pd.concat(frames, ignore_index=True)


def day_block_bootstrap_ap_diff(df_te: pd.DataFrame, y_col: str, ml_col: str, rule_col: str, n_boot: int = 300) -> tuple:
    """以『天』為區塊單位重抽 300 次，估計模型與經驗規則在測試集 AP 差距之 95% 信賴區間。"""
    rng = np.random.default_rng(42)
    temp = df_te[[y_col, ml_col, rule_col]].copy()
    temp["day"] = df_te["timestamp"].dt.floor("D")
    day_groups = [grp for _, grp in temp.groupby("day")]
    n_days = len(day_groups)

    diffs = []
    for _ in range(n_boot):
        sampled_idx = rng.integers(0, n_days, size=n_days)
        boot_df = pd.concat([day_groups[i] for i in sampled_idx], ignore_index=True)
        if boot_df[y_col].sum() == 0:
            continue
        ap_ml = average_precision_score(boot_df[y_col], boot_df[ml_col])
        ap_rule = average_precision_score(boot_df[y_col], boot_df[rule_col])
        diffs.append(ap_ml - ap_rule)

    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


def select_example_timestamp(full_test_panel: pd.DataFrame, scored_test: pd.DataFrame, best_model_col: str) -> pd.Timestamp:
    """
    挑選測試集中具代表性之真實交班/巡檢整點：
    條件：
    1. 當下同時存在「已超標告警中」或「0 kWh 斷訊/缺漏」大樓，展現系統多狀態判讀能力；
    2. 在「目前正常」大樓中挑出前 3 棟優先巡查（Top-3 ★），其中既有真實命中（未來 3 小時真的超標），
       也誠實包含誤報案例（未來 3 小時未超標），完全符合誠實工程揭露原則。
    """
    scored_map = scored_test.set_index(["timestamp", "building_id"])
    # 優先檢視白班 09:00~15:00 交班/尖峰前巡檢時段
    candidate_hours = sorted(scored_test[scored_test["timestamp"].dt.hour.isin([9, 10, 11, 13, 14])]["timestamp"].unique())

    best_ts = None
    best_score = -1

    for ts in candidate_hours:
        sub_all = full_test_panel[full_test_panel["timestamp"] == ts]
        sub_elig = scored_test[scored_test["timestamp"] == ts]
        if len(sub_elig) < 10:
            continue

        top3 = sub_elig.nlargest(3, best_model_col)
        hits = int(top3["target_3h"].sum())
        fps = 3 - hits
        # 希望 Top-3 中有 1~2 棟命中、1~2 棟誤報（誠實呈現誤報與命中並存）
        if hits not in (1, 2):
            continue

        n_active_alarm = int((sub_all["status_tag"] == "高耗電超標").sum())
        n_short_zero = int(sub_all["status_tag"].isin(["0kWh_恢復後回補暴衝", "0kWh_短暫通訊瞬斷", "原始缺漏(NaN)"]).sum())
        n_long_zero = int((sub_all["status_tag"] == "0kWh_長期離線或停用").sum())

        # 計分：同時具備短暫斷訊/缺漏 + 已超標 + 長期離線者最能完整展示各種處置邏輯
        diversity_score = (n_short_zero > 0) * 10 + (n_active_alarm > 0) * 5 + (n_long_zero > 0) * 2 + hits
        if diversity_score > best_score:
            best_score = diversity_score
            best_ts = ts

    if best_ts is None:
        best_ts = candidate_hours[0]
    return pd.Timestamp(best_ts)


def main() -> None:
    os.makedirs(TABLE_DIR, exist_ok=True)

    panel_df = pd.read_csv(os.path.join(PROC_DIR, "bull_office_cleaned.csv"))
    feat_df = build_features(panel_df)

    feature_cols = [
        "load_ratio_curr",
        "load_ratio_lag1",
        "load_ratio_lag2",
        "load_ratio_lag24",
        "load_diff_1h",
        "load_mean_6h",
        "load_max_6h",
        "load_mean_24h",
        "alarm_cnt_6h",
        "alarm_cnt_24h",
        "alarm_lag24",
        "valid_cnt_24h",
        "airTemperature",
        "temp_diff_3h",
        "temp_max_24h",
        "dewTemperature",
        "windSpeed",
        "hour",
        "dayofweek",
        "is_weekend",
        "log_sqm",
        "b_idx",
    ]

    # 僅針對「現在正常運作（讀值有效且未超標）」之大樓預測未來 3 小時是否超標（留 24h 前置期計算 lag24）
    eligible = feat_df[
        feat_df["clean_kwh"].notna()
        & (feat_df["curr_alarm"] == 0)
        & feat_df["target_3h"].notna()
        & (feat_df["timestamp"] >= "2016-01-02 00:00:00")
    ].copy()

    # 嚴格依時間先後切分（禁止隨機切分！）
    train_df = eligible[eligible["timestamp"] <= "2016-12-31 23:00:00"].copy()
    val_df = eligible[(eligible["timestamp"] >= "2017-01-01 00:00:00") & (eligible["timestamp"] <= "2017-04-30 23:00:00")].copy()
    test_df = eligible[eligible["timestamp"] >= "2017-05-01 00:00:00"].copy()

    # 僅用訓練集的中位數填補極少數殘餘歷史特徵空值（零洩漏）
    train_medians = {}
    for col in feature_cols:
        m_val = float(train_df[col].median())
        train_medians[col] = m_val
        train_df[col] = train_df[col].fillna(m_val)
        val_df[col] = val_df[col].fillna(m_val)
        test_df[col] = test_df[col].fillna(m_val)

    # 輸出切分摘要表（對應範例第 7 頁）
    split_summary = pd.DataFrame(
        [
            {
                "資料切分（嚴格依時間）": "訓練集（學習模型參數與基準門檻）",
                "期間": "2016/01–2016/12",
                "有效正常樣本數": len(train_df),
                "未來3小時超標筆數": int(train_df["target_3h"].sum()),
                "超標比例(%)": round(float(train_df["target_3h"].mean() * 100), 2),
            },
            {
                "資料切分（嚴格依時間）": "驗證集（選模型與決定預警門檻）",
                "期間": "2017/01–2017/04",
                "有效正常樣本數": len(val_df),
                "未來3小時超標筆數": int(val_df["target_3h"].sum()),
                "超標比例(%)": round(float(val_df["target_3h"].mean() * 100), 2),
            },
            {
                "資料切分（嚴格依時間）": "測試集（鎖定參數，只用來最終打分數）",
                "期間": "2017/05–2017/12",
                "有效正常樣本數": len(test_df),
                "未來3小時超標筆數": int(test_df["target_3h"].sum()),
                "超標比例(%)": round(float(test_df["target_3h"].mean() * 100), 2),
            },
        ]
    )
    split_summary.to_csv(os.path.join(TABLE_DIR, "split_summary.csv"), index=False, encoding="utf-8-sig")

    # 設計務實且公平的「簡單經驗規則（Baseline）」：
    # 二元提醒規則：當下負載已達警戒線 90% 以上，或（當下達 80% 以上且昨日同時段曾超標）
    # 排序分數（用於挑前 3 棟巡查）：當下負載占警戒線比例 + 0.15 * 昨日同時段是否超標
    for d in (train_df, val_df, test_df):
        d["pred_rule_bin"] = (
            (d["load_ratio_curr"] >= 0.90) | ((d["load_ratio_curr"] >= 0.80) & (d["alarm_lag24"] == 1))
        ).astype(int)
        d["pred_rule_score"] = d["load_ratio_curr"] + 0.15 * d["alarm_lag24"]

    X_tr, y_tr = train_df[feature_cols], train_df["target_3h"].values
    X_va, y_va = val_df[feature_cols], val_df["target_3h"].values
    X_te, y_te = test_df[feature_cols], test_df["target_3h"].values

    models = {
        "邏輯迴歸 (Logistic Regression)": (
            "pred_lr",
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=600, random_state=42)),
        ),
        "隨機森林 (Random Forest)": (
            "pred_rf",
            RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=20, n_jobs=-1, random_state=42),
        ),
        "梯度提升樹 (Gradient Boosting)": (
            "pred_gbr",
            HistGradientBoostingClassifier(max_iter=150, max_depth=6, min_samples_leaf=30, random_state=42),
        ),
    }

    comp_rows = [
        {
            "方法名稱": "簡單經驗規則 (Baseline)",
            "驗證集_AP": round(float(average_precision_score(y_va, val_df["pred_rule_score"])), 3),
            "驗證集最佳門檻": "負載>=90% 或 (>=80%且昨日超標)",
            "測試集_AP": round(float(average_precision_score(y_te, test_df["pred_rule_score"])), 3),
            "測試集_精確率_Precision(%)": round(float(precision_score(y_te, test_df["pred_rule_bin"]) * 100), 1),
            "測試集_召回率_Recall(%)": round(float(recall_score(y_te, test_df["pred_rule_bin"]) * 100), 1),
            "測試集_F1": round(float(f1_score(y_te, test_df["pred_rule_bin"])), 3),
        }
    ]

    thresholds_selected = {}
    for disp_name, (col_name, clf) in models.items():
        clf.fit(X_tr, y_tr)
        p_va = clf.predict_proba(X_va)[:, 1]
        p_te = clf.predict_proba(X_te)[:, 1]
        val_df[col_name] = p_va
        test_df[col_name] = p_te

        # 僅在「驗證集」搜尋使 F1 最高之預警機率門檻（防測試集洩漏）
        best_th, best_val_f1 = 0.5, -1.0
        for th in np.linspace(0.10, 0.65, 56):
            f1_v = f1_score(y_va, (p_va >= th).astype(int))
            if f1_v > best_val_f1:
                best_val_f1 = f1_v
                best_th = float(round(th, 2))
        thresholds_selected[col_name] = best_th

        yhat_te = (p_te >= best_th).astype(int)
        comp_rows.append(
            {
                "方法名稱": disp_name,
                "驗證集_AP": round(float(average_precision_score(y_va, p_va)), 3),
                "驗證集最佳門檻": f"{best_th:.2f}",
                "測試集_AP": round(float(average_precision_score(y_te, p_te)), 3),
                "測試集_精確率_Precision(%)": round(float(precision_score(y_te, yhat_te) * 100), 1),
                "測試集_召回率_Recall(%)": round(float(recall_score(y_te, yhat_te) * 100), 1),
                "測試集_F1": round(float(f1_score(y_te, yhat_te)), 3),
            }
        )

    ci_low, ci_high = day_block_bootstrap_ap_diff(test_df, "target_3h", "pred_gbr", "pred_rule_score", n_boot=300)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(TABLE_DIR, "model_comparison.csv"), index=False, encoding="utf-8-sig")

    # 評估資源受限情境：每次交班/整點只挑風險最高前 3 棟正常大樓優先巡查（Top-3）
    k_patrol = 3
    n_eval_hours = 0
    total_surge_events = 0
    hits_random = 0
    hits_rule = 0
    hits_rf = 0
    hits_gbr = 0

    for ts, grp in test_df.groupby("timestamp"):
        if len(grp) < k_patrol:
            continue
        n_eval_hours += 1
        total_surge_events += int(grp["target_3h"].sum())
        seed_val = int(ts.value // 10**9) % (2**31)
        hits_random += int(grp.sample(n=k_patrol, random_state=seed_val)["target_3h"].sum())
        hits_rule += int(grp.nlargest(k_patrol, "pred_rule_score")["target_3h"].sum())
        hits_rf += int(grp.nlargest(k_patrol, "pred_rf")["target_3h"].sum())
        hits_gbr += int(grp.nlargest(k_patrol, "pred_gbr")["target_3h"].sum())

    topk_df = pd.DataFrame(
        [
            {
                "巡查挑選策略（每次挑 3 棟）": "隨機挑 3 棟",
                "涵蓋未來3小時超標次數": hits_random,
                "總超標次數": total_surge_events,
                "超標涵蓋率(%)": round(hits_random / total_surge_events * 100, 1),
            },
            {
                "巡查挑選策略（每次挑 3 棟）": "簡單經驗規則挑 3 棟",
                "涵蓋未來3小時超標次數": hits_rule,
                "總超標次數": total_surge_events,
                "超標涵蓋率(%)": round(hits_rule / total_surge_events * 100, 1),
            },
            {
                "巡查挑選策略（每次挑 3 棟）": "隨機森林挑 3 棟",
                "涵蓋未來3小時超標次數": hits_rf,
                "總超標次數": total_surge_events,
                "超標涵蓋率(%)": round(hits_rf / total_surge_events * 100, 1),
            },
            {
                "巡查挑選策略（每次挑 3 棟）": "梯度提升樹挑 3 棟",
                "涵蓋未來3小時超標次數": hits_gbr,
                "總超標次數": total_surge_events,
                "超標涵蓋率(%)": round(hits_gbr / total_surge_events * 100, 1),
            },
        ]
    )
    topk_df.to_csv(os.path.join(TABLE_DIR, "topk_patrol_coverage.csv"), index=False, encoding="utf-8-sig")

    # 產出真實測試時間點之《園區大樓每日機電巡檢優先表》（含全部 17 棟狀態與事後真實核對）
    full_test_panel = feat_df[feat_df["timestamp"] >= "2017-05-01 00:00:00"].copy()
    ex_ts = select_example_timestamp(full_test_panel, test_df, "pred_gbr")

    sub_all = full_test_panel[full_test_panel["timestamp"] == ex_ts].sort_values("building_id").copy()
    sub_scored = test_df[test_df["timestamp"] == ex_ts].set_index("building_id")
    top3_blds = set(sub_scored.nlargest(3, "pred_gbr").index)

    card_rows = []
    for _, row in sub_all.iterrows():
        b = row["building_id"]
        short_name = b.replace("Bull_office_", "")
        raw_v = row["raw_kwh"]
        th_v = row["alarm_threshold_kwh"]
        st = row["status_tag"]
        fut_max = row["future_3h_max_kwh"]

        if pd.isna(raw_v):
            kwh_disp = "—"
        else:
            kwh_disp = f"{raw_v:.0f} kWh"

        if b in sub_scored.index:
            prob = float(sub_scored.loc[b, "pred_gbr"])
            actual_surge = int(sub_scored.loc[b, "target_3h"])
            risk_disp = f"{prob * 100:.1f}%"
            sys_read = f"正常運作（占警戒線 {raw_v/th_v*100:.0f}%）"
            if b in top3_blds:
                action = "優先巡查 ★"
                post_check = (
                    f"命中（未來3h最高 {fut_max:.0f} kWh > 警戒 {th_v:.0f}）"
                    if actual_surge == 1
                    else f"誤報（未來3h最高 {fut_max:.0f} kWh，未超標）"
                )
            else:
                action = "照常監控"
                post_check = (
                    f"漏抓（未來3h最高 {fut_max:.0f} kWh > 警戒 {th_v:.0f}）"
                    if actual_surge == 1
                    else "正常未超標"
                )
        else:
            if st == "高耗電超標":
                sys_read = f"已超警戒線（>{th_v:.0f} kWh）"
                action = "現場查核空調/需量"
                risk_disp = "超標告警中"
                post_check = "當下已處於高耗電狀態"
            elif st in ("0kWh_恢復後回補暴衝", "0kWh_短暫通訊瞬斷"):
                sys_read = "0 kWh（疑似電表通訊瞬斷）"
                action = "請人工查核電表/閘道器"
                risk_disp = "無法計算"
                post_check = "確認為通訊掉包，非關機節能"
            elif st == "0kWh_長期離線或停用":
                sys_read = "0 kWh（長期連續歸零）"
                action = "請人工確認停用或斷線"
                risk_disp = "無法計算"
                post_check = "電表持續離線無讀值"
            elif st == "回補暴衝離群值":
                sys_read = "讀值異常暴衝（疑似斷訊回補）"
                action = "請查核電表暫存器"
                risk_disp = "無法計算"
                post_check = "通訊恢復累積值一次回補"
            else:
                sys_read = "資料缺漏"
                action = "請人工確認"
                risk_disp = "無法計算"
                post_check = "缺漏時段不自動推估"

        card_rows.append(
            {
                "大樓代號": short_name,
                "原始編號": b,
                "當下電表讀值": kwh_disp,
                "高耗電警戒線": f"{th_v:.0f} kWh",
                "系統狀態判讀": sys_read,
                "建議處置": action,
                "未來3小時超標風險": risk_disp,
                "事後真實核對": post_check,
            }
        )

    card_df = pd.DataFrame(card_rows)
    card_df.to_csv(os.path.join(TABLE_DIR, "patrol_priority_card_example.csv"), index=False, encoding="utf-8-sig")

    # 儲存實驗統計中繼 JSON 供繪圖與報告精確引用
    metrics_meta = {
        "random_ap_baseline": round(float(test_df["target_3h"].mean()), 3),
        "ap_diff_gbr_vs_rule_ci95": [round(ci_low, 3), round(ci_high, 3)],
        "n_test_eval_hours": n_eval_hours,
        "total_test_surge_events": total_surge_events,
        "example_timestamp": ex_ts.strftime("%Y-%m-%d %H:%M"),
        "example_outdoor_temp_c": round(float(sub_all["airTemperature"].iloc[0]), 1),
        "best_gbr_threshold": thresholds_selected["pred_gbr"],
    }
    with open(os.path.join(TABLE_DIR, "evaluation_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_meta, f, ensure_ascii=False, indent=2)

    print("=== 模型訓練與嚴格時間切分評估完成 ===")
    print("\n[切分摘要]")
    print(split_summary.to_string(index=False))
    print("\n[模型比較（測試集）]")
    print(comp_df.to_string(index=False))
    print(f"梯度提升樹 vs 經驗規則 AP 差距 95% 信賴區間（以天重抽 300 次）：{ci_low:.3f} ~ {ci_high:.3f}")
    print(f"\n[每次只挑 3 棟巡查（測試期間 {n_eval_hours:,} 個整點）]")
    print(topk_df.to_string(index=False))
    print(f"\n[應用輸出範例時間點：{metrics_meta['example_timestamp']}（戶外氣溫 {metrics_meta['example_outdoor_temp_c']}°C）]")
    print(card_df[["大樓代號", "當下電表讀值", "高耗電警戒線", "系統狀態判讀", "建議處置", "未來3小時超標風險", "事後真實核對"]].to_string(index=False))


if __name__ == "__main__":
    main()
