# 0 kWh 就是關機節能嗎？——用公開智慧電表與氣象資料做園區大樓機電巡檢助手

本專案為物聯網課程期末報告之完整可重跑實作，嚴格遵循課程「六段結構與配分標準」，從公開物聯網資料庫擷取、零洩漏（Leak-free）資料清洗、硬體異常推論、嚴格時間切分建模、與簡單經驗規則公平比較，最終產出實務可用的**《園區大樓每日機電巡檢優先表》**。

---

## 一、公開資料來源與授權
- **資料集名稱**：Building Data Genome Project 2 (BDG2)
- **文獻出處**：Miller, C. et al. (2020). *The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition*. Nature Scientific Data, 7, 368.
- **公開授權**：**CC BY 4.0**（Creative Commons Attribution 4.0 International，可合法公開重製、改作與學術發表）
- **分析範圍**：`Site Bull` 園區全部 **17 棟行政辦公大樓（`primaryspaceusage == 'Office'`）**，期間 `2016/01/01 00:00` 至 `2017/12/31 23:00`（共 24 個月、17,544 個小時時間格、**298,248 筆**原始逐時電表紀錄 + **17,529 筆**園區氣象站紀錄）。

---

## 二、專案目錄結構
```text
物聯網期末/
├── README.md                          # 專案說明、重跑步驟與結果檔案索引
├── requirements.txt                   # Python 套件需求清單
├── run_all.py                         # 一鍵端到端重跑腳本（資料檢查 -> 清洗 -> 建模 -> 圖表）
├── src/
│   ├── 01_prepare_data.py             # 驗證本地原始 CSV 或加 --download 從官方 GitHub LFS 自動下載擷取
│   ├── 02_clean_and_eda.py            # 零洩漏資料清洗、電表回補暴衝與 0 kWh 斷訊診斷
│   ├── 03_train_and_evaluate.py       # 嚴格時間切分、經驗規則 vs 3 種 ML 模型、區塊重抽 95% CI、Top-3 巡查評估
│   └── 04_generate_outputs.py         # 產出 5 張 300 DPI 繁體中文簡報圖表與巡檢卡預覽圖
├── data/
│   ├── raw/                           # 未經修改之 Site Bull 17 棟辦公樓原始電表、氣象與建築屬性 CSV
│   └── processed/                     # 清洗後面板資料與僅由 2016 訓練期計算之門檻參數表
└── results/
    ├── tables/                        # 全部結構化結果檔（CSV / JSON）
    ├── figures/                       # 5 張 300 DPI 高解析度簡報圖表（PNG）
    └── presentation_outline.md        # 12 分鐘報告 + 3 分鐘問答之六段式簡報大綱與逐頁講稿
```

---

## 三、如何一鍵重跑（Reproducibility）

### 1. 安裝相依套件
```bash
pip install -r requirements.txt
```

### 2. 執行完整流水線（預設使用 `data/raw/` 已附帶之公開原始子集，約 80 秒跑完）
```bash
python run_all.py
```

### 3. （選用）強制從官方 GitHub LFS 公開網址重新下載原始總表並重跑
```bash
python run_all.py --download
```

---

## 四、核心產出結果檔對照表

| 檔案路徑 | 對應課程評分段落 | 內容說明 |
| :--- | :--- | :--- |
| `results/tables/cleaning_report.csv` | 3. 資料清洗 (20%) | 離群暴衝（119 筆）、假性 0 kWh（19,146 筆）、空白缺漏（495 筆）、氣象缺格（15 小時）、Metadata 大小寫不一致等具體筆數與處理方式 |
| `results/tables/zero_kwh_breakdown.csv` | 3. 資料清洗 / 成果一 | 拆解 19,146 筆 `0 kWh`：19.2% 恢復後緊接回補暴衝、26.6% 短暫瞬斷、54.2% 長期離線 |
| `results/tables/split_summary.csv` | 4. 建模 (20%) | 嚴格時間切分：訓練（2016 全年）、驗證（2017/01–04）、測試（2017/05–12）筆數與超標率 |
| `results/tables/model_comparison.csv` | 4. 建模 / 成果二 | 簡單經驗規則 vs 邏輯迴歸、隨機森林、梯度提升樹之 AP、Precision、Recall、F1 |
| `results/tables/topk_patrol_coverage.csv` | 5. 應用與成果 (20%) | 每次只挑 3 棟優先巡查（Top-3）在 5,786 個測試整點下之超標事件涵蓋率比較 |
| `results/tables/patrol_priority_card_example.csv` | 5. 應用與成果 (20%) | 真實測試時間點（`2017-05-26 14:00`）17 棟大樓完整巡檢卡與事後命中／誤報核對 |
| `results/figures/fig1` ~ `fig5` | 簡報視覺圖表 | 5 張 300 DPI 繁體中文高解析度比較圖與巡檢優先表視覺圖 |
| `results/presentation_outline.md` | 簡報與口頭報告 | 符合 12 分鐘報告、3 分鐘問答之逐頁核心文字、圖表配置與講稿重點 |
