# -*- coding: utf-8 -*-
"""
01_prepare_data.py
功能：準備公開物聯網資料集 Building Data Genome Project 2 (BDG2, CC BY 4.0)
擷取 Site Bull 園區全部 17 棟行政辦公大樓（primaryspaceusage == 'Office'）之：
1. 原始逐時智慧電表資料（bull_office_electricity_raw.csv）
2. 原始園區逐時氣象感測資料（bull_weather_raw.csv）
3. 原始建築基本屬性資料（bull_office_metadata_raw.csv）

支援兩種模式：
- 預設：若 data/raw/ 已存在原始子集 CSV，直接驗證檔案完整性；若存在 data/full_cache/ 則自動擷取。
- 加上 --download 參數：直接從官方 GitHub LFS 公開網址下載原始檔案並重新擷取。
"""

import argparse
import os
import sys
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CACHE_DIR = os.path.join(BASE_DIR, "data", "full_cache")

OFFICIAL_URLS = {
    "metadata.csv": "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/metadata/metadata.csv",
    "weather.csv": "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/weather/weather.csv",
    "electricity.csv": "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/meters/raw/electricity.csv",
}

TARGET_SITE = "Bull"
TARGET_USAGE = "Office"


def download_file(url: str, dest_path: str) -> None:
    """從官方公開網址串流下載原始 CSV 檔案。"""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    print(f"[下載中] {url} -> {dest_path}")
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"[完成] 已儲存 {dest_path} ({os.path.getsize(dest_path):,} bytes)")


def extract_bull_office_raw(force_download: bool = False) -> None:
    """擷取未經任何人工修改的 Site Bull 辦公大樓原始資料表。"""
    os.makedirs(RAW_DIR, exist_ok=True)

    out_meta = os.path.join(RAW_DIR, "bull_office_metadata_raw.csv")
    out_weather = os.path.join(RAW_DIR, "bull_weather_raw.csv")
    out_elec = os.path.join(RAW_DIR, "bull_office_electricity_raw.csv")

    if not force_download and all(os.path.exists(p) for p in (out_meta, out_weather, out_elec)):
        meta_df = pd.read_csv(out_meta)
        weather_df = pd.read_csv(out_weather)
        elec_df = pd.read_csv(out_elec)
        print("[檢查通過] data/raw/ 原始資料檔已就緒：")
        print(f"  - 建築基本資料：{len(meta_df)} 棟大樓")
        print(f"  - 原始電表資料：{len(elec_df):,} 列 × {len(elec_df.columns) - 1} 棟 = {len(elec_df) * (len(elec_df.columns) - 1):,} 筆讀值")
        print(f"  - 原始氣象資料：{len(weather_df):,} 列")
        return

    # 確保完整來源檔存在（由本機快取或網路下載）
    for fname, url in OFFICIAL_URLS.items():
        cpath = os.path.join(CACHE_DIR, fname)
        if force_download or not os.path.exists(cpath):
            download_file(url, cpath)

    print("[擷取中] 正在從 BDG2 原始總表篩選 Site Bull 全部 Office 建築...")
    meta_full = pd.read_csv(os.path.join(CACHE_DIR, "metadata.csv"))
    elec_full = pd.read_csv(os.path.join(CACHE_DIR, "electricity.csv"))
    weather_full = pd.read_csv(os.path.join(CACHE_DIR, "weather.csv"))

    # 保留原始欄位與原始紀錄（不做任何清洗或改值）
    elec_blds = set(elec_full.columns) - {"timestamp"}
    meta_sub = meta_full[
        (meta_full["site_id"] == TARGET_SITE)
        & (meta_full["primaryspaceusage"] == TARGET_USAGE)
        & (meta_full["building_id"].isin(elec_blds))
    ].copy()
    meta_sub = meta_sub.sort_values("building_id").reset_index(drop=True)

    blds = list(meta_sub["building_id"])
    elec_sub = elec_full[["timestamp"] + blds].copy()
    weather_sub = weather_full[weather_full["site_id"] == TARGET_SITE].copy()

    meta_sub.to_csv(out_meta, index=False, encoding="utf-8-sig")
    elec_sub.to_csv(out_elec, index=False, encoding="utf-8-sig")
    weather_sub.to_csv(out_weather, index=False, encoding="utf-8-sig")

    print("[擷取完成] 已輸出原始子集至 data/raw/：")
    print(f"  - {out_meta} ({len(meta_sub)} 棟)")
    print(f"  - {out_elec} ({len(elec_sub):,} 列 × {len(blds)} 棟 = {len(elec_sub)*len(blds):,} 筆)")
    print(f"  - {out_weather} ({len(weather_sub):,} 列)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="準備 BDG2 Site Bull 辦公大樓公開資料集")
    parser.add_argument("--download", action="store_true", help="強制從官方 GitHub LFS 重新下載原始檔案")
    args = parser.parse_args()
    extract_bull_office_raw(force_download=args.download)
