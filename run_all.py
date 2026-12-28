# -*- coding: utf-8 -*-
"""
run_all.py
一鍵重跑腳本：依序執行資料準備 -> 零洩漏資料清洗 -> 時間切分建模與經驗規則比較 -> 圖表與巡檢報表輸出。
使用方式：
  python run_all.py              # 使用 data/raw/ 現有公開原始子集直接重跑（離線可執行）
  python run_all.py --download   # 從官方 GitHub LFS 重新下載原始檔案後重跑
"""

import argparse
import os
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")


def run_step(script_name: str, extra_args: list = None) -> None:
    script_path = os.path.join(SRC_DIR, script_name)
    cmd = [sys.executable, script_path] + (extra_args or [])
    print(f"\n{'=' * 70}\n[執行步驟] {' '.join(cmd)}\n{'=' * 70}")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[耗時] {script_name} 完成（{time.time() - t0:.1f} 秒）")


def main() -> None:
    parser = argparse.ArgumentParser(description="一鍵重跑園區智慧電表巡檢助手專題完整流程")
    parser.add_argument("--download", action="store_true", help="強制從官方 BDG2 GitHub 重新下載原始資料")
    args = parser.parse_args()

    t_start = time.time()
    run_step("01_prepare_data.py", ["--download"] if args.download else [])
    run_step("02_clean_and_eda.py")
    run_step("03_train_and_evaluate.py")
    run_step("04_generate_outputs.py")
    print(f"\n[全部完成] 端到端重跑成功！總耗時：{time.time() - t_start:.1f} 秒。")


if __name__ == "__main__":
    main()
