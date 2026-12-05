"""检查 Step 4c（填充缺失分钟）。在仓库根目录运行：

    python check_fill.py

读取 data/clean 中的三张表（要先运行 python -m src.preprocess），
按资产和数据块打印缺失分钟的处理情况，并把这张表存为
outputs/data_checks/fill_summary.csv。
"""

import logging

import pandas as pd

import config as cfg
from src import preprocess

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
pd.set_option("display.width", 200)

marketData = preprocess.loadCleanData()
summary = preprocess.summarizeFill(marketData)

cfg.DATA_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
summary.to_csv(cfg.DATA_CHECKS_DIR / "fill_summary.csv", index=False)

print(f"MAX_FILL_MINUTES = {cfg.MAX_FILL_MINUTES}")
print(summary.to_string(index=False))
print(
    summary.groupby("block")[
        ["missing", "filled", "over_fill_limit", "no_earlier_bar", "unknown"]
    ].sum()
)
print(f"table: {marketData.shape[0]} rows x {marketData.shape[1]} columns")
