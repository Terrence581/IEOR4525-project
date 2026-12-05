"""运行 Step 5：检查 bid 是否系统性地高于 ask。在仓库根目录运行：

    python check_bid_ask.py

读取 data/clean 中的 bid、ask 两张表（要先运行 python -m src.preprocess），
打印每个资产的统计表，并存为 outputs/data_checks/bid_ask_check.csv。
"""

import logging

import pandas as pd

import config as cfg
from src import preprocess

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
pd.set_option("display.width", 200)

tables = preprocess.loadCleanTables()
summary = preprocess.checkBidAsk(tables["bid"], tables["ask"])

cfg.DATA_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
summary.to_csv(cfg.DATA_CHECKS_DIR / "bid_ask_check.csv", index=False)

print(summary.to_string(index=False))
total = summary[["minutes_compared", "crossed", "locked"]].sum()
print(
    f"all assets: {total['minutes_compared']} minutes compared, "
    f"{total['crossed']} crossed, {total['locked']} locked"
)
