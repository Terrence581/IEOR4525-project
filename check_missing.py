"""运行 Step 4b 的缺失分钟诊断。在仓库根目录运行：

    python check_missing.py

读取 data/clean 中的三张表（要先运行 python -m src.preprocess），
打印六张表，并存成 CSV 文件放在 outputs/data_checks/。
"""

import logging

import pandas as pd

import config as cfg
from src import preprocess

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

marketData = preprocess.loadCleanData()
tables = preprocess.diagnoseMissing(marketData)
preprocess.saveDiagnostics(tables)

for name, table in tables.items():
    print(f"\n=== {name} ===")
    print(table.to_string(index=False))
print(f"\ntables saved to {cfg.DATA_CHECKS_DIR}")
