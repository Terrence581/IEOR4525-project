"""在所有原始文件上检查 Step 3（交易时段 + 合并）。在仓库根目录运行：

python check_merge.py
"""

import logging

import pandas as pd

import config as cfg
from src import preprocess

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
pd.set_option("display.width", 200)

results = []
for path in sorted(cfg.RAW_DIR.glob("*.csv")):
    blocks = preprocess.readBlocks(path)
    merged = preprocess.mergeBlocks(blocks)
    results.append(preprocess.checkMerge(blocks, merged))

summary = pd.DataFrame(results)
print(summary.to_string())
print("total rows:", summary["rows"].sum())

# 看一个资产合并后的表
example = preprocess.mergeBlocks(preprocess.readBlocks(cfg.RAW_DIR / "TSLA.csv"))
print(example.columns.tolist())
print(example.head(3).to_string())
