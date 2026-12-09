"""Check Step 3 (regular hours and the three-block merge) on every raw file.

Run from the project root:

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

# Show one asset's merged table.
example = preprocess.mergeBlocks(preprocess.readBlocks(cfg.RAW_DIR / "TSLA.csv"))
print(example.columns.tolist())
print(example.head(3).to_string())
