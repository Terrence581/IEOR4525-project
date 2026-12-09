"""Report timestamp spellings and bar-time checks for every raw CSV.

Run from the project root:

    python check_timestamps.py
"""

import logging

import pandas as pd

from config import RAW_DIR
from src import preprocess

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
pd.set_option("display.width", 200)

# 1. Which timestamp spellings appear, before parsing.
for path in sorted(RAW_DIR.glob("*.csv")):
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    for col in [0, 9, 18]:
        dateText = raw.iloc[4:, col]
        dateText = dateText[dateText != ""]
        shapes = preprocess.describeTimeFormats(dateText)
        print(path.stem, raw.iat[0, col + 1], shapes.to_dict())

# 2. Parse every file, then check the timestamps.
summaries = []
for path in sorted(RAW_DIR.glob("*.csv")):
    blocks = preprocess.readBlocks(path)
    summaries.append(preprocess.checkBarTimes(blocks))
summary = pd.concat(summaries, ignore_index=True)
print(summary.to_string())
print("rows per block:", summary.groupby("block")["rows"].sum().to_dict())
