"""Check the Step 4c fill of missing minutes.

Run from the project root, after python -m src.preprocess:

    python check_fill.py

Reads the three tables in data/clean, prints how missing minutes were treated
by asset and block, and saves outputs/data_checks/fill_summary.csv.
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
