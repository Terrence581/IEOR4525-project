"""Step 5: check whether bid is systematically above ask.

Run from the project root, after python -m src.preprocess:

    python check_bid_ask.py

Reads the bid and ask tables in data/clean, prints one row per asset, and
saves outputs/data_checks/bid_ask_check.csv.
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
