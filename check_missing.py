"""Run the Step 4b missing-minute diagnostics.

Run from the project root, after python -m src.preprocess:

    python check_missing.py

Reads the three tables in data/clean, prints the six diagnostic tables, and
saves them as CSV files in outputs/data_checks/.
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
