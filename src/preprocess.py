"""Data preparation (project spec Section 3).

This part: read the trade, bid and ask blocks of each raw file and make
their timestamps consistent (one format, one time zone).
Column names follow the team interface in README.md: `asset`, `timestamp`.
"""

import logging
from pathlib import Path

import pandas as pd

import config as cfg

logger = logging.getLogger(__name__)

# The raw files write timestamps in two ways (checked on all 17 files):
#   13 files:                "2021-02-01 09:30:00"
#   AMZN, NFLX, NKE, TSLA:   "1/4/21 9:30"  (no leading zeros)
ISO_FORMAT = "%Y-%m-%d %H:%M:%S"
US_FORMAT = "%m/%d/%y %H:%M"

# Layout of a raw file: 3 blocks side by side, 8 columns each,
# with one empty column between blocks. Rows 0-3 are headers.
BLOCK_NAMES = {"Trade": "trd", "Bid": "bid", "Ask": "ask"}
COLUMN_NAMES = {
    "Dates": "timestamp",
    "Open": "open",
    "Close": "close",
    "High": "high",
    "Low": "low",
    "Value": "value",
    "Volume": "volume",
    "Number Ticks": "ticks",
}
BLOCK_WIDTH = 8
HEADER_ROW = 3
FIRST_DATA_ROW = 4

# Checked by hand: the "#NAME?" first row of NFLX's trade block is the
# 2021-02-01 09:30 bar (its volume, prices and the 09:30 quotes all match).
TIMESTAMP_FIXES = {("NFLX", "trd"): "2021-02-01 09:30:00"}


def describeTimeFormats(dateText: pd.Series) -> pd.Series:
    """Count the timestamp "shapes" in a column (every digit becomes 9).

    Used to check which formats exist before parsing.
    """
    shapes = dateText.str.replace(r"\d", "9", regex=True)
    return shapes.value_counts()


def parseBarTimes(dateText: pd.Series) -> pd.Series:
    """Turn timestamp text in either raw format into datetimes.

    Text that matches neither format (e.g. Excel's "#NAME?") becomes NaT.
    """
    isIso = dateText.str.contains("-", regex=False)

    isoTimes = pd.to_datetime(dateText[isIso], format=ISO_FORMAT, errors="coerce")
    usTimes = pd.to_datetime(dateText[~isIso], format=US_FORMAT, errors="coerce")

    # put the two parts back in the original row order
    barTimes = pd.concat([isoTimes, usTimes]).reindex(dateText.index)
    return barTimes


def readBlocks(path: Path) -> dict[str, pd.DataFrame]:
    """Read one raw file and return its trade, bid and ask blocks.

    Each block is cut out and cleaned on its own, because the blocks have
    different lengths. Timestamps confirmed by hand (TIMESTAMP_FIXES) are
    filled in first; rows whose timestamp still cannot be read are dropped,
    and every timestamp is rounded down to its minute.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys "trd", "bid", "ask". Columns: asset, timestamp, open, close,
        high, low, value, volume, ticks. `timestamp` is New York time and
        marks the start of the one-minute bar.
    """
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    asset = path.stem

    blocks = {}
    for startCol in range(raw.shape[1]):
        if raw.iat[HEADER_ROW, startCol] != "Dates":
            continue
        blockName = BLOCK_NAMES[raw.iat[0, startCol + 1]]
        endCol = startCol + BLOCK_WIDTH

        block = raw.iloc[FIRST_DATA_ROW:, startCol:endCol].copy()
        block.columns = raw.iloc[HEADER_ROW, startCol:endCol].tolist()
        block = block.rename(columns=COLUMN_NAMES)

        # shorter blocks are padded with empty rows at the bottom
        block = block[block["timestamp"] != ""]

        if (asset, blockName) in TIMESTAMP_FIXES:
            fixedTime = TIMESTAMP_FIXES[(asset, blockName)]
            block["timestamp"] = block["timestamp"].replace("#NAME?", fixedTime)
            logger.info(
                "%s %s: set the '#NAME?' timestamp to %s (checked by hand)",
                asset,
                blockName,
                fixedTime,
            )

        dateText = block["timestamp"]
        block["timestamp"] = parseBarTimes(dateText)
        badRows = block["timestamp"].isna()
        if badRows.any():
            badText = dateText[badRows].unique().tolist()
            logger.warning(
                "%s %s: dropped %d row(s) with unreadable timestamp %s",
                asset,
                blockName,
                badRows.sum(),
                badText,
            )
        block = block[~badRows]

        # On each file's first day, 9 files stamp their bid/ask bars hh:mm:01
        # instead of hh:mm:00. A bar is labeled by its start minute, so round
        # down; otherwise these bars would not match the trade bars later.
        offMinute = block["timestamp"].dt.second != 0
        if offMinute.any():
            logger.info(
                "%s %s: moved %d bar(s) from hh:mm:ss to hh:mm:00",
                asset,
                blockName,
                offMinute.sum(),
            )
        block["timestamp"] = block["timestamp"].dt.floor("min")

        for col in ["open", "close", "high", "low", "value", "volume", "ticks"]:
            block[col] = pd.to_numeric(block[col])

        block = addTimeZone(block)
        block.insert(0, "asset", asset)
        blocks[blockName] = block.reset_index(drop=True)

    return blocks


def addTimeZone(block: pd.DataFrame) -> pd.DataFrame:
    """Mark `timestamp` as New York time. Nothing is converted.

    The raw times are already New York local time: the first trade bar of
    every day is 09:30 both before and after the daylight-saving switch on
    2021-03-14. Raw UTC times would jump from 14:30 to 13:30 instead.
    """
    out = block.copy()
    out["timestamp"] = out["timestamp"].dt.tz_localize(cfg.TIMEZONE)
    return out


def checkBarTimes(blocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per block with checks that the timestamps are consistent."""
    rows = []
    for blockName, block in blocks.items():
        times = block["timestamp"]

        # only the trade block is expected to start at 09:30 every day
        daysNotAt0930 = None
        if blockName == "trd":
            firstBarOfDay = times.groupby(times.dt.date).min()
            daysNotAt0930 = (firstBarOfDay.dt.strftime("%H:%M") != "09:30").sum()

        rows.append(
            {
                "asset": block["asset"].iloc[0],
                "block": blockName,
                "rows": len(block),
                "first": times.min(),
                "last": times.max(),
                "zeroSeconds": (times.dt.second == 0).all(),
                "increasing": times.is_monotonic_increasing,
                "duplicates": times.duplicated().sum(),
                "daysNotAt0930": daysNotAt0930,
            }
        )
    return pd.DataFrame(rows)
