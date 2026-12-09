"""Build the three clean minute tables.

Seventeen Bloomberg files become one trade table, one bid table, and one ask
table, saved as data/clean/trades.parquet, bids.parquet, and asks.parquet
(paths in config.py). The three tables have the same (asset, timestamp) rows.
Each has nine columns: asset, timestamp, and the block fields open, high, low,
close, value, volume, and ticks. Saved names have no block prefix (close, not
trd_close), matching src/features.py. Inside this module the combined table
keeps the prefixes; they are removed on save and restored on read.

Each raw file is processed in this order:
    Step 1   readBlocks         split the file into trade, bid, and ask
    Step 2   readBlocks         add the asset and parse timestamps (two formats,
                                "#NAME?" rows, floor to the minute, New York)
    Step 4a  dropDuplicateBars  keep one bar per (asset, timestamp) in each block;
                                this runs before Step 3 because the merge needs unique keys
    Step 3   mergeBlocks        keep 09:30-15:59 and merge the three blocks onto
                                the full minute grid (390 rows per session)
    Step 4b  addMissingFlags    mark minutes with no bar; diagnoseMissing answers
                                six questions about those minutes and does not fill them
    Step 4c  fillMissingBars    set missing value, volume, and ticks to 0; fill a
                                missing price with the previous real close of the day,
                                for at most cfg.MAX_FILL_MINUTES minutes (0 leaves prices empty)
    Step 5   checkBidAsk        check whether bid is systematically above ask;
                                this only checks, and is run with python check_bid_ask.py


From the project root:
    python -m src.preprocess
The three checks below read data/clean and require that command first.
Their tables are written to outputs/data_checks/:
    python check_missing.py     Step 4b missing-minute diagnostics
    python check_fill.py        Step 4c fill summary
    python check_bid_ask.py     Step 5 bid/ask check
"""

import logging
from pathlib import Path

import pandas as pd

import config as cfg

logger = logging.getLogger(__name__)


# =============================================================================
# Raw-file layout
# =============================================================================

# Two timestamp spellings appear in the 17 files:
#   13 files:                 "2021-02-01 09:30:00"
#   AMZN, NFLX, NKE, TSLA:    "1/4/21 9:30" (no zero padding)
ISO_FORMAT = "%Y-%m-%d %H:%M:%S"
US_FORMAT = "%m/%d/%y %H:%M"

# Three blocks sit side by side. Each block is 8 columns, with one empty
# column between blocks. Rows 0-3 are the header.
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
FIELDS = ["open", "high", "low", "close", "value", "volume", "ticks"]
BLOCKS = ["trd", "bid", "ask"]
BLOCK_WIDTH = 8
HEADER_ROW = 3
FIRST_DATA_ROW = 4

# Checked by hand: the "#NAME?" in the first NFLX trade row is the
# 2021-02-01 09:30 bar. Its volume and prices match the 09:30 quotes.
TIMESTAMP_FIXES = {("NFLX", "trd"): "2021-02-01 09:30:00"}


# =============================================================================
# Steps 1 and 2: read one file, add the asset, and parse timestamps
# =============================================================================


def describeTimeFormats(dateText: pd.Series) -> pd.Series:
    """Count timestamp spellings after replacing every digit with 9.

    Used to see the formats before parsing.
    """
    shapes = dateText.str.replace(r"\d", "9", regex=True)
    return shapes.value_counts()


def parseBarTimes(dateText: pd.Series) -> pd.Series:
    """Parse the two raw timestamp spellings into datetimes.

    Text that matches neither spelling, such as Excel "#NAME?", becomes NaT.
    """
    isIso = dateText.str.contains("-", regex=False)

    isoTimes = pd.to_datetime(dateText[isIso], format=ISO_FORMAT, errors="coerce")
    usTimes = pd.to_datetime(dateText[~isIso], format=US_FORMAT, errors="coerce")

    # Put the two pieces back in the original row order.
    barTimes = pd.concat([isoTimes, usTimes]).reindex(dateText.index)
    return barTimes


def addTimeZone(block: pd.DataFrame) -> pd.DataFrame:
    """Label `timestamp` as New York time without converting the clock.

    The raw clock is already New York local time: the first trade bar of every
    day is 09:30 both before and after the 2021-03-14 daylight-saving change.
    A UTC clock would jump from 14:30 to 13:30.
    """
    out = block.copy()
    out["timestamp"] = out["timestamp"].dt.tz_localize(cfg.TIMEZONE)
    return out


def readBlocks(path: Path) -> dict[str, pd.DataFrame]:
    """Run Steps 1 and 2 on one raw file.

    The three blocks have different lengths, so each is cut out and cleaned on
    its own. Hand-checked timestamps in TIMESTAMP_FIXES are filled first. Rows
    whose timestamp still cannot be read are dropped. Every timestamp is floored
    to the minute.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys are "trd", "bid", and "ask". Columns are asset, timestamp, open,
        close, high, low, value, volume, and ticks. `timestamp` is New York
        time and marks the start of the one-minute bar.
    """
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    asset = path.stem

    blocks = {}
    for startCol in range(raw.shape[1]):
        if raw.iat[HEADER_ROW, startCol] != "Dates":
            continue
        blockName = BLOCK_NAMES[raw.iat[0, startCol + 1]]
        endCol = startCol + BLOCK_WIDTH

        # ---- Step 1: cut out this block and make a clean table ----
        block = raw.iloc[FIRST_DATA_ROW:, startCol:endCol].copy()
        block.columns = raw.iloc[HEADER_ROW, startCol:endCol].tolist()
        block = block.rename(columns=COLUMN_NAMES)

        # A shorter block is padded with blank rows. Drop those rows.
        block = block[block["timestamp"] != ""]

        for col in FIELDS:
            block[col] = pd.to_numeric(block[col])

        # ---- Step 2: parse timestamps and add the asset name ----
        # Fill the hand-checked timestamp first (see TIMESTAMP_FIXES).
        if (asset, blockName) in TIMESTAMP_FIXES:
            fixedTime = TIMESTAMP_FIXES[(asset, blockName)]
            block["timestamp"] = block["timestamp"].replace("#NAME?", fixedTime)
            logger.info(
                "%s %s: set the '#NAME?' timestamp to %s (checked by hand)",
                asset,
                blockName,
                fixedTime,
            )

        # Parse both spellings and drop rows that are still unreadable.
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

        # On the first day, nine files label bid and ask bars as hh:mm:01
        # rather than hh:mm:00. A bar is named by its start minute, so floor
        # it; otherwise it will not match the trade bar.
        offMinute = block["timestamp"].dt.second != 0
        if offMinute.any():
            logger.info(
                "%s %s: moved %d bar(s) from hh:mm:ss to hh:mm:00",
                asset,
                blockName,
                offMinute.sum(),
            )
        block["timestamp"] = block["timestamp"].dt.floor("min")

        block = addTimeZone(block)
        block.insert(0, "asset", asset)
        blocks[blockName] = block.reset_index(drop=True)

    return blocks


def checkBarTimes(blocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Step 2 check: one row per block, summarizing the timestamps."""
    rows = []
    for blockName, block in blocks.items():
        times = block["timestamp"]

        # Only the trade block should open at 09:30 every day.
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


# =============================================================================
# Step 3: keep regular trading hours and merge the three blocks
# =============================================================================


def filterTradingHours(block: pd.DataFrame) -> pd.DataFrame:
    """Keep bars whose start is between cfg.RTH_START and cfg.RTH_END, inclusive."""
    clock = block["timestamp"].dt.strftime("%H:%M")
    inHours = (clock >= cfg.RTH_START) & (clock <= cfg.RTH_END)
    return block[inHours].reset_index(drop=True)


def buildMinuteGrid(trd: pd.DataFrame) -> pd.DataFrame:
    """List every regular-hours minute on each day that has trade data.

    Returns
    -------
    pd.DataFrame
        Columns are asset and timestamp, with 390 rows per session.
    """
    asset = trd["asset"].iloc[0]
    days = trd["timestamp"].dt.normalize().unique()

    # Offsets from midnight: 09:30, 09:31, ..., 15:59.
    start = pd.Timedelta(cfg.RTH_START + ":00")
    end = pd.Timedelta(cfg.RTH_END + ":00")
    minutes = pd.timedelta_range(start, end, freq="min")

    pieces = []
    for day in days:
        pieces.append(pd.DataFrame({"asset": asset, "timestamp": day + minutes}))
    return pd.concat(pieces, ignore_index=True)


def mergeBlocks(blocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Step 3 for one asset: merge its three blocks onto the full minute grid.

    Every regular-hours minute of each session is present. A block with no bar
    in a minute has NaN in its seven fields; Step 4 diagnoses those minutes.
    Block columns are prefixed, as in trd_close, bid_close, and ask_close.

    Returns
    -------
    pd.DataFrame
        Columns are asset, timestamp, trd_*, bid_*, and ask_*. One row per
        minute, sorted by timestamp.
    """
    merged = buildMinuteGrid(filterTradingHours(blocks["trd"]))

    for blockName in BLOCKS:
        block = filterTradingHours(blocks[blockName])
        # Fields stay in open, high, low, close, value, volume, ticks order.
        block = block[["asset", "timestamp"] + FIELDS]
        newNames = {field: f"{blockName}_{field}" for field in FIELDS}
        block = block.rename(columns=newNames)
        merged = merged.merge(
            block, on=["asset", "timestamp"], how="left", validate="one_to_one"
        )

    return merged


def checkMerge(blocks: dict[str, pd.DataFrame], merged: pd.DataFrame) -> dict:
    """Step 3 check: grid size, unique keys, and whether any bar was dropped."""
    rowsPerDay = merged.groupby(merged["timestamp"].dt.normalize()).size()
    result = {
        "asset": merged["asset"].iloc[0],
        "days": len(rowsPerDay),
        "rows": len(merged),
        "rowsPerDay": sorted(rowsPerDay.unique().tolist()),
        "uniqueKeys": not merged.duplicated(cfg.ID_COLUMNS).any(),
    }
    for blockName in BLOCKS:
        barsInHours = len(filterTradingHours(blocks[blockName]))
        barsMatched = merged[f"{blockName}_close"].notna().sum()
        result[f"{blockName}Lost"] = barsInHours - barsMatched
        result[f"{blockName}Missing"] = round(1 - barsMatched / len(merged), 4)
    return result


# =============================================================================
# Step 4a: drop duplicate observations
# =============================================================================


def dropDuplicateBars(block: pd.DataFrame, blockName: str) -> pd.DataFrame:
    """Keep one bar per (asset, timestamp) inside a block.

    An exact copy, equal in every column, is dropped and logged at INFO. Two
    different bars in the same minute are a data problem: the first is kept,
    and the minutes are listed in a warning for a later look.
    """
    sameMinute = block.duplicated(cfg.ID_COLUMNS, keep="first")
    exactCopy = block.duplicated(keep="first")
    conflicting = sameMinute & ~exactCopy

    asset = block["asset"].iloc[0]
    if exactCopy.any():
        logger.info(
            "%s %s: dropped %d exact duplicate bar(s)",
            asset,
            blockName,
            exactCopy.sum(),
        )
    if conflicting.any():
        times = block.loc[conflicting, "timestamp"].dt.strftime("%Y-%m-%d %H:%M")
        logger.warning(
            "%s %s: %d minute(s) had different bars, kept the first: %s",
            asset,
            blockName,
            conflicting.sum(),
            times.tolist(),
        )
    return block[~sameMinute].reset_index(drop=True)


# =============================================================================
# Step 4b: diagnose missing minutes
# =============================================================================


def addMissingFlags(merged: pd.DataFrame) -> pd.DataFrame:
    """Mark missing minutes with trd_missing, bid_missing, and ask_missing.

    A flag is True when that block has no bar in the minute. The seven fields
    of a block are always missing together, so `close` is enough. The flags
    stay in the table so a later fill can still tell which values were original.
    """
    out = merged.copy()
    for blockName in BLOCKS:
        out[f"{blockName}_missing"] = out[f"{blockName}_close"].isna()
    return out


def allBlocksMissing(marketData: pd.DataFrame) -> pd.Series:
    """True when trade, bid, and ask all have no bar in the minute."""
    return (
        marketData["trd_missing"]
        & marketData["bid_missing"]
        & marketData["ask_missing"]
    )


def summarizeMissing(marketData: pd.DataFrame) -> pd.DataFrame:
    """Question 1: missing minutes and missing share by asset and block."""
    byAsset = marketData.groupby("asset")
    table = pd.DataFrame({"minutes": byAsset.size()})
    for blockName in BLOCKS:
        flag = f"{blockName}_missing"
        table[f"{blockName}_missing_minutes"] = byAsset[flag].sum()
        table[f"{blockName}_missing_share"] = byAsset[flag].mean().round(4)

    allMissing = allBlocksMissing(marketData)
    table["all_missing_minutes"] = allMissing.groupby(marketData["asset"]).sum()
    return table.reset_index()


def findMissingRuns(marketData: pd.DataFrame, missing: pd.Series) -> pd.DataFrame:
    """Question 2: every run of consecutive missing minutes, by asset and day.

    `missing` is a True/False column of marketData, for example trd_missing.
    position is "between" when data exists on both sides, "dayStart" when the
    gap opens the session, "dayEnd" when it runs through the close, or
    "wholeDay" when the whole session is missing.
    """
    day = marketData["timestamp"].dt.date
    previous = missing.groupby([marketData["asset"], day]).shift()
    # Start a new run when the missing flag changes or the asset-day changes.
    runId = (missing != previous).cumsum()

    missingRows = marketData.loc[missing, ["asset", "timestamp"]]
    runs = missingRows.groupby(runId[missing]).agg(
        asset=("asset", "first"),
        start=("timestamp", "first"),
        end=("timestamp", "last"),
        length=("timestamp", "size"),
    )

    startsAtOpen = runs["start"].dt.strftime("%H:%M") == cfg.RTH_START
    endsAtClose = runs["end"].dt.strftime("%H:%M") == cfg.RTH_END
    runs["position"] = "between"
    runs.loc[startsAtOpen, "position"] = "dayStart"
    runs.loc[endsAtClose, "position"] = "dayEnd"
    runs.loc[startsAtOpen & endsAtClose, "position"] = "wholeDay"
    return runs.reset_index(drop=True)


def summarizeGaps(runs: pd.DataFrame, assets: list[str]) -> pd.DataFrame:
    """Question 2 summary: how long the gaps between trades are, by asset.

    Also records the missing minutes at the open and at the close.
    """
    between = runs[runs["position"] == "between"]
    lengths = between.groupby("asset")["length"]
    table = pd.DataFrame(
        {
            "gaps": lengths.size(),
            "median": lengths.median(),
            "p90": lengths.quantile(0.9),
            "max": lengths.max(),
        }
    )

    lengthBand = pd.cut(
        between["length"],
        bins=[0, 1, 4, 9, 29, float("inf")],
        labels=["len_1", "len_2_4", "len_5_9", "len_10_29", "len_30_plus"],
    )
    table = table.join(pd.crosstab(between["asset"], lengthBand))

    for position in ["dayStart", "dayEnd"]:
        atEdge = runs[runs["position"] == position]
        table[f"{position}_minutes"] = atEdge.groupby("asset")["length"].sum()

    table = table.reindex(assets).fillna(0)
    countColumns = [col for col in table.columns if col not in ["median", "p90"]]
    table[countColumns] = table[countColumns].astype(int)
    table.index.name = "asset"
    return table.reset_index()


def missingByTimeOfDay(marketData: pd.DataFrame, blockName: str) -> pd.DataFrame:
    """Question 3: missing share by asset in each 30-minute period.

    Column "10:00" is 10:00-10:29, and "15:30" is 15:30-15:59.
    """
    halfHour = marketData["timestamp"].dt.floor("30min").dt.strftime("%H:%M")
    shares = marketData.groupby(["asset", halfHour])[f"{blockName}_missing"].mean()
    table = shares.unstack().round(4)
    table.columns.name = None
    return table.reset_index()


def findDataOutages(marketData: pd.DataFrame) -> pd.DataFrame:
    """Question 4: minutes when many assets have no bar in any block.

    Lists every minute with at least cfg.OUTAGE_MIN_ASSETS such assets. During
    a data outage, assets that are otherwise almost never missing are affected.
    """
    emptyRows = marketData[allBlocksMissing(marketData)]
    byMinute = emptyRows.groupby("timestamp")["asset"]
    table = pd.DataFrame(
        {
            "n_assets": byMinute.size(),
            "assets": byMinute.apply(sorted).str.join(", "),
        }
    ).reset_index()

    table = table[table["n_assets"] >= cfg.OUTAGE_MIN_ASSETS]
    table = table.sort_values(["n_assets", "timestamp"], ascending=[False, True])
    return table.reset_index(drop=True)


def findMissingDays(marketData: pd.DataFrame) -> pd.DataFrame:
    """Question 5: sessions on which an asset has no data at all.

    Those days are absent from the minute table, so the missing flags cannot
    see them. A day counts as missing when it falls inside the asset's own date
    range and some other asset has data that day.
    """
    dates = marketData["timestamp"].dt.date
    allDays = sorted(set(dates))

    rows = []
    for asset, assetDates in dates.groupby(marketData["asset"]):
        ownDays = set(assetDates)
        firstDay, lastDay = min(ownDays), max(ownDays)
        for day in allDays:
            if firstDay <= day <= lastDay and day not in ownDays:
                rows.append({"asset": asset, "date": day})
    return pd.DataFrame(rows, columns=["asset", "date"])


def findUnusualDayEdges(
    marketData: pd.DataFrame, tradeRuns: pd.DataFrame
) -> pd.DataFrame:
    """Question 6: trade gaps at the open or the close, with context.

    quotes_missing_share is the share of those minutes in which bid and ask
    are also missing. A high share, or the asset's last day in the file, means
    the data were never there (before listing, or a truncated export) rather
    than a quiet market.
    """
    edges = tradeRuns[tradeRuns["position"] != "between"].copy()
    quotesMissing = marketData["bid_missing"] & marketData["ask_missing"]

    shares = []
    for run in edges.itertuples():
        isAsset = marketData["asset"] == run.asset
        inRun = marketData["timestamp"].between(run.start, run.end)
        shares.append(quotesMissing[isAsset & inRun].mean())
    edges["quotes_missing_share"] = [round(share, 4) for share in shares]

    lastDate = marketData.groupby("asset")["timestamp"].max().dt.date
    edges["is_last_date"] = edges["start"].dt.date == edges["asset"].map(lastDate)
    return edges.reset_index(drop=True)


def diagnoseMissing(marketData: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Step 4b: one table for each of the six missing-minute questions."""
    tradeRuns = findMissingRuns(marketData, marketData["trd_missing"])
    assets = sorted(marketData["asset"].unique())
    return {
        "1_missing_by_asset": summarizeMissing(marketData),
        "2_trade_gaps": summarizeGaps(tradeRuns, assets),
        "3_trade_missing_by_time_of_day": missingByTimeOfDay(marketData, "trd"),
        "4_data_outages": findDataOutages(marketData),
        "5_missing_days": findMissingDays(marketData),
        "6_unusual_day_edges": findUnusualDayEdges(marketData, tradeRuns),
    }


def saveDiagnostics(tables: dict[str, pd.DataFrame]) -> None:
    """Write each diagnostic table to a CSV in cfg.DATA_CHECKS_DIR."""
    cfg.DATA_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(cfg.DATA_CHECKS_DIR / f"{name}.csv", index=False)


# =============================================================================
# Step 4c: fill missing minutes
#   - Price fields (open, high, low, close) take the previous real close of the
#     day, for at most cfg.MAX_FILL_MINUTES minutes, and stay missing after that.
#     cfg.MAX_FILL_MINUTES = 0 leaves every price unfilled.
#   - Activity fields (value, volume, ticks) are 0 in every missing minute.
#   - Minutes whose state cannot be judged ("unknown") keep a missing price.
#     Their value, volume, and ticks are also 0. {block}_unknown stays only on
#     the combined table.
# =============================================================================


def checkWholeBars(marketData: pd.DataFrame) -> None:
    """Stop if a minute is missing only some of a block's seven fields.

    Filling that bar from close would hide its real price range, so it needs
    its own treatment. The current files have no such bars.
    """
    for blockName in BLOCKS:
        columns = [f"{blockName}_{field}" for field in FIELDS]
        nMissing = marketData[columns].isna().sum(axis=1)
        partial = (nMissing > 0) & (nMissing < len(FIELDS))
        if partial.any():
            raise ValueError(
                f"{blockName}: {partial.sum()} minute(s) have only some fields "
                "missing; handle them before filling"
            )


def findUnknownMinutes(marketData: pd.DataFrame, blockName: str) -> pd.Series:
    """True when a block has no bar and it is not clear whether the minute traded.

    Three cases, all found in Step 4b:
    - the minute falls in an outage listed in cfg.DATA_OUTAGES;
    - the minute is before the block's first bar in the file (COIN before its
      2021-04-14 listing);
    - the minute is after the block's last bar (the NET, NKE, TSLA, and USX
      exports stop early on their last day).
    """
    missing = marketData[f"{blockName}_missing"]
    times = marketData["timestamp"]

    inOutage = pd.Series(False, index=marketData.index)
    for start, end in cfg.DATA_OUTAGES:
        startTime = pd.Timestamp(start, tz=cfg.TIMEZONE)
        endTime = pd.Timestamp(end, tz=cfg.TIMEZONE)
        inOutage = inOutage | times.between(startTime, endTime)

    realTimes = times.where(~missing)
    firstBar = realTimes.groupby(marketData["asset"]).transform("min")
    lastBar = realTimes.groupby(marketData["asset"]).transform("max")
    outsideData = (times < firstBar) | (times > lastBar)

    return missing & (inOutage | outsideData)


def countMinutesSince(marketData: pd.DataFrame, blockName: str) -> pd.Series:
    """Minutes since the block's previous real bar on the same day.

    A real bar is 0. Minutes before the day's first real bar are missing
    (NaN). The count does not cross the day.
    """
    missing = marketData[f"{blockName}_missing"]
    day = marketData["timestamp"].dt.date

    # Count real bars so far today. Missing rows after a real bar share its
    # count, so the row number inside each (asset, day, count) group is 0 on
    # the real bar and 1, 2, 3, ... on the missing minutes after it.
    barsSoFar = (~missing).astype(int).groupby([marketData["asset"], day]).cumsum()
    minutesSince = marketData.groupby([marketData["asset"], day, barsSoFar]).cumcount()
    return minutesSince.where(barsSoFar > 0)  # no real bar yet today


def fillMissingBars(marketData: pd.DataFrame, blockName: str) -> pd.DataFrame:
    """Run Step 4c on one block (trd, bid, or ask).

    Three columns are added:
    - {block}_minutes_since: minutes since the block's previous real bar today
      (0 on a real bar; missing before the day's first bar);
    - {block}_filled: True when the price was carried forward from an earlier bar;
    - {block}_unknown: True when it is unclear whether the minute traded. Those
      prices are not filled (see findUnknownMinutes).
    A real bar is not changed, and nothing is filled across the day.
    """
    out = marketData.copy()
    missing = out[f"{blockName}_missing"]
    day = out["timestamp"].dt.date
    groups = [out["asset"], day]

    minutesSince = countMinutesSince(out, blockName)
    unknown = findUnknownMinutes(out, blockName)
    lastClose = out[f"{blockName}_close"].groupby(groups).ffill()
    canFill = missing & ~unknown & (minutesSince <= cfg.MAX_FILL_MINUTES)
    for field in ["open", "high", "low", "close"]:
        out.loc[canFill, f"{blockName}_{field}"] = lastClose[canFill]

    # Every missing minute gets 0 for value, volume, and ticks.
    for field in ["value", "volume", "ticks"]:
        out.loc[missing, f"{blockName}_{field}"] = 0.0

    out[f"{blockName}_minutes_since"] = minutesSince
    out[f"{blockName}_filled"] = canFill
    out[f"{blockName}_unknown"] = unknown
    return out


def summarizeFill(marketData: pd.DataFrame) -> pd.DataFrame:
    """Step 4c check: how each block's missing minutes were treated.

    Every missing minute falls in exactly one of four classes:
    - filled: the price was filled;
    - over_fill_limit: more than cfg.MAX_FILL_MINUTES from the previous real
      bar, so the price was not filled (with L = 0, every ordinary no-trade
      minute is in this class);
    - no_earlier_bar: the day has no real bar yet, so the price was not filled;
    - unknown: a minute with no data, whose price is never filled.
    Therefore missing = filled + over_fill_limit + no_earlier_bar + unknown.
    """
    rows = []
    for blockName in BLOCKS:
        missing = marketData[f"{blockName}_missing"]
        filled = marketData[f"{blockName}_filled"]
        unknown = marketData[f"{blockName}_unknown"]
        minutesSince = marketData[f"{blockName}_minutes_since"]
        overLimit = missing & ~unknown & (minutesSince > cfg.MAX_FILL_MINUTES)
        noEarlierBar = missing & ~unknown & minutesSince.isna()

        byAsset = marketData.groupby("asset")
        table = pd.DataFrame(
            {
                "block": blockName,
                "missing": missing.groupby(marketData["asset"]).sum(),
                "filled": filled.groupby(marketData["asset"]).sum(),
                "over_fill_limit": overLimit.groupby(marketData["asset"]).sum(),
                "no_earlier_bar": noEarlierBar.groupby(marketData["asset"]).sum(),
                "unknown": unknown.groupby(marketData["asset"]).sum(),
            }
        )
        table["filled_share"] = (table["filled"] / byAsset.size()).round(4)
        rows.append(table.reset_index())
    return pd.concat(rows, ignore_index=True)


# =============================================================================
# Step 5: check whether bid is systematically above ask (check only)
# =============================================================================


def checkBidAsk(bid: pd.DataFrame, ask: pd.DataFrame) -> pd.DataFrame:
    """Count, by asset, the minutes in which bid is above ask.

    bid and ask are the tables returned by loadCleanTables, with block prefixes
    and aligned row by row. Only minutes with a real record on both sides
    (volume > 0) are compared. Filled prices are excluded.
    The spread is ask_close - bid_close: positive is normal, zero is locked,
    and negative is crossed (bid above ask).

    Returns
    -------
    pd.DataFrame
        One row per asset: minutes_compared, crossed, crossed_share, locked,
        and locked_share.
    """
    if not bid[cfg.ID_COLUMNS].equals(ask[cfg.ID_COLUMNS]):
        raise ValueError(
            "bid and ask tables must have the same (asset, timestamp) rows"
        )

    bothReal = (bid["bid_volume"] > 0) & (ask["ask_volume"] > 0)
    spread = ask["ask_close"] - bid["bid_close"]
    crossed = bothReal & (spread < 0)
    locked = bothReal & (spread == 0)

    asset = bid["asset"]
    table = pd.DataFrame({"minutes_compared": bothReal.groupby(asset).sum()})
    table["crossed"] = crossed.groupby(asset).sum()
    table["crossed_share"] = (table["crossed"] / table["minutes_compared"]).round(6)
    table["locked"] = locked.groupby(asset).sum()
    table["locked_share"] = (table["locked"] / table["minutes_compared"]).round(6)
    return table.reset_index()


# =============================================================================
# Save: one table per block
# =============================================================================


def splitBlocks(marketData: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split the combined table into one table per block (trd, bid, ask).

    Each table keeps every row, so the three tables stay aligned. Columns are
    asset, timestamp, and the block's seven fields (open, high, low, close,
    value, volume, ticks): nine columns, with no block prefix. The Step 4b and
    4c flags (missing, filled, unknown, minutes_since) stay on the combined
    table and are not written into these three.
    """
    tables = {}
    for blockName in BLOCKS:
        fieldColumns = [f"{blockName}_{field}" for field in FIELDS]
        table = marketData[cfg.ID_COLUMNS + fieldColumns]
        # Drop the block prefix (trd_close -> close). features.py reads the plain names.
        tables[blockName] = table.rename(columns=dict(zip(fieldColumns, FIELDS)))
    return tables


# =============================================================================
# Read the three data/clean tables (used by the Step 4 and Step 5 checks)
# =============================================================================


def loadCleanTables() -> dict[str, pd.DataFrame]:
    """Read the three data/clean tables, keyed by "trd", "bid", and "ask".

    Saved names have no block prefix. The prefix is restored on read (close
    becomes bid_close) so the tables can be joined by column and the checks
    can use the combined-table names. Run python -m src.preprocess first.
    """
    tables = {}
    for blockName in BLOCKS:
        path = cfg.CLEAN_PATHS[blockName]
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run python -m src.preprocess")
        table = pd.read_parquet(path)
        prefixed = {field: f"{blockName}_{field}" for field in FIELDS}
        tables[blockName] = table.rename(columns=prefixed)
    return tables


def loadCleanData() -> pd.DataFrame:
    """Read the three data/clean tables, join them, and restore the check flags.

    The tables are row-aligned, so they are concatenated by column. The flags
    are recomputed from the data with the Step 4b and 4c rules:
    - {block}_missing: volume == 0 (a real record always has volume > 0);
    - {block}_minutes_since: see countMinutesSince;
    - {block}_filled: missing, but the price is not null (it was filled);
    - {block}_unknown: see findUnknownMinutes.
    After changing cfg.MAX_FILL_MINUTES, rebuild the three tables before
    running the checks.
    """
    tables = loadCleanTables()
    marketData = tables["trd"]
    for blockName in ["bid", "ask"]:
        table = tables[blockName]
        if not table[cfg.ID_COLUMNS].equals(marketData[cfg.ID_COLUMNS]):
            raise ValueError(f"{blockName} table has different rows from trade table")
        fields = table.drop(columns=cfg.ID_COLUMNS)
        marketData = pd.concat([marketData, fields], axis=1)

    for blockName in BLOCKS:
        missing = marketData[f"{blockName}_volume"] == 0
        hasPrice = marketData[f"{blockName}_close"].notna()
        marketData[f"{blockName}_missing"] = missing
        marketData[f"{blockName}_minutes_since"] = countMinutesSince(
            marketData, blockName
        )
        marketData[f"{blockName}_filled"] = missing & hasPrice
        marketData[f"{blockName}_unknown"] = findUnknownMinutes(marketData, blockName)
    return marketData


# =============================================================================
# Build the combined table: Steps 1, 2, 4a, 3, 4b, and 4c on all 17 files
# =============================================================================


def buildMarketData() -> pd.DataFrame:
    """Run Steps 1-4 on every raw file and stack the assets into one table."""
    tables = []
    for path in sorted(cfg.RAW_DIR.glob("*.csv")):
        blocks = readBlocks(path)  # Steps 1-2

        duplicatesRemoved = 0
        for blockName in BLOCKS:  # Step 4a
            before = len(blocks[blockName])
            blocks[blockName] = dropDuplicateBars(blocks[blockName], blockName)
            duplicatesRemoved += before - len(blocks[blockName])

        merged = mergeBlocks(blocks)  # Step 3
        merged = addMissingFlags(merged)  # Step 4b
        checkWholeBars(merged)  # Step 4c
        for blockName in BLOCKS:
            merged = fillMissingBars(merged, blockName)
        tables.append(merged)
        logger.info(
            "%s: %d rows, %d duplicate bar(s) removed",
            path.stem,
            len(merged),
            duplicatesRemoved,
        )

    marketData = pd.concat(tables, ignore_index=True)
    marketData = marketData.sort_values(cfg.ID_COLUMNS).reset_index(drop=True)
    return marketData


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    marketData = buildMarketData()
    tables = splitBlocks(marketData)

    cfg.CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for blockName, table in tables.items():
        path = cfg.CLEAN_PATHS[blockName]
        table.to_parquet(path, index=False)
        print(f"saved {blockName}: {table.shape[0]} rows x {table.shape[1]} columns")
        print(f"  to {path}")
