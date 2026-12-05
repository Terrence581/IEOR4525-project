"""数据准备。

把 17 个 Bloomberg 原始文件整理成三张干净的分钟表（trade、bid、ask 各一张），
保存为 data/clean/trades.parquet、bids.parquet、asks.parquet（路径见 config.py）。
三张表的行完全相同（asset, timestamp）。列依次是：asset、timestamp、
该块的 7 个字段（open、high、low、close、value、volume、ticks），共 9 列。
文件里的列名不带块前缀（是 close，不是 trd_close），和 src/features.py 的读法一致；
本模块内部的总表仍用带前缀的列名，保存时去掉、读回时加上。

每个原始文件按下面的顺序处理：
    Step 1   readBlocks         把文件切成 trade、bid、ask 三块，每块单独处理
    Step 2   readBlocks         加上资产名，统一时间戳（两种写法、"#NAME?" 行、
                                取整到分钟、纽约时区）
    Step 4a  dropDuplicateBars  每块里每个 (asset, timestamp) 只保留一根 bar；
                                放在 Step 3 之前，因为合并要求主键唯一
    Step 3   mergeBlocks        只保留 09:30-15:59，在完整的分钟网格上
                                合并三块（每个交易日 390 行）
    Step 4b  addMissingFlags    标记某块没有 bar 的分钟；diagnoseMissing
                                针对这些分钟回答六个问题（这一步不填充）
    Step 4c  fillMissingBars    缺失分钟的 value、volume、ticks 设为 0；价格用
                                当天上一根真实 bar 的 close 填充，最多填
                                cfg.MAX_FILL_MINUTES 分钟（0 = 价格不填充）
    Step 5   checkBidAsk        检查 bid 是否系统性地高于 ask；只检查，不改数据，
                                用 python check_bid_ask.py 单独运行


在仓库根目录运行，生成并保存三张表：
    python -m src.preprocess
下面三个检查读取 data/clean 中的三张表，要先运行上面这一步
（结果表都存到 outputs/data_checks/）：
    python check_missing.py     Step 4b 缺失诊断
    python check_fill.py        Step 4c 填充情况
    python check_bid_ask.py     Step 5 bid/ask 检查
"""

import logging
from pathlib import Path

import pandas as pd

import config as cfg

logger = logging.getLogger(__name__)


# =============================================================================
# 原始文件的格式
# =============================================================================

# 原始文件里的时间戳有两种写法（17 个文件都检查过）：
#   13 个文件：               "2021-02-01 09:30:00"
#   AMZN、NFLX、NKE、TSLA：   "1/4/21 9:30"（不补零）
ISO_FORMAT = "%Y-%m-%d %H:%M:%S"
US_FORMAT = "%m/%d/%y %H:%M"

# 原始文件的布局：3 块左右并排，每块 8 列，块与块之间隔一列空列。
# 第 0-3 行是表头。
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

# 人工核对过：NFLX trade 块第一行的 "#NAME?" 就是 2021-02-01 09:30 这根 bar
# （它的成交量、价格和 09:30 的报价都对得上）。
TIMESTAMP_FIXES = {("NFLX", "trd"): "2021-02-01 09:30:00"}


# =============================================================================
# Step 1 + Step 2：读取一个文件的三块数据，加上资产名，统一时间戳
# =============================================================================


def describeTimeFormats(dateText: pd.Series) -> pd.Series:
    """统计一列时间戳文本有哪些"形状"（每个数字都替换成 9）。

    用来在解析之前查看有哪些写法。
    """
    shapes = dateText.str.replace(r"\d", "9", regex=True)
    return shapes.value_counts()


def parseBarTimes(dateText: pd.Series) -> pd.Series:
    """把两种原始写法的时间戳文本转成 datetime。

    两种写法都不符合的文本（例如 Excel 的 "#NAME?"）变成 NaT。
    """
    isIso = dateText.str.contains("-", regex=False)

    isoTimes = pd.to_datetime(dateText[isIso], format=ISO_FORMAT, errors="coerce")
    usTimes = pd.to_datetime(dateText[~isIso], format=US_FORMAT, errors="coerce")

    # 把两部分按原来的行顺序拼回去
    barTimes = pd.concat([isoTimes, usTimes]).reindex(dateText.index)
    return barTimes


def addTimeZone(block: pd.DataFrame) -> pd.DataFrame:
    """把 `timestamp` 标注为纽约时间，不做任何换算。

    原始时间已经是纽约本地时间：2021-03-14 夏令时切换前后，每天第一根
    trade bar 都是 09:30。如果原始时间是 UTC，它会从 14:30 跳到 13:30。
    """
    out = block.copy()
    out["timestamp"] = out["timestamp"].dt.tz_localize(cfg.TIMEZONE)
    return out


def readBlocks(path: Path) -> dict[str, pd.DataFrame]:
    """对一个原始文件做 Step 1 + Step 2。

    三块的长度不同，所以每块单独切出来、单独清洗。先填入人工核对过的时间戳
    （TIMESTAMP_FIXES）；仍然读不出时间戳的行删除；所有时间戳往下取整到分钟。

    Returns
    -------
    dict[str, pd.DataFrame]
        键为 "trd"、"bid"、"ask"。列：asset、timestamp、open、close、high、
        low、value、volume、ticks。`timestamp` 是纽约时间，表示这根一分钟
        bar 的开始时刻。
    """
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    asset = path.stem

    blocks = {}
    for startCol in range(raw.shape[1]):
        if raw.iat[HEADER_ROW, startCol] != "Dates":
            continue
        blockName = BLOCK_NAMES[raw.iat[0, startCol + 1]]
        endCol = startCol + BLOCK_WIDTH

        # ---- Step 1：切出这一块，整理成一张干净的表 ----
        block = raw.iloc[FIRST_DATA_ROW:, startCol:endCol].copy()
        block.columns = raw.iloc[HEADER_ROW, startCol:endCol].tolist()
        block = block.rename(columns=COLUMN_NAMES)

        # 较短的块在底部用空行补齐，这里删掉这些空行
        block = block[block["timestamp"] != ""]

        for col in FIELDS:
            block[col] = pd.to_numeric(block[col])

        # ---- Step 2：统一时间戳，加上资产名 ----
        # 先填入人工核对过的时间戳（见 TIMESTAMP_FIXES）
        if (asset, blockName) in TIMESTAMP_FIXES:
            fixedTime = TIMESTAMP_FIXES[(asset, blockName)]
            block["timestamp"] = block["timestamp"].replace("#NAME?", fixedTime)
            logger.info(
                "%s %s: set the '#NAME?' timestamp to %s (checked by hand)",
                asset,
                blockName,
                fixedTime,
            )

        # 按两种写法解析；仍然读不出的行删除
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

        # 有 9 个文件在第一天把 bid/ask 的 bar 标成 hh:mm:01，而不是 hh:mm:00。
        # bar 用开始的那一分钟标记，所以往下取整；否则之后对不上 trade 的 bar。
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
    """Step 2 的检查：每块一行，看时间戳是否一致。"""
    rows = []
    for blockName, block in blocks.items():
        times = block["timestamp"]

        # 只有 trade 块应该每天都从 09:30 开始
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
# Step 3：只保留常规交易时段，合并三块
# =============================================================================


def filterTradingHours(block: pd.DataFrame) -> pd.DataFrame:
    """保留开始时间在 cfg.RTH_START 到 cfg.RTH_END 之间（含两端）的 bar。"""
    clock = block["timestamp"].dt.strftime("%H:%M")
    inHours = (clock >= cfg.RTH_START) & (clock <= cfg.RTH_END)
    return block[inHours].reset_index(drop=True)


def buildMinuteGrid(trd: pd.DataFrame) -> pd.DataFrame:
    """在该资产有 trade 数据的每一天，列出常规交易时段的每一分钟。

    Returns
    -------
    pd.DataFrame
        列为 asset、timestamp；每个交易日 390 行。
    """
    asset = trd["asset"].iloc[0]
    days = trd["timestamp"].dt.normalize().unique()

    # 从午夜算起的时间：09:30, 09:31, ..., 15:59
    start = pd.Timedelta(cfg.RTH_START + ":00")
    end = pd.Timedelta(cfg.RTH_END + ":00")
    minutes = pd.timedelta_range(start, end, freq="min")

    pieces = []
    for day in days:
        pieces.append(pd.DataFrame({"asset": asset, "timestamp": day + minutes}))
    return pd.concat(pieces, ignore_index=True)


def mergeBlocks(blocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """对一个资产做 Step 3：在完整的分钟网格上合并它的三块数据。

    每个交易日都有常规时段的全部分钟。某块在某一分钟没有 bar 时，它的 7 列
    为 NaN；Step 4 再诊断这些分钟。各块的列名加上前缀：trd_close、
    bid_close、ask_close 等。

    Returns
    -------
    pd.DataFrame
        列为 asset、timestamp、trd_*、bid_*、ask_*；每分钟一行，
        按 timestamp 排序。
    """
    merged = buildMinuteGrid(filterTradingHours(blocks["trd"]))

    for blockName in BLOCKS:
        block = filterTradingHours(blocks[blockName])
        # 字段按 open、high、low、close、value、volume、ticks 的顺序排列
        block = block[["asset", "timestamp"] + FIELDS]
        newNames = {field: f"{blockName}_{field}" for field in FIELDS}
        block = block.rename(columns=newNames)
        merged = merged.merge(
            block, on=["asset", "timestamp"], how="left", validate="one_to_one"
        )

    return merged


def checkMerge(blocks: dict[str, pd.DataFrame], merged: pd.DataFrame) -> dict:
    """Step 3 的检查：网格大小、主键是否唯一、合并时有没有丢掉 bar。"""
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
# Step 4a：删除重复的观测
# =============================================================================


def dropDuplicateBars(block: pd.DataFrame, blockName: str) -> pd.DataFrame:
    """每块里每个 (asset, timestamp) 只保留一根 bar。

    完全相同的副本（每一列都相等）直接删除，并以 INFO 级别记录。同一分钟
    出现两根不同的 bar 说明数据有问题：保留第一根，并用 warning 列出这些
    分钟，方便之后人工查看。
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
# Step 4b：诊断缺失的分钟
# =============================================================================


def addMissingFlags(merged: pd.DataFrame) -> pd.DataFrame:
    """标记每块缺失的分钟：新增 trd_missing、bid_missing、ask_missing 三列。

    某块在这一分钟没有 bar 时为 True。同一块的 7 列总是同时缺失，所以只看
    `close` 就够了。这些标记要保留：之后无论怎么填充，都需要知道哪些值是
    原始数据里本来就有的。
    """
    out = merged.copy()
    for blockName in BLOCKS:
        out[f"{blockName}_missing"] = out[f"{blockName}_close"].isna()
    return out


def allBlocksMissing(marketData: pd.DataFrame) -> pd.Series:
    """trade、bid、ask 在这一分钟都没有 bar 时为 True。"""
    return (
        marketData["trd_missing"]
        & marketData["bid_missing"]
        & marketData["ask_missing"]
    )


def summarizeMissing(marketData: pd.DataFrame) -> pd.DataFrame:
    """问题 1：每个资产、每块的缺失分钟数和缺失比例。"""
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
    """问题 2：找出每个资产每一天里所有连续缺失的分钟段。

    `missing` 是 marketData 里的一列 True/False，例如 trd_missing。
    position 表示这一段的位置："between"（前后都有数据）、"dayStart"
    （从开盘就开始缺）、"dayEnd"（一直缺到收盘）或 "wholeDay"（整天都缺）。
    """
    day = marketData["timestamp"].dt.date
    previous = missing.groupby([marketData["asset"], day]).shift()
    # 缺失状态改变，或进入新的资产-日期时，就开始新的一段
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
    """问题 2 的汇总：每个资产两笔成交之间的空档有多长。

    另外加上每天开头和结尾缺失的分钟数。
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
    """问题 3：每个资产在一天中每个 30 分钟时段里的缺失比例。

    列 "10:00" 表示 10:00-10:29，……，"15:30" 表示 15:30-15:59。
    """
    halfHour = marketData["timestamp"].dt.floor("30min").dt.strftime("%H:%M")
    shares = marketData.groupby(["asset", halfHour])[f"{blockName}_missing"].mean()
    table = shares.unstack().round(4)
    table.columns.name = None
    return table.reset_index()


def findDataOutages(marketData: pd.DataFrame) -> pd.DataFrame:
    """问题 4：很多资产同时三块都没有 bar 的分钟。

    列出至少有 cfg.OUTAGE_MIN_ASSETS 个这样的资产的每一分钟。发生数据中断时，
    平时几乎从不缺失的资产也会受影响。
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
    """问题 5：某个资产整天都没有数据的交易日。

    这些日子根本不在分钟表里，所以缺失标记看不出来。如果某一天在该资产
    自己的日期范围内，并且其他资产这天有数据，就算作缺失。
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
    """问题 6：一天开头或结尾 trade 缺失的情况，并附上判断用的信息。

    quotes_missing_share 是这些分钟里 bid 和 ask 也缺失的比例。比例高，
    或者正好是该资产在文件里的最后一天，说明是数据本身不存在（还没上市、
    导出被截断），而不是市场清淡。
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
    """Step 4b：关于缺失分钟的六个问题，每个问题一张表。"""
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
    """把每张诊断表存成 CSV 文件，放在 cfg.DATA_CHECKS_DIR。"""
    cfg.DATA_CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(cfg.DATA_CHECKS_DIR / f"{name}.csv", index=False)


# =============================================================================
# Step 4c：填充缺失的分钟
#   - 价格字段（open、high、low、close）= 当天上一根真实 bar 的 close，
#     最多填 cfg.MAX_FILL_MINUTES 分钟，超过之后保持缺失；
#     cfg.MAX_FILL_MINUTES = 0 时价格完全不填充
#   - 活跃度字段（value、volume、ticks）：所有缺失分钟都设为 0
#   - 无法判断发生了什么的分钟（"unknown"）：价格始终保持缺失，
#     value、volume、ticks 同样是 0；{block}_unknown 只留在总表里
# =============================================================================


def checkWholeBars(marketData: pd.DataFrame) -> None:
    """如果某一分钟的 bar 只缺了 7 个字段中的一部分，就报错停下。

    用 close 填充这种 bar 会掩盖它真实的价格区间，需要单独处理。
    目前的数据里没有这种情况。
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
    """某块没有 bar、并且无法判断这一分钟有没有交易时为 True。

    三种情况，都是在 Step 4b 中发现的：
    - 落在 cfg.DATA_OUTAGES 所列数据中断时段内的分钟；
    - 该块在文件中第一根 bar 之前的分钟（例如 COIN 在 2021-04-14 上市之前）；
    - 该块在文件中最后一根 bar 之后的分钟（NET、NKE、TSLA、USX 的导出
      在最后一天提前截断）。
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
    """距当天该块上一根真实 bar 的分钟数。

    真实 bar 上为 0；当天第一根真实 bar 之前为缺失（NaN）；不跨天。
    """
    missing = marketData[f"{blockName}_missing"]
    day = marketData["timestamp"].dt.date

    # 数一数当天到目前为止有几根真实 bar；真实 bar 后面的缺失行和它的计数相同，
    # 所以在每个 (asset, day, 计数) 组内数行号：真实 bar 上是 0，
    # 后面的缺失分钟依次是 1, 2, 3, ...
    barsSoFar = (~missing).astype(int).groupby([marketData["asset"], day]).cumsum()
    minutesSince = marketData.groupby([marketData["asset"], day, barsSoFar]).cumcount()
    return minutesSince.where(barsSoFar > 0)  # 当天还没有真实 bar


def fillMissingBars(marketData: pd.DataFrame, blockName: str) -> pd.DataFrame:
    """对一块数据（trd、bid 或 ask）做 Step 4c。

    新增三列：
    - {block}_minutes_since：距当天该块上一根真实 bar 的分钟数
      （真实 bar 上为 0；当天第一根 bar 之前为缺失）；
    - {block}_filled：价格是从之前的 bar 填过来的为 True；
    - {block}_unknown：无法判断这一分钟有没有交易的为 True，这些分钟的
      价格不填充（见 findUnknownMinutes）。
    真实的 bar 不会被改动，也不会跨天填充。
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

    # 所有缺失分钟的 value、volume、ticks 都设为 0
    for field in ["value", "volume", "ticks"]:
        out.loc[missing, f"{blockName}_{field}"] = 0.0

    out[f"{blockName}_minutes_since"] = minutesSince
    out[f"{blockName}_filled"] = canFill
    out[f"{blockName}_unknown"] = unknown
    return out


def summarizeFill(marketData: pd.DataFrame) -> pd.DataFrame:
    """Step 4c 的检查：每块的缺失分钟分别被怎样处理。

    每个缺失分钟正好属于下面四类中的一类：
    - filled：价格已填充；
    - over_fill_limit：距当天上一根真实 bar 超过 cfg.MAX_FILL_MINUTES 分钟，
      价格没填（L = 0 时，所有普通的没成交分钟都在这一类）；
    - no_earlier_bar：当天还没有真实 bar，价格没填；
    - unknown：没有数据的分钟，价格始终不填。
    所以 missing = filled + over_fill_limit + no_earlier_bar + unknown。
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
# Step 5：检查 bid 是否系统性地高于 ask（只检查，不改数据）
# =============================================================================


def checkBidAsk(bid: pd.DataFrame, ask: pd.DataFrame) -> pd.DataFrame:
    """按资产统计 bid 高于 ask 的分钟有多少。

    bid、ask 是 loadCleanTables 读回的两张表（列名带块前缀），逐行对齐。
    只比较 bid 和 ask 在这一分钟都有真实记录的分钟（volume > 0），
    填充的价格不参与比较。
    价差 = ask_close - bid_close：大于 0 正常；等于 0 为 locked；
    小于 0 为 crossed（bid 高于 ask，倒挂）。

    Returns
    -------
    pd.DataFrame
        每个资产一行：minutes_compared（参与比较的分钟数）、crossed、
        crossed_share、locked、locked_share。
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
# 保存：每块一张表
# =============================================================================


def splitBlocks(marketData: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """把合并后的总表拆成每块一张表（trd、bid、ask）。

    每张表都保留总表的全部行，所以三张表逐行对齐。列依次是：asset、
    timestamp、该块的 7 个字段（open、high、low、close、value、volume、
    ticks），共 9 列，列名不带块前缀。Step 4b、4c 的标记列（missing、
    filled、unknown、minutes_since）只留在总表里，不放进这三张表。
    """
    tables = {}
    for blockName in BLOCKS:
        fieldColumns = [f"{blockName}_{field}" for field in FIELDS]
        table = marketData[cfg.ID_COLUMNS + fieldColumns]
        # 去掉块前缀（trd_close → close）：src/features.py 按无前缀的列名读取
        tables[blockName] = table.rename(columns=dict(zip(fieldColumns, FIELDS)))
    return tables


# =============================================================================
# 读取：data/clean 中的三张表（Step 4、Step 5 的检查用）
# =============================================================================


def loadCleanTables() -> dict[str, pd.DataFrame]:
    """读取 data/clean 中的三张表，键为 "trd"、"bid"、"ask"。

    文件里的列名不带块前缀；读回后加上前缀（close → bid_close），
    这样三张表可以按列拼成总表，检查函数也沿用总表的列名。
    需要先运行 python -m src.preprocess 生成这三张表。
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
    """读取 data/clean 中的三张表，拼成一张总表，并补回检查要用的标记列。

    三张表逐行对齐，所以直接按列拼在一起。标记列从数据本身重新算出来，
    规则和 Step 4b、4c 相同：
    - {block}_missing：volume == 0（真实记录的 volume 一定大于 0）；
    - {block}_minutes_since：见 countMinutesSince；
    - {block}_filled：缺失、但价格不是空值（被填充过）；
    - {block}_unknown：见 findUnknownMinutes。
    改了 cfg.MAX_FILL_MINUTES 以后，要先重新生成三张表，再运行检查。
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
# 生成总表：对全部 17 个文件运行 Steps 1、2、4a、3、4b 和 4c
# =============================================================================


def buildMarketData() -> pd.DataFrame:
    """对每个原始文件运行 Steps 1-4，再把所有资产纵向拼成一张表。"""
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
