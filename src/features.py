"""市场与日历特征：直接使用已验证的清洗数据。"""
import numpy as np
import pandas as pd

import config as cfg
import feature_config as fcfg

from tqdm import tqdm


def price_volatility_features(trade: pd.DataFrame) -> pd.DataFrame:
    """输入分钟 Trade 表，返回 asset、timestamp 和 19 个特征。

    清洗层保证时间、类型及一分钟一行；缺失分钟保留行，价格为 NaN。
    支持 asset/timestamp 普通列或命名索引；填充价格与其他价格一样参与计算。
    """
    data = trade.reset_index() if "timestamp" not in trade.columns else trade.copy()
    data = data.sort_values(["asset", "timestamp"]).reset_index(drop=True)
    result = data[["asset", "timestamp"]].copy()
    result[fcfg.PRICE_FEATURE_COLUMNS] = np.nan

    # 分股票、分交易日计算，shift 和 rolling 都不会跨日或跨股票。
    for _, day in tqdm(data.groupby(["asset", data["timestamp"].dt.date], sort=False), desc="Calculating price volatility features"):
        close = day["close"]
        # Close 缺失、非正或无穷时设为 NaN，避免无效对数和除法。
        close = close.where((close > 0) & np.isfinite(close))
        # 原始 NaN 按已确认无成交处理：同日沿用最后成交价，不改输入表。
        # 当日首次成交前仍为空；非正或无穷等异常价格不作为无成交填补。
        last_close = close.ffill().where(day["close"].isna() | close.notna())
        log_close = np.log(last_close)
        returns = log_close.diff()
        out = pd.DataFrame(index=day.index)

        # 收益率比较两个端点的最后成交价；首次成交前或历史不足则为 NaN。
        for h in fcfg.PRICE_RETURN_WINDOWS:
            out[f"ret_{h}m"] = log_close - log_close.shift(h)

        # 无成交分钟收益为零，恢复成交时计入价格变化；完整 H 个收益率才算 RV。
        # 首次成交前、异常价格或历史不足导致的缺失仍保留，不直接跳过。
        for h in fcfg.PRICE_RV_WINDOWS:
            out[f"rv_{h}m"] = np.sqrt(returns.pow(2).rolling(h, min_periods=h).sum())

        for h in fcfg.PRICE_RANGE_WINDOWS:
            # 极值跳过 NaN，填充价格正常参与；整窗无可用值则自然为 NaN。
            upper = day["high"].rolling(h, min_periods=1).max()
            lower = day["low"].rolling(h, min_periods=1).min()
            # 当日尚不足 H 个分钟区间时，不把短窗口冒充 H 分钟窗口。
            upper.iloc[:h - 1] = np.nan
            lower.iloc[:h - 1] = np.nan
            # 当前 Close 无效则结果为空；价格全部相同则范围和距离为零。
            out[f"range_{h}m"] = (upper - lower) / close
            out[f"dist_high_{h}m"] = (upper - close) / close
            out[f"dist_low_{h}m"] = (close - lower) / close

        for short, long in fcfg.PRICE_RV_RATIO_WINDOWS:
            # 除以 sqrt(窗口长度)，比较每分钟波动强度；分母为零则置空。
            short_rv = out[f"rv_{short}m"] / np.sqrt(short)
            long_rv = out[f"rv_{long}m"] / np.sqrt(long)
            out[f"rv_intensity_ratio_{short}_{long}"] = short_rv / long_rv.where(long_rv > 0)

        result.loc[day.index, fcfg.PRICE_FEATURE_COLUMNS] = out[fcfg.PRICE_FEATURE_COLUMNS]

    return result


def trading_activity_features(trade: pd.DataFrame, trading_dates=None) -> pd.DataFrame:
    """返回 asset、timestamp 和 24 个成交活跃度特征。

    输入包含 volume、value、ticks；0 是有效无成交，NaN 保持缺失。
    trading_dates 可传入覆盖输入期间的有序交易日期；默认使用总表日期并集。
    默认方式依赖清洗表保留所有交易日（即使整天缺失也有分钟行）。
    """
    data = trade.reset_index() if "timestamp" not in trade.columns else trade.copy()
    data = data.sort_values(["asset", "timestamp"]).reset_index(drop=True)
    result = data[["asset", "timestamp"]].copy()
    result[fcfg.ACTIVITY_FEATURE_COLUMNS] = np.nan
    data["date"] = data["timestamp"].dt.date
    data["minute"] = data["timestamp"].dt.hour * 60 + data["timestamp"].dt.minute

    for _, day in tqdm(data.groupby(["asset", "date"], sort=False), desc="Calculating trading activity features"):
        out = pd.DataFrame(index=day.index)
        for col in ("volume", "value", "ticks"):
            # 原值保留：零正常参与；NaN 不填补，不使用 log 变换。
            out[f"trade_{col}"] = day[col]
            for h in fcfg.ACTIVITY_WINDOWS:
                # 完整 H 分钟才计算；任何 NaN 或日内历史不足都会令结果为空。
                window = day[col].rolling(h, min_periods=h)
                out[f"{col}_sum_{h}m"] = window.sum()
                out[f"{col}_mean_{h}m"] = window.mean()
        for short, long in fcfg.VOLUME_RATIO_WINDOWS:
            # 比较均值而非累计值；长窗口为零时比值为空，短窗口为零可得到零。
            denominator = out[f"volume_mean_{long}m"]
            out[f"volume_ratio_{short}_{long}"] = (
                out[f"volume_mean_{short}m"] / denominator.where(denominator > 0)
            )
        result.loc[day.index, out.columns] = out

    dates = pd.Index(sorted(data["date"].unique()) if trading_dates is None else trading_dates)
    for _, asset_data in data.groupby("asset", sort=False):
        # 行是交易日，列是日内分钟；缺失日期/分钟保留 NaN，不向更早历史凑数。
        volume = asset_data.pivot(index="date", columns="minute", values="volume")
        volume = volume.reindex(dates)
        # 先 shift 一天再滚动，当前值不进入自身参考分布，更不会使用未来数据。
        history = volume.shift(1).rolling(
            fcfg.VOLUME_TOD_LOOKBACK_DAYS, min_periods=fcfg.VOLUME_TOD_MIN_DAYS
        )
        mean = history.mean()
        std = history.std(ddof=0)
        # 历史 NaN 跳过，零参与；样本不足、标准差为零或当前量缺失则结果为空。
        zscore = (volume - mean) / std.where(std > 0)
        keys = pd.MultiIndex.from_arrays([asset_data["date"], asset_data["minute"]])
        result.loc[asset_data.index, "volume_tod_zscore"] = (
            zscore.stack(future_stack=True).reindex(keys).to_numpy()
        )

    return result


def quote_liquidity_features(bid: pd.DataFrame, ask: pd.DataFrame) -> pd.DataFrame:
    """4.3：返回 asset、timestamp 和相对价差，不填补报价。"""
    bid = bid.reset_index() if "timestamp" not in bid.columns else bid.copy()
    ask = ask.reset_index() if "timestamp" not in ask.columns else ask.copy()
    keys = ["asset", "timestamp"]
    # 按资产和分钟对齐，不按行号；仅一侧有记录的分钟也保留。
    quotes = bid[keys + ["close"]].merge(
        ask[keys + ["close"]], on=keys, how="outer", suffixes=("_bid", "_ask")
    )
    midpoint = (quotes["close_bid"] + quotes["close_ask"]) / 2
    result = quotes[keys].copy()
    # 任一侧 Close 缺失，结果自然为 NaN；中间价为零时置空，避免除零。
    result["relative_spread"] = (
        (quotes["close_ask"] - quotes["close_bid"]) / midpoint.where(midpoint != 0)
    )
    return result.sort_values(keys).reset_index(drop=True)


def rolling_liquidity_features(trade, bid, ask) -> pd.DataFrame:
    """新增 9 列：滚动价差均值、标准差和有成交分钟比例。

    输入为清洗后的连续分钟网格，支持普通列或命名索引。
    只在新增价差统计内部过滤无效报价，不改变原有 relative_spread。
    """
    keys = ["asset", "timestamp"]
    frames = [frame.reset_index() if "timestamp" not in frame.columns else frame.copy()
              for frame in (trade, bid, ask)]
    data = frames[0][keys + ["ticks"]].copy()
    for frame, side in zip(frames[1:], ("bid", "ask")):
        data = data.merge(frame[keys + ["close"]].rename(columns={"close": side}),
                          on=keys, how="left", validate="one_to_one")
    data = data.sort_values(keys).reset_index(drop=True)
    result = data[keys].copy()
    result[fcfg.LIQUIDITY_FEATURE_COLUMNS] = np.nan

    for _, day in tqdm(data.groupby(["asset", data["timestamp"].dt.date], sort=False), desc="Calculating liquidity features"):
        bid_close, ask_close = day["bid"], day["ask"]
        valid = (np.isfinite(bid_close) & np.isfinite(ask_close)
                 & (bid_close > 0) & (ask_close > 0) & (bid_close <= ask_close))
        bid_close, ask_close = bid_close.where(valid), ask_close.where(valid)
        spread = (ask_close - bid_close) / ((ask_close + bid_close) / 2)
        # 缺失/异常 ticks 不冒充无成交；清洗层已填的 0 仍是有效无成交。
        ticks = day["ticks"]
        active = (ticks > 0).astype(float).where(np.isfinite(ticks) & (ticks >= 0))
        out = pd.DataFrame(index=day.index)
        for h in fcfg.LIQUIDITY_WINDOWS:
            mean = spread.rolling(h, min_periods=1).mean()
            std = spread.rolling(h, min_periods=2).std(ddof=0)
            # 有效报价可不足 H 个，但必须已经经过完整 H 分钟，不跨日。
            mean.iloc[:h - 1] = np.nan
            std.iloc[:h - 1] = np.nan
            out[f"spread_mean_{h}m"] = mean
            out[f"spread_std_{h}m"] = std
            out[f"trade_minute_ratio_{h}m"] = active.rolling(h, min_periods=h).sum() / h
        result.loc[day.index, fcfg.LIQUIDITY_FEATURE_COLUMNS] = out[fcfg.LIQUIDITY_FEATURE_COLUMNS]

    return result


def calendar_features(data: pd.DataFrame) -> pd.DataFrame:
    """4.4 日历：09:30 编为 0，星期一至星期五编为 0 至 4。"""
    data = data.reset_index() if "timestamp" not in data.columns else data.copy()
    result = data[["asset", "timestamp"]].copy()
    times = data["timestamp"]
    # 使用清洗后的当地分钟起点，不再转换时区；无需价格信息。
    result["minute_from_open"] = times.dt.hour * 60 + times.dt.minute - (9 * 60 + 30)
    result["day_of_week"] = times.dt.dayofweek
    return result.sort_values(["asset", "timestamp"]).reset_index(drop=True)


def cross_asset_features(price_features: pd.DataFrame) -> pd.DataFrame:
    """4.4 跨资产：输入 4.1 的结果，返回排除自身后的 8 个同期均值。

    使用历史收益率和历史 RV，不使用未来 label；每个资产、分钟一行。
    """
    data = price_features.reset_index() if "timestamp" not in price_features.columns else price_features.copy()
    result = data[["asset", "timestamp"]].copy()
    for col in fcfg.CROSS_ASSET_SOURCE_COLUMNS:
        values = data[col]
        grouped = values.groupby(data["timestamp"])
        # 每列分别跳过 NaN，零正常参与；扣除自身，不固定除以 16。
        total = grouped.transform("sum") - values.fillna(0)
        count = grouped.transform("count") - values.notna().astype(int)
        # 自身缺失不影响使用其他股票；没有其他有效值时结果为 NaN。
        result[f"market_{col}"] = total / count.where(count > 0)
    return result.sort_values(["asset", "timestamp"]).reset_index(drop=True)


def build_labels(trade: pd.DataFrame) -> pd.DataFrame:
    """为当前行生成未来 5/15/30 分钟 RV、对数标签和有效性，训练无需再移位。

    使用清洗后的同日连续分钟网格。t 行表示分钟起点，完整特征在该分钟
    结束后可用；标签使用 r[t+1] 到 r[t+H]，不包含当前分钟收益率。
    """
    data = trade.reset_index() if "timestamp" not in trade.columns else trade.copy()
    data = data.sort_values(["asset", "timestamp"]).reset_index(drop=True)
    result = data[["asset", "timestamp"]].copy()
    for h in fcfg.LABEL_HORIZONS:
        result[f"future_rv_{h}m"] = np.nan
        result[fcfg.LABEL_COLUMNS[f"{h}m"]] = np.nan
        result[f"valid_{h}m"] = False

    for _, day in tqdm(data.groupby(["asset", data["timestamp"].dt.date], sort=False), desc="Calculating labels"):
        close = day["close"]
        close = close.where((close > 0) & np.isfinite(close))
        # 与历史 return/RV 相同：原始 NaN 用同日最后成交价，首次成交前不填。
        # 非正或无穷等异常价格保持无效；不修改原始 Close。
        last_close = close.ffill().where(day["close"].isna() | close.notna())
        squared_returns = np.log(last_close).diff().pow(2)
        for h in fcfg.LABEL_HORIZONS:
            # t+H 处的历史 H 分钟平方和，向前对齐到 t，正好覆盖 t+1 至 t+H。
            # 需要填充后完整 H 个收益率；无成交贡献零，恢复成交的变化正常计入。
            # 日末不足 H 个未来分钟仍为 NaN，不跨日，也不跳过剩余缺失。
            future_rv = np.sqrt(squared_returns.rolling(h, min_periods=h).sum().shift(-h))
            result.loc[day.index, f"future_rv_{h}m"] = future_rv
            # 零波动是有效标签：RV=0，log 标签为 log(epsilon)。
            result.loc[day.index, fcfg.LABEL_COLUMNS[f"{h}m"]] = np.log(future_rv + fcfg.LABEL_EPSILON)
            result.loc[day.index, f"valid_{h}m"] = future_rv.notna()

    return result


def load_clean_data():
    """读取三张已清洗的总表，路径统一由 config 设置。"""
    return (pd.read_parquet(cfg.TRADE_PATH), pd.read_parquet(cfg.BID_PATH),
            pd.read_parquet(cfg.ASK_PATH))


def build_dataset(trade, bid, ask):
    """以 Trade 的分钟主键为基准，合并 63 个特征和已对齐的标签。"""
    price = price_volatility_features(trade)
    tables = [
        trading_activity_features(trade),
        quote_liquidity_features(bid, ask),
        rolling_liquidity_features(trade, bid, ask),
        calendar_features(trade),
        cross_asset_features(price),
        build_labels(trade),
    ]
    dataset = price
    for table in tables:
        # 按主键左连接：报价缺失不删行，只有报价的时点不扩充预测样本。
        dataset = dataset.merge(table, on=["asset", "timestamp"], how="left")
    # 保留缺失特征与无效标签，训练时按任务选择，不在这里 dropna 或标准化。
    return dataset.sort_values(["asset", "timestamp"]).reset_index(drop=True)


def main():
    """生成数据集；从项目根目录运行 python -m src.features。"""
    trade, bid, ask = load_clean_data()
    dataset = build_dataset(trade, bid, ask)
    cfg.DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(cfg.DATASET_PATH, index=False)
    print(f"已保存 {len(dataset):,} 行、{len(dataset.columns)} 列：{cfg.DATASET_PATH}")


if __name__ == "__main__":
    main()
