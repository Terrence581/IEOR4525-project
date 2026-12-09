"""Market and calendar features, built from the cleaned minute tables."""
import numpy as np
import pandas as pd
from tqdm import tqdm

import config as cfg
import feature_config as fcfg


def price_volatility_features(trade: pd.DataFrame) -> pd.DataFrame:
    """Return asset, timestamp, and the 19 price and volatility features.

    The clean table has one row per minute. A missing minute keeps its row and
    a NaN price. asset and timestamp may be columns or a named index. A filled
    price is used in the same way as any other price.
    """
    data = trade.reset_index() if "timestamp" not in trade.columns else trade.copy()
    data = data.sort_values(["asset", "timestamp"]).reset_index(drop=True)
    result = data[["asset", "timestamp"]].copy()
    result[fcfg.PRICE_FEATURE_COLUMNS] = np.nan

    # Computed within one asset and one session, so shift and rolling never
    # cross a day or an asset.
    for _, day in tqdm(data.groupby(["asset", data["timestamp"].dt.date], sort=False), desc="Calculating price volatility features"):
        close = day["close"]
        # A missing, non-positive, or infinite close becomes NaN.
        close = close.where((close > 0) & np.isfinite(close))
        # An original NaN is a minute with no trade: carry the last trade forward
        # inside the day, without editing the input. The series stays empty until
        # the first trade. A non-positive or infinite price is not treated as a
        # no-trade fill.
        last_close = close.ffill().where(day["close"].isna() | close.notna())
        log_close = np.log(last_close)
        returns = log_close.diff()
        out = pd.DataFrame(index=day.index)

        # A return uses the last trade at the two endpoints. It is NaN before
        # the first trade or when the history is shorter than the window.
        for h in fcfg.PRICE_RETURN_WINDOWS:
            out[f"ret_{h}m"] = log_close - log_close.shift(h)

        # A no-trade minute contributes a zero return. The price change is
        # recorded when trading resumes. RV needs a complete window of H returns.
        # Gaps from the open, bad prices, or a short history stay missing.
        for h in fcfg.PRICE_RV_WINDOWS:
            out[f"rv_{h}m"] = np.sqrt(returns.pow(2).rolling(h, min_periods=h).sum())

        for h in fcfg.PRICE_RANGE_WINDOWS:
            # Extrema skip NaN. A window with no usable price stays NaN.
            upper = day["high"].rolling(h, min_periods=1).max()
            lower = day["low"].rolling(h, min_periods=1).min()
            # Do not report a shorter opening window as if it were H minutes.
            upper.iloc[:h - 1] = np.nan
            lower.iloc[:h - 1] = np.nan
            # An invalid close makes the row empty. Identical prices give a
            # range and a distance of zero.
            out[f"range_{h}m"] = (upper - lower) / close
            out[f"dist_high_{h}m"] = (upper - close) / close
            out[f"dist_low_{h}m"] = (close - lower) / close

        for short, long in fcfg.PRICE_RV_RATIO_WINDOWS:
            # Divide by sqrt(window) to compare volatility per minute.
            # A zero long-window intensity leaves the ratio empty.
            short_rv = out[f"rv_{short}m"] / np.sqrt(short)
            long_rv = out[f"rv_{long}m"] / np.sqrt(long)
            out[f"rv_intensity_ratio_{short}_{long}"] = short_rv / long_rv.where(long_rv > 0)

        result.loc[day.index, fcfg.PRICE_FEATURE_COLUMNS] = out[fcfg.PRICE_FEATURE_COLUMNS]

    return result


def trading_activity_features(trade: pd.DataFrame, trading_dates=None) -> pd.DataFrame:
    """Return asset, timestamp, and the 24 trading-activity features.

    volume, value, and ticks are required. Zero is a real no-trade minute.
    NaN stays missing. trading_dates may supply the ordered session dates that
    cover the input; the default is the union of dates in the table. That
    default needs the clean table to keep every session, including a session
    whose minutes are all missing.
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
            # Keep the raw value. Zero is included. NaN is not filled, and
            # there is no log transform.
            out[f"trade_{col}"] = day[col]
            for h in fcfg.ACTIVITY_WINDOWS:
                # Require a complete H-minute window. Any NaN or a short open
                # leaves the result empty.
                window = day[col].rolling(h, min_periods=h)
                out[f"{col}_sum_{h}m"] = window.sum()
                out[f"{col}_mean_{h}m"] = window.mean()
        for short, long in fcfg.VOLUME_RATIO_WINDOWS:
            # Compare means, not sums. A zero long window leaves the ratio
            # empty. A zero short window can produce a zero ratio.
            denominator = out[f"volume_mean_{long}m"]
            out[f"volume_ratio_{short}_{long}"] = (
                out[f"volume_mean_{short}m"] / denominator.where(denominator > 0)
            )
        result.loc[day.index, out.columns] = out

    dates = pd.Index(sorted(data["date"].unique()) if trading_dates is None else trading_dates)
    for _, asset_data in data.groupby("asset", sort=False):
        # Rows are sessions and columns are minutes of the day. A missing date
        # or minute stays NaN and is not replaced by an older observation.
        volume = asset_data.pivot(index="date", columns="minute", values="volume")
        volume = volume.reindex(dates)
        # Shift by one session before rolling, so the current value is not in
        # its own reference distribution and no future session is used.
        history = volume.shift(1).rolling(
            fcfg.VOLUME_TOD_LOOKBACK_DAYS, min_periods=fcfg.VOLUME_TOD_MIN_DAYS
        )
        mean = history.mean()
        std = history.std(ddof=0)
        # Historical NaN is skipped and zero is included. Too few sessions, a
        # zero standard deviation, or a missing current volume leave NaN.
        zscore = (volume - mean) / std.where(std > 0)
        keys = pd.MultiIndex.from_arrays([asset_data["date"], asset_data["minute"]])
        result.loc[asset_data.index, "volume_tod_zscore"] = (
            zscore.stack(future_stack=True).reindex(keys).to_numpy()
        )

    return result


def quote_liquidity_features(bid: pd.DataFrame, ask: pd.DataFrame) -> pd.DataFrame:
    """Return asset, timestamp, and the relative spread. Quotes are not filled."""
    bid = bid.reset_index() if "timestamp" not in bid.columns else bid.copy()
    ask = ask.reset_index() if "timestamp" not in ask.columns else ask.copy()
    keys = ["asset", "timestamp"]
    # Align on asset and minute, not on row number. A minute present on only
    # one side is kept.
    quotes = bid[keys + ["close"]].merge(
        ask[keys + ["close"]], on=keys, how="outer", suffixes=("_bid", "_ask")
    )
    midpoint = (quotes["close_bid"] + quotes["close_ask"]) / 2
    result = quotes[keys].copy()
    # A missing close on either side leaves NaN. A zero midpoint is left empty.
    result["relative_spread"] = (
        (quotes["close_ask"] - quotes["close_bid"]) / midpoint.where(midpoint != 0)
    )
    return result.sort_values(keys).reset_index(drop=True)


def rolling_liquidity_features(trade, bid, ask) -> pd.DataFrame:
    """Return nine columns: rolling spread mean, spread standard deviation, and the share of minutes with a trade.

    The input is the cleaned continuous minute grid. asset and timestamp may be
    columns or a named index. Invalid quotes are dropped only inside these new
    statistics. relative_spread is left unchanged.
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
        # A missing or invalid tick is not treated as no trade. A 0 already
        # written by cleaning is a real no-trade minute.
        ticks = day["ticks"]
        active = (ticks > 0).astype(float).where(np.isfinite(ticks) & (ticks >= 0))
        out = pd.DataFrame(index=day.index)
        for h in fcfg.LIQUIDITY_WINDOWS:
            mean = spread.rolling(h, min_periods=1).mean()
            std = spread.rolling(h, min_periods=2).std(ddof=0)
            # Fewer than H valid quotes is allowed, but the clock window must
            # already cover H minutes and must not cross the day.
            mean.iloc[:h - 1] = np.nan
            std.iloc[:h - 1] = np.nan
            out[f"spread_mean_{h}m"] = mean
            out[f"spread_std_{h}m"] = std
            out[f"trade_minute_ratio_{h}m"] = active.rolling(h, min_periods=h).sum() / h
        result.loc[day.index, fcfg.LIQUIDITY_FEATURE_COLUMNS] = out[fcfg.LIQUIDITY_FEATURE_COLUMNS]

    return result


def calendar_features(data: pd.DataFrame) -> pd.DataFrame:
    """Calendar features: 09:30 is 0, and Monday through Friday are 0 through 4."""
    data = data.reset_index() if "timestamp" not in data.columns else data.copy()
    result = data[["asset", "timestamp"]].copy()
    times = data["timestamp"]
    # Use the cleaned local minute start. No timezone conversion and no prices.
    result["minute_from_open"] = times.dt.hour * 60 + times.dt.minute - (9 * 60 + 30)
    result["day_of_week"] = times.dt.dayofweek
    return result.sort_values(["asset", "timestamp"]).reset_index(drop=True)


def cross_asset_features(price_features: pd.DataFrame) -> pd.DataFrame:
    """Cross-asset means of the eight historical return and RV columns, excluding the asset itself.

    Uses historical returns and historical RV, not future labels. One row per
    asset and minute.
    """
    data = price_features.reset_index() if "timestamp" not in price_features.columns else price_features.copy()
    result = data[["asset", "timestamp"]].copy()
    for col in fcfg.CROSS_ASSET_SOURCE_COLUMNS:
        values = data[col]
        grouped = values.groupby(data["timestamp"])
        # Skip NaN within each column. Zero is included. Subtract the asset
        # itself instead of always dividing by 16.
        total = grouped.transform("sum") - values.fillna(0)
        count = grouped.transform("count") - values.notna().astype(int)
        # A missing own value does not block the other assets. NaN when no
        # other asset is valid.
        result[f"market_{col}"] = total / count.where(count > 0)
    return result.sort_values(["asset", "timestamp"]).reset_index(drop=True)


def build_labels(trade: pd.DataFrame) -> pd.DataFrame:
    """Future 5-, 15-, and 30-minute RV, log label, and validity for the current row.

    Training must not shift these labels again. The input is the cleaned
    same-day minute grid. Row t is the start of the minute, and its features
    are available at the end of that minute. The label uses r[t+1] through
    r[t+H] and does not include the current minute's return.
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
        # Same last-trade series as the historical return and RV. An original
        # NaN carries the last trade forward inside the day and is empty before
        # the first trade. A non-positive or infinite price stays invalid. The
        # original close is not modified.
        last_close = close.ffill().where(day["close"].isna() | close.notna())
        squared_returns = np.log(last_close).diff().pow(2)
        for h in fcfg.LABEL_HORIZONS:
            # The H-minute sum ending at t+H, shifted back to t, covers t+1
            # through t+H. It needs H complete returns after the fill. A no-trade
            # minute contributes zero, and the change is counted when trading
            # resumes. The end of the day stays NaN. The window does not cross
            # the session and does not skip a remaining gap.
            future_rv = np.sqrt(squared_returns.rolling(h, min_periods=h).sum().shift(-h))
            result.loc[day.index, f"future_rv_{h}m"] = future_rv
            # Zero volatility is a valid label: RV is 0 and the log label is log(epsilon).
            result.loc[day.index, fcfg.LABEL_COLUMNS[f"{h}m"]] = np.log(future_rv + fcfg.LABEL_EPSILON)
            result.loc[day.index, f"valid_{h}m"] = future_rv.notna()

    return result


def load_clean_data():
    """Read the three cleaned tables. Paths come from config."""
    return (pd.read_parquet(cfg.TRADE_PATH), pd.read_parquet(cfg.BID_PATH),
            pd.read_parquet(cfg.ASK_PATH))


def build_dataset(trade, bid, ask):
    """Join the 63 features and the aligned labels onto the trade minute key."""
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
        # Left join on the key. A missing quote does not drop the row, and a
        # quote-only minute does not add a prediction row.
        dataset = dataset.merge(table, on=["asset", "timestamp"], how="left")
    # Keep missing features and invalid labels. Training selects rows by task.
    # Do not dropna or standardize here.
    return dataset.sort_values(["asset", "timestamp"]).reset_index(drop=True)


def main():
    """Build the modeling table. Run from the project root: python -m src.features."""
    trade, bid, ask = load_clean_data()
    dataset = build_dataset(trade, bid, ask)
    cfg.DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(cfg.DATASET_PATH, index=False)
    print(f"Saved {len(dataset):,} rows and {len(dataset.columns)} columns to {cfg.DATASET_PATH}")


if __name__ == "__main__":
    main()
