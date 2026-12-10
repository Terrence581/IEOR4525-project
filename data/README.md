# Data and Feature Dictionary

For environment setup, data preparation commands, validation, and final testing, see the [reproduction guide](../README.md). This document defines the data passed from preprocessing to model training.

## Files and conventions

| Path | Contents |
| --- | --- |
| `raw/<TICKER>.csv` | Original trade, bid, and ask blocks; preserve the source files |
| `clean/trades.parquet` | Cleaned trade minute bars |
| `clean/bids.parquet` | Cleaned bid minute bars |
| `clean/asks.parquet` | Cleaned ask minute bars |
| `processed/dataset.parquet` | Features and aligned future labels |

The three clean tables share the same `(asset, timestamp)` keys and each has nine columns: `asset`, `timestamp`, `open`, `high`, `low`, `close`, `value`, `volume`, and `ticks`. Files are aligned by keys, not by row position. Missingness and filling flags are used during cleaning and diagnostics, but are not included in these saved nine-column tables.

Timestamps are timezone-aware New York minute starts. Regular hours run from 09:30 through 15:59; the 09:30 bar is complete at 09:31. The grid is constructed for asset-dates observed in the trade data, so a completely absent asset-date is not automatically added. COIN has no rows before April 14, 2021.

Under the default cleaning configuration, prices are not forward-filled (`MAX_FILL_MINUTES = 0`); missing activity fields are written as zero. The feature-specific last-trade-price convention below does not modify those clean tables. Data files are excluded from Git, while this README and directory placeholders are tracked.

## Modeling table (`data/processed/dataset.parquet`)

**74 columns = 2 keys + 63 features + 9 label-related fields.** Rows are one asset ×
one minute, on the trade minute grid. A missing feature never removes a row.

| Field | Type | Meaning |
| --- | --- | --- |
| `asset` | string | Ticker. Not used as a numeric feature (one-hot only in the normalized-pooled pipeline) |
| `timestamp` | datetime | New York time, start of the minute |
| Features, RV and log labels | float | May be NaN. Returns and ratios are decimals, not percentages |
| `valid_5m`, `valid_15m`, `valid_30m` | bool | Whether the label for that horizon is valid |

### General rules

- Every historical intraday window **includes the current minute and never crosses days**. If a
  window is shorter than H minutes at the start of the day, the feature is NaN.
- **Prices for returns, RV and labels** use the last trade price of the same day. A NaN
  close is treated as "no trade" and forward-filled, but never across
  days. The input table is not modified. Before the first valid trade of the day the
  price stays NaN. After a valid prior price is available, a minute with no trade has a zero return. Non-positive or infinite
  closes are invalid.
- **Range and distance features** use the raw high, low and close from the clean table,
  not the forward-filled price.

### Price / volatility — 19 columns

| Feature | Columns | Definition |
| --- | --- | --- |
| Log return | `ret_1m`, `ret_5m`, `ret_15m`, `ret_30m` | Log of the current last-trade price over the price H minutes earlier. Only the two endpoints must be valid |
| Realized volatility | `rv_1m`, `rv_5m`, `rv_15m`, `rv_30m` | √Σ of the H one-minute squared log returns. Valid zeros are kept |
| Relative range | `range_5m`, `range_15m`, `range_30m` | (window max high − window min low) / current raw close |
| Distance to high | `dist_high_5m`, `dist_high_15m`, `dist_high_30m` | (window max high − current close) / current close |
| Distance to low | `dist_low_5m`, `dist_low_15m`, `dist_low_30m` | (current close − window min low) / current close |
| RV intensity ratio | `rv_intensity_ratio_5_30`, `rv_intensity_ratio_15_30` | (short RV / √short window) ÷ (long RV / √long window). NaN if either RV is missing or the denominator is zero |

Window extremes skip NaN, but H minutes must have elapsed. Each measure is NaN if an extremum it needs is unavailable or the current close is invalid. Distance to high needs only the high; distance to low needs only the low.

### Trading activity — 24 columns

| Feature | Columns | Definition |
| --- | --- | --- |
| Current activity | `trade_volume`, `trade_value`, `trade_ticks` | Volume, dollar value and number of trades in the current minute, as in the clean table |
| Volume sum / mean | `volume_sum_{5,15,30}m`, `volume_mean_{5,15,30}m` | Sum / mean of volume over the window |
| Value sum / mean | `value_sum_{5,15,30}m`, `value_mean_{5,15,30}m` | Sum / mean of dollar value over the window |
| Ticks sum / mean | `ticks_sum_{5,15,30}m`, `ticks_mean_{5,15,30}m` | Sum / mean of trade count over the window |
| Volume ratio | `volume_ratio_5_30`, `volume_ratio_15_30` | Short-window mean volume / long-window mean volume |
| Time-of-day volume z-score | `volume_tod_zscore` | (current volume − mean) / std of volume at the same minute over previous trading days |

- Sums and means require all H rows to be non-NaN. Zeros count normally. Volume ratios are NaN when either mean is missing or the long-window mean is nonpositive.
- `volume_tod_zscore` looks back **20 previous trading days** and needs at least **5
  valid values** (set in `feature_config.py`). It excludes the current day, skips NaN,
  keeps zeros and uses `ddof = 0`. It is NaN if the current value is missing, the history
  is too short or the std is zero. This is a rolling, past-only standardization, not a
  full-sample one.

### Quote / liquidity — 10 columns

These are the 10 columns removed when `USE_QUOTE_FEATURES = False`.

| Feature | Columns | Definition |
| --- | --- | --- |
| Relative spread | `relative_spread` | (ask close − bid close) / mid-price. NaN if either side is missing or the mid is zero. Quotes are not forward-filled |
| Mean relative spread | `spread_mean_5m`, `spread_mean_15m`, `spread_mean_30m` | Mean of valid relative spreads over the last H minutes. Needs ≥ 1 valid quote |
| Relative spread std | `spread_std_5m`, `spread_std_15m`, `spread_std_30m` | Std (`ddof = 0`) of valid relative spreads over the last H minutes. Needs ≥ 2 valid quotes. Zero if the spread is constant |
| Traded-minute ratio | `trade_minute_ratio_5m`, `trade_minute_ratio_15m`, `trade_minute_ratio_30m` | Minutes with trade ticks > 0 in the last H minutes, divided by H. Lies in [0, 1] |

- The rolling spread statistics accept only finite, positive quotes with
  bid close ≤ ask close. A zero spread (bid = ask) is valid. Crossed, missing and
  non-positive quotes are skipped. The window is still H calendar minutes; it never
  reaches further back to collect H quotes. When few quotes are valid, the statistics
  are less stable.
- The plain `relative_spread` does **not** apply this filter, so crossed quotes keep
  their value there. This difference is intentional, for backward compatibility.

### Calendar — 2 columns

| Column | Definition |
| --- | --- |
| `minute_from_open` | Minutes since 09:30: 0 at 09:30 and 389 at 15:59 |
| `day_of_week` | 0 = Monday … 4 = Friday. One-hot encoded during training |

### Cross-asset — 8 columns

| Feature | Columns |
| --- | --- |
| Average return of the other assets | `market_ret_1m`, `market_ret_5m`, `market_ret_15m`, `market_ret_30m` |
| Average RV of the other assets | `market_rv_1m`, `market_rv_5m`, `market_rv_15m`, `market_rv_30m` |

Each column is the equal-weighted mean of the corresponding feature across the **other**
assets at the same timestamp; the asset itself is excluded. NaN values are skipped and
zeros kept. The value is NaN if no other asset is valid. These columns are computed for
the full 17-asset universe and are not recomputed if training uses fewer assets.

### Labels and auxiliary fields — 9 columns (not features)

| Task | Training label | RV on the original scale | Validity flag |
| --- | --- | --- | --- |
| `5m` | `y_log_rv_5m` | `future_rv_5m` | `valid_5m` |
| `15m` | `y_log_rv_15m` | `future_rv_15m` | `valid_15m` |
| `30m` | `y_log_rv_30m` | `future_rv_30m` | `valid_30m` |

- The label on row t uses the same-day returns r[t+1] … r[t+H]. **Labels are already
  aligned, so do not shift them again.**
- If the remaining day is shorter than H, or H valid returns cannot be formed after
  forward-filling, the RV and log label are NaN and `valid` is False.
- If the starting price is valid and no trade occurs in the whole future window, RV is
  0 and `valid` is True.
- Validity is horizon-specific. Never call `dropna()` on the whole table.
