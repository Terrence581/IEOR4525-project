"""Parameters for feature and label construction.

Rebuild the modeling table after changing any value here.
"""

# 4.1 Price and volatility. Windows are in minutes.
PRICE_RETURN_WINDOWS = (1, 5, 15, 30)
PRICE_RV_WINDOWS = (1, 5, 15, 30)
PRICE_RANGE_WINDOWS = (5, 15, 30)
PRICE_RV_RATIO_WINDOWS = ((5, 30), (15, 30))
PRICE_FEATURE_COLUMNS = (
    [f"ret_{h}m" for h in PRICE_RETURN_WINDOWS]
    + [f"rv_{h}m" for h in PRICE_RV_WINDOWS]
    + [f"range_{h}m" for h in PRICE_RANGE_WINDOWS]
    + [f"dist_high_{h}m" for h in PRICE_RANGE_WINDOWS]
    + [f"dist_low_{h}m" for h in PRICE_RANGE_WINDOWS]
    + [f"rv_intensity_ratio_{s}_{l}" for s, l in PRICE_RV_RATIO_WINDOWS]
)

# 4.2 Trading activity. Intraday windows are in minutes.
ACTIVITY_WINDOWS = (5, 15, 30)
VOLUME_RATIO_WINDOWS = ((5, 30), (15, 30))
# Chosen on the development sample only. Not tuned on the test window.
VOLUME_TOD_LOOKBACK_DAYS = 20
VOLUME_TOD_MIN_DAYS = 5
ACTIVITY_FEATURE_COLUMNS = (
    [f"trade_{col}" for col in ("volume", "value", "ticks")]
    + [f"{col}_{stat}_{h}m" for col in ("volume", "value", "ticks")
       for h in ACTIVITY_WINDOWS for stat in ("sum", "mean")]
    + [f"volume_ratio_{short}_{long}" for short, long in VOLUME_RATIO_WINDOWS]
    + ["volume_tod_zscore"]
)

# Rolling liquidity statistics. Every window is built; training may keep one or more.
LIQUIDITY_WINDOWS = (5, 15, 30)
LIQUIDITY_FEATURE_COLUMNS = (
    [f"spread_{stat}_{h}m" for stat in ("mean", "std") for h in LIQUIDITY_WINDOWS]
    + [f"trade_minute_ratio_{h}m" for h in LIQUIDITY_WINDOWS]
)

# 4.4 Cross-asset features use these historical returns and realized volatilities.
CROSS_ASSET_SOURCE_COLUMNS = (
    [f"ret_{h}m" for h in PRICE_RETURN_WINDOWS]
    + [f"rv_{h}m" for h in PRICE_RV_WINDOWS]
)

# The table always contains every horizon below, regardless of config.TARGETS.
LABEL_HORIZONS = (5, 15, 30)
LABEL_EPSILON = 1e-8  # Keeps log(0) finite. Evaluation uses the same constant.
LABEL_COLUMNS = {f"{h}m": f"y_log_rv_{h}m" for h in LABEL_HORIZONS}
