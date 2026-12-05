"""特征与标签的生成配置；修改计算参数后需重新生成总表。"""

# 4.1 价格与波动率特征：计算窗口以分钟为单位。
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

# 4.2 成交活跃度：日内窗口以分钟为单位。
ACTIVITY_WINDOWS = (5, 15, 30)
VOLUME_RATIO_WINDOWS = ((5, 30), (15, 30))
# 可调整的示例参数，尚未通过实验选定；只能根据开发集确定。
VOLUME_TOD_LOOKBACK_DAYS = 20
VOLUME_TOD_MIN_DAYS = 5
ACTIVITY_FEATURE_COLUMNS = (
    [f"trade_{col}" for col in ("volume", "value", "ticks")]
    + [f"{col}_{stat}_{h}m" for col in ("volume", "value", "ticks")
       for h in ACTIVITY_WINDOWS for stat in ("sum", "mean")]
    + [f"volume_ratio_{short}_{long}" for short, long in VOLUME_RATIO_WINDOWS]
    + ["volume_tod_zscore"]
)

# 新增流动性统计：候选窗口统一生成，训练时可选择单窗口或多窗口。
LIQUIDITY_WINDOWS = (5, 15, 30)
LIQUIDITY_FEATURE_COLUMNS = (
    [f"spread_{stat}_{h}m" for stat in ("mean", "std") for h in LIQUIDITY_WINDOWS]
    + [f"trade_minute_ratio_{h}m" for h in LIQUIDITY_WINDOWS]
)

# 4.4 跨资产特征使用的历史收益率和波动率。
CROSS_ASSET_SOURCE_COLUMNS = (
    [f"ret_{h}m" for h in PRICE_RETURN_WINDOWS]
    + [f"rv_{h}m" for h in PRICE_RV_WINDOWS]
)

# 标签生成：总表始终生成以下全部期限，不受训练 TARGETS 选择影响。
LABEL_HORIZONS = (5, 15, 30)
LABEL_EPSILON = 1e-8  # 避免零 RV 取对数；评价反变换使用同一个值。
LABEL_COLUMNS = {f"{h}m": f"y_log_rv_{h}m" for h in LABEL_HORIZONS}

