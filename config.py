"""共用数据约定与模型实验配置；特征与标签生成定义见 feature_config.py。"""
from pathlib import Path

from feature_config import (
    ACTIVITY_FEATURE_COLUMNS,
    CROSS_ASSET_SOURCE_COLUMNS,
    LABEL_COLUMNS,
    LIQUIDITY_FEATURE_COLUMNS,
    PRICE_FEATURE_COLUMNS,
)

# 路径：原始数据、三张清洗表、特征总表和实验输出。
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"  # 17 个 Bloomberg 原始 CSV
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
TRADE_PATH = CLEAN_DIR / "trades.parquet"
BID_PATH = CLEAN_DIR / "bids.parquet"
ASK_PATH = CLEAN_DIR / "asks.parquet"
# src/preprocess.py 的输出：每块一张干净的分钟表（目前做到 Steps 1-4）。
# 和上面三个路径是同一组文件：preprocess 按块名写入，features 按路径读取。
CLEAN_PATHS = {"trd": TRADE_PATH, "bid": BID_PATH, "ask": ASK_PATH}
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset.parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
# Step 4b 的诊断表（CSV）存在这里
DATA_CHECKS_DIR = OUTPUT_DIR / "data_checks"

# 共用数据约定：原始时间已是纽约当地时间，清洗时仅附加时区。
TIMEZONE = "America/New_York"
ID_COLUMNS = ["asset", "timestamp"]

# 清洗设置（src/preprocess.py）。
# 常规交易时段；bar 用开始的那一分钟标记（每天 390 根）
RTH_START = "09:30"
RTH_END = "15:59"
# Step 4b：至少有这么多个资产同时三块都没有 bar 时，列出这一分钟
OUTAGE_MIN_ASSETS = 3
# Step 4c：缺失分钟的价格用上一根真实 bar 的 close 填充，最多填这么多分钟；
# 0 = 价格不填充（保持 NaN）。缺失分钟的 value、volume、ticks 一律为 0
MAX_FILL_MINUTES = 0
# Step 4c：Step 4b 发现的数据中断时段（很多资产同时三块都为空）；
# 这些分钟的价格不填充，并标记为 unknown
DATA_OUTAGES = [("2021-05-05 11:27", "2021-05-05 11:31")]

# 实验选择：从已生成的总表选列，不影响 features.py 生成哪些特征。
# 每次改下面的设置时同时改 RUN_NAME。验证和测试写到 outputs/<RUN_NAME>/，不会覆盖其他实验。
# 先保持 RUN_STAGE = "validate"；该目录验证完成后，再把 RUN_STAGE 改成 "test"。
# 测试使用该目录里保存的特征列表，不会重新读取这里的开关。
#
# 基准（三个流程、三个模型、三个期限）：RUN_NAME = "baseline"，下面保持默认。
# 回望窗口（只跑 Pipeline 3）：EXPERIMENTS 只留 "normalized_pooled"，
#   LOOKBACK_WINDOWS 分别设为 (5,)、(15,)、(30,) 和 (1, 5, 15, 30)，RUN_NAME 各用一个。
#   只含该分钟窗口的列，加上没有分钟窗口的列。跨窗口比值只在相关窗口都选中时保留。
# 报价和流动性：USE_QUOTE_FEATURES = False，窗口和流程按该实验设定，RUN_NAME 另起。
#   关掉后去掉全部 10 列：relative_spread、价差均值和标准差、trade_minute_ratio。
# 日内时段不用单独训练。baseline 测试会按 TEST_TIME_OF_DAY 给出分组指标。
# volume_tod_zscore 的 20 日回望在 feature_config.py，改它需要重新生成总表。
RUN_NAME = "baseline"
USE_QUOTE_FEATURES = True
LOOKBACK_WINDOWS = (1, 5, 15, 30)

def _feature(column, windows=(), quote=False):
    return {"column": column, "windows": tuple(windows), "quote": quote}

_FEATURE_SPECS = []
for _horizon in (1, 5, 15, 30):
    _FEATURE_SPECS += [
        _feature(f"ret_{_horizon}m", (_horizon,)),
        _feature(f"rv_{_horizon}m", (_horizon,)),
        _feature(f"market_ret_{_horizon}m", (_horizon,)),
        _feature(f"market_rv_{_horizon}m", (_horizon,)),
    ]
for _horizon in (5, 15, 30):
    _FEATURE_SPECS += [
        _feature(f"range_{_horizon}m", (_horizon,)),
        _feature(f"dist_high_{_horizon}m", (_horizon,)),
        _feature(f"dist_low_{_horizon}m", (_horizon,)),
        _feature(f"trade_minute_ratio_{_horizon}m", (_horizon,), quote=True),
    ]
    for _field in ("volume", "value", "ticks"):
        _FEATURE_SPECS += [
            _feature(f"{_field}_sum_{_horizon}m", (_horizon,)),
            _feature(f"{_field}_mean_{_horizon}m", (_horizon,)),
        ]
    for _stat in ("mean", "std"):
        _FEATURE_SPECS.append(_feature(f"spread_{_stat}_{_horizon}m", (_horizon,), quote=True))
for _short, _long in ((5, 30), (15, 30)):
    _FEATURE_SPECS += [
        _feature(f"rv_intensity_ratio_{_short}_{_long}", (_short, _long)),
        _feature(f"volume_ratio_{_short}_{_long}", (_short, _long)),
    ]
_FEATURE_SPECS += [
    _feature(f"trade_{_field}") for _field in ("volume", "value", "ticks")
]
_FEATURE_SPECS += [
    _feature("volume_tod_zscore"),
    _feature("relative_spread", quote=True),
    _feature("minute_from_open"),
    _feature("day_of_week"),
]

def _columns_for(use_quote, windows):
    selected = set(windows)
    columns = []
    for spec in _FEATURE_SPECS:
        if spec["quote"] and not use_quote:
            continue
        if spec["windows"] and not set(spec["windows"]).issubset(selected):
            continue
        columns.append(spec["column"])
    return columns

# 报价和流动性共 10 列。trade_minute_ratio 统计有成交的分钟比例，框架把它和价差放在同一类。
QUOTE_FEATURES = [spec["column"] for spec in _FEATURE_SPECS if spec["quote"]]
PRICE_FEATURES = list(PRICE_FEATURE_COLUMNS)
ACTIVITY_FEATURES = list(ACTIVITY_FEATURE_COLUMNS)
LIQUIDITY_FEATURES = list(LIQUIDITY_FEATURE_COLUMNS)
CALENDAR_FEATURES = ["minute_from_open", "day_of_week"]
CROSS_ASSET_FEATURES = [f"market_{column}" for column in CROSS_ASSET_SOURCE_COLUMNS]
FEATURE_COLUMNS = _columns_for(USE_QUOTE_FEATURES, LOOKBACK_WINDOWS)
# 再去掉个别列，不必改上面的开关。
FEATURE_EXCLUDE = []
# 这些列按类别做 one-hot，不再当作连续数值。新增类别列时把列名加到这里。
CATEGORICAL_FEATURES = ["day_of_week"]

# TARGETS 使用期限简称，对应总表中的实际标签列：
TARGETS = ["5m", "15m", "30m"]  # 本次训练选择的标签。
# "5m" → "y_log_rv_5m"；"15m" → "y_log_rv_15m"；"30m" → "y_log_rv_30m"。
ASSETS = []  # 空列表表示使用全部股票。
MODELS = ["ridge", "lasso", "xgboost"]
EXPERIMENTS = ["individual", "pooled", "normalized_pooled"]

# 运行阶段：先验证选方案，确定并保存配置后再运行 "test"。
RUN_STAGE = "validate"

# 未传入 params 时使用的默认参数。这不是调参结果；验证组在每一折里另选参数，
# 再把选定的字典传给 train_model(..., params=...)。
MODEL_PARAMS = {
    "ridge": {"alpha": 1.0},
    # tol 放宽到 1e-3：价差、滚动合计和均值是完全共线的，默认 1e-4 会让最小的 alpha 迭代到上限。
    # 预测几乎不变。网格搜索只改 alpha，这里的 max_iter 和 tol 会一起带上。
    "lasso": {"alpha": 1e-3, "max_iter": 20000, "tol": 1e-3},
    "xgboost": {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.08,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 20,
        "reg_lambda": 1.0,
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": 42,
        "verbosity": 0,
    },
}
# 线性模型不能接受 NaN，用训练集的中位数填补后，对最终特征矩阵做标准化。
# normalized_pooled 会先按股票标准化，线性模型再做这一次整体标准化。
# XGBoost 保留 NaN，不做整体标准化。
PREPROCESS_CONFIG = {
    "impute_strategy": "median",
    "scale_linear_models": True,
}

# 测试期为一个月，并且 17 只股票在其中每个交易日都有数据。
# 最早结束的是 NET、USX、TSLA、AMZN，最后交易日都是 2021-07-13。
# test_end 不含当天，所以最后一根纳入测试的 bar 属于 2021-07-13。
# 6 月 1 日至 6 月 13 日留在开发集里，最终测试前的重训会用到；不单独作为验证月，
# 因为这个月被测试起点切开了。
SPLIT_CONFIG = {
    "dev_start": "2021-01-01",
    "test_start": "2021-06-14",   # 含
    "test_end": "2021-07-14",     # 不含
    "val_months": ["2021-03", "2021-04", "2021-05"],
    "gap_minutes": None,
}
# 只影响 test 阶段的分组指标，不改变训练样本，也不筛选测试预测。
# 每个时段左闭右开。bar 记的是起点，当天最后一根是 15:59，所以 end 用 16:00 能覆盖到收盘。
# 想少测一个时段，从列表里删掉对应的一项即可。
TEST_TIME_OF_DAY = [
    {"name": "opening", "start": "09:30", "end": "11:30"},
    {"name": "midday", "start": "11:30", "end": "14:00"},
    {"name": "closing", "start": "14:00", "end": "16:00"},
]
# 验证组：各模型的候选参数。只写要搜索的参数，其余沿用 MODEL_PARAMS。
PARAM_GRIDS = {
    "ridge": [{"alpha": a} for a in [0.1, 1.0, 10.0, 100.0]],
    "lasso": [{"alpha": a} for a in [1e-4, 1e-3, 1e-2]],
    "xgboost": [
        {"max_depth": 4, "learning_rate": 0.08, "n_estimators": 200},
        {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 400},
    ],
}
# 用各折验证集平均 RMSE（log RV 尺度）选参数，越小越好。
SELECTION_METRIC = "rmse"
