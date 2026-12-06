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
# 数据组以后新增的列不会自动进入模型。要使用新列，把列名加进下面某一组，
# 或直接写进 FEATURE_COLUMNS。只想用少数几列时，把 FEATURE_COLUMNS 改成
# 例如 ["ret_1m", "rv_5m", "relative_spread"]。
PRICE_FEATURES = list(PRICE_FEATURE_COLUMNS)
ACTIVITY_FEATURES = list(ACTIVITY_FEATURE_COLUMNS)
QUOTE_FEATURES = ["relative_spread"]
LIQUIDITY_FEATURES = list(LIQUIDITY_FEATURE_COLUMNS)
CALENDAR_FEATURES = ["minute_from_open", "day_of_week"]
CROSS_ASSET_FEATURES = [f"market_{column}" for column in CROSS_ASSET_SOURCE_COLUMNS]
FEATURE_COLUMNS = (
    PRICE_FEATURES
    + ACTIVITY_FEATURES
    + QUOTE_FEATURES
    + LIQUIDITY_FEATURES
    + CALENDAR_FEATURES
    + CROSS_ASSET_FEATURES
)
# 从 FEATURE_COLUMNS 中去掉个别列，不必重写上面的列表。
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
    "lasso": {"alpha": 1e-3, "max_iter": 20000},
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
# 线性模型不能接受 NaN，用训练集的中位数填补后再标准化。
# XGBoost 保留 NaN。normalized_pooled 按股票标准化，不再做第二次整体标准化。
PREPROCESS_CONFIG = {
    "impute_strategy": "median",
    "scale_linear_models": True,
}

SPLIT_CONFIG = {
    "dev_start": "2021-01-01",
    "test_start": "2021-07-01",   # 含
    "test_end": "2021-08-01",     # 不含；删掉这一行则 test 包含 7 月 1 日之后的全部数据
    "val_months": ["2021-03", "2021-04", "2021-05", "2021-06"],
    "gap_minutes": None,
}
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
