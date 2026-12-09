"""Shared data conventions and experiment settings.

Feature and label construction is defined in feature_config.py. The switches
below choose which of those columns enter a model. They do not change the
columns written by src/features.py.
"""
from pathlib import Path

from feature_config import (
    ACTIVITY_FEATURE_COLUMNS,
    CROSS_ASSET_SOURCE_COLUMNS,
    LABEL_COLUMNS,
    LIQUIDITY_FEATURE_COLUMNS,
    PRICE_FEATURE_COLUMNS,
)

# Paths: raw Bloomberg files, three clean tables, the modeling table, and outputs.
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"  # 17 Bloomberg CSVs
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
TRADE_PATH = CLEAN_DIR / "trades.parquet"
BID_PATH = CLEAN_DIR / "bids.parquet"
ASK_PATH = CLEAN_DIR / "asks.parquet"
# One clean minute table per block. preprocess writes them by block name;
# features reads them by path.
CLEAN_PATHS = {"trd": TRADE_PATH, "bid": BID_PATH, "ask": ASK_PATH}
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset.parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
# Step 4b diagnostic CSVs.
DATA_CHECKS_DIR = OUTPUT_DIR / "data_checks"

# Raw timestamps are already New York local time. Cleaning only attaches the zone.
TIMEZONE = "America/New_York"
ID_COLUMNS = ["asset", "timestamp"]

# Cleaning settings used by src/preprocess.py.
# Regular trading hours. A bar is labeled by its start minute (390 bars a day).
RTH_START = "09:30"
RTH_END = "15:59"
# Step 4b: list a minute when at least this many assets are missing all three blocks.
OUTAGE_MIN_ASSETS = 3
# Step 4c: fill a missing price with the previous real close, for at most this
# many minutes. 0 leaves prices as NaN. Missing value, volume, and ticks are 0.
MAX_FILL_MINUTES = 0
# Minutes found in Step 4b where many assets are empty in all three blocks.
# Prices in these minutes are not filled, and the minutes are marked unknown.
DATA_OUTAGES = [("2021-05-05 11:27", "2021-05-05 11:31")]

# Experiment switches. Change RUN_NAME whenever the settings below change.
# Validation and test write to outputs/<RUN_NAME>/ and do not overwrite other runs.
# Leave RUN_STAGE = "validate" until that directory has a saved configuration,
# then set it to "test". The test stage uses the saved feature list and does
# not re-read USE_QUOTE_FEATURES, LOOKBACK_WINDOWS, EXPERIMENTS, or MODELS.
#
# Baseline (three pipelines, three models, three horizons): RUN_NAME = "baseline"
# and the defaults below.
# Lookback windows (Pipeline 3 only): set EXPERIMENTS to ["normalized_pooled"]
# and LOOKBACK_WINDOWS to (5,), (15,), (30,), and (1, 5, 15, 30), each with its
# own RUN_NAME. A column is kept when every minute window it uses is selected.
# Windowless columns are always kept. A cross-window ratio is kept only when
# both of its windows are selected.
# Quote and liquidity ablation: USE_QUOTE_FEATURES = False, with its own RUN_NAME.
# That drops all 10 columns: relative_spread, spread mean and standard deviation,
# and trade_minute_ratio.
# Time of day does not need a separate fit. A baseline test reports
# TEST_TIME_OF_DAY groups from the same predictions.
# The 20-day lookback of volume_tod_zscore is VOLUME_TOD_LOOKBACK_DAYS in
# feature_config.py. Changing it requires rebuilding the dataset.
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


# Ten quote and liquidity columns. trade_minute_ratio is the share of minutes
# with a trade, and is grouped with the spread features.
QUOTE_FEATURES = [spec["column"] for spec in _FEATURE_SPECS if spec["quote"]]
PRICE_FEATURES = list(PRICE_FEATURE_COLUMNS)
ACTIVITY_FEATURES = list(ACTIVITY_FEATURE_COLUMNS)
LIQUIDITY_FEATURES = list(LIQUIDITY_FEATURE_COLUMNS)
CALENDAR_FEATURES = ["minute_from_open", "day_of_week"]
CROSS_ASSET_FEATURES = [f"market_{column}" for column in CROSS_ASSET_SOURCE_COLUMNS]
FEATURE_COLUMNS = _columns_for(USE_QUOTE_FEATURES, LOOKBACK_WINDOWS)
# Drop individual names without changing the switches above.
FEATURE_EXCLUDE = []
# One-hot encoded. Add a column name here when a new categorical feature is used.
CATEGORICAL_FEATURES = ["day_of_week"]

# Short horizon names. "5m" -> y_log_rv_5m, and likewise for 15m and 30m.
TARGETS = ["5m", "15m", "30m"]
ASSETS = []  # Empty means every asset.
MODELS = ["ridge", "lasso", "xgboost"]
EXPERIMENTS = ["individual", "pooled", "normalized_pooled"]

# Validate and save a specification before running "test".
RUN_STAGE = "validate"

# Defaults used when a caller does not pass params. Validation searches
# PARAM_GRIDS and passes the chosen dictionary to train_model(..., params=...).
MODEL_PARAMS = {
    "ridge": {"alpha": 1.0},
    # tol is 1e-3 because spreads and rolling sums versus means are exactly
    # collinear. The default 1e-4 runs the smallest alpha to the iteration cap.
    # Predictions are unchanged at the reported precision. The grid overrides
    # alpha only; max_iter and tol stay with the fitted model.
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
# Linear models cannot take NaN. They are median-imputed, then the finished
# design matrix is standardized. normalized_pooled standardizes by asset first
# and then applies this second standardization. XGBoost keeps NaN and skips it.
PREPROCESS_CONFIG = {
    "impute_strategy": "median",
    "scale_linear_models": True,
}

# One test month on which all 17 assets have a bar every session.
# NET, USX, TSLA, and AMZN end on 2021-07-13. test_end is exclusive, so the
# last bar in the test window belongs to 2021-07-13. June 1-13 stays in the
# development sample and is used by the final refit. It is not a validation
# month, because the test start splits June.
SPLIT_CONFIG = {
    "dev_start": "2021-01-01",
    "test_start": "2021-06-14",   # inclusive
    "test_end": "2021-07-14",     # exclusive
    "val_months": ["2021-03", "2021-04", "2021-05"],
    "gap_minutes": None,
}
# Grouping only. This does not change the training rows or drop test predictions.
# Each window is left-closed and right-open. Bars are labeled by their start, and
# the last bar of the day is 15:59, so an end of 16:00 includes the close.
# Delete an entry to skip that period.
TEST_TIME_OF_DAY = [
    {"name": "opening", "start": "09:30", "end": "11:30"},
    {"name": "midday", "start": "11:30", "end": "14:00"},
    {"name": "closing", "start": "14:00", "end": "16:00"},
]
# Candidates. Unlisted settings stay at MODEL_PARAMS.
PARAM_GRIDS = {
    "ridge": [{"alpha": a} for a in [0.1, 1.0, 10.0, 100.0]],
    "lasso": [{"alpha": a} for a in [1e-4, 1e-3, 1e-2]],
    "xgboost": [
        {"max_depth": 4, "learning_rate": 0.08, "n_estimators": 200},
        {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 400},
    ],
}
# Choose the candidate with the lowest mean validation RMSE on log realized volatility.
SELECTION_METRIC = "rmse"
