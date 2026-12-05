"""共用数据约定与模型实验配置；特征与标签生成定义见 feature_config.py。"""
from pathlib import Path

from feature_config import LABEL_COLUMNS

# 路径：原始数据、三张清洗表、特征总表和实验输出。
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
TRADE_PATH = CLEAN_DIR / "trades.parquet"
BID_PATH = CLEAN_DIR / "bids.parquet"
ASK_PATH = CLEAN_DIR / "asks.parquet"
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset.parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# 共用数据约定：原始时间已是纽约当地时间，清洗时仅附加时区。
TIMEZONE = "America/New_York"
ID_COLUMNS = ["asset", "timestamp"]

# 实验选择：从已生成的总表选列，不影响 features.py 生成哪些特征。
FEATURE_COLUMNS = []  # 待填写，例如 ["ret_1m", "rv_5m"]。
# TARGETS 使用期限简称，对应总表中的实际标签列：
TARGETS = ["5m", "15m", "30m"]  # 本次训练选择的标签。
# "5m" → "y_log_rv_5m"；"15m" → "y_log_rv_15m"；"30m" → "y_log_rv_30m"。
ASSETS = []  # 空列表表示使用全部股票。
MODELS = ["ridge", "lasso", "xgboost"]
EXPERIMENTS = ["individual", "pooled", "normalized_pooled"]

# 运行阶段：先验证选方案，确定并保存配置后再运行 "test"。
RUN_STAGE = "validate"

# 训练设置：训练组补充。
SPLIT_CONFIG = {}  # 最终测试期、时间验证折、间隔及标签跨界规则。
PARAM_GRIDS = {}  # 各模型的候选参数。
PREPROCESS_CONFIG = {}  # 模型训练时的缺失填补、标准化等设置。
SELECTION_METRIC = None  # 验证阶段选择方案使用的指标。
