"""共用数据约定与模型实验配置；特征与标签生成定义见 feature_config.py。"""
from pathlib import Path

from feature_config import LABEL_COLUMNS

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
