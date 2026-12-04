"""建议的实验配置，具体字段和方案由各组确认后补充。"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset.parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
ID_COLUMNS = ["stock", "timestamp"]

# 默认只做验证；方案确定并保存后，手动改为 "test" 运行最终测试。
RUN_STAGE = "validate"

# 数据组填写；示例：FEATURE_COLUMNS = ["ret_1m", "rv_5m"]
FEATURE_COLUMNS = []
# 示例：LABEL_COLUMNS = {"5m": "y_log_rv_5m"}，最终列名待确认。
LABEL_COLUMNS = {}
TARGETS = ["5m", "15m", "30m"]

# 可只运行其中一部分；股票列表为空表示使用全部股票。
EXPERIMENTS = ["individual", "pooled", "normalized_pooled"]
STOCKS = []
MODELS = ["ridge", "lasso", "xgboost"]

# 训练组补充：最终测试期、开发集内部的时间验证折、间隔及标签跨界规则。
SPLIT_CONFIG = {}
# 训练组补充：各模型候选参数、预处理设置和参数选择指标。
PARAM_GRIDS = {}
PREPROCESS_CONFIG = {}
SELECTION_METRIC = None
