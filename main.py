"""建议的主流程骨架，可由训练组调整；当前尚未实现完整实验。"""
import config as cfg
from src.models import create_ridge, create_lasso, create_xgboost
from src.evaluation import calculate_metrics

MODEL_FACTORIES = {
    "ridge": create_ridge,
    "lasso": create_lasso,
    "xgboost": create_xgboost,
}


def load_dataset():
    """读取 long-format 总表；具体 feature 和 label 从 cfg 选取。"""
    import pandas as pd

    data = pd.read_parquet(cfg.DATASET_PATH)
    if cfg.ASSETS:
        data = data[data["asset"].isin(cfg.ASSETS)]
    # TODO：检查主键唯一性、时间类型、所需字段和标签有效性。
    return data.sort_values(cfg.ID_COLUMNS).reset_index(drop=True)


def reserve_test(data):
    """按 cfg.SPLIT_CONFIG 留出最终 test，返回 development、test。"""
    raise NotImplementedError("训练组补充：按日期留出测试集，处理标签跨界。")


def run_validation(development, mode):
    """只使用开发集做时间验证和选参数，不接收 test。"""
    # 1. 遍历 cfg.TARGETS、cfg.MODELS、cfg.PARAM_GRIDS。
    #    X 从 cfg.FEATURE_COLUMNS 选取，y 从 cfg.LABEL_COLUMNS 选取。
    # 2. 按 cfg.SPLIT_CONFIG 做时间扩展验证，处理有效标签、间隔和跨界标签。
    # 3. 每折仅用训练部分拟合填补、缩放等处理；normalized_pooled 按股票
    #    标准化并加入 one-hot。每折使用 MODEL_FACTORIES 创建新模型。
    # 4. 对 validation 预测后调用 calculate_metrics，含 baseline 的共同样本比较。
    # 5. 按 cfg.SELECTION_METRIC 汇总成绩，保存验证预测、指标和选定配置。
    #    配置须包含 mode、股票（单股模式）、任务、模型、特征及预处理参数设置。
    #    输出到 cfg.OUTPUT_DIR；此阶段绝不生成 test 预测或指标。
    raise NotImplementedError("训练组补充：时间验证、选参数与配置保存。")


def run_individual(development):
    """实验一：每只股票分别做模型验证。"""
    for asset, asset_data in development.groupby("asset"):
        run_validation(asset_data, mode="individual")


def run_pooled(development):
    """实验二：所有股票合并做模型验证。"""
    run_validation(development, mode="pooled")


def run_normalized_pooled(development):
    """实验三：合并验证，每折内部按股票标准化并编码身份。"""
    run_validation(development, mode="normalized_pooled")


def run_final_test(development, test):
    """方案确定后单独运行：读取已保存配置、重训、测试，不再调参。"""
    # 1. 读取验证阶段保存且已确认的配置；缺少配置时应报错，不使用默认参数。
    # 2. 对每个已确定实验，按保存的特征、任务、模型和 mode 组织数据。
    #    individual 逐股重训；pooled 合并；normalized_pooled 按股处理后合并。
    # 3. 在完整 development 上重新拟合预处理和模型，随后预测 test。
    # 4. 预测完成后调用 calculate_metrics，保存最终模型、test 预测和指标。
    #    预测保留 asset、timestamp、任务、模型、mode 和 split="test"。
    # 5. test 指标只用于报告，不能据此返回修改参数或特征。
    raise NotImplementedError("训练组补充：读取确定配置、最终重训和测试。")


def main():
    if cfg.RUN_STAGE not in ("validate", "test"):
        raise ValueError("RUN_STAGE 只能为 validate 或 test。")
    if not cfg.FEATURE_COLUMNS or any(t not in cfg.LABEL_COLUMNS for t in cfg.TARGETS):
        raise ValueError("请先在 config.py 中补充特征列表和任务对应的标签列。")
    data = load_dataset()
    development, test = reserve_test(data)

    if cfg.RUN_STAGE == "validate":
        # 日常开发只运行这里，test 不传入验证流程。
        if "individual" in cfg.EXPERIMENTS:
            run_individual(development)
        if "pooled" in cfg.EXPERIMENTS:
            run_pooled(development)
        if "normalized_pooled" in cfg.EXPERIMENTS:
            run_normalized_pooled(development)
    else:
        # 手动切换到 test 后才执行最终测试。
        run_final_test(development, test)


if __name__ == "__main__":
    main()
