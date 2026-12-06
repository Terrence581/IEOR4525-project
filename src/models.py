"""创建三种回归模型，返回的模型使用 .fit() 训练、.predict() 预测。

本模块不读取数据、不切分日期、不决定按股票单独训练还是合并训练。
填补、标准化和股票 one-hot 在 main.train_model 中完成。
"""


def create_ridge(**params):
    """创建 Ridge 模型；参数由调用方从配置传入。"""
    from sklearn.linear_model import Ridge

    return Ridge(**params)


def create_lasso(**params):
    """创建 Lasso 模型；参数由调用方从配置传入。"""
    from sklearn.linear_model import Lasso

    return Lasso(**params)


def create_xgboost(**params):
    """创建 XGBoost 回归模型；参数由调用方从配置传入。"""
    from xgboost import XGBRegressor

    return XGBRegressor(**params)


def historical_baseline(data, horizon):
    """用过去同期限的已实现波动率作基准，尺度与对数标签一致。

    horizon 用 "5m"、"15m" 或 "30m"。预测是 log(rv + LABEL_EPSILON)，
    与 y_log_rv 同一尺度，不拟合参数。rv 缺失时预测为 NaN。
    不在这里筛 ``valid_*``，评价时再和模型预测取共同样本。
    """
    import numpy as np
    import pandas as pd

    from feature_config import LABEL_EPSILON

    key = f"{horizon}m" if isinstance(horizon, int) else str(horizon)
    column = f"rv_{key}"
    if column not in data.columns:
        raise KeyError(f"基准预测需要列 {column}")
    realized = pd.to_numeric(data[column], errors="coerce")
    realized = realized.where(realized >= 0)
    prediction = np.log(realized + LABEL_EPSILON)
    prediction = prediction.where(realized.notna())
    return pd.Series(prediction.to_numpy(), index=data.index, name="y_baseline")
