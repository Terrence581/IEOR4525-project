"""创建三种回归模型，返回的模型使用 .fit() 训练、.predict() 预测。

本模块不读取数据、不切分日期、不决定按股票单独训练还是合并训练。
填补、标准化和股票 one-hot 的训练流程后续再接入。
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
    """用过去同期限的历史波动率生成基准预测，不需要拟合模型。"""
    # TODO：待历史 RV 字段、标签尺度和缺失处理规则确定后实现。
    raise NotImplementedError("待确定历史波动率基准的字段和计算口径。")
