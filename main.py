"""训练模型。

验证组拿到一折的训练集后调用 train_model，再用返回对象的 predict 得到预测。
时间切分、选参和评价不在这里实现。

特征只来自 config.FEATURE_COLUMNS（再去掉 FEATURE_EXCLUDE）。数据组以后
往总表里加列，不会自动进入模型；把新列名写进配置即可，数值列不用改训练代码。
类别列还要写进 config.CATEGORICAL_FEATURES。
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as cfg
from src.models import create_lasso, create_ridge, create_xgboost

MODEL_FACTORIES = {
    "ridge": create_ridge,
    "lasso": create_lasso,
    "xgboost": create_xgboost,
}
LINEAR_MODELS = {"ridge", "lasso"}
MODES = {"individual", "pooled", "normalized_pooled"}


def selected_feature_columns():
    """当前要送进模型的特征列。重复列、标签列和主键会被拒绝。"""
    excluded = set(cfg.FEATURE_EXCLUDE)
    columns = [column for column in cfg.FEATURE_COLUMNS if column not in excluded]
    if not columns:
        raise ValueError("FEATURE_COLUMNS 为空。在 config.py 里选择至少一列特征。")
    duplicates = [column for column in columns if columns.count(column) > 1]
    if duplicates:
        raise ValueError(f"FEATURE_COLUMNS 有重复列: {sorted(set(duplicates))}")

    forbidden = set(cfg.ID_COLUMNS) | set(cfg.LABEL_COLUMNS.values())
    forbidden.update(f"valid_{target}" for target in cfg.LABEL_COLUMNS)
    forbidden.update(f"future_rv_{target}" for target in cfg.LABEL_COLUMNS)
    overlap = [column for column in columns if column in forbidden]
    if overlap:
        raise ValueError(f"这些列不能作为特征: {overlap}")
    return columns


def _as_valid_mask(series):
    """把有效性标记转成布尔值。总表里的 valid_* 是 bool。"""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).to_numpy(dtype=float) != 0
    raise TypeError(f"{series.name} 应为布尔列，实际是 {series.dtype}")


def _one_hot_encoder():
    """兼容新旧版 scikit-learn 的 OneHotEncoder 参数名。"""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _fill_stat(stat, empty, zero_empty=False):
    """把均值或标准差里的缺失和零换成可计算的数。"""
    invalid = ~np.isfinite(stat)
    if zero_empty:
        invalid = invalid | (stat == 0)
    return stat.mask(invalid, empty).fillna(empty)


def _map_asset_stat(asset, by_asset, fallback):
    """按股票对齐训练时的均值或标准差；没见过的股票用全体统计量。"""
    aligned = {
        column: asset.map(by_asset[column]).fillna(fallback[column])
        for column in by_asset.columns
    }
    return pd.DataFrame(aligned, index=asset.index)


class _PreparedModel:
    """一只已经拟合好的模型，以及只在训练集上估计的填补和标准化。"""

    def __init__(self, model_name, mode, target, params):
        self.model_name = model_name
        self.mode = mode
        self.target = target
        self.params = dict(params)
        self.feature_columns = selected_feature_columns()
        self.categorical_columns = [
            column for column in self.feature_columns
            if column in set(cfg.CATEGORICAL_FEATURES)
        ]
        self.numeric_columns = [
            column for column in self.feature_columns
            if column not in self.categorical_columns
        ]
        self.label_column = cfg.LABEL_COLUMNS[target]
        self.estimator = None
        self.n_train_rows = 0
        self.training_assets = []
        self.imputer = None
        self.scaler = None
        self.category_encoder = None
        self.category_fill = {}
        self.asset_encoder = None
        self.asset_mean = None
        self.asset_std = None
        self.global_mean = None
        self.global_std = None

    def fit(self, data, y):
        """在已经筛过有效标签的 data 上拟合。y 与 data 行序一致。"""
        self._check_feature_frame(data)
        self.training_assets = data["asset"].astype(str).drop_duplicates().tolist()
        self.n_train_rows = len(data)
        if self.mode == "normalized_pooled":
            self._fit_asset_scale(data)
        features = self._transform(data, fitting=True)
        self.estimator = MODEL_FACTORIES[self.model_name](**self.params)
        self.estimator.fit(features, np.asarray(y, dtype=float))
        return self

    def predict(self, data):
        """对 data 的每一行给出预测，顺序和索引与输入一致。不按 valid_* 删行。"""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("predict 需要 DataFrame，列与训练集相同。")
        if data.empty:
            return pd.Series(dtype=float, index=data.index, name="y_pred")
        self._check_feature_frame(data)
        features = self._transform(data, fitting=False)
        prediction = self.estimator.predict(features)
        return pd.Series(prediction, index=data.index, name="y_pred")

    def _check_feature_frame(self, data):
        required = ["asset", *self.feature_columns]
        missing = [column for column in required if column not in data.columns]
        if missing:
            raise KeyError(f"数据缺少列: {missing}")
        if self.mode == "normalized_pooled" and data["asset"].isna().any():
            raise ValueError("normalized_pooled 的 asset 不能为空。")

    def _numeric_frame(self, data):
        if not self.numeric_columns:
            return pd.DataFrame(index=data.index)
        numeric = data[self.numeric_columns].apply(pd.to_numeric, errors="coerce")
        return numeric.replace([np.inf, -np.inf], np.nan)

    def _fit_asset_scale(self, data):
        """用每只股票自己的训练均值和标准差。缺失值不参与估计。"""
        numeric = self._numeric_frame(data)
        if numeric.empty:
            return
        asset = data["asset"].astype(str)
        self.asset_mean = _fill_stat(numeric.groupby(asset, sort=False).mean(), empty=0.0)
        self.asset_std = _fill_stat(numeric.groupby(asset, sort=False).std(ddof=0), empty=1.0, zero_empty=True)
        self.global_mean = _fill_stat(numeric.mean(), empty=0.0)
        self.global_std = _fill_stat(numeric.std(ddof=0), empty=1.0, zero_empty=True)

    def _scale_by_asset(self, data, numeric):
        asset = data["asset"].astype(str)
        mean = _map_asset_stat(asset, self.asset_mean, self.global_mean)
        std = _map_asset_stat(asset, self.asset_std, self.global_std)
        return (numeric - mean) / std

    def _transform(self, data, fitting):
        blocks = []
        numeric = self._numeric_frame(data)
        if self.mode == "normalized_pooled" and not numeric.empty:
            numeric = self._scale_by_asset(data, numeric)

        scale_linear = (
            self.model_name in LINEAR_MODELS
            and cfg.PREPROCESS_CONFIG.get("scale_linear_models", True)
            and self.mode != "normalized_pooled"
        )
        impute = self.model_name in LINEAR_MODELS
        if not numeric.empty:
            values = numeric.to_numpy(dtype=float)
            if impute and self.mode == "normalized_pooled":
                # 标准化后的 0 就是该股票自己的训练均值。
                values = np.where(np.isfinite(values), values, 0.0)
            elif impute:
                if fitting:
                    strategy = cfg.PREPROCESS_CONFIG.get("impute_strategy", "median")
                    self.imputer = SimpleImputer(strategy=strategy)
                    values = self.imputer.fit_transform(values)
                    statistics = np.asarray(self.imputer.statistics_, dtype=float)
                    missing_stat = ~np.isfinite(statistics)
                    if missing_stat.any():
                        statistics = statistics.copy()
                        statistics[missing_stat] = 0.0
                        self.imputer.statistics_ = statistics
                        values = self.imputer.transform(numeric.to_numpy(dtype=float))
                else:
                    values = self.imputer.transform(values)
                values = np.where(np.isfinite(values), values, 0.0)
            if scale_linear:
                if fitting:
                    self.scaler = StandardScaler()
                    values = self.scaler.fit_transform(values)
                else:
                    values = self.scaler.transform(values)
            blocks.append(values)

        if self.categorical_columns:
            blocks.append(self._encode_categories(data, fitting))
        if self.mode == "normalized_pooled":
            blocks.append(self._encode_asset(data, fitting))
        if not blocks:
            raise ValueError("没有可用特征。检查 FEATURE_COLUMNS 和 CATEGORICAL_FEATURES。")
        return blocks[0] if len(blocks) == 1 else np.hstack(blocks)

    def _category_frame(self, data):
        frame = data[self.categorical_columns].copy()
        for column in frame.columns:
            if pd.api.types.is_numeric_dtype(frame[column]):
                # 1 和 1.0 必须是同一个类别。
                frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
        return frame

    def _encode_categories(self, data, fitting):
        frame = self._category_frame(data)
        if fitting:
            self.category_fill = {}
            for column in frame.columns:
                observed = frame[column].dropna()
                if observed.empty:
                    fill = 0
                else:
                    modes = observed.mode(dropna=True)
                    fill = modes.iloc[0]
                self.category_fill[column] = fill
            self.category_encoder = _one_hot_encoder()
            filled = frame.fillna(self.category_fill)
            return np.asarray(self.category_encoder.fit_transform(filled), dtype=float)
        filled = frame.fillna(self.category_fill)
        return np.asarray(self.category_encoder.transform(filled), dtype=float)

    def _encode_asset(self, data, fitting):
        asset = data[["asset"]].astype(str)
        if fitting:
            self.asset_encoder = _one_hot_encoder()
            return np.asarray(self.asset_encoder.fit_transform(asset), dtype=float)
        return np.asarray(self.asset_encoder.transform(asset), dtype=float)


class _IndividualModels:
    """每只股票一个模型。预测时按 asset 分发；训练里没见过的股票为 NaN。"""

    def __init__(self, models, model_name, target, params):
        self.models = models
        self.model_name = model_name
        self.mode = "individual"
        self.target = target
        self.params = dict(params)
        self.feature_columns = selected_feature_columns()
        self.label_column = cfg.LABEL_COLUMNS[target]
        self.training_assets = list(models)
        self.n_train_rows = sum(model.n_train_rows for model in models.values())

    def predict(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("predict 需要 DataFrame，列与训练集相同。")
        if "asset" not in data.columns:
            raise KeyError("individual 预测需要 asset 列。")
        values = np.full(len(data), np.nan, dtype=float)
        if data.empty:
            return pd.Series(values, index=data.index, name="y_pred")
        asset = data["asset"].astype(str)
        for name, model in self.models.items():
            mask = asset.eq(name).to_numpy()
            if not mask.any():
                continue
            values[mask] = model.predict(data.loc[mask]).to_numpy()
        return pd.Series(values, index=data.index, name="y_pred")


def _training_rows(data, target):
    """只保留这个期限标签有效的行。其他期限的无效标签不影响这一行。"""
    if target not in cfg.LABEL_COLUMNS:
        known = ", ".join(cfg.LABEL_COLUMNS)
        raise KeyError(f"未知期限 {target!r}。可选: {known}")
    label = cfg.LABEL_COLUMNS[target]
    valid_column = f"valid_{target}"
    feature_columns = selected_feature_columns()
    required = ["asset", "timestamp", label, valid_column, *feature_columns]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise KeyError(f"训练集缺少列: {missing}")
    if data.duplicated(cfg.ID_COLUMNS).any():
        raise ValueError("训练集的 (asset, timestamp) 不唯一。")

    finite = np.isfinite(pd.to_numeric(data[label], errors="coerce").to_numpy(dtype=float))
    mask = _as_valid_mask(data[valid_column]) & finite
    train = data.loc[mask]
    if train.empty:
        raise ValueError(f"{target} 没有 valid_{target} 为 True 且标签有限的训练行。")
    if train["asset"].isna().any():
        raise ValueError("训练集的 asset 不能为空。")
    # 训练时不需要调用方的索引。重置后，按股票切分不会因为重复索引对错行。
    train = train.reset_index(drop=True)
    for column in feature_columns:
        if column in set(cfg.CATEGORICAL_FEATURES):
            continue
        if not pd.api.types.is_numeric_dtype(train[column]):
            raise TypeError(
                f"{column} 不是数值列。如果它是类别特征，把列名加入 "
                "config.CATEGORICAL_FEATURES。"
            )
    return train, label


def train_model(train_data, target, model_name, mode, params=None):
    """在给定训练集上拟合一个模型，返回带 predict 方法的对象。

    调用方负责把数据切到训练集。本函数不读测试集，也不计算指标。

    mode
        ``individual``：每只股票单独拟合，不做股票 one-hot。
        ``pooled``：所有股票一起拟合。线性模型用全体训练集做一次标准化。
        ``normalized_pooled``：用训练集里每只股票自己的均值和标准差做标准化，
        并加上股票 one-hot。训练集没见过的股票退回全体均值和标准差，one-hot 为 0。

    线性模型在训练集上做中位数填补。XGBoost 保留 NaN。填补和标准化的统计量
    都只来自这次传入的训练集。``params`` 覆盖 config.MODEL_PARAMS 里的同名项。
    """
    if model_name not in MODEL_FACTORIES:
        known = ", ".join(MODEL_FACTORIES)
        raise KeyError(f"未知模型 {model_name!r}。可选: {known}")
    if mode not in MODES:
        known = ", ".join(sorted(MODES))
        raise KeyError(f"未知训练方式 {mode!r}。可选: {known}")
    if not isinstance(train_data, pd.DataFrame):
        raise TypeError("train_data 需要是 DataFrame。")

    resolved = dict(cfg.MODEL_PARAMS.get(model_name, {}))
    if params:
        resolved.update(params)
    train, label = _training_rows(train_data, target)
    y = pd.to_numeric(train[label], errors="coerce")

    if mode == "individual":
        models = {}
        for asset, part in train.groupby(train["asset"].astype(str), sort=False):
            model = _PreparedModel(model_name, mode, target, resolved)
            model.fit(part, y.loc[part.index])
            models[asset] = model
        return _IndividualModels(models, model_name, target, resolved)

    model = _PreparedModel(model_name, mode, target, resolved)
    return model.fit(train, y)


def load_dataset():
    """读取 long-format 总表，并检查训练要用的列。"""
    data = pd.read_parquet(cfg.DATASET_PATH)
    if cfg.ASSETS:
        data = data[data["asset"].isin(cfg.ASSETS)]
    missing_id = [column for column in cfg.ID_COLUMNS if column not in data.columns]
    if missing_id:
        raise KeyError(f"总表缺少主键列: {missing_id}")
    if not pd.api.types.is_datetime64_any_dtype(data["timestamp"]):
        raise TypeError("timestamp 需要是 datetime。")
    if data.duplicated(cfg.ID_COLUMNS).any():
        raise ValueError("总表的 (asset, timestamp) 不唯一。")

    feature_columns = selected_feature_columns()
    missing = [column for column in feature_columns if column not in data.columns]
    for target in cfg.TARGETS:
        if target not in cfg.LABEL_COLUMNS:
            raise KeyError(f"TARGETS 中的 {target!r} 不在 LABEL_COLUMNS 里。")
        for column in (cfg.LABEL_COLUMNS[target], f"valid_{target}"):
            if column not in data.columns:
                missing.append(column)
    if missing:
        raise KeyError(f"总表缺少训练所需的列: {missing}")
    return data.sort_values(cfg.ID_COLUMNS).reset_index(drop=True)


def reserve_test(data):
    """按 cfg.SPLIT_CONFIG 留出最终 test，返回 development、test。"""
    raise NotImplementedError("验证组补充：按日期留出测试集，处理标签跨界。")


def run_validation(development, mode):
    """只使用开发集做时间验证和选参数，不接收 test。

    每一折的训练段确定后，用 train_model 拟合，再对验证段 predict。
    例如::

        model = train_model(train_fold, target, model_name, mode, params)
        y_pred = model.predict(valid_fold)

    指标、选参和保存配置由验证组实现。这里不生成 test 预测。
    """
    raise NotImplementedError("验证组补充：时间验证、选参数与配置保存。")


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
    """方案确定后单独运行：读取已保存配置、重训、测试，不再调参。

    重训时对完整 development 调用 train_model，参数用验证组保存的字典，
    然后 model.predict(test)。评价由评价组实现。
    """
    raise NotImplementedError("验证组补充：读取确定配置、最终重训和测试。")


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
