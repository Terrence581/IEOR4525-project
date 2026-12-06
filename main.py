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

import argparse
import json
import time
import warnings
from datetime import datetime

from src.evaluation import calculate_metrics
from src.models import historical_baseline

HIGHER_IS_BETTER = {"r2", "r2_vs_baseline", "spearman", "pr_auc", "recall"}
_FALLBACK_WARNED = False


def _log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _horizon_minutes(target):
    return int(str(target).rstrip("m"))


def _as_timestamp(value, reference):
    """把配置里的日期转成与数据相同时区的 Timestamp；总表的 timestamp 带纽约时区。"""
    stamp = pd.Timestamp(value)
    tz = getattr(reference.dt, "tz", None)
    if tz is not None and stamp.tzinfo is None:
        stamp = stamp.tz_localize(tz)
    return stamp


def _basic_metrics(y_true, y_pred, y_baseline):
    """评价组的 calculate_metrics 完成前的临时指标，口径相同（log RV 尺度）。"""
    error = y_pred - y_true
    result = {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
    }
    if y_baseline is not None:
        sse_base = float(np.sum((y_baseline - y_true) ** 2))
        result["r2_vs_baseline"] = float(1 - np.sum(error ** 2) / sse_base) if sse_base > 0 else np.nan
    return result


def _metrics(y_true, y_pred, y_baseline=None):
    """在真实值、预测值（和 baseline）都有效的共同样本上计算指标。"""
    global _FALLBACK_WARNED
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if y_baseline is not None:
        y_baseline = np.asarray(y_baseline, dtype=float)
        mask &= np.isfinite(y_baseline)
        y_baseline = y_baseline[mask]
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"n": 0}
    try:
        result = dict(calculate_metrics(y_true, y_pred, y_baseline))
    except NotImplementedError:
        if not _FALLBACK_WARNED:
            _log("提示：src/evaluation.calculate_metrics 尚未实现，暂用 MAE / RMSE / R² vs baseline")
            _FALLBACK_WARNED = True
        result = _basic_metrics(y_true, y_pred, y_baseline)
    result.setdefault("n", int(len(y_true)))
    return result


def reserve_test(data):
    """按 cfg.SPLIT_CONFIG 留出最终 test，返回 development、test。

    开发集末尾 t 的标签用到 t+1…t+H，若伸进 test 期，则该期限的 valid 置为 False。
    """
    split = cfg.SPLIT_CONFIG
    if not split:
        raise ValueError("config.SPLIT_CONFIG 为空。")
    timestamps = data["timestamp"]
    test_start = _as_timestamp(split["test_start"], timestamps)

    dev_mask = timestamps < test_start
    if split.get("dev_start"):
        dev_mask &= timestamps >= _as_timestamp(split["dev_start"], timestamps)
    test_mask = timestamps >= test_start
    if split.get("test_end"):
        test_mask &= timestamps < _as_timestamp(split["test_end"], timestamps)

    development = data.loc[dev_mask].copy()
    test = data.loc[test_mask].copy()
    if development.empty or test.empty:
        raise ValueError(
            f"开发集 {len(development)} 行、test {len(test)} 行；数据时间范围为 "
            f"{timestamps.min()} 至 {timestamps.max()}，请检查 config.SPLIT_CONFIG。"
        )

    for target in cfg.TARGETS:
        crosses = development["timestamp"] + pd.Timedelta(minutes=_horizon_minutes(target)) >= test_start
        development.loc[crosses, f"valid_{target}"] = False

    _log(f"开发集 {len(development):,} 行（{development['timestamp'].min():%Y-%m-%d} 至 "
         f"{development['timestamp'].max():%Y-%m-%d}）；test {len(test):,} 行已留出，验证阶段不使用")
    return development.reset_index(drop=True), test.reset_index(drop=True)


def _task_rows(data, target):
    """某个期限的评价样本：valid 为真、标签有限、历史 RV baseline 可算。

    所有模型和 baseline 都在这批行上比较。特征缺失不删行，由 train_model 处理。
    """
    label = cfg.LABEL_COLUMNS[target]
    baseline = historical_baseline(data, target)
    y = pd.to_numeric(data[label], errors="coerce")
    mask = _as_valid_mask(data[f"valid_{target}"]) & np.isfinite(y.to_numpy(dtype=float)) & baseline.notna().to_numpy()
    rows = data.loc[mask].copy()
    rows["_y"] = y.loc[mask].to_numpy(dtype=float)
    rows["_y_base"] = baseline.loc[mask].to_numpy(dtype=float)
    return rows.reset_index(drop=True)


def _make_folds(rows, target):
    """扩展窗口时间验证。第 k 折：验证 = 第 k 个验证月；训练 = 满足 t + H < 验证月开始 的全部开发数据。"""
    split = cfg.SPLIT_CONFIG
    gap = split.get("gap_minutes")
    gap = _horizon_minutes(target) if gap is None else gap
    timestamps = rows["timestamp"]
    folds = []
    for k, month in enumerate(split["val_months"], start=1):
        val_start = _as_timestamp(month, timestamps)
        val_end = val_start + pd.offsets.MonthBegin(1)
        train_index = np.flatnonzero((timestamps < val_start - pd.Timedelta(minutes=gap)).to_numpy())
        val_index = np.flatnonzero(((timestamps >= val_start) & (timestamps < val_end)).to_numpy())
        if len(train_index) == 0 or len(val_index) == 0:
            warnings.warn(f"{target} 第 {k} 折（{month}）训练或验证为空，跳过", stacklevel=2)
            continue
        folds.append((k, train_index, val_index))
    return folds


def _full_params(model_name, params):
    resolved = dict(cfg.MODEL_PARAMS.get(model_name, {}))
    resolved.update(params or {})
    return resolved


def _prediction_frame(rows, target, mode, model_name, param_id, fold, split, y_pred):
    return pd.DataFrame({
        "asset": rows["asset"].to_numpy(),
        "timestamp": rows["timestamp"].to_numpy(),
        "task": target, "model": model_name, "mode": mode,
        "param_id": param_id, "fold": fold, "split": split,
        "y_true": rows["_y"].to_numpy(),
        "y_pred": np.asarray(y_pred, dtype=float),
        "y_base": rows["_y_base"].to_numpy(),
    })


def run_validation(development, mode):
    """只使用开发集做时间验证和选参数，不接收 test。

    对每个期限、模型和候选参数：每一折用 train_model 在训练段拟合（填补、标准化等
    只用训练段），对验证段 predict，再计算指标。按 cfg.SELECTION_METRIC 的各折平均
    选参数。individual 模式下同一组参数用于所有股票（由 train_model 逐股拟合）。
    """
    out_dir = cfg.OUTPUT_DIR / "validate" / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, predictions = [], []

    for target in cfg.TARGETS:
        rows = _task_rows(development, target)
        folds = _make_folds(rows, target)
        if not folds:
            warnings.warn(f"{mode} {target} 没有可用的折，跳过", stacklevel=2)
            continue
        _log(f"{mode} | {target} | 样本 {len(rows):,} 行 | " + "，".join(
            f"折{k} 训练{len(tr):,}/验证{len(va):,}" for k, tr, va in folds))

        for k, _, val_index in folds:
            part = rows.iloc[val_index]
            metric_rows.append({"task": target, "model": "baseline", "param_id": 0, "params": "{}", "fold": k,
                                **_metrics(part["_y"], part["_y_base"], part["_y_base"])})

        for model_name in cfg.MODELS:
            for param_id, params in enumerate(cfg.PARAM_GRIDS[model_name]):
                started = time.time()
                for k, train_index, val_index in folds:
                    train_part, val_part = rows.iloc[train_index], rows.iloc[val_index]
                    model = train_model(train_part, target, model_name, mode, params)
                    y_pred = model.predict(val_part).to_numpy()
                    metric_rows.append({"task": target, "model": model_name, "param_id": param_id,
                                        "params": json.dumps(params), "fold": k,
                                        **_metrics(val_part["_y"], y_pred, val_part["_y_base"])})
                    predictions.append(_prediction_frame(val_part, target, mode, model_name,
                                                         param_id, k, "validation", y_pred))
                scores = [r[cfg.SELECTION_METRIC] for r in metric_rows
                          if r["task"] == target and r["model"] == model_name and r["param_id"] == param_id]
                _log(f"  {mode} | {target} | {model_name:<7} | 参数{param_id} {params} | "
                     f"平均 {cfg.SELECTION_METRIC} {np.nanmean(scores):.4f} | {time.time() - started:.0f}s")

    if not metric_rows:
        return {"choices": [], "predictions": pd.DataFrame()}

    # ---- 选参：各折平均 ----
    fold_metrics = pd.DataFrame(metric_rows)
    numeric = [c for c in fold_metrics.columns
               if c not in ("task", "model", "param_id", "params", "fold")
               and pd.api.types.is_numeric_dtype(fold_metrics[c])]
    average = fold_metrics.groupby(["task", "model", "param_id", "params"], as_index=False)[numeric].mean()
    metric = cfg.SELECTION_METRIC
    higher = metric in HIGHER_IS_BETTER
    grouped = average.groupby(["task", "model"])[metric]
    best = average.loc[grouped.idxmax() if higher else grouped.idxmin()].reset_index(drop=True)
    best.insert(0, "mode", mode)

    choices = [{
        "mode": mode, "task": r.task, "model": r.model,
        "params": _full_params(r.model, json.loads(r.params)),
        "grid_params": json.loads(r.params),
        "selection_metric": metric, "validation_score": float(getattr(r, metric)),
    } for r in best.itertuples() if r.model != "baseline"]

    predictions = pd.concat(predictions, ignore_index=True)
    keep = best.loc[best["model"] != "baseline", ["task", "model", "param_id"]]
    predictions = predictions.merge(keep, on=["task", "model", "param_id"])

    fold_metrics.insert(0, "mode", mode)
    fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    best.to_csv(out_dir / "summary.csv", index=False)
    return {"choices": choices, "predictions": predictions, "fold_metrics": fold_metrics}


def run_individual(development):
    """实验一：每只股票分别建模（train_model 在每折内逐股拟合）。"""
    return run_validation(development, mode="individual")


def run_pooled(development):
    """实验二：所有股票合并做模型验证。"""
    return run_validation(development, mode="pooled")


def run_normalized_pooled(development):
    """实验三：合并验证，每折内部按股票标准化并编码身份。"""
    return run_validation(development, mode="normalized_pooled")


def _summarize_validation(results):
    """汇总三种方式，并在共同样本上比较：只保留每个 (期限, 折) 里所有方案都有预测的行。"""
    out_dir = cfg.OUTPUT_DIR / "validate"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [r for r in results if r["choices"]]
    if not results:
        raise RuntimeError("没有任何验证结果。")
    predictions = pd.concat([r["predictions"] for r in results], ignore_index=True)
    pd.concat([r["fold_metrics"] for r in results]).to_csv(out_dir / "fold_metrics.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv.gz", index=False)

    # 共同样本：individual 下训练期没有数据的股票（如 COIN 的前两折）没有预测
    predictions = predictions[np.isfinite(predictions["y_pred"])]
    n_schemes = predictions.groupby("task")[["mode", "model"]].apply(lambda g: len(g.drop_duplicates()))
    counts = predictions.groupby(["task", "fold", "asset", "timestamp"])["y_pred"].transform("size")
    common = predictions[counts.to_numpy() == predictions["task"].map(n_schemes).to_numpy()]

    rows = []
    for (task, fold, mode, model), part in common.groupby(["task", "fold", "mode", "model"]):
        rows.append({"task": task, "fold": fold, "mode": mode, "model": model,
                     **_metrics(part["y_true"], part["y_pred"], part["y_base"])})
    base = common.drop_duplicates(["task", "fold", "asset", "timestamp"])
    for (task, fold), part in base.groupby(["task", "fold"]):
        rows.append({"task": task, "fold": fold, "mode": "-", "model": "baseline",
                     **_metrics(part["y_true"], part["y_base"], part["y_base"])})
    per_fold = pd.DataFrame(rows)
    numeric = [c for c in per_fold.columns if c not in ("task", "fold", "mode", "model")
               and pd.api.types.is_numeric_dtype(per_fold[c])]
    comparison = per_fold.groupby(["task", "mode", "model"], as_index=False)[numeric].mean()
    order = {t: i for i, t in enumerate(cfg.TARGETS)}
    higher = cfg.SELECTION_METRIC in HIGHER_IS_BETTER
    comparison = (comparison.assign(_o=comparison["task"].map(order))
                  .sort_values(["_o", cfg.SELECTION_METRIC], ascending=[True, higher]).drop(columns="_o"))
    comparison.to_csv(out_dir / "comparison.csv", index=False)
    pd.concat([pd.read_csv(cfg.OUTPUT_DIR / "validate" / r["choices"][0]["mode"] / "summary.csv")
               for r in results]).to_csv(out_dir / "summary.csv", index=False)

    selected = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset_path": str(cfg.DATASET_PATH),
        "feature_columns": selected_feature_columns(),
        "split": cfg.SPLIT_CONFIG,
        "selection_metric": cfg.SELECTION_METRIC,
        "choices": [c for r in results for c in r["choices"]],
    }
    with open(out_dir / "selected_config.json", "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2, default=str)

    _log("验证完成。三种方式在共同样本上的比较（各折平均）：")
    print(comparison.to_string(index=False, float_format="%.4f"))
    _log(f"结果已保存到 {out_dir}")


def run_final_test(development, test):
    """方案确定后单独运行：读取已保存配置、重训、测试，不再调参。"""
    path = cfg.OUTPUT_DIR / "validate" / "selected_config.json"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，请先运行 validate 阶段。")
    with open(path, encoding="utf-8") as f:
        selected = json.load(f)
    if selected["feature_columns"] != selected_feature_columns():
        raise ValueError("当前特征列表与验证时不同；test 阶段不能更改方案，请重新验证。")

    out_dir = cfg.OUTPUT_DIR / "test"
    out_dir.mkdir(parents=True, exist_ok=True)
    test_start = _as_timestamp(cfg.SPLIT_CONFIG["test_start"], development["timestamp"])
    rows_out, predictions = [], []

    for target in cfg.TARGETS:
        choices = [c for c in selected["choices"] if c["task"] == target]
        if not choices:
            continue
        dev_rows, test_rows = _task_rows(development, target), _task_rows(test, target)
        gap = cfg.SPLIT_CONFIG.get("gap_minutes")
        gap = _horizon_minutes(target) if gap is None else gap
        train_rows = dev_rows[dev_rows["timestamp"] < test_start - pd.Timedelta(minutes=gap)]
        _log(f"{target} | 用开发集 {len(train_rows):,} 行重训，test {len(test_rows):,} 行")
        rows_out.append({"task": target, "mode": "-", "model": "baseline", "params": "{}",
                         **_metrics(test_rows["_y"], test_rows["_y_base"], test_rows["_y_base"])})
        for choice in choices:
            model = train_model(train_rows, target, choice["model"], choice["mode"], choice["params"])
            y_pred = model.predict(test_rows).to_numpy()
            result = _metrics(test_rows["_y"], y_pred, test_rows["_y_base"])
            rows_out.append({"task": target, "mode": choice["mode"], "model": choice["model"],
                             "params": json.dumps(choice["grid_params"]), **result})
            predictions.append(_prediction_frame(test_rows, target, choice["mode"], choice["model"],
                                                 None, None, "test", y_pred))
            _log(f"  {choice['mode']:<17} | {choice['model']:<7} | test RMSE {result.get('rmse', np.nan):.4f}")

    summary = pd.DataFrame(rows_out)
    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out_dir / "predictions.csv.gz", index=False)
    _log("最终 test 结果：")
    print(summary.drop(columns="params").to_string(index=False, float_format="%.4f"))
    _log(f"结果已保存到 {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validate", "test"], default=cfg.RUN_STAGE)
    parser.add_argument("--fake", action="store_true", help="读取 data/processed/fake_dataset.parquet")
    args = parser.parse_args()
    if args.fake:
        cfg.DATASET_PATH = cfg.PROJECT_ROOT / "data" / "processed" / "fake_dataset.parquet"
    if not cfg.FEATURE_COLUMNS or any(t not in cfg.LABEL_COLUMNS for t in cfg.TARGETS):
        raise ValueError("请先在 config.py 中补充特征列表和任务对应的标签列。")

    started = time.time()
    data = load_dataset()
    _log(f"读入 {cfg.DATASET_PATH.name}：{len(data):,} 行，{data['asset'].nunique()} 个资产，"
         f"{len(selected_feature_columns())} 个特征")
    development, test = reserve_test(data)

    if args.stage == "validate":
        # 日常开发只运行这里，test 不传入验证流程。
        results = []
        if "individual" in cfg.EXPERIMENTS:
            results.append(run_individual(development))
        if "pooled" in cfg.EXPERIMENTS:
            results.append(run_pooled(development))
        if "normalized_pooled" in cfg.EXPERIMENTS:
            results.append(run_normalized_pooled(development))
        _summarize_validation(results)
    else:
        # 方案确定后才执行最终测试。
        run_final_test(development, test)
    _log(f"总耗时 {time.time() - started:.0f} 秒")


if __name__ == "__main__":
    main()

