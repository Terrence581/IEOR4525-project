"""Train, validate, and test the intraday volatility models.

Features come only from config.FEATURE_COLUMNS, after FEATURE_EXCLUDE.
A column added to the modeling table later is ignored until its name is
listed in the config. A categorical column must also be listed in
config.CATEGORICAL_FEATURES. Numeric columns need no change to this file.

From the project root:
    python main.py                # config.RUN_STAGE, default validate
    python main.py --stage test   # refit the saved specification and score the holdout
"""
import argparse
import gzip
import json
import re
import time
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import auc, precision_recall_curve, recall_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as cfg
from feature_config import CROSS_ASSET_SOURCE_COLUMNS, LABEL_EPSILON
from src.evaluation import calculate_metrics
from src.features import cross_asset_features
from src.models import create_lasso, create_ridge, create_xgboost, historical_baseline

MODEL_FACTORIES = {
    "ridge": create_ridge,
    "lasso": create_lasso,
    "xgboost": create_xgboost,
}
LINEAR_MODELS = {"ridge", "lasso"}
MODES = {"individual", "pooled", "normalized_pooled"}


# ---------------------------------------------------------------------------
# Training. Callers pass the training rows. Scaling statistics are fit on
# those rows only.
# ---------------------------------------------------------------------------

def selected_feature_columns():
    """Feature columns sent to the model. Duplicates, labels, and keys are rejected."""
    excluded = set(cfg.FEATURE_EXCLUDE)
    columns = [column for column in cfg.FEATURE_COLUMNS if column not in excluded]
    if not columns:
        raise ValueError("FEATURE_COLUMNS is empty. Select at least one column in config.py.")
    duplicates = [column for column in columns if columns.count(column) > 1]
    if duplicates:
        raise ValueError(f"FEATURE_COLUMNS has duplicate columns: {sorted(set(duplicates))}")

    forbidden = set(cfg.ID_COLUMNS) | set(cfg.LABEL_COLUMNS.values())
    forbidden.update(f"valid_{target}" for target in cfg.LABEL_COLUMNS)
    forbidden.update(f"future_rv_{target}" for target in cfg.LABEL_COLUMNS)
    overlap = [column for column in columns if column in forbidden]
    if overlap:
        raise ValueError(f"These columns cannot be features: {overlap}")
    return columns


def _as_valid_mask(series):
    """Convert a validity flag to booleans. valid_* in the table is bool."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).to_numpy(dtype=float) != 0
    raise TypeError(f"{series.name} should be boolean, got {series.dtype}")


def _one_hot_encoder():
    """Accept the OneHotEncoder argument name used by either scikit-learn generation."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _fill_stat(stat, empty, zero_empty=False):
    """Replace a missing or zero mean or standard deviation with a usable number."""
    invalid = ~np.isfinite(stat)
    if zero_empty:
        invalid = invalid | (stat == 0)
    return stat.mask(invalid, empty).fillna(empty)


def _map_asset_stat(asset, by_asset, fallback):
    """Align a training mean or standard deviation by asset. An unseen asset uses the pooled statistic."""
    aligned = {
        column: asset.map(by_asset[column]).fillna(fallback[column])
        for column in by_asset.columns
    }
    return pd.DataFrame(aligned, index=asset.index)


class _PreparedModel:
    """One fitted model, with imputation and scaling estimated on its training rows only."""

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
        self.scale_linear = False
        self.category_encoder = None
        self.category_fill = {}
        self.asset_encoder = None
        self.asset_mean = None
        self.asset_std = None
        self.global_mean = None
        self.global_std = None

    def fit(self, data, y):
        """Fit on rows whose label is already valid. y follows the row order of data."""
        self._check_feature_frame(data)
        self.training_assets = data["asset"].astype(str).drop_duplicates().tolist()
        self.n_train_rows = len(data)
        # Record scaling at fit time. Prediction does not reread config, so a later edit cannot change the scale.
        self.scale_linear = self.model_name in LINEAR_MODELS and bool(
            cfg.PREPROCESS_CONFIG.get("scale_linear_models", True)
        )
        if self.mode == "normalized_pooled":
            self._fit_asset_scale(data)
        features = self._transform(data, fitting=True)
        self.estimator = MODEL_FACTORIES[self.model_name](**self.params)
        self.estimator.fit(features, np.asarray(y, dtype=float))
        return self

    def predict(self, data):
        """Predict every row of data, in the same order and index. Do not drop rows by valid_*."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("predict requires a DataFrame with the training columns.")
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
            raise KeyError(f"Data is missing columns: {missing}")
        if self.mode == "normalized_pooled" and data["asset"].isna().any():
            raise ValueError("normalized_pooled requires a non-null asset.")

    def _numeric_frame(self, data):
        if not self.numeric_columns:
            return pd.DataFrame(index=data.index)
        numeric = data[self.numeric_columns].apply(pd.to_numeric, errors="coerce")
        return numeric.replace([np.inf, -np.inf], np.nan)

    def _fit_asset_scale(self, data):
        """Use each asset's own training mean and standard deviation. Missing values are excluded."""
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

        impute = self.model_name in LINEAR_MODELS
        if not numeric.empty:
            values = numeric.to_numpy(dtype=float)
            if impute and self.mode == "normalized_pooled":
                # After the asset standardization, 0 is that asset's own training mean.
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
            blocks.append(values)

        if self.categorical_columns:
            blocks.append(self._encode_categories(data, fitting))
        if self.mode == "normalized_pooled":
            blocks.append(self._encode_asset(data, fitting))
        if not blocks:
            raise ValueError("No usable features. Check FEATURE_COLUMNS and CATEGORICAL_FEATURES.")
        features = blocks[0] if len(blocks) == 1 else np.hstack(blocks)
        # The ridge and lasso penalties depend on scale. All three modes
        # standardize the finished matrix, including one-hot columns.
        # normalized_pooled has already standardized by asset.
        if self.scale_linear:
            if fitting:
                self.scaler = StandardScaler()
                features = self.scaler.fit_transform(features)
            else:
                features = self.scaler.transform(features)
        return features

    def _category_frame(self, data):
        frame = data[self.categorical_columns].copy()
        for column in frame.columns:
            if pd.api.types.is_numeric_dtype(frame[column]):
                # 1 and 1.0 must be the same category.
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
    """One model per asset. Predictions are dispatched by asset. An asset absent from training is NaN."""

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
            raise TypeError("predict requires a DataFrame with the training columns.")
        if "asset" not in data.columns:
            raise KeyError("An individual prediction needs an asset column.")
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
    """Keep rows whose label is valid for this horizon. Another horizon's invalid label does not drop the row."""
    if target not in cfg.LABEL_COLUMNS:
        known = ", ".join(cfg.LABEL_COLUMNS)
        raise KeyError(f"Unknown horizon {target!r}. Choices: {known}")
    label = cfg.LABEL_COLUMNS[target]
    valid_column = f"valid_{target}"
    feature_columns = selected_feature_columns()
    required = ["asset", "timestamp", label, valid_column, *feature_columns]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise KeyError(f"Training data is missing columns: {missing}")
    if data.duplicated(cfg.ID_COLUMNS).any():
        raise ValueError("Training (asset, timestamp) keys are not unique.")

    finite = np.isfinite(pd.to_numeric(data[label], errors="coerce").to_numpy(dtype=float))
    mask = _as_valid_mask(data[valid_column]) & finite
    train = data.loc[mask]
    if train.empty:
        raise ValueError(f"{target} has no training rows with valid_{target} true and a finite label.")
    if train["asset"].isna().any():
        raise ValueError("Training asset cannot be null.")
    # The caller index is not needed. Resetting it keeps a per-asset slice from matching the wrong row.
    train = train.reset_index(drop=True)
    for column in feature_columns:
        if column in set(cfg.CATEGORICAL_FEATURES):
            continue
        if not pd.api.types.is_numeric_dtype(train[column]):
            raise TypeError(
                f"{column} is not numeric. If it is categorical, add its name to "
                "config.CATEGORICAL_FEATURES."
            )
    return train, label


def train_model(train_data, target, model_name, mode, params=None):
    """Fit one model on the given training rows and return an object with predict.

    The caller supplies the training rows. This function does not read the test
    set and does not compute metrics.

    mode
        ``individual``: one fit per asset, with no asset one-hot.
        ``pooled``: one fit on every asset. Linear models are standardized once
        on the pooled training rows.
        ``normalized_pooled``: standardize each numeric column with that asset's
        own training mean and standard deviation, then add an asset one-hot.
        An asset absent from training uses the pooled mean and standard
        deviation, and its one-hot is zero.

    Ridge and lasso then standardize the finished matrix, including one-hot
    columns, in all three modes. Linear models are median-imputed first.
    XGBoost keeps NaN and skips that second standardization. Every imputer,
    scaler, and encoder is fit only on the rows passed in. ``params`` overrides
    the same keys in config.MODEL_PARAMS.
    """
    if model_name not in MODEL_FACTORIES:
        known = ", ".join(MODEL_FACTORIES)
        raise KeyError(f"Unknown model {model_name!r}. Choices: {known}")
    if mode not in MODES:
        known = ", ".join(sorted(MODES))
        raise KeyError(f"Unknown training mode {mode!r}. Choices: {known}")
    if not isinstance(train_data, pd.DataFrame):
        raise TypeError("train_data must be a DataFrame.")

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


def load_dataset(final_test=False, assets=None):
    """Read the long-format modeling table and check the columns training needs."""
    data = pd.read_parquet(cfg.DATASET_PATH)
    missing_id = [column for column in cfg.ID_COLUMNS if column not in data.columns]
    if missing_id:
        raise KeyError(f"The modeling table is missing key columns: {missing_id}")
    if not pd.api.types.is_datetime64_any_dtype(data["timestamp"]):
        raise TypeError("timestamp must be datetime.")
    if data.duplicated(cfg.ID_COLUMNS).any():
        raise ValueError("The modeling table's (asset, timestamp) keys are not unique.")

    assets = cfg.ASSETS if assets is None else assets
    if assets:
        data = data[data["asset"].isin(assets)]
    if final_test:
        return data.sort_values(cfg.ID_COLUMNS).reset_index(drop=True)
    feature_columns = selected_feature_columns()
    missing = [column for column in feature_columns if column not in data.columns]
    for target in cfg.TARGETS:
        if target not in cfg.LABEL_COLUMNS:
            raise KeyError(f"TARGETS entry {target!r} is not in LABEL_COLUMNS.")
        for column in (cfg.LABEL_COLUMNS[target], f"valid_{target}"):
            if column not in data.columns:
                missing.append(column)
    if missing:
        raise KeyError(f"The modeling table is missing columns required for training: {missing}")
    return data.sort_values(cfg.ID_COLUMNS).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Validation and test. The test set is reserved here and is not passed to
# validation.
# ---------------------------------------------------------------------------

HIGHER_IS_BETTER = {"r2", "r2_vs_baseline", "spearman", "pr_auc", "recall"}
_FALLBACK_WARNED = False


def _log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _horizon_minutes(target):
    return int(str(target).rstrip("m"))


def _as_timestamp(value, reference):
    """Convert a config date to a Timestamp in the data timezone. The table timestamps are New York time."""
    stamp = pd.Timestamp(value)
    tz = getattr(reference.dt, "tz", None)
    if tz is None:
        return stamp if stamp.tzinfo is None else stamp.tz_convert(cfg.TIMEZONE).tz_localize(None)
    return stamp.tz_localize(tz) if stamp.tzinfo is None else stamp.tz_convert(tz)


def _basic_metrics(y_true, y_pred, y_baseline):
    """Temporary metrics used until calculate_metrics is implemented. Same log-RV scale."""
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
    """Score the rows on which the truth, the prediction, and the baseline are all finite."""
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
            _log("src/evaluation.calculate_metrics is not implemented; using MAE, RMSE, and R-squared versus the baseline.")
            _FALLBACK_WARNED = True
        result = _basic_metrics(y_true, y_pred, y_baseline)
    result.setdefault("n", int(len(y_true)))
    return result


def reserve_test(data, split=None):
    """Hold out the final test set from cfg.SPLIT_CONFIG. Return development, test.

    A development row at t uses returns through t+H. If that window reaches the
    test period, valid for that horizon is set to False.
    """
    split = cfg.SPLIT_CONFIG if split is None else split
    if not split:
        raise ValueError("config.SPLIT_CONFIG is empty.")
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
            f"Development has {len(development)} rows and test has {len(test)}; "
            f"timestamps run from {timestamps.min()} to {timestamps.max()}. Check config.SPLIT_CONFIG."
        )

    for target in cfg.TARGETS:
        crosses = development["timestamp"] + pd.Timedelta(minutes=_horizon_minutes(target)) >= test_start
        development.loc[crosses, f"valid_{target}"] = False

    _log(f"Development: {len(development):,} rows "
         f"({development['timestamp'].min():%Y-%m-%d} to {development['timestamp'].max():%Y-%m-%d}); "
         f"test: {len(test):,} rows held out and unused during validation")
    return development.reset_index(drop=True), test.reset_index(drop=True)


def _task_rows(data, target):
    """Rows scored for one horizon: a true validity flag, a finite label, and a historical-RV baseline.

    Every model and the baseline are compared on these rows. Missing features
    do not drop a row; train_model handles them.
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
    """Expanding-window validation. Fold k validates on the k-th validation month and trains on development rows with t + H before that month."""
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
            warnings.warn(f"{target} fold {k} ({month}) has an empty train or validation slice; skipping", stacklevel=2)
            continue
        folds.append((k, train_index, val_index))
    return folds


def _full_params(model_name, params):
    resolved = dict(cfg.MODEL_PARAMS.get(model_name, {}))
    resolved.update(params or {})
    return resolved


def _select_best(frame, keys, metric):
    """Choose parameters by the mean metric across folds. A tie keeps the earlier grid point."""
    if frame.empty or metric not in frame.columns:
        return frame.iloc[0:0].copy()
    scored = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=[metric])
    if scored.empty:
        return scored
    scored = scored.sort_values([*keys, "param_id"])
    picker = scored.groupby(list(keys), sort=False)[metric]
    higher = metric in HIGHER_IS_BETTER
    return scored.loc[picker.idxmax() if higher else picker.idxmin()].reset_index(drop=True)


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


def _experiment_dir(*parts):
    """Output directory for this run: outputs/<RUN_NAME>/... Runs with different names do not overwrite each other."""
    name = str(getattr(cfg, "RUN_NAME", "baseline")).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("config.RUN_NAME must be non-empty and contain only letters, digits, underscores, and hyphens.")
    return cfg.OUTPUT_DIR.joinpath(name, *parts)


def run_validation(development, mode):
    """Validate and choose parameters on the development sample. The test set is not an argument.

    For each horizon, model, and candidate, every fold fits with train_model on
    the training slice (imputation and scaling use that slice only), predicts
    the validation slice, and scores it. The candidate with the best mean of
    cfg.SELECTION_METRIC across folds is kept. In individual mode each asset
    chooses its own candidate. Pooled and normalized_pooled share one candidate.
    """
    out_dir = _experiment_dir("validate", mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, asset_rows, predictions = [], [], []

    for target in cfg.TARGETS:
        rows = _task_rows(development, target)
        folds = _make_folds(rows, target)
        if not folds:
            warnings.warn(f"{mode} {target} has no usable folds; skipping", stacklevel=2)
            continue
        _log(f"{mode} | {target} | {len(rows):,} rows | " + ", ".join(
            f"fold {k} train {len(tr):,}/val {len(va):,}" for k, tr, va in folds))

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
                    frame = _prediction_frame(val_part, target, mode, model_name,
                                              param_id, k, "validation", y_pred)
                    predictions.append(frame)
                    if mode == "individual":
                        scored = frame.copy()
                        scored["asset"] = scored["asset"].astype(str)
                        for asset, part in scored.groupby("asset", sort=False):
                            asset_metrics = _metrics(part["y_true"], part["y_pred"], part["y_base"])
                            if asset_metrics.get("n", 0) == 0 or cfg.SELECTION_METRIC not in asset_metrics:
                                continue
                            asset_rows.append({
                                "task": target, "model": model_name, "asset": asset,
                                "param_id": param_id, "params": json.dumps(params), "fold": k,
                                **asset_metrics,
                            })
                scores = [r[cfg.SELECTION_METRIC] for r in metric_rows
                          if r["task"] == target and r["model"] == model_name and r["param_id"] == param_id]
                _log(f"  {mode} | {target} | {model_name:<7} | param {param_id} {params} | "
                     f"mean {cfg.SELECTION_METRIC} {np.nanmean(scores):.4f} | {time.time() - started:.0f}s")

    if not metric_rows:
        return {"choices": [], "predictions": pd.DataFrame()}

    # ---- Select by the mean across folds. Individual mode then selects once per asset. ----
    fold_metrics = pd.DataFrame(metric_rows)
    numeric = [c for c in fold_metrics.columns
               if c not in ("task", "model", "param_id", "params", "fold", "asset")
               and pd.api.types.is_numeric_dtype(fold_metrics[c])]
    average = fold_metrics.groupby(["task", "model", "param_id", "params"], as_index=False)[numeric].mean()
    metric = cfg.SELECTION_METRIC
    best = _select_best(average, ["task", "model"], metric)
    best.insert(0, "mode", mode)
    params_for = {}
    grids_for = {}
    asset_best = pd.DataFrame()
    if mode == "individual" and asset_rows:
        asset_folds = pd.DataFrame(asset_rows)
        asset_numeric = [c for c in numeric if c in asset_folds.columns]
        asset_average = asset_folds.groupby(
            ["task", "model", "asset", "param_id", "params"], as_index=False
        )[asset_numeric].mean()
        asset_best = _select_best(asset_average, ["task", "model", "asset"], metric)
        asset_best.insert(0, "mode", mode)
        asset_best.to_csv(out_dir / "asset_params.csv", index=False)
        asset_folds.insert(0, "mode", mode)
        asset_folds.to_csv(out_dir / "asset_fold_metrics.csv", index=False)
        for (task, model_name), part in asset_best.groupby(["task", "model"], sort=False):
            params_for[(task, model_name)] = {
                row.asset: _full_params(model_name, json.loads(row.params)) for row in part.itertuples()
            }
            grids_for[(task, model_name)] = {
                row.asset: json.loads(row.params) for row in part.itertuples()
            }
            distinct = part["params"].nunique()
            _log(f"  individual | {task} | {model_name:<7} | {len(part)} assets, "
                 f"{distinct} distinct parameter sets")
        best["params_by_asset"] = [
            json.dumps(grids_for.get((row.task, row.model), {}), ensure_ascii=False)
            if row.model != "baseline" else ""
            for row in best.itertuples()
        ]

    choices = []
    for row in best.itertuples():
        if row.model == "baseline":
            continue
        choice = {
            "mode": mode, "task": row.task, "model": row.model,
            "params": _full_params(row.model, json.loads(row.params)),
            "grid_params": json.loads(row.params),
            "selection_metric": metric, "validation_score": float(getattr(row, metric)),
        }
        per_asset = params_for.get((row.task, row.model))
        if per_asset:
            choice["params_by_asset"] = per_asset
            choice["grid_params_by_asset"] = grids_for[(row.task, row.model)]
        choices.append(choice)

    predictions = pd.concat(predictions, ignore_index=True)
    if mode == "individual" and not asset_best.empty:
        predictions["asset"] = predictions["asset"].astype(str)
        keep = asset_best.loc[asset_best["model"] != "baseline", ["task", "model", "asset", "param_id"]]
        predictions = predictions.merge(keep, on=["task", "model", "asset", "param_id"])
    else:
        keep = best.loc[best["model"] != "baseline", ["task", "model", "param_id"]]
        predictions = predictions.merge(keep, on=["task", "model", "param_id"])

    fold_metrics.insert(0, "mode", mode)
    fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    best.to_csv(out_dir / "summary.csv", index=False)
    return {"choices": choices, "predictions": predictions, "fold_metrics": fold_metrics}


def run_individual(development):
    """Pipeline 1: one model per asset, with hyperparameters chosen from that asset's validation error."""
    return run_validation(development, mode="individual")


def run_pooled(development):
    """Pipeline 2: validate one model on the stacked assets."""
    return run_validation(development, mode="pooled")


def run_normalized_pooled(development):
    """Pipeline 3: pooled validation, with per-asset scaling and an asset identity inside each fold."""
    return run_validation(development, mode="normalized_pooled")


def _summarize_validation(results):
    """Summarize the pipelines and compare them on the common sample: a row is kept only when every scheme predicts it for that horizon and fold."""
    out_dir = _experiment_dir("validate")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [r for r in results if r["choices"]]
    if not results:
        raise RuntimeError("Validation produced no results.")
    predictions = pd.concat([r["predictions"] for r in results], ignore_index=True)
    pd.concat([r["fold_metrics"] for r in results]).to_csv(out_dir / "fold_metrics.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv.gz", index=False)

    # Common sample: an asset with no training rows, such as COIN in the early folds, has no individual prediction.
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
    pd.concat([pd.read_csv(_experiment_dir("validate", r["choices"][0]["mode"]) / "summary.csv")
               for r in results]).to_csv(out_dir / "summary.csv", index=False)

    selected = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "run_name": cfg.RUN_NAME,
        "use_quote_features": bool(cfg.USE_QUOTE_FEATURES),
        "lookback_windows": list(cfg.LOOKBACK_WINDOWS),
        "dataset_path": str(cfg.DATASET_PATH),
        "feature_columns": selected_feature_columns(),
        "categorical_features": list(cfg.CATEGORICAL_FEATURES),
        "preprocess_config": dict(cfg.PREPROCESS_CONFIG),
        "assets": list(cfg.ASSETS),
        "split": cfg.SPLIT_CONFIG,
        "selection_metric": cfg.SELECTION_METRIC,
        "choices": [c for r in results for c in r["choices"]],
    }
    with open(out_dir / "selected_config.json", "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2, default=str)

    _log("Validation finished. Common-sample comparison across pipelines (mean over folds):")
    print(comparison.to_string(index=False, float_format="%.4f"))
    _log(f"Results saved to {out_dir}")


def _read_test_plan(path):
    """Read the choices saved by validation. Also accepts an older experiments list."""
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find {path}. Run the validate stage first.")
    with path.open(encoding="utf-8") as stream:
        plan = json.load(stream)
    if not isinstance(plan, dict):
        raise ValueError("The validation configuration must be a JSON object.")
    if "dataset_path" in plan and Path(plan["dataset_path"]).name != Path(cfg.DATASET_PATH).name:
        raise ValueError("The dataset file name differs from validation. Check --fake and the saved configuration.")

    if "choices" in plan:
        columns = plan["feature_columns"]
        categories = [column for column in plan.get("categorical_features", cfg.CATEGORICAL_FEATURES)
                      if column in columns]
        if "preprocess_config" not in plan:
            _log("The saved validation configuration has no preprocessing settings; using config.PREPROCESS_CONFIG.")
        runs = []
        for choice in plan["choices"]:
            run = {
                **choice,
                "id": choice.get("id", f"{choice['task']}_{choice['mode']}_{choice['model']}"),
                "target": choice["task"],
                "feature_columns": choice.get("feature_columns", columns),
                "categorical_features": choice.get("categorical_features", categories),
                "preprocess_config": choice.get("preprocess_config",
                                                plan.get("preprocess_config", cfg.PREPROCESS_CONFIG)),
            }
            runs.append(run)
        plan["experiments"] = runs
    split = dict(plan.get("split") or cfg.SPLIT_CONFIG)
    split["test_start"] = split.get("test_start") or "2021-07-01"
    split["dev_start"] = split.get("dev_start") or split.get("development_start") or "2021-01-01"
    if not split.get("test_end"):
        split["test_end"] = str(pd.Timestamp(split["test_start"]) + pd.offsets.MonthBegin(1))
    plan["split"] = split
    return plan


def _check_test_runs(runs, available):
    """Check every locked experiment and its model inputs before training."""
    if not isinstance(runs, list) or not runs:
        raise ValueError("The configuration needs a non-empty choices or experiments list.")
    seen = set()
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError("Every experiments entry must be a JSON object.")
        run_id = run.get("id", "")
        if (not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id)
                or run_id.lower() in seen or run_id.lower().startswith("historical_baseline")):
            raise ValueError(f"Duplicate or invalid experiment id: {run_id!r}")
        seen.add(run_id.lower())
        if run.get("target") not in cfg.LABEL_COLUMNS or run.get("model") not in MODEL_FACTORIES or run.get("mode") not in MODES:
            raise ValueError(f"{run_id}: target, model, or mode is invalid.")
        for key in ("params", "preprocess_config"):
            if not isinstance(run.get(key), dict):
                raise ValueError(f"{run_id}: locked {key} must be a dictionary.")
        settings = run["preprocess_config"]
        if ("impute_strategy" not in settings or "scale_linear_models" not in settings
                or not isinstance(settings["scale_linear_models"], bool)):
            raise ValueError(f"{run_id}: preprocess_config needs impute_strategy and scale_linear_models.")
        columns = run.get("feature_columns")
        categories = run.get("categorical_features")
        if (not isinstance(columns, list) or not columns or not isinstance(categories, list)
                or any(not isinstance(column, str) for column in columns + categories)):
            raise ValueError(f"{run_id}: feature_columns and categorical_features must be lists.")
        if not set(categories).issubset(columns):
            raise ValueError(f"{run_id}: categorical_features must be a subset of feature_columns.")
        missing = set(columns) - available
        if missing:
            raise ValueError(f"{run_id}: the modeling table is missing features {sorted(missing)}.")
        leave_out = run.get("leave_one_asset_out", False)
        if not isinstance(leave_out, bool):
            raise ValueError(f"{run_id}: leave_one_asset_out must be true or false.")
        if leave_out and run["mode"] == "individual":
            raise ValueError(f"{run_id}: leave-one-asset-out requires pooled or normalized_pooled.")
        per_asset = run.get("params_by_asset", {})
        if not isinstance(per_asset, dict) or any(not isinstance(params, dict) for params in per_asset.values()):
            raise ValueError(f"{run_id}: params_by_asset must map an asset code to a parameter dictionary.")
        if per_asset and run["mode"] != "individual":
            raise ValueError(f"{run_id}: params_by_asset applies only to individual mode.")
        classifier = run.get("high_volatility")
        if classifier is not None:
            if leave_out:
                raise ValueError(f"{run_id}: configure high-volatility classification on an ordinary experiment.")
            keys = ("slope", "intercept", "probability_cutoff")
            if (not isinstance(classifier, dict) or any(
                not isinstance(classifier.get(key), (int, float)) or not np.isfinite(classifier[key])
                for key in keys
            ) or not 0 < classifier["probability_cutoff"] < 1):
                raise ValueError(f"{run_id}: the high-volatility settings need locked slope, intercept, and probability_cutoff.")
        with _frozen_test_config(run):
            selected_feature_columns()


def _ny_time(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize(cfg.TIMEZONE) if stamp.tzinfo is None else stamp.tz_convert(cfg.TIMEZONE)


def _local_timestamps(series):
    if series.isna().any():
        raise ValueError("timestamp cannot be missing.")
    return series.dt.tz_localize(cfg.TIMEZONE) if series.dt.tz is None else series.dt.tz_convert(cfg.TIMEZONE)


def _test_bounds(split):
    start, cutoff, end = (_ny_time(split[key]) for key in ("dev_start", "test_start", "test_end"))
    if not start < cutoff < end:
        raise ValueError("dev_start, test_start, and test_end must be strictly increasing.")
    return start, cutoff, end


@contextmanager
def _frozen_test_config(run):
    """Apply a saved configuration to the training interface, then restore the project configuration."""
    settings = {
        "FEATURE_COLUMNS": run["feature_columns"],
        "FEATURE_EXCLUDE": [],
        "CATEGORICAL_FEATURES": run["categorical_features"],
        "PREPROCESS_CONFIG": run["preprocess_config"],
        # params is the full dictionary saved by validation. Do not overlay the current config defaults.
        "MODEL_PARAMS": {},
    }
    original = {name: getattr(cfg, name) for name in settings}
    try:
        for name, value in settings.items():
            setattr(cfg, name, value)
        yield
    finally:
        for name, value in original.items():
            setattr(cfg, name, value)


def _test_rows(data, target, end):
    """Keep valid labels and complete windows, and drop windows that cross a known data outage."""
    h = int(target[:-1])
    label = cfg.LABEL_COLUMNS[target]
    times = _local_timestamps(data["timestamp"])
    last_bar = times + pd.Timedelta(minutes=h)
    valid = _as_valid_mask(data[f"valid_{target}"]).copy()
    valid &= np.isfinite(pd.to_numeric(data[label], errors="coerce").to_numpy(dtype=float))
    future_rv = pd.to_numeric(data[f"future_rv_{target}"], errors="coerce").to_numpy(dtype=float)
    valid &= np.isfinite(future_rv) & (future_rv >= 0)
    # timestamp is the bar start. The outcome is available when the last bar of the window ends.
    valid &= ((last_bar + pd.Timedelta(minutes=1) <= end) &
              (last_bar.dt.normalize() == times.dt.normalize()) &
              (times.dt.strftime("%H:%M") >= cfg.RTH_START) &
              (last_bar.dt.strftime("%H:%M") <= cfg.RTH_END)).to_numpy()
    for start, stop in getattr(cfg, "DATA_OUTAGES", ()):
        overlaps = (times <= _ny_time(stop)) & (last_bar >= _ny_time(start))
        valid &= ~overlaps.to_numpy()
    return data.loc[valid]


def _market_regime(development, test):
    """Define the market regime from the terciles of cross-asset historical RV in the development sample."""
    dev_market = development.groupby("timestamp")["rv_30m"].mean().dropna()
    if dev_market.empty:
        return pd.Series("unknown", index=test.index)
    low, high = dev_market.quantile([1 / 3, 2 / 3])
    test_market = test["timestamp"].map(test.groupby("timestamp")["rv_30m"].mean())
    regime = pd.Series("middle", index=test.index)
    regime.loc[test_market < low] = "low"
    regime.loc[test_market > high] = "high"
    return regime.where(test_market.notna(), "unknown")


def _fit_test_model(train, test, run, params):
    fitted = train_model(train, run["target"], run["model"], run["mode"], params)
    return fitted.predict(test)


def _leave_one_asset_out(train, test, development, test_market, run):
    """Hold out one asset at a time, and remove that asset from the cross-asset features used in training."""
    prediction = pd.Series(np.nan, index=test.index, dtype=float)
    columns = [
        column for column in CROSS_ASSET_SOURCE_COLUMNS
        if f"market_{column}" in run["feature_columns"]
    ]
    for asset, held_out in test.groupby("asset", sort=False):
        other_train = train.loc[train["asset"] != asset]
        if other_train.empty:
            raise ValueError(f"{run['id']}: no training rows remain after holding out {asset}.")
        if columns:
            # Market features use the full historical feature grid, including rows that had no valid label.
            reference = development.loc[development["asset"] != asset]
            cross = cross_asset_features(reference).set_index(cfg.ID_COLUMNS)
            train_keys = pd.MultiIndex.from_frame(other_train[cfg.ID_COLUMNS])
            other_train = other_train.copy()
            held_out = held_out.copy()
            reference_test = test_market.loc[test_market["asset"] != asset]
            averages = reference_test.groupby("timestamp")[columns].mean()
            for column in columns:
                market_column = f"market_{column}"
                other_train[market_column] = cross[market_column].reindex(train_keys).to_numpy()
                held_out[market_column] = held_out["timestamp"].map(averages[column])
        prediction.loc[held_out.index] = _fit_test_model(other_train, held_out, run, run["params"])
    return prediction


def _experiment_prediction(train, test, development, test_market, run):
    with _frozen_test_config(run):
        if run.get("leave_one_asset_out", False):
            return _leave_one_asset_out(train, test, development, test_market, run)
        overrides = run.get("params_by_asset", {})
        if not overrides:
            return _fit_test_model(train, test, run, run["params"])
        prediction = pd.Series(np.nan, index=test.index, dtype=float)
        for asset, asset_train in train.groupby("asset", sort=False):
            asset_test = test.loc[test["asset"] == asset]
            if not asset_test.empty:
                params = {**run["params"], **overrides.get(str(asset), {})}
                prediction.loc[asset_test.index] = _fit_test_model(asset_train, asset_test, run, params)
        return prediction


def _clock_minutes(value):
    """Convert HH:MM to minutes since midnight."""
    parts = str(value).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"A period time must be HH:MM, got {value!r}.")
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f"A period time must be HH:MM, got {value!r}.") from None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"A period time must be HH:MM, got {value!r}.")
    return hour * 60 + minute


def _validated_time_windows():
    """Check config.TEST_TIME_OF_DAY. Windows are left-closed, right-open, and must not overlap."""
    periods = cfg.TEST_TIME_OF_DAY
    if not isinstance(periods, list) or not periods:
        raise ValueError("config.TEST_TIME_OF_DAY needs at least one period.")
    windows = []
    seen = set()
    for item in periods:
        if not isinstance(item, dict):
            raise ValueError("Every TEST_TIME_OF_DAY entry needs name, start, and end.")
        name = str(item.get("name", "")).strip()
        if not name or name in seen:
            raise ValueError(f"Period name is missing or duplicated: {name!r}.")
        seen.add(name)
        start = _clock_minutes(item.get("start"))
        end = _clock_minutes(item.get("end"))
        if start >= end:
            raise ValueError(f"Period {name} must have start earlier than end.")
        windows.append({"name": name, "start": start, "end": end})
    ordered = sorted(windows, key=lambda window: (window["start"], window["end"]))
    previous = ordered[0]
    for window in ordered[1:]:
        if window["start"] < previous["end"]:
            raise ValueError(f"Periods {previous['name']} and {window['name']} overlap.")
        previous = window
    return windows


def _time_of_day_labels(timestamps):
    """Assign each test minute to a configured period. A minute outside those periods is missing and is left out of the period metrics."""
    windows = _validated_time_windows()
    clock = _local_timestamps(timestamps)
    minutes = clock.dt.hour * 60 + clock.dt.minute
    labels = pd.Series(pd.NA, index=timestamps.index, dtype="string")
    for window in windows:
        match = (minutes >= window["start"]) & (minutes < window["end"])
        labels.loc[match] = window["name"]
    return labels


def _score_groups(data):
    yield "overall", "all", data
    for column in ("asset", "market_regime"):
        if column not in data.columns:
            continue
        for group, subset in data.groupby(column, sort=True):
            yield column, group, subset
    if "time_of_day" in data.columns:
        for window in _validated_time_windows():
            yield "time_of_day", window["name"], data.loc[data["time_of_day"].eq(window["name"])]


def _raw_variance(log_rv):
    rv = np.maximum(np.exp(log_rv) - LABEL_EPSILON, 0.0)
    return np.square(rv)


def _regression_metrics(group):
    if group.empty:
        return dict(n=0, mae_log_rv=np.nan, rmse_log_rv=np.nan,
                    r2_vs_baseline=np.nan, qlike=np.nan, spearman=np.nan)
    actual = group["y_true"]
    predicted = group["y_pred"]
    error = actual - predicted
    mse = (error ** 2).mean()
    baseline_mse = ((actual - group["y_baseline"]) ** 2).mean()
    forecast_variance = np.maximum(_raw_variance(predicted), LABEL_EPSILON ** 2)
    true_variance = group["future_rv"] ** 2
    actual_rank, predicted_rank = actual.rank(), predicted.rank()
    rho = np.nan
    if actual_rank.nunique() > 1 and predicted_rank.nunique() > 1:
        rho = actual_rank.corr(predicted_rank)
    return {
        "n": len(group),
        "mae_log_rv": error.abs().mean(),
        "rmse_log_rv": np.sqrt(mse),
        "r2_vs_baseline": 1 - mse / baseline_mse if baseline_mse > 0 else np.nan,
        "qlike": (np.log(forecast_variance) + true_variance / forecast_variance).mean(),
        "spearman": rho,
    }


def _classify_high_volatility(frame, train, run):
    """Turn a regression score into a high-volatility probability with the mapping fit during validation."""
    settings = run["high_volatility"]
    column = f"future_rv_{run['target']}"
    thresholds = train.groupby("asset")[column].quantile(0.9)
    threshold = frame["asset"].map(thresholds)
    frame["high_volatility_rv_threshold"] = threshold
    frame["high_volatility_actual"] = (frame["future_rv"] > threshold).where(threshold.notna())
    logits = settings["slope"] * frame["y_pred"] + settings["intercept"]
    frame["high_volatility_probability"] = 1 / (1 + np.exp(-np.clip(logits, -700, 700)))
    frame["high_volatility_predicted"] = frame["high_volatility_probability"] >= settings["probability_cutoff"]


def _classification_metrics(data):
    data = data.dropna(subset=["high_volatility_actual", "high_volatility_probability"])
    actual = data["high_volatility_actual"].astype(bool)
    probability = data["high_volatility_probability"]
    score = np.nan
    if actual.nunique() == 2:
        precision, recall, _ = precision_recall_curve(actual, probability)
        score = auc(recall, precision)
    return dict(
        n=len(data),
        n_high_volatility=int(actual.sum()),
        pr_auc=score,
        recall=recall_score(actual, data["high_volatility_predicted"]) if actual.any() else np.nan,
        brier_score=((probability - actual.astype(int)) ** 2).mean(),
    )


def _evaluate_horizon(development, test, runs, regime, split, prediction_file):
    target = runs[0]["target"]
    _, cutoff, end = _test_bounds(split)
    train = _test_rows(development, target, cutoff)
    rows = _test_rows(test, target, end)
    gap = pd.Timedelta(minutes=max(_horizon_minutes(target), split.get("gap_minutes") or 0))
    train = train.loc[_local_timestamps(train["timestamp"]) < cutoff - gap]
    if train.empty or rows.empty:
        raise ValueError(f"{target}: not enough development or test rows remain after removing label boundaries.")
    if _local_timestamps(rows["timestamp"]).min() - _local_timestamps(train["timestamp"]).max() < gap:
        raise ValueError(f"{target}: the gap between development and test forecast origins is shorter than {gap}.")

    frame = rows[cfg.ID_COLUMNS].copy()
    frame["time_of_day"] = _time_of_day_labels(rows["timestamp"])
    frame["market_regime"] = regime.reindex(frame.index)
    frame["y_true"] = rows[cfg.LABEL_COLUMNS[target]].astype(float)
    frame["future_rv"] = rows[f"future_rv_{target}"].astype(float)
    frame["y_baseline"] = historical_baseline(rows, target)
    base_valid = np.isfinite(frame["y_baseline"])
    predictions = {}
    # Ordinary experiments and leave-one-asset-out experiments are each compared on their own common valid rows.
    common = {False: base_valid.copy(), True: base_valid.copy()}
    for run in runs:
        prediction = _experiment_prediction(train, rows, development, test, run)
        finite = prediction.where(np.isfinite(prediction))
        with np.errstate(over="ignore", invalid="ignore"):
            finite = finite.where(np.isfinite(_raw_variance(finite)))
        common[bool(run.get("leave_one_asset_out", False))] &= finite.notna()
        predictions[run["id"]] = finite
    for leave_out in {run.get("leave_one_asset_out", False) for run in runs}:
        if not common[leave_out].any():
            raise ValueError(f"{target} leave_one_asset_out={leave_out}: no common test rows remain for comparing a model with the baseline.")

    regression, classification, calibration = [], [], []
    for run in runs + [
        {"id": "historical_baseline", "model": "baseline", "mode": "-",
         "leave_one_asset_out": leave_out}
        for leave_out in (False, True)
        if any(bool(item.get("leave_one_asset_out", False)) == leave_out for item in runs)
    ]:
        leave_out = bool(run.get("leave_one_asset_out", False))
        experiment = run["id"]
        baseline = run["model"] == "baseline"
        out = frame.copy()
        out["y_pred"] = frame["y_baseline"] if baseline else predictions[experiment]
        out["in_common_sample"] = common[leave_out]
        meta = dict(experiment=experiment, target=target, model=run["model"], mode=run["mode"],
                    variant=run.get("variant", ""), leave_one_asset_out=leave_out, split="test")
        for column, value in meta.items():
            out[column] = value
        if run.get("high_volatility") is not None:
            _classify_high_volatility(out, train, run)
        for dimension, key, group in _score_groups(out):
            by_asset = run.get("grid_params_by_asset") or {}
            if dimension == "asset" and str(key) in by_asset:
                recorded_params = by_asset[str(key)]
            elif by_asset:
                recorded_params = by_asset
            else:
                recorded_params = run.get("grid_params", run.get("params", {}))
            summary = dict(**meta, task=target, params=json.dumps(recorded_params),
                           group_by=dimension, group=str(key))
            scored = group.loc[group["in_common_sample"]]
            regression.append(dict(**summary, n_eligible=len(group), **_regression_metrics(scored)))
            if run.get("high_volatility") is not None:
                classification.append(dict(**summary, **_classification_metrics(group)))
        if run.get("high_volatility") is not None:
            prob = out.dropna(subset=["high_volatility_actual", "high_volatility_probability"])
            bins = pd.cut(prob["high_volatility_probability"], np.linspace(0, 1, 11), include_lowest=True)
            for interval, group in prob.groupby(bins, observed=True):
                calibration.append(dict(
                    **meta, bin=str(interval), n=len(group),
                    mean_probability=group["high_volatility_probability"].mean(),
                    observed_rate=group["high_volatility_actual"].mean(),
                ))
        if not baseline:
            out["task"] = target
            out["param_id"] = run.get("param_id")
            out["fold"] = None
            out = out.rename(columns={"y_baseline": "y_base"})
            # Keep one schema even when only some experiments have classification.
            columns = [
                "asset", "timestamp", "task", "model", "mode", "param_id", "fold", "split",
                "y_true", "y_pred", "y_base", "experiment", "variant", "leave_one_asset_out",
                "future_rv", "in_common_sample", "time_of_day", "market_regime",
                "high_volatility_rv_threshold", "high_volatility_actual",
                "high_volatility_probability", "high_volatility_predicted",
            ]
            out.reindex(columns=columns).to_csv(prediction_file, index=False, header=prediction_file.tell() == 0)
    return regression, classification, calibration


def run_final_test(development, test, selected=None, output_dir=None):
    """Refit the selected experiments on the development sample and write the holdout predictions and grouped metrics once."""
    if selected is None:
        selected = _read_test_plan(_experiment_dir("validate") / "selected_config.json")
    split = selected["split"]
    output = Path(output_dir or _experiment_dir("test"))
    if output.exists():
        raise FileExistsError(
            f"Output directory already exists: {output}. Choose another config.RUN_NAME, or delete the directory before testing."
        )
    time_windows = _validated_time_windows()
    available = set(development.columns) & set(test.columns)
    runs = selected.get("experiments")
    _check_test_runs(runs, available)
    required = {"asset", "timestamp", "rv_30m"}
    for run in runs:
        target = run["target"]
        required.update((f"rv_{target}", f"valid_{target}", f"future_rv_{target}", cfg.LABEL_COLUMNS[target]))
        if run.get("leave_one_asset_out", False) and any(
            name.startswith("market_") for name in run["feature_columns"]
        ):
            required.update(CROSS_ASSET_SOURCE_COLUMNS)
    missing = required - available
    if missing:
        raise ValueError(f"Columns required by the test are missing: {sorted(missing)}")
    start, cutoff, end = _test_bounds(split)
    dev_times = _local_timestamps(development["timestamp"])
    test_times = _local_timestamps(test["timestamp"])
    if (not dev_times.between(start, cutoff, inclusive="left").all()
            or not test_times.between(cutoff, end, inclusive="left").all()):
        raise ValueError("The supplied development or test rows fall outside the locked date range.")
    development = development.reset_index(drop=True)
    test = test.reset_index(drop=True)
    regime = _market_regime(development, test)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".final-test-", dir=output.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        regression, classification, calibration = [], [], []
        with gzip.open(staging / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as predictions:
            for target in dict.fromkeys(run["target"] for run in runs):
                _log(f"Testing {target}...")
                results = _evaluate_horizon(development, test, [run for run in runs if run["target"] == target],
                                            regime, split, predictions)
                regression.extend(results[0])
                classification.extend(results[1])
                calibration.extend(results[2])
        metrics = pd.DataFrame(regression)
        metrics.to_csv(staging / "metrics.csv", index=False)
        summary = metrics.loc[metrics["group_by"] == "overall"].rename(
            columns={"mae_log_rv": "mae", "rmse_log_rv": "rmse"}
        )
        summary.to_csv(staging / "summary.csv", index=False)
        time_metrics = metrics.loc[metrics["group_by"] == "time_of_day"].copy()
        time_metrics.to_csv(staging / "time_of_day_metrics.csv", index=False)
        _log("Test metrics by time of day:")
        show = [column for column in (
            "target", "mode", "model", "group", "n", "rmse_log_rv", "mae_log_rv",
            "r2_vs_baseline", "qlike", "spearman",
        ) if column in time_metrics.columns]
        print(time_metrics[show].to_string(index=False, float_format="%.4f"))
        if classification:
            pd.DataFrame(classification).to_csv(staging / "classification_metrics.csv", index=False)
            pd.DataFrame(calibration).to_csv(staging / "calibration.csv", index=False)
        metadata = {
            "dataset_path": str(cfg.DATASET_PATH),
            "development_start": start.isoformat(),
            "test_start": cutoff.isoformat(),
            "test_end": end.isoformat(),
            "n_development_rows": len(development),
            "n_test_rows": len(test),
            "time_of_day": time_windows,
            "plan": selected,
        }
        (staging / "run_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    _log(f"Final test results: {output}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["validate", "test"], default=cfg.RUN_STAGE)
    parser.add_argument("--fake", action="store_true", help="Read data/processed/fake_dataset.parquet")
    parser.add_argument("--selected-config", type=Path, help="Validation configuration. Default: outputs/<RUN_NAME>/validate/selected_config.json")
    parser.add_argument("--test-output", type=Path, help="Test output directory. Default: outputs/<RUN_NAME>/test")
    args = parser.parse_args(argv)
    if args.fake:
        cfg.DATASET_PATH = cfg.PROJECT_ROOT / "data" / "processed" / "fake_dataset.parquet"
    started = time.time()
    if args.stage == "test":
        path = args.selected_config or _experiment_dir("validate") / "selected_config.json"
        selected = _read_test_plan(path)
        data = load_dataset(final_test=True, assets=selected.get("assets"))
        development, test = reserve_test(data, selected["split"])
        result = run_final_test(development, test, selected, args.test_output)
        _log(f"Elapsed {time.time() - started:.0f}s")
        return result

    if not cfg.FEATURE_COLUMNS or any(t not in cfg.LABEL_COLUMNS for t in cfg.TARGETS):
        raise ValueError("Set the feature list and the label column for each task in config.py first.")

    data = load_dataset()
    _log(f"Loaded {cfg.DATASET_PATH.name}: {len(data):,} rows, "
         f"{data['asset'].nunique()} assets, {len(selected_feature_columns())} features")
    development, test = reserve_test(data)

    # Validation uses the development sample only. The held-out test set is not passed in.
    results = []
    if "individual" in cfg.EXPERIMENTS:
        results.append(run_individual(development))
    if "pooled" in cfg.EXPERIMENTS:
        results.append(run_pooled(development))
    if "normalized_pooled" in cfg.EXPERIMENTS:
        results.append(run_normalized_pooled(development))
    _summarize_validation(results)
    _log(f"Elapsed {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
