"""Construct the three regressors.

Returned models train with .fit() and predict with .predict(). This module
does not read data, split dates, or choose individual versus pooled training.
Imputation, scaling, and the asset one-hot are applied in main.train_model.
"""


def create_ridge(**params):
    """Ridge regressor. The caller supplies parameters from the config."""
    from sklearn.linear_model import Ridge

    return Ridge(**params)


def create_lasso(**params):
    """Lasso regressor. The caller supplies parameters from the config."""
    from sklearn.linear_model import Lasso

    return Lasso(**params)


def create_xgboost(**params):
    """XGBoost regressor. The caller supplies parameters from the config."""
    from xgboost import XGBRegressor

    return XGBRegressor(**params)


def historical_baseline(data, horizon):
    """Past realized volatility at the same horizon, on the log-label scale.

    horizon is "5m", "15m", or "30m". The prediction is log(rv + LABEL_EPSILON),
    the same scale as y_log_rv. No parameters are fit. A missing rv gives NaN.
    ``valid_*`` is not applied here; evaluation later uses the common sample.
    """
    import numpy as np
    import pandas as pd

    from feature_config import LABEL_EPSILON

    key = f"{horizon}m" if isinstance(horizon, int) else str(horizon)
    column = f"rv_{key}"
    if column not in data.columns:
        raise KeyError(f"The baseline needs column {column}.")
    realized = pd.to_numeric(data[column], errors="coerce")
    realized = realized.where(realized >= 0)
    prediction = np.log(realized + LABEL_EPSILON)
    prediction = prediction.where(realized.notna())
    return pd.Series(prediction.to_numpy(), index=data.index, name="y_baseline")
