"""Optional metric hook called by main after a prediction is made.

This module does not train or split the sample. Validation calls
calculate_metrics once per fold. The test stage computes its own grouped
metrics in main.py. If this function raises NotImplementedError, validation
falls back to MAE, RMSE, and R-squared against the historical-volatility
baseline, all on the log realized-volatility scale.
"""


def calculate_metrics(y_true, y_pred, y_baseline=None):
    """Return a metric dictionary. Validation and test should use one definition.

    Relative-to-baseline metrics belong on the rows where both the model and
    the baseline are finite. Selection and file output stay in main.
    """
    raise NotImplementedError(
        "calculate_metrics is not implemented; main.py uses its MAE, RMSE, "
        "and R-squared fallback."
    )
