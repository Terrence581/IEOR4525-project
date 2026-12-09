# Intraday realized-volatility forecasting

Forecast the log of future realized volatility at the 5-, 15-, and 30-minute horizons for 17 equities, using one-minute trade, bid, and ask data.

The modeling table is long format: one row is one asset at one minute. The key is `(asset, timestamp)`. A label is already aligned to the forecast origin, so training does not shift it again. The target is `log(future RV + 1e-8)`.

## Layout

```text
config.py            experiment settings and the selected feature list
feature_config.py    windows, label columns, and feature-generation constants
main.py              validation, hyperparameter selection, and the holdout test
src/preprocess.py    raw CSVs to three clean minute tables
src/features.py      clean tables to data/processed/dataset.parquet
src/models.py        ridge, lasso, XGBoost, and the historical-volatility baseline
src/evaluation.py    metric hook used during validation
check_*.py           diagnostics for timestamps, the merge, missing minutes, fills, and crossed quotes
```

Raw files, parquet tables, and `outputs/` are local. They are not part of the code submission.

## Build the modeling table

From the project root, after placing the 17 Bloomberg CSVs in `data/raw/`:

```bash
python -m src.preprocess
python check_timestamps.py
python check_merge.py
python check_missing.py
python check_fill.py
python check_bid_ask.py
python -m src.features
```

`python -m src.features` writes `data/processed/dataset.parquet`. Changing `VOLUME_TOD_LOOKBACK_DAYS` in `feature_config.py` requires this rebuild. The experiment switches in `config.py` do not.

## Train and test

Install the packages in `requirements.txt`, then from the project root:

```bash
python main.py                 # config.RUN_STAGE, default validate
python main.py --stage test   # refit the saved specification and score the holdout
```

Validation writes `outputs/<RUN_NAME>/validate/`, including `selected_config.json`. The test stage reads that file, refits on the development sample, and writes `outputs/<RUN_NAME>/test/`. It does not search hyperparameters again, and it does not re-read `USE_QUOTE_FEATURES`, `LOOKBACK_WINDOWS`, `EXPERIMENTS`, or `MODELS`. The test directory must not already exist.

`--fake` reads `data/processed/fake_dataset.parquet`. `--selected-config` and `--test-output` override the default paths.

## What the experiment compares

Three training modes, each with ridge, lasso, and XGBoost:

| Entry | Mode |
| --- | --- |
| `run_individual()` | One model per asset. Each asset keeps the hyperparameter with the lowest mean validation RMSE. |
| `run_pooled()` | One model on the stacked assets, with one shared hyperparameter. |
| `run_normalized_pooled()` | One model, after per-asset standardization on the training fold, plus an asset one-hot. |

The baseline is `log(historical RV + 1e-8)` on the same horizon. Ridge and lasso median-impute and then standardize the finished design matrix on the training rows only. XGBoost keeps missing values. `day_of_week` is one-hot encoded. An asset one-hot is used only in `normalized_pooled`.

Validation is an expanding window on the development sample. A training timestamp `t` is kept only when `t + H` is before the validation month. The holdout is reserved by `SPLIT_CONFIG` and is not passed to validation. At the final refit, the last `H` minutes of development are dropped so their labels do not reach the test window.

`SELECTION_METRIC` is RMSE on log realized volatility. `PARAM_GRIDS` must contain every model in `MODELS`.

## Outputs

`outputs/<RUN_NAME>/test/` contains `predictions.csv.gz`, `metrics.csv`, `summary.csv` (rows with `group_by == overall`), `time_of_day_metrics.csv`, and `run_config.json`. Time-of-day windows are left-closed and right-open. They slice the same test predictions; they do not refit the model.

## Feature switches

`FEATURE_COLUMNS` is built from `USE_QUOTE_FEATURES` and `LOOKBACK_WINDOWS`. A column is kept when every minute window it uses is selected. A windowless column is always kept. A ratio is kept only when both of its windows are selected. `USE_QUOTE_FEATURES = False` drops all ten quote and liquidity columns. The column dictionary is `data/README.md`.
