# Intraday Realized-Volatility Forecasting

Predict 5-, 15-, and 30-minute future realized volatility for 17 equities using one-minute trade, bid, and ask data. The main experiment compares Ridge, Lasso, and XGBoost under individual, pooled, and normalized-pooled training, with historical volatility as the benchmark.

## 1. Set up the environment

Run commands from the repository root. Use Python 3.11 in a separate environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

Feature construction requires pandas with support for `stack(future_stack=True)`; pandas 2.3.3 is used in the project environment. Dependencies in `requirements.txt` are unpinned. For reproducible comparisons, use the same package versions and record the environment alongside each run:

```bash
python -m pip freeze > environment.txt
```

## 2. Prepare the data

Data files and generated results are excluded from Git. Obtain the input files separately from the project team; cloning this repository does not download them.

Choose the starting point matching the files you have:

| Available input | Location | Commands to run |
| --- | --- | --- |
| Original CSVs | `data/raw/<TICKER>.csv` | Both commands below |
| Three cleaned tables | `data/clean/trades.parquet`, `bids.parquet`, `asks.parquet` | Feature construction only |
| Completed modeling table | `data/processed/dataset.parquet` | Skip to validation |

```bash
python -m src.preprocess
python -m src.features
```

The CSV reader expects the original multi-block Bloomberg export, with trade, bid, and ask blocks. The filename stem becomes the asset identifier. The project uses ABR, AMZN, ASML, BA, COIN, GS, NET, NFLX, NIO, NKE, NVDA, TGP, TSLA, UAL, UBS, USX, and ZNGA.

The data flow is:

```text
Raw CSVs
  → src/preprocess.py → three cleaned minute tables
  → src/features.py  → data/processed/dataset.parquet
  → main.py + config.py + src/models.py
      → validate: fit folds, select parameters, save the specification
      → test: refit on development data, predict and evaluate the holdout
```

The modeling table has one row per `(asset, timestamp)`: **2 keys, 63 features, and 9 label-related columns**. Timestamps are New York minute starts; the 09:30 row becomes available at 09:31. Labels are already aligned to each forecast origin and must not be shifted again. The target is `log(future RV + 1e-8)`. See the [data dictionary](data/README.md) for column names and missing-value rules.

Rebuilding overwrites the corresponding clean tables or modeling table. Changes to `feature_config.py` require rebuilding features; changes to cleaning settings require rebuilding both stages. Selecting existing feature columns in `config.py` does not require rebuilding the dataset.


## 3. Run the main experiment

The baseline settings in `config.py` are:

```python
RUN_NAME = "baseline"
USE_QUOTE_FEATURES = True
LOOKBACK_WINDOWS = (1, 5, 15, 30)
TARGETS = ["5m", "15m", "30m"]
MODELS = ["ridge", "lasso", "xgboost"]
EXPERIMENTS = ["individual", "pooled", "normalized_pooled"]
ASSETS = []  # All assets in the dataset.
```

`TARGETS` selects the existing `y_log_rv_5m`, `y_log_rv_15m`, and `y_log_rv_30m` columns. `FEATURE_COLUMNS` is derived from the feature switches; `FEATURE_EXCLUDE` can remove individual columns.

| Pipeline | Training and parameter selection |
| --- | --- |
| `individual` | One model per asset, with parameters selected separately for each asset |
| `pooled` | One shared model across assets, without an explicit asset identifier |
| `normalized_pooled` | One shared model with per-asset feature standardization and an asset one-hot identifier |

Preprocessing is fitted on training rows only. Individual and pooled linear models median-impute numeric features. Normalized-pooled linear models fill missing numeric values with zero after per-asset standardization. All linear models then standardize the complete design matrix. XGBoost retains numeric NaNs. `day_of_week` is one-hot encoded in all pipelines.

### Validate and select parameters

```bash
python main.py --stage validate
```

The default split reserves **June 14–July 13, 2021** for the final test (`test_end = "2021-07-14"` is exclusive). Development data start on January 1, with the first observed session on January 4. Expanding-window validation uses March, April, and May as its three validation months. June development observations are used in the final refit, not as another validation fold.

Candidates in `PARAM_GRIDS` are selected by the lowest mean validation RMSE on the log-RV scale. Training label windows are prevented from reaching the next split. The test set is not used for parameter selection. Assets without training history in a fold cannot receive an individual-model prediction in that fold.

Validation writes `outputs/<RUN_NAME>/validate/selected_config.json`, together with fold scores and comparisons. **Reusing the same `RUN_NAME` overwrites validation files**, so use a new name for a new experiment.

### Refit and evaluate the final test

```bash
python main.py --stage test
```

This reads the saved `selected_config.json`, refits the selected models on the development sample, and evaluates the held-out test period. It does not search parameters again. The saved plan supplies the feature list, pipelines, models, parameters, and split; changing feature switches after validation does not change that test plan. Keep the modeling dataset and feature definitions consistent with validation.

Test results go to `outputs/<RUN_NAME>/test/`. The command refuses to overwrite an existing test directory. To test a saved plan into a new directory:

```bash
python main.py --stage test --selected-config outputs/baseline/validate/selected_config.json --test-output outputs/baseline/test_rerun
```

Running `python main.py` without `--stage` uses `RUN_STAGE` in `config.py`, currently `"validate"`. The optional `--fake` flag requires a separately prepared `data/processed/fake_dataset.parquet`; it does not generate synthetic data.

## 4. Read the results

| File | Contents |
| --- | --- |
| `validate/selected_config.json` | Selected parameters and saved experiment settings for final testing |
| `validate/fold_metrics.csv` | Validation scores by fold and candidate |
| `validate/summary.csv` | Selected results by task, pipeline, and model |
| `validate/comparison.csv` | Selected models compared on common validation rows, averaged across folds |
| `validate/individual/asset_params.csv` | Parameters selected separately for each asset |
| `test/summary.csv` | Overall test scores; MAE and RMSE columns are named `mae` and `rmse` |
| `test/metrics.csv` | Overall, per-asset, market-regime, and time-of-day scores |
| `test/time_of_day_metrics.csv` | Time-of-day subset of `metrics.csv`; no additional training |
| `test/predictions.csv.gz` | One compressed CSV containing row-level predictions for all tested models |
| `test/run_config.json` | Test dates, dataset path, row counts, and the selected plan |

Test scores include `mae_log_rv`, `rmse_log_rv`, `r2_vs_baseline`, `qlike`, and `spearman`. QLIKE is computed on variance; the other error metrics use log RV. Scores use common eligible rows across the compared models and historical baseline at each horizon. `n` is the scored count; `n_eligible` is the count before this common-sample filter.

For example:

```python
import pandas as pd

scores = pd.read_csv("outputs/baseline/test/metrics.csv")
overall = scores.loc[scores["group_by"].eq("overall")]

pred = pd.read_csv("outputs/baseline/test/predictions.csv.gz")
plot_data = pred.loc[
    pred["task"].eq("5m")
    & pred["mode"].eq("normalized_pooled")
    & pred["model"].eq("xgboost")
    & pred["asset"].eq("AMZN")
    & pred["in_common_sample"].eq(True)
].copy()
plot_data["timestamp"] = pd.to_datetime(plot_data["timestamp"], utc=True).dt.tz_convert("America/New_York")
plot_data = plot_data.sort_values("timestamp")
```

`y_true`, `y_pred`, and `y_base` are log-RV values; `future_rv` is the observed RV on its original scale. Model predictions are distinguished by `experiment`, `task`, `mode`, and `model`. Baseline predictions are stored in `y_base`, rather than separate prediction rows. Fitted model objects are not saved; the test stage refits them from the selected configuration.

## 5. Configure the experiments

Each experiment uses the same validation and test commands. Set the following values in `config.py`, assigning a distinct `RUN_NAME` to each configuration:

| Experiment | `EXPERIMENTS` | `LOOKBACK_WINDOWS` | `USE_QUOTE_FEATURES` |
| --- | --- | --- | --- |
| Main comparison | `["individual", "pooled", "normalized_pooled"]` | `(1, 5, 15, 30)` | `True` |
| Feature lookback comparison | `["normalized_pooled"]` | `(1,)`, `(5,)`, `(15,)`, `(30,)`, and `(1, 5, 15, 30)`, in separate runs | `True` |
| Quote/liquidity ablation | `["normalized_pooled"]` | `(1, 5, 15, 30)` | `True` and `False`, in separate runs |

Keep `MODELS = ["ridge", "lasso", "xgboost"]` and `TARGETS = ["5m", "15m", "30m"]` to compare every model and forecast horizon. For example, a five-minute feature-window experiment uses:

```python
RUN_NAME = "window_5m"
EXPERIMENTS = ["normalized_pooled"]
LOOKBACK_WINDOWS = (5,)
USE_QUOTE_FEATURES = True
```

Then run:

```bash
python main.py --stage validate
python main.py --stage test
```

`LOOKBACK_WINDOWS` selects historical feature windows, independently of the future label horizons in `TARGETS`. A feature is retained only when all of its minute windows are selected; windowless features remain. `USE_QUOTE_FEATURES = False` removes ten quote/liquidity columns, including the trade-derived `trade_minute_ratio` features. These switches select columns from the existing dataset and do not require rebuilding it.

For comparisons across runs, keep the dataset, split, assets, and parameter grids fixed. Use the saved row-level predictions to align the common `(asset, timestamp, task)` observations before comparing scores if eligible samples differ. Time-of-day comparisons are already included in each test output and require no separate fit.

## Source files

| File | Role |
| --- | --- |
| `config.py` | Paths, cleaning settings, selected features, models, parameter grids, and date splits |
| `feature_config.py` | Feature windows and all label-construction settings |
| `src/preprocess.py` | Raw CSV parsing, minute alignment, and cleaning |
| `src/features.py` | Feature and label construction |
| `src/models.py` | Regressor constructors and historical-volatility baseline |
| `main.py` | Training preprocessing, validation, parameter selection, refitting, and final-test metrics |
| `data/README.md` | Modeling-table schema and feature dictionary |
