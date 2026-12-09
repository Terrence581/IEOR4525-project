# Forecasting Intraday Volatility — Reproducibility Guide

IEOR 4500/4525 group project. We forecast realized volatility (RV) over the next
H ∈ {5, 15, 30} minutes for 17 assets, using one-minute Bloomberg trade, bid and ask
bars. The models are Ridge, Lasso and XGBoost, each trained under three pipelines
(individual, pooled, normalized pooled). Historical volatility is the benchmark.

This document covers:

1. how to regenerate every number in the report from the raw data (§1–§5);
2. the exact definition of every column in the modeling dataset (§6).

---

## 1. Repository layout

```text
IEOR4525-project/
├── config.py            # Experiment settings: paths, feature sets, split, models, grids
├── feature_config.py    # Feature-construction parameters (windows, ε, z-score look-back)
├── main.py              # Validation and final-test driver
├── requirements.txt
├── src/
│   ├── preprocess.py    # Raw CSV → cleaned trade / bid / ask minute tables
│   ├── features.py      # Clean tables → 63 features + aligned labels
│   ├── models.py        # Ridge / Lasso / XGBoost constructors
│   └── evaluation.py    # Metrics: RMSE, MAE, R² vs. baseline, QLIKE, Spearman
├── check_*.py           # Optional data-quality checks
├── data/                # Not tracked by git
│   ├── raw/             # 17 Bloomberg CSV files
│   ├── clean/           # trades.parquet, bids.parquet, asks.parquet
│   └── processed/       # dataset.parquet
└── outputs/             # Not tracked by git; all results are written here
```

## 2. Environment

- Python 3.10 or newer (the team ran the code on Windows and macOS).
- From the repository root:

```bash
pip install -r requirements.txt
```

Dependencies: numpy, pandas, pyarrow, scikit-learn, tqdm, xgboost.

XGBoost uses `random_state = 42` and `tree_method = "hist"`. Ridge and Lasso are
deterministic. Re-running on the same data should reproduce the reported metrics up to
floating-point differences across platforms and library versions.

## 3. Data

Raw input: 17 Bloomberg one-minute CSV files, one per asset:

ABR, AMZN, ASML, BA, COIN, GS, NET, NFLX, NIO, NKE, NVDA, TGP, TSLA, UAL, UBS, USX, ZNGA.

Each file contains trade, bid and ask blocks with open, high, low, close, value, volume
and ticks. The data are **not committed to git** (`.gitignore` excludes `data/` and
`outputs/`). Get the files from the team's shared drive and put them in `data/raw/`.

| Convention | Value |
| --- | --- |
| Time zone | America/New_York |
| Session | Regular hours 09:30–15:59, 390 one-minute bars per full day |
| Bar timestamp | Start of the minute: the 09:30 row is complete only at 09:31 |
| Primary key | `(asset, timestamp)`, long format, sorted by both columns |
| Known outage | 2021-05-05 11:27–11:31 (`DATA_OUTAGES` in `config.py`) |
| Price forward-fill in cleaning | Disabled (`MAX_FILL_MINUTES = 0`) |

COIN listed on 2021-04-14 and has no rows before that date (see §7).

## 4. Step-by-step reproduction

Run every command **from the repository root**.

### Step 1 — Clean the raw data

```bash
python -m src.preprocess
```

This splits each file into trade, bid and ask blocks, standardizes the timestamps,
removes duplicate bars, keeps 09:30–15:59 on a complete minute grid and flags missing
bars. It writes `data/clean/trades.parquet`, `bids.parquet` and `asks.parquet`. The
three tables have identical `(asset, timestamp)` rows and 9 columns each: `asset`,
`timestamp`, `open`, `high`, `low`, `close`, `value`, `volume`, `ticks`.

Optional checks (results go to `outputs/data_checks/`):

```bash
python check_missing.py     # missing-bar diagnosis
python check_fill.py        # fill summary
python check_bid_ask.py     # bid > ask diagnostics
```

### Step 2 — Build features and labels

```bash
python -m src.features
```

This writes `data/processed/dataset.parquet`, which has **74 columns**: 2 keys, 63
features and 9 label-related fields (§6). Missing features stay NaN. No imputation,
scaling or row deletion is done at this stage.

| Sample | Period | Rows |
| --- | --- | ---: |
| Development | 2021-01-04 – 2021-06-11 | 657,930 |
| Test | 2021-06-14 – 2021-07-13 (21 sessions) | 139,230 |

### Step 3 — Validation (hyperparameter selection)

```bash
python main.py --stage validate
```

- **Folds.** Expanding-window validation with three folds, which validate on March,
  April and May 2021.
- **Gap.** A training row at time t is kept only if t + H < t₀, so no training label
  overlaps the validation window.
- **Preprocessing**, fitted on each fold's training rows only:
  - Linear models use median imputation and then standardization.
  - XGBoost keeps NaN.
  - The normalized-pooled pipeline adds per-asset standardization and an asset one-hot.
  - `day_of_week` is one-hot encoded.
- **Selection.** Hyperparameters are chosen by mean validation RMSE (log-RV scale) over
  the grids in `PARAM_GRIDS`. The individual pipeline selects them per asset.
- **Output.** Results go to `outputs/<RUN_NAME>/validate/`: `fold_metrics.csv`,
  `summary.csv`, `comparison.csv`, `predictions.csv.gz` and `selected_config.json`.

The test period is never passed to the validation code.

### Step 4 — Final test

```bash
python main.py --stage test
```

This reads `selected_config.json`, refits on the full development sample, predicts the
test month and writes to `outputs/<RUN_NAME>/test/`: `metrics.csv`, `summary.csv`,
`time_of_day_metrics.csv`, `predictions.csv.gz` and `run_config.json`.

If the test directory already exists, the command stops with `FileExistsError` so that
results are never overwritten. To re-run, rename the old folder or pass
`--test-output <dir>`.

| Flag | Meaning |
| --- | --- |
| `--stage validate\|test` | Stage to run (default: `RUN_STAGE` in `config.py`) |
| `--selected-config PATH` | Use a specific validation result for the test stage |
| `--test-output DIR` | Write test results to another folder |
| `--fake` | Use `data/processed/fake_dataset.parquet` (smoke test only) |

## 5. Reproducing each experiment in the report

Change only these settings in `config.py`: `RUN_NAME`, `EXPERIMENTS`, `MODELS`,
`USE_QUOTE_FEATURES` and `LOOKBACK_WINDOWS`. Do **not** change `feature_config.py`,
`src/features.py`, `SPLIT_CONFIG`, `PARAM_GRIDS`, `ASSETS`, `TARGETS` or
`MODEL_PARAMS`. Each run writes to its own folder, `outputs/<RUN_NAME>/`.

### 5.1 Main comparison: models × pipelines vs. historical volatility

```python
RUN_NAME = "baseline"
USE_QUOTE_FEATURES = True
LOOKBACK_WINDOWS = (1, 5, 15, 30)
MODELS = ["ridge", "lasso", "xgboost"]
EXPERIMENTS = ["individual", "pooled", "normalized_pooled"]
```

```bash
python main.py --stage validate
python main.py --stage test
```

The results in `outputs/baseline/test/` give the overall, per-asset and time-of-day
metrics.

### 5.2 Estimation-window experiment (Section 4.2, Table 8)

This experiment compares 1-, 5-, 15- and 30-minute look-back feature sets with the
all-predictor model (`window_all`), using the normalized-pooled pipeline. It was run
with `run_part2.py`.

> ⚠️ `run_part2.py` is not yet in this repository. Its author should commit it and add
> the run command here.

The outputs are in `outputs/part2/`. `design.json` records SHA-256 hashes of the dataset
and of every source file used.

### 5.3 Bid–ask ablation (Section 4.3, Table 9; Appendix B.2)

This experiment asks whether bid–ask and quote-activity variables add value beyond
trade data. It removes the 10 quote/liquidity predictors: `relative_spread`,
`spread_mean_{5,15,30}m`, `spread_std_{5,15,30}m` and `trade_minute_ratio_{5,15,30}m`.

```python
RUN_NAME = "no_quote"
USE_QUOTE_FEATURES = False
LOOKBACK_WINDOWS = (1, 5, 15, 30)
MODELS = ["ridge", "lasso", "xgboost"]
EXPERIMENTS = ["normalized_pooled"]
```

```bash
python main.py --stage validate
python main.py --stage test
```

The comparison "with quote" model is `window_all` from §5.2, evaluated on the same
common sample (n = 135,621 / 128,481 / 117,771 for 5 / 15 / 30 minutes).

```
improvement = (RMSE_without − RMSE_with) / RMSE_without × 100%
```

**After an ablation run, restore the §5.1 settings before committing `config.py`.**

---

## 6. Data dictionary (`data/processed/dataset.parquet`)

**74 columns = 2 keys + 63 features + 9 label-related fields.** Rows are one asset ×
one minute, on the trade minute grid. A missing feature never removes a row.

| Field | Type | Meaning |
| --- | --- | --- |
| `asset` | string | Ticker. Not used as a numeric feature (one-hot only in the normalized-pooled pipeline) |
| `timestamp` | datetime | New York time, start of the minute |
| Features, RV and log labels | float | May be NaN. Returns and ratios are decimals, not percentages |
| `valid_5m`, `valid_15m`, `valid_30m` | bool | Whether the label for that horizon is valid |

### 6.1 General rules

- Every intraday window **includes the current minute and never crosses days**. If a
  window is shorter than H minutes at the start of the day, the feature is NaN.
- **Prices for returns, RV and labels** use the last trade price of the same day. A NaN
  close is treated as "no trade" and forward-filled without a limit, but never across
  days. The input table is not modified. Before the first valid trade of the day the
  price stays NaN. A minute with no trade has a zero return. Non-positive or infinite
  closes are invalid.
- **Range and distance features** use the raw high, low and close from the clean table,
  not the forward-filled price.
- **RV** is the square root of the sum of squared one-minute log returns. It is not
  divided by window length and not annualized. H returns need H + 1 prices.

### 6.2 Price / volatility — 19 columns

| Feature | Columns | Definition |
| --- | --- | --- |
| Log return | `ret_1m`, `ret_5m`, `ret_15m`, `ret_30m` | Log of the current last-trade price over the price H minutes earlier. Only the two endpoints must be valid |
| Realized volatility | `rv_1m`, `rv_5m`, `rv_15m`, `rv_30m` | √Σ of the H one-minute squared log returns. Valid zeros are kept |
| Relative range | `range_5m`, `range_15m`, `range_30m` | (window max high − window min low) / current raw close |
| Distance to high | `dist_high_5m`, `dist_high_15m`, `dist_high_30m` | (window max high − current close) / current close |
| Distance to low | `dist_low_5m`, `dist_low_15m`, `dist_low_30m` | (current close − window min low) / current close |
| RV intensity ratio | `rv_intensity_ratio_5_30`, `rv_intensity_ratio_15_30` | (short RV / √short window) ÷ (long RV / √long window). NaN if either RV is missing or the denominator is zero |

Window extremes skip NaN, but H minutes must have elapsed. A range or distance feature
is NaN if all extremes are missing or the current close is invalid.

### 6.3 Trading activity — 24 columns

| Feature | Columns | Definition |
| --- | --- | --- |
| Current activity | `trade_volume`, `trade_value`, `trade_ticks` | Volume, dollar value and number of trades in the current minute, as in the clean table |
| Volume sum / mean | `volume_sum_{5,15,30}m`, `volume_mean_{5,15,30}m` | Sum / mean of volume over the window |
| Value sum / mean | `value_sum_{5,15,30}m`, `value_mean_{5,15,30}m` | Sum / mean of dollar value over the window |
| Ticks sum / mean | `ticks_sum_{5,15,30}m`, `ticks_mean_{5,15,30}m` | Sum / mean of trade count over the window |
| Volume ratio | `volume_ratio_5_30`, `volume_ratio_15_30` | Short-window mean volume / long-window mean volume |
| Time-of-day volume z-score | `volume_tod_zscore` | (current volume − mean) / std of volume at the same minute over previous trading days |

- Sums and means require all H rows to be non-NaN. Zeros count normally.
- `volume_tod_zscore` looks back **20 previous trading days** and needs at least **5
  valid values** (set in `feature_config.py`). It excludes the current day, skips NaN,
  keeps zeros and uses `ddof = 0`. It is NaN if the current value is missing, the history
  is too short or the std is zero. This is a rolling, past-only standardization, not a
  full-sample one.

### 6.4 Quote / liquidity — 10 columns

These are the 10 columns removed when `USE_QUOTE_FEATURES = False`.

| Feature | Columns | Definition |
| --- | --- | --- |
| Relative spread | `relative_spread` | (ask close − bid close) / mid-price. NaN if either side is missing or the mid is zero. Quotes are not forward-filled |
| Mean relative spread | `spread_mean_5m`, `spread_mean_15m`, `spread_mean_30m` | Mean of valid relative spreads over the last H minutes. Needs ≥ 1 valid quote |
| Relative spread std | `spread_std_5m`, `spread_std_15m`, `spread_std_30m` | Std (`ddof = 0`) of valid relative spreads over the last H minutes. Needs ≥ 2 valid quotes. Zero if the spread is constant |
| Traded-minute ratio | `trade_minute_ratio_5m`, `trade_minute_ratio_15m`, `trade_minute_ratio_30m` | Minutes with trade ticks > 0 in the last H minutes, divided by H. Lies in [0, 1] |

- The rolling spread statistics accept only finite, positive quotes with
  bid close ≤ ask close. A zero spread (bid = ask) is valid. Crossed, missing and
  non-positive quotes are skipped. The window is still H calendar minutes; it never
  reaches further back to collect H quotes. When few quotes are valid, the statistics
  are less stable.
- The plain `relative_spread` does **not** apply this filter, so crossed quotes keep
  their value there. This difference is intentional, for backward compatibility.
- Traded-minute ratio example: ticks `[0, 2, 0, 100, 0]` give 2/5 = 0.4, not 102/5.
  Zero-filled ticks count as "no trade". If the ticks contain NaN, infinite or negative
  values, the ratio is NaN.
- `trade_minute_ratio` is computed from trades, but `config.py` groups it with the
  liquidity features, so the bid–ask ablation drops it too.

### 6.5 Calendar — 2 columns

| Column | Definition |
| --- | --- |
| `minute_from_open` | Minutes since 09:30: 0 at 09:30 and 389 at 15:59 |
| `day_of_week` | 0 = Monday … 4 = Friday. One-hot encoded during training |

### 6.6 Cross-asset — 8 columns

| Feature | Columns |
| --- | --- |
| Average return of the other assets | `market_ret_1m`, `market_ret_5m`, `market_ret_15m`, `market_ret_30m` |
| Average RV of the other assets | `market_rv_1m`, `market_rv_5m`, `market_rv_15m`, `market_rv_30m` |

Each column is the equal-weighted mean of the corresponding feature across the **other**
assets at the same timestamp; the asset itself is excluded. NaN values are skipped and
zeros kept. The value is NaN if no other asset is valid. These columns are computed for
the full 17-asset universe and are not recomputed if training uses fewer assets.

### 6.7 Labels and auxiliary fields — 9 columns (not features)

| Task | Training label | RV on the original scale | Validity flag |
| --- | --- | --- | --- |
| `5m` | `y_log_rv_5m` | `future_rv_5m` | `valid_5m` |
| `15m` | `y_log_rv_15m` | `future_rv_15m` | `valid_15m` |
| `30m` | `y_log_rv_30m` | `future_rv_30m` | `valid_30m` |

- The label on row t uses the same-day returns r[t+1] … r[t+H]. **Labels are already
  aligned, so do not shift them again.**
- If the remaining day is shorter than H, or H valid returns cannot be formed after
  forward-filling, the RV and log label are NaN and `valid` is False.
- If the starting price is valid and no trade occurs in the whole future window, RV is
  0 and `valid` is True.
- `y_log_rv = log(future_rv + 1e-8)`. Inverse: `exp(y) − 1e-8`.
- Validity is horizon-specific. Never call `dropna()` on the whole table.

---

## 7. Notes and caveats

- **COIN.** COIN has no training rows in the April validation fold, so the individual
  pipeline cannot predict it there. Cross-pipeline comparisons use the common sample of
  rows that every pipeline predicts.
- **Time-of-day buckets** (`TEST_TIME_OF_DAY`) affect grouped test metrics only:
  opening 09:30–11:30, midday 11:30–14:00, closing 14:00–16:00.
- **Run records.** Each `run_config.json` records the dataset path, split dates, row
  counts and selected parameters, so a re-run can be checked against this document.
- **Runtime.** The full `baseline` validation is the slowest run, because individual
  models are fitted for every asset × fold × grid point. Keep the computer from
  sleeping while it runs.
