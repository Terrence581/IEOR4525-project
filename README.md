# 日内波动率预测项目

使用 17 只股票的分钟级 Trade、Bid、Ask 数据，预测未来 5、15、30 分钟的波动率。

当前仓库是建议的流程骨架，尚不能直接完成训练。数据组负责清洗与特征/标签构建，训练模型组负责验证、训练和评价；具体实现可以调整，双方先保持数据接口一致。

## 1. 整体流程

```text
数据准备
原始 CSV（data/raw/）
  → preprocess.py：拆分 Trade/Bid/Ask、清洗并按时间对齐
  → 清洗表：Trade、Bid、Ask 各一张（data/clean/trades.parquet、bids.parquet、asks.parquet）
  → features.py：同时生成 feature 和 label
  → 总表（data/processed/dataset.parquet）

模型实验
main.py：组织整个实验流程
  ├─ 读取 config.py：数据路径、特征/标签、时间切分和模型设置
  ├─ 读取 dataset 总表，留出最终 test
  ├─ 调用 models.py：创建 Ridge、Lasso、XGBoost，进行训练和预测
  ├─ 预测后调用 evaluation.py：计算指标、分组汇总和绘图
  └─ 将预测、指标、模型和配置保存到 outputs/

通过 config.py 的 RUN_STAGE 选择运行阶段：
  ├─ validate：只在开发集内部训练与验证，根据评价结果选参数并保存确定配置
  └─ test：读取确定配置，用完整开发集重训，再预测和评价最终 test
```

清洗表和总表可以共享、重复使用。只改模型或参数时，不需要重新处理原始 CSV。

## 2. dataset 总表

使用 **long format**：一行是一只股票的一个分钟预测时点。所有股票纵向合并，不为每只股票展开一套特征列。

第一列为 `asset`，第二列为 `timestamp`，之后是 feature、label 和必要的辅助字段。注意这里的label是已经做过对齐的，也就是说t时刻对应就是t以后对应的label。以 `(asset, timestamp)` 为唯一主键，并按这两列排序。

### 数据示例

下面的字段名和数值仅用于说明格式，不是真实计算结果，也不是最终特征清单。

| asset | timestamp | ret_1m | rv_5m | relative_spread | … | y_log_rv_5m | y_log_rv_15m | valid_5m | valid_15m |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| NVDA | 2021-06-01 10:00 | 0.0010 | 0.0025 | 0.0004 | … | -5.80 | -5.20 | True | True |
| TSLA | 2021-06-01 10:00 | -0.0008 | 0.0030 | NaN | … | -5.60 | -5.00 | True | True |
| TSLA | 2021-06-01 15:50 | 0.0005 | 0.0020 | 0.0003 | … | -6.00 | NaN | True | False |

第二行表示报价特征缺失，但成交特征和标签仍可用。第三行表示 5 分钟标签有效、15 分钟标签无效；

| 字段类别 | 类型与含义 | 是否输入模型 |
| --- | --- | --- |
| `asset` | 字符串股票代码 | 单股模式用于分组；需要身份特征时在训练阶段做 one-hot |
| `timestamp` | datetime 分钟时间戳 | 用于时间切分和对齐，不直接作为普通数值特征 |
| feature 列 | 数值特征，允许 NaN | 仅使用配置中明确列出的特征 |
| label 列 | 对应期限的目标值，例如未来 RV 的对数 | 作为 y，不能混入 X |
| 有效性与辅助列 | 布尔标记、原始量或质量信息 | 按约定筛选或变换，不自动作为特征 |

时间戳的时区、分钟起止含义、特征和标签公式由数据组确认后补充。当前不锁定特征数量。

### 缺失值与训练边界

- 清洗层：按约定处理异常和有限填充，保留质量标记；具体规则待定。
- 特征层：窗口不足或数据无效时保留缺失。
- 模型层：按模型要求处理缺失；统计型填补、标准化、编码等只在当前训练集拟合，再应用到验证/测试集。
- 无效 label 不填补(例如只剩三分钟让预测5分钟，label根本没法算，pdf上说直接排除)；该样本不用于对应期限的训练或评价。
- 特征只使用预测时点及以前的信息；标签跨收盘、非交易区间或集合边界的情况按统一规则处理。

## 3. config 与 main 怎么配合

`config.py` 声明实验设置，`main.py` 按这些设置执行流程。

| 配置 | 用途 |
| --- | --- |
| `DATASET_PATH`、`OUTPUT_DIR` | 读取总表、保存实验结果 |
| `FEATURE_COLUMNS` | 明确选择 X 的列，避免把 label 和辅助字段误当特征 |
| `LABEL_COLUMNS`、`TARGETS` | 将预测任务映射到 y 的列 |
| `ASSETS` | 选择股票；空列表表示全部股票 |
| `EXPERIMENTS`、`MODELS` | 选择训练方式和算法 |
| `SPLIT_CONFIG` | 最终测试期、时间验证折、间隔及标签边界规则，待补充 |
| `PARAM_GRIDS`、`PREPROCESS_CONFIG`、`SELECTION_METRIC` | 候选参数、预处理设置和选参指标，待补充 |
| `RUN_STAGE` | `validate` 或 `test`，默认只做验证 |

例如，只用两个特征预测未来 5 分钟时，可按最终字段名填写：

```python
FEATURE_COLUMNS = ["ret_1m", "rv_5m"]
LABEL_COLUMNS = {"5m": "y_log_rv_5m"}
TARGETS = ["5m"]
RUN_STAGE = "validate"
```

这只是选列示例，仍需补齐切分、训练和评价实现才能运行。

## 4. 三种实验，共用一套验证流程

Ridge、Lasso、XGBoost 分别比较以下三种训练方式，另设历史波动率 baseline。

| main 中的入口 | 训练方式 |
| --- | --- |
| `run_individual()` | 每只股票分别训练模型 |
| `run_pooled()` | 所有股票纵向合并，共同训练模型 |
| `run_normalized_pooled()` | 合并训练，但在每折训练集内按股票标准化，并加入股票 one-hot |

三个入口调用公共的 `run_validation()`。普通 Pooled 的线性模型也可能需要整体缩放；Normalized Pooled 强调按股票分别标准化。所有方式均保持统一的时间边界，不随机划分相邻分钟。

### 阶段一：validate

1. 只使用开发集，按时间扩展窗口进行多折验证。
2. 每折拟合新的预处理流程和模型，对 validation 预测。
3. 预测完成后调用 `evaluation.calculate_metrics()`。
4. 汇总验证结果，选择参数和方案，保存验证预测、指标及确定配置。

验证函数不接收 test。此阶段不生成 test 预测，也不根据 test 调整任何方案。

### 阶段二：test

全部方案确定并保存后，手动将 `RUN_STAGE` 改为 `"test"`。

`run_final_test()` 读取确定配置 → 在完整开发集重新拟合预处理和模型 → 对 test 预测 → 调用同一套评价函数 → 保存最终结果。

此阶段不重新调参，test 指标只用于最终报告。仅仅留出 test 数据，不等于已经执行测试。

## 5. evaluation 在什么时候使用，结果保存在哪里

`src/models.py` 创建三种模型，使用模型自身的 `.fit()` 和 `.predict()`。`src/evaluation.py` 定义指标、分组汇总和绘图函数，不负责切分或训练。

**validation 或 test 产生预测之后，main 才调用评价函数。**main 组织结果保存；以后也可以直接读取已保存的预测重新算指标或画图，无需重训。

建议输出到 `outputs/`，按实验版本区分，具体保存逻辑待实现：

| 结果 | 建议内容 |
| --- | --- |
| 预测表 | `asset`、`timestamp`、任务、模型、训练方式、fold、split、真实值、预测值、baseline |
| 指标表 | 对应实验/分组、实际样本数、各项指标及其尺度 |
| 确定配置 | 选定特征、模型参数、预处理设置、时间划分和数据版本 |
| 模型与图表 | 模型及配套处理参数、比较图和诊断图 |

预测表格式示意（数值非真实结果，y 的尺度需统一）：

| asset | timestamp | task | model | mode | fold | split | y_true | y_pred |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| TSLA | 2021-06-01 10:00 | 5m | ridge | pooled | 1 | validation | -5.60 | -5.70 |

## 6. 当前状态与待补充

以上是建议框架，未实现函数会明确报错。目前没有生成训练或测试结果。

- 数据部分：确认时间含义、清洗规则、最终字段与特征/标签计算方式。
- 训练模型部分：实现时间切分、多折验证、预处理、选参、配置保存与读取、最终重训及评价。
- 两组共同确认数据版本、字段接口、评价样本与指标口径，并补充依赖到 `requirements.txt`。

原始 CSV、生成的 Parquet 和 outputs 由共享位置传递，不提交 Git；代码、配置和说明提交 Git。共享位置和数据版本确定后再补充。
