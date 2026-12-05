# 建模数据字典

本文对应当前 `src/features.py` 和 `feature_config.py`：**63 个特征 + 9 个标签相关字段 + 2 个主键，共 74 列**。这些是总表提供的列；训练可选择其中一部分，不必全部使用。新增 9 列需重新运行 `python -m src.features` 才会写入总表。

## 文件与行结构

- `raw/`：原始 CSV。
- `clean/trades.parquet`、`clean/bids.parquet`、`clean/asks.parquet`：三张清洗表。
- `processed/dataset.parquet`：features 生成的建模总表。

总表为 long format，每行是一只股票的一个分钟，按 `asset`、`timestamp` 排序，以 Trade 的分钟网格为准。缺失特征不会导致整行被删除。

| 字段 | 类型 | 含义 |
|---|---|---|
| `asset` | 股票标识 | 股票代码，不自动作为数值特征 |
| `timestamp` | datetime | 纽约当地时间，标记分钟起点；例如 09:30 行的完整特征在 09:31 才可用 |
| 特征及 RV/log label | 数值 | 可为 NaN；收益率和相对比例使用小数，不乘 100 |
| `valid_5m`、`valid_15m`、`valid_30m` | bool | 对应期限的标签是否有效 |

输入约定：每只股票每分钟唯一，缺失分钟保留行；三张表的时间口径一致。正常完整交易日为 09:30–15:59。所有日内窗口均包含当前分钟并且不跨日；同时段成交量标准化单独回望此前交易日。

## 价格使用规则

- **Return、RV 和 label**：内部使用同日最后成交价。原始 close 的 NaN 按已确认无成交处理，向前填充不限分钟数；当天首次有效成交前仍为空，不跨日、不修改输入表。
- 无成交分钟收益为零；恢复成交时计入相对最后成交价的变化。非正或无穷的 close 在该位置仍视为无效。
- **Range、distance**：仍用清洗表中的原始 high、low、close，不使用上述内部前填价格。
- RV 为“一分钟对数收益率的平方和再开根号”，不除以窗口长度，不年化。计算 H 个收益率通常需要 H+1 个分钟价格。

## 特征一览

下表列名均为总表的实际列名。窗口单位为分钟，除非另行说明。

### 1. Price / Volatility：19 列

| 指标 | 实际列名 | 窗口 | 计算与缺失处理 |
|---|---|---|---|
| 对数收益率 | `ret_1m`、`ret_5m`、`ret_15m`、`ret_30m` | 1 / 5 / 15 / 30 | 当前与 H 分钟前最后成交价的对数比；只要求两个端点有效，端点缺失或历史不足为 NaN |
| 已实现波动率 | `rv_1m`、`rv_5m`、`rv_15m`、`rv_30m` | 1 / 5 / 15 / 30 | 前填后 H 个一分钟收益率的平方和开根号；仍缺收益率或历史不足为 NaN，有效零值保留 |
| 相对价格范围 | `range_5m`、`range_15m`、`range_30m` | 5 / 15 / 30 | （窗口最高 high − 最低 low）/ 当前原始 close |
| 距最高价 | `dist_high_5m`、`dist_high_15m`、`dist_high_30m` | 5 / 15 / 30 | （窗口最高 high − 当前原始 close）/ 当前原始 close |
| 距最低价 | `dist_low_5m`、`dist_low_15m`、`dist_low_30m` | 5 / 15 / 30 | （当前原始 close − 窗口最低 low）/ 当前原始 close |
| 波动强度比 | `rv_intensity_ratio_5_30`、`rv_intensity_ratio_15_30` | 5/30、15/30 | 短期 RV/√短窗口，再除以长期 RV/√长窗口；任一 RV 缺失或分母为零则 NaN |

Range / distance：窗口内极值跳过 NaN，但要求已经经过 H 个分钟区间；所需极值全缺失、当前 close 无效或日初窗口长度不足时为 NaN。

### 2. Trading Activity：24 列

| 指标 | 实际列名 | 窗口 | 计算与缺失处理 |
|---|---|---|---|
| 当前成交活动 | `trade_volume`、`trade_value`、`trade_ticks` | 当前分钟 | 成交量、成交金额、成交笔数；保持清洗表原值及单位，零有效，NaN 不在 features 层补零 |
| 成交量合计 | `volume_sum_5m`、`volume_sum_15m`、`volume_sum_30m` | 5 / 15 / 30 | 窗口内 volume 求和 |
| 平均成交量 | `volume_mean_5m`、`volume_mean_15m`、`volume_mean_30m` | 5 / 15 / 30 | 窗口内 volume 均值 |
| 成交金额合计 | `value_sum_5m`、`value_sum_15m`、`value_sum_30m` | 5 / 15 / 30 | 窗口内 value 求和 |
| 平均成交金额 | `value_mean_5m`、`value_mean_15m`、`value_mean_30m` | 5 / 15 / 30 | 窗口内 value 均值 |
| 成交笔数合计 | `ticks_sum_5m`、`ticks_sum_15m`、`ticks_sum_30m` | 5 / 15 / 30 | 窗口内 ticks 求和 |
| 平均成交笔数 | `ticks_mean_5m`、`ticks_mean_15m`、`ticks_mean_30m` | 5 / 15 / 30 | 窗口内 ticks 均值 |
| 成交量比值 | `volume_ratio_5_30`、`volume_ratio_15_30` | 5/30、15/30 | 短窗口平均成交量 / 长窗口平均成交量；任一均值缺失或分母为零则 NaN |
| 同时段成交量标准化 | `volume_tod_zscore` | 此前交易日的同一分钟 | （当前 volume − 历史均值）/ 历史标准差；具体规则见下 |

Sum / mean 要求完整 H 行且该列无 NaN；任一缺失或日初窗口不足则 NaN。零正常参与统计。

`volume_tod_zscore` 当前回望此前 **20 个交易日**，至少需要 **5 个有效值**；参数在 `feature_config.py` 中，尚未通过实验选定。不包含当天，历史 NaN 跳过、零参与，标准差使用 `ddof=0`。当前值缺失、历史样本不足或标准差为零时为 NaN。它使用随时间更新的历史数据，不是全样本或训练集整体的标准化。默认交易日来自输入表的日期并集，清洗表需保留交易日，不能通过删除缺失日压缩回望窗口。

### 3. Quote / Liquidity：1 列

| 实际列名 | 含义 | 缺失处理 |
|---|---|---|
| `relative_spread` | （ask close − bid close）/ 两者中间价 | 按 asset、timestamp 对齐；任一侧缺失或中间价为零则 NaN；不额外前填报价 |

### 新增滚动流动性特征：9 列

原有 54 个特征及标签定义保持不变。以下列放在原有 `relative_spread` 之后、日历特征之前；9 个标签相关字段仍位于总表末尾。窗口由 `feature_config.py` 的 `LIQUIDITY_WINDOWS = (5, 15, 30)` 配置；训练可选单窗口或同时使用多个窗口。

| 指标 | 实际列名 | 计算与缺失处理 |
|---|---|---|
| 平均相对价差 | `spread_mean_5m`、`spread_mean_15m`、`spread_mean_30m` | 最近 H 分钟有效相对价差的均值；至少 1 个有效报价，否则 NaN |
| 相对价差标准差 | `spread_std_5m`、`spread_std_15m`、`spread_std_30m` | 最近 H 分钟有效相对价差的标准差，`ddof=0`；至少 2 个有效报价，否则 NaN；有效价差恒定时为 0 |
| 有成交分钟比例 | `trade_minute_ratio_5m`、`trade_minute_ratio_15m`、`trade_minute_ratio_30m` | 最近 H 分钟中 Trade ticks > 0 的分钟数 / H；范围 [0, 1]，不是平均成交笔数 |

- 全部窗口包含当前已结束分钟，按资产、交易日分别计算，不跨日；日初不足完整 H 分钟时为 NaN。输入沿用清洗层的连续分钟网格约定。
- **新增价差统计**只接受有限、正数且 bid close ≤ ask close 的双边报价；Bid = Ask 的零价差有效，倒挂、缺失和非正报价不参与统计。不前填报价，也不把缺报价设成零价差。
- 该过滤仅在新增函数内部执行，**原有 `relative_spread` 的计算不变**，因此其倒挂值仍保留。两者缺失口径不同是有意保留兼容性。
- 均值与标准差跳过窗口内无效报价，但窗口长度始终为 H 个分钟，不向更早历史凑够 H 个报价。有效报价较少时统计较不稳定，解释结果时需结合报价覆盖度。
- 成交比例保留清洗层既定口径：填成 0 的 ticks 计作无成交，完整窗口全无成交时比例为 0。输入 ticks 若仍有 NaN、无穷或负数，该窗口的成交比例为 NaN，不把异常当零；不区分数据中断与真实无成交。
- 例如 ticks 为 `[0, 2, 0, 100, 0]`，5 分钟成交比例为 2/5 = 0.4，而非 102/5。
- 新增函数不修改输入表，不截尾、不做 log 变换或标准化；模型所需填补与变换仍仅在训练折拟合。

### 4. Calendar：2 列

| 实际列名 | 含义 | 缺失处理 |
|---|---|---|
| `minute_from_open` | 从 09:30 起经过的分钟数，09:30 为 0，正常完整交易日 15:59 为 389 | 只依赖有效时间，不受价格缺失影响 |
| `day_of_week` | 星期一为 0，依次至星期五为 4 | 同上；编码或其他变换由训练阶段决定 |

### 5. Cross-Asset：8 列

| 指标 | 实际列名 | 窗口 |
|---|---|---|
| 其他股票平均收益率 | `market_ret_1m`、`market_ret_5m`、`market_ret_15m`、`market_ret_30m` | 1 / 5 / 15 / 30 |
| 其他股票平均 RV | `market_rv_1m`、`market_rv_5m`、`market_rv_15m`、`market_rv_30m` | 1 / 5 / 15 / 30 |

同一 timestamp，对其他股票的对应历史特征取等权均值，排除自身。每列分别跳过 NaN、保留零；没有其他有效股票时为 NaN。自身缺失不妨碍使用其他股票。这些特征基于生成总表时的股票集合，之后训练筛选单只股票不会重新计算它们。

## 标签与辅助字段：9 列，不属于 feature

| 任务简称 | 实际训练标签 | 原尺度 RV（供评价等使用） | 有效性标记 |
|---|---|---|---|
| `5m` | `y_log_rv_5m` | `future_rv_5m` | `valid_5m` |
| `15m` | `y_log_rv_15m` | `future_rv_15m` | `valid_15m` |
| `30m` | `y_log_rv_30m` | `future_rv_30m` | `valid_30m` |

- 当前 t 行的未来 RV：同日下一分钟至第 H 分钟，即 `r[t+1]` 到 `r[t+H]` 的平方和开根号。标签已经对齐，训练不要再次 shift。
- 使用与历史 return/RV 相同的最后成交价序列。未来窗口时间不足，或前填后仍无法得到完整 H 个收益率，则 RV 和 log label 为 NaN、valid 为 False。
- 已有有效起始价格且未来完整窗口内无成交时，RV 为零、valid 为 True。
- Log label 为 `log(future_rv + 1e-8)`；反变换为 `exp(y) - 1e-8`。零 RV 是有效标签。
- 总表始终生成全部三个期限，训练选择不改变生成内容。

## 训练时怎么选

在根目录 `config.py` 中设置，例如：

```python
FEATURE_COLUMNS = ["ret_5m", "rv_5m", "trade_volume", "relative_spread"]
TARGETS = ["5m"]
```

训练循环可以通过 `cfg.LABEL_COLUMNS[target]` 将 `"5m"` 转为实际列名 `"y_log_rv_5m"`，并使用对应的 `valid_5m` 筛选有效标签，或者怎么方便怎么改config就好了。当前训练主流程仍是待补充的骨架。


- 某一期限标签无效，不意味着其他期限也无效；不要对整张表统一 `dropna()`。
- 特征缺失的填补、模型标准化和编码由训练阶段处理，统计量只在当前训练折拟合。

生成参数见根目录 `feature_config.py`，计算实现见 `src/features.py`。从项目根目录执行 `python -m src.features` 可读取三张 clean 表并保存总表。
