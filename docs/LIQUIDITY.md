# PR（参与率）流动性框架

> 代码：`python/finhack_pro/backtest/liquidity.py`
> 集成：`python/finhack_pro/screening/portfolio_backtest.py`
> 测试：`python/tests/test_liquidity.py`（19 例）

## 为什么需要

回测里最容易自欺的一句话是"按开盘价全部成交"。真实约束有两层：

1. **制度层**：涨跌停、停牌、T+1、整手 —— 已由 `backtest/execution.py::ExecutionGate` 覆盖
2. **容量层**：你只能吃到当日成交量的一个比例，且吃得越多价格推得越远 —— 本模块负责

不建这一层，50 只微盘股等权组合的回测会得出年化 18.79%，而真实可实现的
可能只有 6-8%。差额几乎全在冲击成本里。

## 核心指标

```text
PR（参与率） = 成交金额 / ADV
ADV          = 过去 N 日成交额均值（默认 N=20，min_periods=10）
```

用**金额**而非股数：拆股、低价股用股数会失真，金额口径跨标的可比。
ADV 滚动窗口不含未来；停牌日按 0 计入，会让复牌后的容量估计偏保守——这是对的。

## 三个能力

### 1. 动态参与率熔断

两级阈值，语义不同：

| 阈值 | 默认 | 行为 |
|---|---|---|
| `max_pr`（软） | 10% | 超出部分**顺延到下一日**（拆单） |
| `hard_pr`（硬） | 25% | 整单拒绝，不顺延 |
| `portfolio_max_pr` | 15% | 组合层面当日总买入受限 |

硬熔断为什么不"能买多少买多少"：部分成交会让回测在极端不流动的票上产生
虚假收益——你以为什么都没损失，其实是在用不存在的流动性建仓。

**市场级熔断**（`MarketRegimeBreaker`）：全市场成交额总和跌破自身 60 日窗口的
20% 分位 → 暂停开新仓 5 个交易日（卖单不受限）。

用成交额而不是指数涨跌：崩盘当天成交额往往放大，但那是**抛售驱动的流动性**，
买方实际吃不到；ADV 萎缩才是真正的"没人接盘"。

### 2. 算法拆单

```python
plan = model.plan_order("600519", "buy", 3_000_000, snap)
# plan.slices = [1.0e7, 1.0e7, 1.0e7]  ← 按每日 PR 上限均分
# plan.deferred = 0.0                  ← 未排进去的部分
```

规则按顺序：

1. ADV=0 或金额=0 → 拒绝（`no_liquidity` / `zero_amount`）
2. 总 PR > `hard_pr × schedule_days` → 整单拒绝（拆也装不下）
3. 每日上限 = `ADV × max_pr`，按 TWAP 均分
4. 单日容量低于 `min_fill_amount` → 拒绝（碎单没意义）

回测里未成交部分进队列，逐日推进，超过 `schedule_days` 仍未完成则放弃并记入
`rejections`——**不无限挂着**，否则等于变相延长了执行窗口。

### 3. 冲击成本动态惩罚

平方根定律：

```text
impact_bp = η · σ_daily · sqrt(PR) · 10000
cost_bp   = min(impact_bp, max_impact_bp) + spread_bp
```

- `η`（`impact_coef`）默认 0.6，文献常见区间 0.5-1.0
- `σ_daily` 用标的自身 20 日收益波动率 —— 同样 10% 参与率，高波动股冲击更大
- PR 翻 4 倍 → 成本翻 2 倍（sqrt 关系），这就是"大单为什么贵"
- σ 缺失或为 0 时返回 0，**不编造惩罚**
- 封顶 `max_impact_bp=300`，防止极端 PR 把成本算成天文数字

实测含义：一笔吃掉 10% ADV 的单，在日波动 2% 的票上，冲击约
`0.6 × 0.02 × sqrt(0.1) × 10000 ≈ 38bp`，加上 5bp 价差，单边约 43bp。
一个年换手 10 倍的组合，光这部分就是 4.3%/年。

## 实测：容量测算（同一策略，只改本金）

标的池 4422 只、top50、月频、持仓缓冲 1.3、剔 ST、涨停过滤、PR 模型全开：

| 本金 | 年化 | Sharpe | α | 平均 PR | 最大 PR | 换手 | 5 年成本/初始 | 成交笔数 |
|---|---|---|---|---|---|---|---|---|
| 100 万 | **+8.12%** | 0.455 | **+9.86%** | 0.27% | 10.0% | 6.3x | 10.3% | 3460 |
| 1 亿 | **+1.86%** | 0.196 | **+3.90%** | **6.13%** | 10.0% | 7.8x | **28.8%** | 7944 |

读法：

- **最大 PR 恒等于 10%** —— 说明封顶在起作用，不是摆设。
- 资金放大 100 倍，平均 PR 从 0.27% 升到 6.13%，成交笔数从 3460 涨到 7944
  （大单被拆到多日），成本占比从 10.3% 涨到 28.8%。
- **α 从 9.86% 衰减到 3.90%** —— 这就是容量上限。该策略的可承载资金大致在
  **1-3 亿**区间，再往上 α 会被冲击成本吃光。

这条曲线是 PR 框架最有价值的产出：它回答的不是"策略赚多少"，而是
**"这套东西最多能装多少钱"**。没有这一层，回测永远只会告诉你前一个数字。

## 用法

### 单次体检（不改仓位）

```python
from finhack_pro.backtest.liquidity import (
    LiquidityModel, LiquidityConfig, check_portfolio_liquidity,
)

model = LiquidityModel(LiquidityConfig(max_pr=0.10))
report = check_portfolio_liquidity(
    holdings={"600519": 3_000_000, "000001": 800_000},
    snapshots={"600519": snap1, "000001": snap2},
    model=model,
)
print(report.summary())
# {'positions': 2, 'weighted_pr': 0.06, 'max_pr': 0.12, 'breach_count': 1,
#  'breach_symbols': ['600519'], 'est_cost_bp': 18.4, 'days_to_clear': 2}
```

缺快照的标的**不跳过**，记为 `no_liquidity` —— 看不见的风险比看得见的大。

### 接入回测

```bash
python scripts/backtest_composite.py \
  --top 50 --rebalance 20 --max-symbols 6000 \
  --liq --max-pr 0.10 --hard-pr 0.25 --portfolio-max-pr 0.15 \
  --impact-coef 0.6 --spread-bp 5 --schedule-days 3 \
  --hold-buffer 1.3 --exclude-st
```

不传 `--liq` 即退回"按开盘价全额成交"的旧口径，便于对照——但那种数字不可用于
实盘决策。

## 与 ExecutionGate 的分工

| 层 | 负责 | 文件 |
|---|---|---|
| 制度层 | 涨跌停价、停牌、T+1、整手、最小变动价位 | `backtest/execution.py` |
| 容量层 | ADV、PR、熔断、拆单、冲击成本 | `backtest/liquidity.py` |
| 组合层 | 选股、调仓、成本汇总、净值 | `screening/portfolio_backtest.py` |

涨跌停幅度常量复用 `execution.py` 的 `LIMIT_PCT_CHINEXT` / `LIMIT_PCT_ST`，
不另写一份——两处口径不一致时，错的那处永远发现不了。

## 已知限制

1. **平方根定律是经验公式**，不是从订单簿推出来的。参数 η 需要用自己的成交
   数据校准；默认 0.6 只能算"合理量级"，不能算"精确"。
2. **ADV 用历史均值**，突发事件（重组、暴雷）当天的真实容量远低于 ADV。
   熔断器缓解但不消除。
3. **拆单按 TWAP 均分**，没有做 VWAP（缺少日内成交量分布数据）。
4. **A 股涨跌停会放大冲击**：接近涨停时买盘流动性急剧衰减，模型里没有单独刻画。
5. **组合层 PR 只约束买入**，卖出按单票约束处理 —— 极端赎回场景会低估冲击。
