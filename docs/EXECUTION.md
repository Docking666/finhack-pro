# 实盘闭环：现状核对与 P0 范围

> 代码：`python/finhack_pro/execution/`（2570 行）、`crates/finhack-execution/`
> 本文回答一个问题：P0「实盘闭环完全缺失」这个判断准不准，该做什么。

## 一、核对结果：零件齐，闭环不通

| 组件 | 状态 | 证据 |
|---|---|---|
| `BrokerAdapter` 抽象 | ✅ 已有 | `broker_base.py`（295 行，含订单/持仓/账户/回调模型） |
| QMT 适配器 | ✅ 已有 | `broker_qmt.py`（629 行，含 `xtquant` 延迟导入 + 回调派发线程） |
| PTrade 适配器 | ✅ 已有 | `broker_ptrade.py`（521 行） |
| 模拟券商 | ✅ 已有 | `broker_factory.py` 内置 `paper` |
| 适配器工厂 | ✅ 已有 | `BrokerFactory.register / create / list` |
| 实盘交易器 | ⚠️ 有但不驱动策略 | `live_trader.py`（691 行） |
| 集成测试 | ❌ 缺 | `test_broker_adapters.py`（1243 行）只测数据模型与抽象基类 |
| 执行语义统一 | ❌ 缺 | 回测走 `ExecutionGate`，实盘走 `BrokerAdapter`，两套记账 |

所以准确的说法不是「完全缺失」，而是**三处断点**：

1. **`LiveTrader` 不驱动 `BaseStrategy.on_bar`**
   `_trading_loop` 只做「随机走价 ±0.1% → 触发行情回调」，没有任何策略调度。
   实盘跑的不是回测里的那个策略。
2. **执行语义两套**
   回测用 `ExecutionGate`（涨跌停/停牌/T+1/整手/成本），实盘用券商接口。
   同一个信号在两边可能一个成交、一个被拒，且无法归因。
3. **没有一条从信号到成交的集成测试**
   1243 行测试全部停在数据结构层面。适配器能不能连、下单返回什么、断线怎么处理，
   一行都没验过。

## 二、P0 的正确范围（比"接 QMT 适配器"小得多）

| 步骤 | 内容 | 状态 |
|---|---|---|
| P0.1 | `ExecutionClient` 协议 + `BacktestExecutionClient` / `BrokerExecutionClient` | ✅ 本次完成 |
| P0.2 | `StrategyRunner`：一条循环同时驱动回测与实盘，策略零修改 | 待做 |
| P0.3 | 集成测试：同一策略同一批 bar，两条路径成交序列一致 | 待做 |
| P0.4 | `RiskGate`：单笔/单日限额、账户白名单、kill switch | 待做 |

QMT 适配器**不需要重写**，只需要接入 P0.1 的协议并被 P0.3 测到。

## 三、P0.1 已落地的东西

```python
from finhack_pro.execution.client import (
    BacktestExecutionClient, BrokerExecutionClient, ExecutionClient,
)

# 回测：复用 ExecutionGate，不另写规则
bt = BacktestExecutionClient(gate, cost_model)

# 实盘：默认 dry_run，只记录不下单
live = BrokerExecutionClient(qmt_adapter)          # dry_run=True
live = BrokerExecutionClient(qmt_adapter, dry_run=False)  # 需显式关闭
```

三条设计约束：

1. **`dry_run` 默认 True 是安全边界**，不是注释。误把实盘客户端传给生产循环，
   最坏结果是"没下单"，不是"下错了单"。
2. **不接受委托 ≠ 成交**。`BrokerExecutionClient` 在实盘模式下返回
   `fills=[]`、`accepted_volume=n` —— 成交是异步回调，这里不伪造。
3. **券商异常显式失败**，返回 `broker_error:...`，不吞成"没成交"。
   吞掉等于策略以为没成交，下个 bar 再发一次，形成重复下单。

已测 11 例：包装层字段不被改写、拒绝原因透传、买入不收印花税/卖出收、
dry_run 零下单、券商异常显式失败、查账户失败返回 NaN 而不是 0
（返回 0 会被上层当成"没钱"从而静默停止交易）。

## 四、下一步为什么这样排

- **先统一语义，再接真账户**。顺序反了会得到一个"能下单但对不上账"的系统，
  比没有更危险。
- P0.3 的一致性测试是回测可信度的**唯一**证明方式：不是"我们实现了实盘"，
  而是"同一份策略代码在两条路径上给出相同成交"。
- P0.4 的风控闸必须早于真实资金。当前 `LiveTrader` 有 `dry_run` 字段，
  但没有单笔限额与日累计限额。
