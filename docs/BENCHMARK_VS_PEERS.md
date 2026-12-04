# 对标同类项目：回测性能与架构差异

> 数据来源：AKQuant 官方 PyPI/GitHub 文档（2026-07）、NautilusTrader 官网与 BENCHMARKS.md、
> 本项目实测（2026-12-05，Windows / Python 3.13 / Ryzen 级 12 线程）

## 一、先对齐口径

"bar/s" 在不同项目里指三件完全不同的事，混着比会得出相反结论：

| 口径 | 含义 | 典型值 |
|---|---|---|
| **A. 指标内核** | 单个数组上算 RSI/MACD/ATR | 百万~千万 bar/s |
| **B. 单标的策略循环** | 逐 bar 喂给策略回调，撮合成交 | 十万级 bar/s |
| **C. 组合/横截面回测** | 多标的 × 多日矩阵运算 + 定期调仓 | 十万级 bar/cell per s |

AKQuant 的 152k bar/s 属于 **B**（200k 根 SMA 策略，1.31s）。

## 二、同类项目的实际数字

### AKQuant（Rust + PyO3，与我们的架构同源）

| 项 | 值 |
|---|---|
| 官方基准 | 200k bars SMA 策略 **1.31s ≈ 152k bars/s** |
| 对比 Backtrader | 26.55s（**20×**） |
| 对比 PyBroker | 23.61s（18×） |
| 核心结构 | `BinaryHeap` 事件队列 + Pipeline（Data→Execution→Strategy） |
| 数据传递 | `add_arrays` 借 NumPy 缓冲**零拷贝**进引擎；`ctx.history` 走 Buffer Protocol 映射 Rust 内存 |
| 指标 | **增量更新**，不重算 |
| 风控 | `RiskManager` 在 **Rust 层**拦截，Python 漏洞也进不了撮合 |
| 历史读取 | `get_history` 返回窗口快照（窗口小，拷贝可忽略） |

### NautilusTrader（Rust-native，最激进）

- 内核与策略生命周期全在 Rust，Python 只是控制面；**纳秒级时钟**
- 流式读取标称 **5M rows/s**（这是 IO/解码吞吐，不是回测吞吐，别混用）
- 关键手段：**对象池复用事件对象**，减少分配与 GC 压力
- 基准方法论值得抄：3s 预热 + 5s 测量 + 50 样本取中位数，报 spread 与 CPU 空闲率

## 三、我们现在的数字

| 口径 | 吞吐 | 状态 |
|---|---|---|
| A. 指标内核（Rust） | **4.15 M bar/s** | 超过 AKQuant 的 B 口径 27× |
| A. Rank IC 内核（Rust/Rayon） | **179 M cell/s** | 独有，同类多为 pandas 实现 |
| B. 单标的策略循环 | **74.3 k bar/s**（200k 根 2.69s） | 约 AKQuant 的一半 |
| C. 组合回测（4422 标的 × 1212 日） | **339 k bar/s** | 超过 AKQuant 的 B 口径 2.2× |

### B 口径这一轮从 1.9k → 74.3k（39×）

四处改动，全部语义等价：

| 改动 | 原因 | 收益 |
|---|---|---|
| `data.iterrows()` → 按位置取 numpy 数组 | 每行构造一个 Series | 20k 根 5.38s → 1.58s |
| `context.data_feed` 改**惰性代理** | 每 bar 建 `TimeSliceContext` + `DataBarrier` + 逐位置浅拷贝持仓；而**全部内置策略都不读它** | 200k 根 62s → 6.2s |
| `_time_series_is_sorted` 缓存到 `df.attrs` | 每 bar 做 O(n) 排序检查，整段 O(n²) | 省 0.4s/50k |
| DualThrust 带宽：`np.array(列表)+np.max/min` → 内建 `max/min(生成器)` | 窗口只有 21 个元素，numpy 数组构造开销大于它省的计算 | 50k 根 2.25s → 0.73s |

**回归验证**：600519 / 2024 / dual_thrust(k=0.3) 仍是 `+5.93% / 19 笔 / 夏普 0.441`，
与优化前 MCP 调用结果完全一致。

## 四、还差的那 2 倍在哪

现状 74k vs AKQuant 152k。逐 bar 成本约 13µs，构成：

| 项 | 估计 |
|---|---|
| `strategy.on_bar` Python 调用 + 业务判断 | ~6µs |
| `BarData` 构造 + `pd.Timestamp` 转换 | ~3µs |
| 引擎循环体（估值、持仓记账） | ~4µs |

AKQuant 做到 6.5µs/bar 的原因不是"用了 Rust"，而是三件具体的事：

1. **零拷贝**：`ctx.history` 是内存视图，不是每 bar 复制切片
2. **对象复用**：`Bar` 用对象池，不每 bar 分配
3. **增量指标**：滚动极值/均线 O(1) 更新

我们三条都还没做。做到的话单标的可以上 100-120k，剩下不到 1.5× 是 Python
回调本身的税——这部分只能把策略逻辑一起搬进 Rust 才能消掉，属于**天级工作量**。

## 五、结论与取舍

- **组合层（主动管理的主场景）已经超过 AKQuant 的公开基准**，不需要再追
- **单标的层落后约 2 倍**，瓶颈是对象分配与每 bar 的 Python 回调，不是"没接 Rust"
- 值不值得继续追，取决于用途：
  - 手工研究单标的策略 → 74k 足够（200k 根 2.7 秒，无感）
  - 上万组参数网格搜索 → 应该走 `batch_backtest`（Rust + Rayon，20 策略 2.1ms），
    而不是把单次回测磨到极致

**不建议**为了追平数字去重写策略层——同样的工程量投在因子研究和风控上收益更高。
