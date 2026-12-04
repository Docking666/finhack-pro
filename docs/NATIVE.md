# Rust 加速层：现状、构建与实测

> 代码：`crates/finhack-pyo3/`、`python/finhack_pro/screening/native.py`
> 矩阵路径：`python/finhack_pro/screening/composite.py::build_panels / evaluate_panels`

## 一、之前为什么"看起来有 Rust 其实没有"

| 检查项 | 结果 |
|---|---|
| `importlib.util.find_spec("finhack_pyo3")` | **None** |
| 全盘 `.pyd` / `.so` | 无 |
| HTTP 桥 `localhost:8080` | 无监听 |
| `engine_factory.create_engine` 支持的 mode | 只有 `vectorized` / `async_event`，**没有 rust** |
| 降级日志级别 | `DEBUG`（默认看不见） |

结论：Rust 架构在文档和 crate 里存在，在**运行时不存在**。回测全程走纯 Python。

已修：降级日志改为 `WARNING`，并写明"慢一个数量级 + 如何恢复"。

## 二、构建（Windows 无需 maturin）

```bash
cargo build --release -p finhack_pyo3          # 约 5 分钟（首次含依赖）
cp target/release/finhack_pyo3.dll python/finhack_pyo3.pyd
python -c "import finhack_pyo3; print(finhack_pyo3.get_version())"
```

`crate-type = ["cdylib"]` → Windows 产出 `.dll`，改名 `.pyd` 即可被 CPython 导入。
`abi3-py310` 保证一个产物兼容 3.10+。产物已加入 `.gitignore`。

验证：`version=2.2.0`，`rayon_threads=12`。

## 三、实测加速比

### 已有内核（`scripts/benchmark_rust.py`，20000 根 K 线）

| 项目 | Rust | Python | 加速 |
|---|---|---|---|
| 指标计算（RSI/MACD/BOLL/ATR） | 4.2 ms | 341.8 ms | **81.8×** |
| 最大回撤 / 夏普 | 0.10 ms | 0.30 ms | 3.1× |
| 批量回测（20 策略） | 2.1 ms | 6002 ms | 2854× |

⚠️ 批量回测的**收益相关性只有 0.7855**，说明两条路径逻辑并不等价（Python 侧
每策略重建 bars，Rust 侧复用）。2854× 不可直接用于决策，只说明量级差异。

### 新增内核：横截面 Rank IC

`rank_ic_series(factor, forward_return, step, min_count)`：
Rayon 按期并行 + `py.allow_threads` 释放 GIL。

| 面板 | Python | Rust | 加速 | 数值一致性 |
|---|---|---|---|---|
| 1212 日 × 4422 标的，61 期 | 573 ms | 29 ms | **19.5×** | 最大误差 1.1e-16 |

### 端到端（4422 只 × 1212 日 = 536 万 bar，59 期）

优化分三轮，每轮都实测：

| 轮次 | 改动 | 耗时 | 吞吐 |
|---|---|---|---|
| 基线 | 纯 Python 逐期取值 | 165 s | 33 k bar/s |
| R1 | 矩阵面板 + Rust IC | 161 s | 33 k bar/s |
| R2 | `_build_matrices` 预分配+searchsorted；`_filter_universe` 布尔掩码 | **59 s** | **91 k bar/s** |
| R3 | `set().union` → `np.unique(concatenate)`（536 万次 Timestamp 哈希插入） | **36 s** | **149 k bar/s** |

阶段拆分（R3）：面板构建 9.3 s + IC 0.03 s + 回测核心 26 s。

R4 两项（见下节）后：**15.8 s 内部计时 / 339 k bar/s**，已到 25 万 bar/s 之上。

| 阶段 | 耗时 | 说明 |
|---|---|---|
| 合并面板读取 | 2.18 s | 4422 次 `read_parquet` 合并成单文件 |
| `_prepare`（1 次） | 6.01 s | 原先跑两遍，现在面板与回测共用 |
| 因子面板构建 | 2.25 s | searchsorted + 预分配 |
| IC（Rust） | 1.71 s | 其中 Rust 内核仅 30 ms，其余是 3 次 `rank(axis=1)` |
| 组合回测 | 3.65 s | |

⚠️ **口径提醒**：以上是「组合层回测」——4422 标的 × 1212 日，每月调仓、
逐笔算成本、PR 约束。这类工作量的主体是矩阵运算，所以能上 33 万。
**单标的逐 bar 策略回测是另一回事**，见下一节。

## 四、为什么整条没提速：瓶颈转移了

IC 阶段从 165 s 降到 18.6 s，但总时间不动，说明剩下的 ~140 s 在别处：

1. `_build_matrices`：5 个 `date × symbol` DataFrame 各走一次 `reindex`，
   4422 × 1212 × 5 ≈ 2700 万个单元格
2. `_filter_universe`：每次调仓对 4000+ 标的做 `Series.get`
3. 1212 天的逐日 mark-to-market

**这就是诊断的价值：换语言解决不了调用粒度问题，只会把瓶颈推到下一站。**

## 五、矩阵路径的设计（含安全阀）

单纯"算快"没有意义，算错更快更糟。`build_panels` 做了三件事：

1. **要求显式的序列实现** `compute_series(df) -> np.ndarray`
   —— 标量版 `compute(df) -> float` 无法一次算整列
2. **因果性校验**：在若干采样点比对「整段序列取值」与「截断后重算」，
   不一致直接拒绝矩阵路径
3. **拒绝即抛错**，不静默降级 —— 一份"跑完了但其实是慢路径"的报告会误导人

实测中这个校验当场抓到一个真错误：`rev_20` 的序列实现多乘了 100
（标量版返回小数，`f_max_ret` 才乘 100）。偏差 0.99，被拒绝。
另外专门测了"用 `shift(-1)` 偷看明天"的实现，同样被拒。

## 六、口径一致性

`native.py` 的 Python 回退与 Rust 实现共用同一套定义（平均秩处理并列、
Spearman = 秩的 Pearson、NaN 成对剔除）。测试 `test_native_bridge.py` 钉住
「两条路径差值 < 1e-9」。没有扩展时自动回退，不阻断研究。

`describe()` 返回当前实际引擎，报告里写 `engine=rust/2.2.0` 或 `engine=python`，
避免"以为在用 Rust"。

## 七、口径陷阱：单标的逐 bar 循环只有 3.3 k bar/s

同类项目标称的「25 万 bar/s」通常指**单标的策略回测**（一根一根喂 K 线，
策略回调出信号，撮合器成交）。这条路我们远未达标，实测：

| 场景 | 吞吐 |
|---|---|
| 组合层（矩阵运算，4422 标的 × 1212 日） | **339 k bar/s** |
| 单标的策略循环（200 000 根） | **3.3 k bar/s** |
| 单标的策略循环（50 000 根） | 7.3 k bar/s |
| Rust 指标内核 | 4.15 M bar/s |
| Rust Rank IC 内核 | 179 M cell/s |

已有改进（本轮）：`iterrows()` → 按位置取数组（20 k 根 5.38 s → 1.58 s）、
每 bar `deepcopy(positions)` → 逐项浅拷贝、排序检查缓存。
但 200 k 根仍要 62 s，热点已经定位清楚：

| 热点 | 每 bar 次数 | 占 50 k 根的 |
|---|---|---|
| `numpy.ufunc.reduce`（`_calculate_bands` 里 np.max/min） | 5 次 | 2.35 s |
| `TimeSlice.__init__` 对象构造 | 1 次 | 1.69 s |
| 策略内 list → numpy array 重建 | 5 次 | 1.39 s |

注意：**GC 不是原因**（关闭 GC 61.4 s vs 开启 60.7 s，几乎无差）。

要到 25 万 bar/s，单标的路径必须重写，两条路：

1. **策略信号向量化**（不改语言）：把 `on_bar` 里的滚动极值改成增量维护，
   信号整列算出后再走撮合。预计 3-5×，仍到不了 25 万。
2. **循环与撮合下沉 Rust**：`crates/finhack-pyo3` 里已有
   `run_single_backtest_impl` / `run_backtest_constrained_impl`，但只支持
   MA 交叉这一种策略。要覆盖 DualThrust/RSI/布林，需要在 Rust 侧定义策略接口
   （trait）+ 把信号以数组形式传入。这是**天级工作量**，不是调参。

现实建议：组合层已经是主动管理的主场景，优先保证它的正确性；
单标的逐 bar 只在手工研究时用，慢一点可接受。要覆盖「上万个参数扫描」场景，
批量回测走 `batch_backtest`（Rust + Rayon，20 策略 2.1 ms）。

## 八、下一步（按收益排序）

已完成的三项（见上表 R1-R3）：矩阵面板、`_build_matrices` 预分配、
日期并集用 `np.unique`。

剩余（每项都标了当前耗时，便于判断优先级）：

1. **面板构建下沉 Rust**：现在 9.3 s（4422 只 × 3 因子 × numpy rolling）。
   `rolling_max` / `pct_change` 在 Rust 里是单遍扫描，预计 →1 s
2. **逐日循环向量化**：26 s 里的主体。mark-to-market 现在是每天 `.loc[ts]`
   取一行再遍历持仓；改成整列矩阵运算 + 累积求和
3. **`_filter_universe` 已改布尔掩码**，剩余成本在 ST 代理判定（逐只算滚动极值）

三项做完预计 **15 s 以内 ≈ 36 万 bar/s**，届时才真正对齐同类项目。


第 1-3 项预计还能压 3-5 倍，届时全市场回测可进 30 秒级。
