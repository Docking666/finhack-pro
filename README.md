# FinHack Pro - 多智能体量化交易系统

[![Rust](https://img.shields.io/badge/Rust-1.75+-orange.svg)](https://www.rust-lang.org)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Docking666/finhack-pro?include_prereleases)](https://github.com/Docking666/finhack-pro/releases)

> 基于 **Rust + Python 混合架构** 的高性能多智能体量化交易系统，支持A股回测与实盘交易。7个AI智能体协同工作，覆盖技术面、基本面、舆情、微观事件等多维度分析。

## 目录

- [快速开始（推荐）](#快速开始推荐)
- [系统概述](#系统概述)
- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [本地量化数据与选股链路](#本地量化数据与选股链路)
- [安全与可靠性](#安全与可靠性)
- [回测引擎系统](#回测引擎系统)
- [撮合精度约束](#撮合精度约束-backtestexecutionpy)
- [性能加速模块](#性能加速模块)
- [Rust 加速层](#rust-加速层)
- [创意工坊](#创意工坊workshop)
- [可观测性模块](#可观测性模块)
- [信号处理流水线](#信号处理流水线)
- [差异化策略框架](#差异化策略框架)
- [WebUI 管理界面](#webui-管理界面)
- [接口文档](#接口文档)
- [数据管道](#数据管道)
- [组合回测与风控](#组合回测与风控)
- [策略参数优化](#策略参数优化)
- [实盘交易集成](#实盘交易集成)
- [监控与告警](#监控与告警)
- [API文档自动化](#api文档自动化)
- [CI/CD流水线](#cicd流水线)
- [部署教程](#部署教程)
- [详细教程](#详细教程)
- [配置说明](#配置说明)
- [桌面版](#桌面版)
- [常见问题](#常见问题)
- [贡献指南](#贡献指南)

---

## 快速开始（推荐）

### 方式一：下载桌面版（零配置）

> 最简单的方式，无需安装任何开发环境。

1. 前往 [Releases](https://github.com/Docking666/finhack-pro/releases) 下载对应平台安装包
2. 安装并启动应用
3. 在"API配置"页面填入 OpenAI API Key
4. 开始体验回测和 Agent 分析

| 平台 | 文件 | 说明 |
|------|------|------|
| Windows | `FinHack-Pro-*-x64-setup.exe` | Windows 64位安装包 |
| macOS (Intel) | `FinHack-Pro-*-x64.dmg` | macOS Intel芯片 |
| macOS (Apple Silicon) | `FinHack-Pro-*-arm64.dmg` | macOS M1/M2/M3芯片 |

### 方式二：Python 纯模式（推荐开发者）

> 只需 Python 3.10+，无需编译 Rust，5分钟上手。

```bash
# 1. 克隆仓库
git clone https://github.com/Docking666/finhack-pro.git
cd finhack-pro/python

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置 API Key（至少配一个 LLM 和一个数据源）
cp ../.env.example ../.env
# 编辑 .env，填入你的 API Key：
#   OPENAI_API_KEY=sk-xxx          (必需，驱动智能体分析)
#   TUSHARE_TOKEN=xxx              (可选，A股数据源)
#   不配 TUSHARE 也能用，系统会自动使用 AKShare 免费数据源

# 4. 运行智能体分析（示例：分析贵州茅台）
# 通过 WebUI 运行（推荐）：启动后访问流水线页面，输入 600519.SH
# 或直接用 Python 调用：
python -c "import asyncio; from finhack_pro.agents.coordinator import AgentCoordinator; asyncio.run(AgentCoordinator({'llm': {'openai_api_key': 'sk-xxx'}}).run_analysis_pipeline('600519.SH'))"

# 5. 或启动 WebUI 可视化界面
pip install fastapi uvicorn[standard] python-multipart
python -m finhack_pro.webui.app
# 浏览器访问 http://localhost:8000
```

### 方式三：完整模式（Rust + Python）

> 需要编译 Rust 核心，适合需要极致性能的场景（指标计算/批量回测加速）。

```bash
# 1. 安装 Rust (https://rustup.rs)
# 2. 编译 Rust 核心 + PyO3 加速模块
cargo build --release

# 3. 编译 PyO3 绑定（指标/回测/回撤/夏普走 Rust，零拷贝共享内存）
pip install maturin
cd crates/finhack-pyo3
maturin develop --release   # 安装进当前 Python 环境

# 4. 其余步骤同方式二
# 5. 验证 Rust 加速生效
python -c "from finhack_pro.backtest import get_pyo3_isolated; print('Rust加速:', get_pyo3_isolated().is_available)"
```

**环境要求汇总：**

| 组件 | 桌面版 | Python模式 | 完整模式 |
|------|--------|-----------|---------|
| Python 3.10+ | 内置 | **必需** | **必需** |
| Rust 1.75+ | 内置 | 不需要 | **必需** |
| OpenAI API Key | **必需** | **必需** | **必需** |
| Tushare Token | 可选 | 可选 | 可选 |
| PostgreSQL | 不需要 | 不需要 | 可选 |
| Redis | 不需要 | 不需要 | 可选 |

---

## 系统概述

FinHack Pro 是一个面向A股市场的多智能体量化交易系统，采用 **Rust 核心引擎 + Python 策略层** 的混合架构设计：

- **Rust 核心层**：高性能数据处理、风控引擎、执行引擎、回测引擎
- **Python 策略层**：7个AI智能体协同工作，支持LLM驱动的多空辩论
- **信号处理层**：7种滤波器 + 信号聚合器 + 策略验证框架
- **差异化策略**：5种面向个人投资者的微观策略

### 七智能体协作架构

```
┌──────────────────────────────────────────────────────────────────┐
│                    七智能体分析流水线                               │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ╔══ Phase 1: 并行数据采集与分析（asyncio并发）════════════╗      │
│  ║                                                        ║      │
│  ║  市场数据 ──→ [市场分析Agent] ──→ 技术面分析报告        ║      │
│  ║  新闻数据 ──→ [新闻社媒Agent] ──→ 情感分析报告          ║      │
│  ║  财务数据 ──→ [基本面Agent]   ──→ 基本面分析报告        ║      │
│  ║  另类数据 ──→ [微观事件Agent] ──→ 微观事件报告          ║      │
│  ║                                                        ║      │
│  ╚════════════════════════════════════════════════════════╝      │
│                            ↓                                     │
│  ╔══ Phase 2: 串行决策与执行 ══════════════════════════════╗      │
│  ║                                                        ║      │
│  ║  四份报告 → [多空研究员] → 多空辩论 → 策略信号          ║      │
│  ║      ↓                                                 ║      │
│  ║  策略信号 → [信号聚合器] → 去重/加权/滤波 → 聚合信号    ║      │
│  ║      ↓                                                 ║      │
│  ║  聚合信号 → [风险管理Agent] → 风控决策                  ║      │
│  ║      ↓                                                 ║      │
│  ║  风控通过 → [交易执行Agent] → 执行报告                  ║      │
│  ║                                                        ║      │
│  ╚════════════════════════════════════════════════════════╝      │
│                                                                  │
│  ════════════════════════════════════════════════════════════    │
│  ↕ 共享记忆系统 (17种记忆类型，所有Agent读写)                     │
│  ↕ 共享工具集 (14个内置工具，所有Agent调用)                       │
└──────────────────────────────────────────────────────────────────┘
```

**关键设计：**
- **Phase 1 并行**：Step 1-4 使用 `asyncio.create_task` 并发执行，SharedMemory 内部有 `asyncio.Lock` 保护并发写入，单任务失败不阻塞其他任务
- **短路逻辑**：策略信号为 HOLD 时直接结束流水线
- **记忆衰减**：旧记忆自动降权，重要记忆持久化到 JSONL 文件
- **多空辩论（v2.3.3）**：策略生成 Agent 通过三轮 LLM 调用（多头研究员 → 空头研究员 → 裁判）综合技术面/新闻/基本面/微观事件四方报告，输出最终策略信号
- **思维链传递（v2.3.3）**：各分析 Agent 输出带 `thinking` 推理摘要，下游辩论 Agent 可见上游推理过程
- **断点恢复（v2.3.3）**：步骤级 checkpoint，崩溃后重跑跳过已完成步骤（详见[详细教程](#详细教程)）

---

## MCP 服务端（智能体操控入口）

FinHack Pro 内置 MCP 服务端（`finhack_pro.mcp.server`），让 AI 智能体通过 stdio
直接查询与操控：9 个工具覆盖因子/策略/行情/仓库查询、触发回测、生成因子（同步 IC/IR）、
沙箱执行代码、改配置。

- **stdio 传输**：无网络监听，零网络暴露面
- **工具分级**：读操作与回测/生成因子直接执行；**执行代码/改配置必须显式 `confirm=true`**
- **密钥不可改**：MCP 拒绝修改 api_key/token 等字段
- **操作审计**：所有调用写 `data/mcp_audit.jsonl`

```bash
pip install "mcp>=2.0"
python -m finhack_pro.mcp.server       # stdio 模式（由客户端拉起，非手动运行）
```

WorkBuddy `~/.workbuddy/mcp.json` 接入：

```json
{
  "mcpServers": {
    "finhack-pro": {
      "command": "C:/Python313/python.exe",
      "args": ["-m", "finhack_pro.mcp.server"],
      "env": {"PYTHONPATH": "C:/Users/Quark/WorkBuddy/finhack-src/python"}
    }
  }
}
```

配置后需在客户端连接器页点"信任"。完整工具清单、安全边界与故障排查见
`docs/MCP_SERVER.md`。

---

## 核心特性

### 智能体系统

| 智能体 | 角色 | 职责 | 核心能力 |
|--------|------|------|----------|
| **市场分析Agent** | MARKET_ANALYZER | 技术面分析 | RSI/MACD/布林带/均线系统、趋势判断 |
| **新闻社媒Agent** | NEWS_ANALYST | 舆情监控 | 新闻搜索、情感分析、事件识别 |
| **基本面Agent** | FUNDAMENTAL_ANALYST | 财务分析 | PE/PB/ROE/成长性、投资评级 |
| **微观事件Agent** | MICRO_EVENT_MONITOR | 微观事件监控 | 龙虎榜/大宗交易/北向资金/融资融券/交易所公告 |
| **多空研究员** | STRATEGY_GENERATOR | 策略生成 | **多空辩论机制**、对抗性思考 |
| **风险管理Agent** | RISK_MANAGER | 风控审核 | 仓位限制、VaR、回撤控制 |
| **交易执行Agent** | TRADE_EXECUTOR | 订单执行 | TWAP/VWAP、A股规则适配 |

### 共享基础设施

#### 共享记忆系统

- **17种记忆类型**：市场观察、分析报告、新闻事件、情感、策略决策、风控决策、执行记录、交易结果、Agent思考、系统事件、微观事件、另类数据、供应链、行业趋势、龙虎榜、交易所公告
- **4级重要性**：LOW / MEDIUM / HIGH / CRITICAL
- **多条件检索**：按类型、时间、关键词、标签、Agent筛选
- **记忆衰减**：旧记忆自动降权，重要记忆持久化到JSONL文件
- **三层上下文架构（v2.3.3）**：① 结构化对象参数直传（信号/评分，类型安全）② 完整报告落盘为 Markdown（`data/pipeline/{run_id}/step{n}_{name}.md`，跨模型可读全文）③ 报告路径引用写入 SharedMemory（检索/复盘）

#### 共享工具集

- **14个内置工具**（7个通用 + 7个另类数据）：

| 工具名称 | 分类 | 说明 |
|----------|------|------|
| `fetch_market_data` | 数据获取 | 获取A股日线/分钟线行情 |
| `calculate_indicator` | 技术分析 | 计算RSI/MACD/布林带等技术指标 |
| `search_news` | 舆情 | 搜索相关新闻 |
| `analyze_sentiment` | 舆情 | 新闻/社媒情感分析 |
| `fetch_fundamental` | 基本面 | 获取财务数据 |
| `get_portfolio_status` | 风控 | 获取组合状态 |
| `calculate_risk_metrics` | 风控 | 计算风险指标 |
| `fetch_dragon_tiger` | 另类数据 | 龙虎榜数据（游资/机构动向） |
| `fetch_exchange_notices` | 另类数据 | 交易所公告（停复牌/风险提示） |
| `fetch_sentiment_data` | 另类数据 | 股吧/雪球舆情数据 |
| `fetch_industry_hot` | 另类数据 | 行业板块热度排名 |
| `fetch_block_trade` | 另类数据 | 大宗交易数据 |
| `fetch_north_flow` | 另类数据 | 北向资金流入流出 |
| `fetch_margin_trading` | 另类数据 | 融资融券数据 |

- **LLM Function Calling**：自动生成 OpenAI/Anthropic 格式的工具描述
- **权限控制**：可按 Agent 角色限制工具访问

### 性能特性

- **Rust核心**：零成本抽象，Tokio异步运行时
- **内存安全**：所有权系统保证，无GC停顿
- **精确计算**：rust_decimal处理所有金融数值
- **A股规则**：涨跌停/T+1/手续费(万三+千一印花税)/滑点模拟
- **Phase 1 并行**：4个分析Agent并发执行，预计减少60%等待时间

---

## 系统架构

```
┌──────────────────────────────────────────────────────────────────┐
│                      FinHack Pro 系统架构                         │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  🐍 Python 策略层 (AI智能体 + 策略研究 + 信号处理)                 │
│                                                                  │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐             │
│  │ 市场分析Agent │ │新闻社媒Agent │ │ 基本面Agent  │  ← 并行     │
│  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘             │
│  ┌──────┴───────┐       │               │                      │
│  │微观事件Agent  │       │               │  ← 并行              │
│  └──────┬───────┘       │               │                      │
│         └───────────────┼───────────────┘                      │
│                         ↓                                       │
│  ┌──────────────────────────────────────────┐                   │
│  │ 信号聚合器 + 滤波管道 (7种滤波器)         │                   │
│  │ 去重 → 加权 → KAMA/FRAMA/卡尔曼 → 聚合   │                   │
│  └──────────────────┬───────────────────────┘                   │
│                     ↓                                           │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐             │
│  │ 多空研究员   │ │ 风险管理Agent │ │ 交易执行Agent │             │
│  │(策略生成)    │ │              │ │              │  ← 串行     │
│  └──────────────┘ └──────────────┘ └──────────────┘             │
│                                                                  │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐             │
│  │ 策略验证框架 │ │ 差异化策略   │ │ 策略工坊     │             │
│  │(Walk-Forward │ │(小市值/事件  │ │(AI辅助生成)  │             │
│  │ Monte Carlo) │ │ 驱动/情绪反转)│ │              │             │
│  └──────────────┘ └──────────────┘ └──────────────┘             │
│                                                                  │
│  ════════════════════════════════════════════════════════════    │
│  共享记忆(SharedMemory, 17种类型) + 工具集(ToolRegistry, 14个)   │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  🦀 Rust 核心层 (可选，PyO3 直连加速)                             │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐        │
│  │finhack-core│ │finhack-bus │ │finhack-risk│ │finhack-execution│
│  │ 核心类型  │ │ 消息总线  │ │ 风控引擎  │ │ 执行引擎      │       │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────┘        │
│  ┌──────────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐   │
│  │finhack-backtest│ │finhack-data│ │finhack-api │ │finhack-bridge│   │
│  │ 回测引擎     │ │ 数据引擎  │ │ REST API │ │ Python桥接  │   │
│  └──────────────┘ └──────────┘ └──────────┘ └──────────────┘   │
│  ┌──────────────────┐                                          │
│  │ finhack-pyo3     │  ← PyO3 零拷贝绑定（指标/批量回测/回撤/夏普）│
│  │ 子进程隔离+共享内存 │                                        │
│  └──────────────────┘                                          │
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│  🗄️ 基础设施（可选）                                             │
│  ├── PostgreSQL  (数据持久化)                                    │
│  ├── Redis      (缓存/消息队列)                                  │
│  ├── InfluxDB   (时序数据)                                       │
│  └── Grafana    (监控面板)                                       │
└──────────────────────────────────────────────────────────────────┘
```

---

## 本地量化数据与选股链路

近几轮新增的**全市场选股能力**，由四层可插拔组件组成，链路完整可复现：

```
本地量化仓库(MarketWarehouse) → 支撑阻力检测(S/R) → 数据源插件注册中心
  → 条件编译器+筛选引擎(LLM 仅编译期出场) → 选股漏斗 → [可选 LLM 终选]
```

### 本地量化仓库 (`data/warehouse.py`)

与 `DataCache`（TTL 24h / 500MB / 30 天清理的短期缓存）严格区分，仓库是
**永久事实库**：`data/warehouse/{freq}/{symbol}.parquet`（缺 pyarrow 时
显式降级 gzip CSV）。全市场扫描与回测可复现都依赖它。

- **PIT first-write-wins**：已存在的历史 bar 默认不被后续取数覆盖（重新拉取
  可能带不同复权因子，静默覆盖会篡改既有回测结论）。需覆盖必须显式
  `overwrite=True`。
- **只存不复权原始价 + `adj_factor` 列，复权在读取时折算**（2026-12 修订）。
  前复权价 = 原始价 × f_i / f_latest，而 f_latest 是"抓取当日"的最新因子，
  每次分红送股都会变。把它写进"只增不改"的永久库，就会在增量追加的接缝处
  留下一个人为跳空（幅度 = 期间累计除权幅度），回测会当成真实暴跌 bar。
  ```python
  wh.get("600519.SH", adjust="raw")   # 默认，原始价
  wh.get("600519.SH", adjust="qfq")   # 以**本次区间末日**因子为 1 折算
  ```
  用区间末日做基准（而非全序列末日）是为了可重复：追加新数据后重读同一区间，
  结果完全不变；读全量与读子区间也不会出现两套价格水平导致涨跌停判定失真。
  数据源侧：`FreeStockDBSource(adjust="")` 会自动附带 `adj_factor`；
  `put()` 检测到同一文件混用两种口径会告警（否则会二次复权）。
- 覆盖度索引 `_index.json` + `missing_range()`/`holes()`，支持增量补数与空洞检测。
- **历史股票池 `universe(as_of)`**（2026-12 修订）：不能用 `symbols()` 做历史回测的候选池
  —— 它回答的是"**今天**仓库里有哪些标的"。回测 2020 年时，2023 年上市的票会被塞进
  2020 年的池子（未来信息），而当年在市、后来退市的票则整个缺席（幸存者偏差）。
  现在按覆盖区间做 PIT 过滤：`coverage.start > as_of`（未上市）与
  `coverage.end` 早于 as_of 超过容忍窗口（已无行情）都剔除；
  被剔除的标的仍进 `stage.dropped`，`why_dropped()` 可归因。

  > **已知边界**：stockdb 只有 `日k / 复权 / 股票代码` 三张表，没有上市/退市日期。
  > 所以这条只能解决"未上市"和"当天无行情"两类偏差；**已经退市、且从未被采集过的
  > 标的**无法凭空恢复，`universe_stats()["delisted_never_ingested_risk"]` 恒为 `True`
  > 如实标注，不假装解决。
- 原子写入（临时文件 + replace）；入库前经 `DataValidator` 校验，拒收即不落盘。
- 全市场采集器 `data/collector.py`：**三态结果**（ingested / failed / rejected），
  取数失败与校验拒收分开暴露 —— 在线取数失败是**非随机**的（停牌/ST/次新更易
  失败），只进日志会让股票池系统性偏离。支持断点续传（按 missing_range 只取缺口）、
  限流抖动（并发 4 + 随机 sleep）、失败清单落盘 `_failures_{freq}.json`。

```bash
# 建库（断点续传，可中断重跑；失败清单在 data/warehouse/_failures_daily.json）
python scripts/fetch_data.py --symbols 600519.SH,000001.SZ --start 2020-01-01 \
  --warehouse --workers 4
```

### 支撑阻力区域检测 (`data/levels.py`)

**输出"区域"而非"线"**：对每簇极值做最小二乘拟合，给出 `center/lower/upper/slope`。
聚类判据是**拟合残差**而非价格距离 —— 价格距离识别不了倾斜通道（上行通道下轨
各触点价格相差很远但彼此共线），每点重 fit 整簇还能拦下链式误合并。
触碰次数 + 成交量双重确认后按强度评分。`detect_batch` 单标的失败不中断整批，
但调用方可从差集发现（静默丢弃会让机会池偏向数据干净的大盘股）。
**无未来函数**：`detect()` 只用传入的 bar，回测必须传截至决策时点的截断序列
（模块文档有明确用法）。

### 数据源插件注册中心 (`data/registry.py`)

原 `SOURCE_REGISTRY` 是静态字典，外部能力挂不进来。现为可插拔注册中心：

- **可逆副作用**：`register()` 返回 disposer，调用即完整还原注册前状态
  （含"原本不存在"与"原本是别的源"两种情形，保持注册顺序）。
- **配置即组装**：`build_source_chain` 不认识任何具体源，只按名字查注册中心；
  `required_config` 声明必需配置，缺失则跳过并告警（调用方可见的主动降级，
  区别于 factory 内部静默降级）。
- **entry_points 自动发现**（组名 `finhack_pro.data_sources`），默认不覆盖已注册源。
- 内置源：`akshare_tx / akshare_em / akshare_sina / baostock / tushare /
  warehouse / free_stockdb`。第三方插件声明 entry_points 组即可挂载。

```yaml
# 本地优先、在线补新（配置即组装）
data:
  sources: ["warehouse", "akshare_tx", "baostock"]
  warehouse_dir: "data/warehouse"
```

#### 数据源模式：`api`（默认）/ `local`

同一套代码要服务两种部署，用 `data.mode` 一个开关切换：

| 模式 | 默认源链 | 适用场景 |
|---|---|---|
| `api`（默认） | `akshare_sina → akshare_em → akshare_tx` | 轻量 Web 端 / 笔记本，不依赖本地引擎，开箱可用 |
| `local` | `free_stockdb → warehouse → akshare_sina` | 本地化部署：stockdb 全量本地数据，离线可用、全市场扫描快 |
| `online` | `stockdb_online → akshare_sina` | 可选：走 stockdb 在线 MCP，免本地引擎；需账号验证、有速率限制 |

```yaml
data:
  mode: "local"          # api（默认）/ local / online
  local_source: "free_stockdb"
  # stockdb_online_url: "http://106.75.217.246:7898/mcp"
```

- **`api` 模式不碰本地引擎**：轻量场景不该因为 `stockdb.exe` 没启动而变慢或报错
- **`local` 模式仍保留 API 兜底**：引擎没起或某只票缺数据时不至于整链断掉
- 显式配置 `data.sources` 时以 `sources` 为准（专家配置不再猜测）
- `mode` 拼错会直接 `ValidationError`，不会静默退回 `api` —— 否则用户以为在用
  本地全量数据，实际在打在线 API
- API 首选新浪而非东财：东财端点在国内网络常被反爬直接断开（`RemoteDisconnected`），
  腾讯端点在新版 akshare 上解析不稳

### 选股筛选层 (`screening/`)

**LLM 只在编译期出场一次**，不参与任何单只股票的评价 —— 5400 只 × 1 次 LLM
编译可行，5400 只 × 1 次 LLM 评价在成本、延迟、可复现性上全不过关。

| 模块 | 职责 |
|---|---|
| `factors.py` | 因子注册表（13 内置因子 + 结构类因子按需挂载），注册可逆 |
| `spec.py` | `FilterSpec` 契约（LLM 的产出止步于此），字段白名单校验 |
| `compiler.py` | 自然语言 → `FilterSpec`（LLM 唯一出场处，`chat_fn` 注入式） |
| `engine.py` | 确定性执行，无 LLM，同输入必同输出 |

四条硬约束：字段白名单（LLM 编造的字段名进 `unresolved`，绝不静默忽略）；
`unresolved` 显式化（"用户提三个条件只执行两个"是最危险的失效模式）；
时间锚定 `as_of`（"最近5天"相对决策日而非今天）；编译器不得输出股票代码
（LLM 顺带推荐标的一律视为编译失败）。

执行引擎：**NaN ≠ 不满足**（算不出是 unavailable 进 skipped，混同会让股票池
系统性剔除新上市/停牌标的）；空条件必须报错（等价于没筛选）。

```python
from finhack_pro.screening import ConditionCompiler, ScreenEngine, build_default_factor_registry
reg = build_default_factor_registry()
spec = ConditionCompiler(chat_fn, reg).compile("放量突破20日线的强势股", as_of="2024-06-30")
if not spec.ok: print("未能解析:", spec.unresolved)
spec.validate(reg)
result = ScreenEngine(reg).screen(market_data, spec)
```

### stockdb 在线 MCP 数据源 (`data/stockdb_online.py`)

`data.mode = "online"` 或把 `stockdb_online` 写进 `data.sources` 即可启用。
免本地引擎，走 `http://106.75.217.246:7898/mcp`（41 个工具：行情/板块/财务/期货/指数/因子/数据库）。

三个必须先知道的约束：

1. **地址是整数形式 IPv4**。上游给的 `http://1783355894:7898/mcp` 里
   `1783355894 == 106.75.217.246`，curl 能解析、Python 的 `getaddrinfo` 不能
   → 默认值写点分地址。
2. **必须先账号验证**，否则 `tools/call` 一律返回
   `{'error': '请打开主程序stockdb 完成验证并继续使用'}`。
   代码里抛 `StockDBNotVerified`（继承 `StockDBOnlineError`），让上层给准确指引而不是重试到超时。
   验证入口 `https://a.123128.xyz/verify`：机器ID + 微信昵称首字。
3. **不要走本机代理**。代理转这个 http 端点会 502（上游公告："开代理无法下载数据"），
   故 `httpx.Client(trust_env=False)` 直连。

边界（来自上游文档）：在线 API 用于 tick / 财务 / 成分股 / 交易日等**参考数据**，
**不承担批量历史 K 线** —— 全量行情仍应走 `数据更新.exe` 本地同步。
本模块默认 `fq=None` 返回不复权价，与仓库"原始价 + adj_factor"的口径一致。

### 因子有效性检验 (`screening/factor_eval.py`)

因子在进入综合打分之前，必须先回答「它到底有没有区分度」。这里提供量化研究里
最低标准的检验（完整的四关设计与阈值说明见 `docs/FACTOR_EVAL.md`）：

| 指标 | 含义 | 门槛（默认） |
|---|---|---|
| Rank IC | 每个调仓日横截面 Spearman（因子值 vs 未来 h 日收益） | \|IC\| ≥ 0.02 |
| ICIR | `mean(IC)/std(IC)`，衡量预测能力的**稳定性** | \|ICIR\| ≥ 0.3 |
| t 值 | IC 序列的显著性（关卡层启用） | \|t\| ≥ 2 |
| 分层单调性 | 按因子值分 5 组，组均收益的秩相关 | ≥ 0.6（方向须与 IC 一致） |
| 换手代理 | 相邻调仓日因子秩的自相关 | ≥ 0.1（越低换手越高） |
| 自洽性 | 确定性（两次同值）+ 隔离性（不被别处调用污染） | 必须通过 |

```bash
python scripts/eval_factors.py --limit 300 --horizon 5 --step 5
# 四关报告（G0 自洽 / G1 统计 / G2 结构 / G3 归因），可选 --benchmark hs300.csv
python scripts/research_factors.py --gates --out gates.json
```

判定规则（任何一条不满足即"未通过"，未通过的因子不应进入权重）：

- 有效期数 < `min_periods`（默认 20）→ 样本不足，不下结论
- `IC < 0` → 标 `direction=-1`，**不自动取反**：样本内翻符号等于偷看答案，
  必须样本外复核后才可反向使用
- 分层单调性方向与 IC 相反 → 关系非单调（或有异常值主导）
- 因子秩自相关过低 → 换手太高，扣完成本后大概率归零
- 同一输入两次结果不同 → 不可复现（随机数 / 时间戳 / 全局可变状态）

三道前视防线：因子只用 `df[date ≤ t]`（`compute` 取最后一根 bar 的约定天然满足）；
未来收益 `close[t+h]/close[t]` **不含 t 当日**；按 `step` 抽样避免重叠窗口导致
IC 序列自相关、t 值虚高。

### 因子层归因 (`screening/factor_attribution.py`)

IC 只回答"排序有没有用"，不回答"这钱是不是市场白送的"。归因把两者拆开：
`r − r_f = α + β·(r_m − r_f) + ε`，Newey-West 修正标准误（因子收益序列有自相关，
普通 OLS 会把 t 吹高）。**多头腿**看 `β≈1 且 α 不显著`＝纯 β 包装；
**多空腿**的 α 才是纯横截面选股能力。缺基准时返回 `available=False` 并写明原因，
不回退到"标的自身"——那会让 β≡1、α≡0，比不报更糟。

### 关卡报告 (`screening/gates.py`)

`run_gates` 把四关串起来，输出带 `schema_version` 的 `GateReport`：
第几关淘汰、关键数字、方向告警都可直接落盘。研究脚本、Web、MCP 三处共用同一口径，
避免"报告里通过、页面上不通过"。注意 `GateReport.verdict` 与
`FactorEvaluator.passed` 口径**故意不同**：前者判"是否值得进下一关"（负 IC 给
pass + 方向告警），后者判"能否直接正向打分"（负 IC 一律不过）。


> 现状提示：`screening/` 的综合打分权重（0.4/0.3/0.2/0.1）仍是经验值。
> 跑 `eval_factors.py` 之后，应当只把通过检验的因子纳入权重，并按其 IC 大小分配。
>
> **实证结论（2026-12，见 `docs/FACTOR_RESEARCH.md`）**：用在线 MCP 面板
> （48 只蓝筹 × 2 年 / 5 年）检验了 12 个候选因子 + 13 个内置因子，
> **无一通过 ICIR≥0.3 门槛**。2 年样本上看似有信号的 `ret_accel` 在 5 年样本消失；
> 内置 `ma20`/`close` 等甚至呈负 IC（高价蓝筹跑输）。因此未向注册表添加任何新因子，
> 现有经验权重视为**启发式规则**而非经检验的 alpha 模型。可用
> `python scripts/research_factors.py` 复现（含速率限制处理，不绕过访问控制）。

### 全市场选股漏斗 (`screening/funnel.py`)

**便宜且区分度高的过滤放前面**，让昂贵的结构检测只作用于小候选集：

```
5000+ → ①数据可用性 → ②流动性 → ③条件筛选 → ④结构检测 → ⑤终选(20只)
```

每条纪律：每层丢弃可归因（`FunnelReport.why_dropped()` 一步定位"为什么没进池"）；
截断到 `as_of` 在第①层完成（PIT）；LLM 是可选第⑤层不是过滤器（默认确定性
综合打分，注入 `final_select` 后 LLM 只在 60→20 出场）；启用 LLM 即如实标记
`deterministic=False`。实测 500 只合成数据 3.2s 完成全链路。

**2026-12 修订（三处会直接造假的前视/幸存者问题）**：

1. `as_of` 改为**必填**，传空直接 `ValueError`。留空等于"用最新数据算历史池"，
   而报告里 `as_of=""` 看不出来，是最隐蔽的一类前视。
2. 第①层除 bar 条数外，校验**末根 bar 距决策日的交易日数**（`max_stale_days`，默认 5）。
   只查条数时，一只半年前停牌的票仍有 120 根老 bar，能用陈年价格参与"今天"的选股。
3. 综合打分不再把缺失分项填 0.5 中性值。缺失即 `incomplete=True` 并**排除出终选**——
   原先 strength+proximity 占 0.7 权重，"算不出来"稳定优于"算出来很差"，
   等于系统性把脏数据标的抬进前 20。

流动性门槛默认开启：`min_avg_amount=1e7`（日均成交额 1000 万）、
`max_zero_volume_ratio=0.05`（近 20 日零成交占比 5%）。

### free-stockdb 本地数据引擎接入 (`data/free_stockdb.py`)

上游 [free-stockdb](https://github.com/hello245m/free-stockdb)（代码 MIT）：
本地 C++ 时序引擎，A 股 2000 年至今日/周/月/1/5/15/30 分钟 K 线 + tick（按需），
含复权因子、市值估值、ST 标记。上游「数据更新.exe」增量同步到本地磁盘
（断点续传），`stockdb.exe` 起本地 HTTP 服务（默认 `127.0.0.1:7899`）。

```bash
# 使用顺序（勿跳步）：
# 1. 上游「数据更新.exe」把历史数据同步到本地磁盘
# 2. 启动 stockdb.exe
# 3. 验证引擎与响应形态（本机）
python scripts/import_free_stockdb.py probe
# 4. 列出标的
python scripts/import_free_stockdb.py list
# 5. 全量导入本地仓库（复用采集器：断点续传 + 失败清单 + 诱饵拒收）
python scripts/import_free_stockdb.py import --start 2000-01-01 --workers 4
```

三个关键约束（违反任何一个都会污染数据）：

1. **复权口径对齐**：上游 `日k` 表存不复权原始价，前复权按上游同一公式
   （qfq = 原价 × f_current / f_latest，含 ETF 三位小数差异）默认折算，
   与项目内其他源（默认 qfq）一致 —— 否则仓库混入两套价格口径，回测作废。
   需要原始价须显式 `adjust=""`。
2. **只连本机**：公共无鉴权服务器仅供测试，连续批量拉取触发风控后会返回
   **随机 mock 数据**（cache_decoy）。客户端默认 `127.0.0.1`；内置两道诱饵
   检测（pct_chg 与 close/pre_close 交叉校验、整段重复），命中即拒收不入库。
   连公共服务器须显式改 host 并自担风险。
3. **数据许可**：代码 MIT 可放心用；数据本身的上游许可未在仓库声明，
   再分发需自行确认。

### 数据落盘根目录（勿写系统盘）

行情仓库、缓存、DuckDB 全部由**单一配置**派生，不使用 cwd 相对路径
（相对路径会随脚本启动目录漂移，且默认写进系统盘）：

```dotenv
# 仓库根 .env（已被 .gitignore 忽略，不入库）
# 选剩余空间最大的非系统盘；全量 A 股行情入库约需 30G
FINHACK_DATA__DATA_ROOT=D:/finhack/finhack-data
```

> 上游 `free-stockdb` 的 26G 数据目录**不要跟着搬** —— stockdb 程序自身记着
> 原路径，搬动会导致它找不到库。只迁「写入侧」（warehouse / cache / duckdb）。

| 派生路径 | 用途 |
|---|---|
| `<root>/warehouse/` | `MarketWarehouse` 事实库（parquet / gzip CSV） |
| `<root>/cache/` | `DataCache` 短期缓存 |
| `<root>/market.duckdb` | DuckDB 查询层 |

`config.py::_apply_data_root` 是**唯一**路径解析点；`require_data_root()`
在未配置时直接报错，不静默回退。WebUI、采集脚本、同步脚本读同一份配置。
本机 free-stockdb 上游数据目录 `E:/finhack/free-stockdb/stockdb/` 与上述
派生目录分开存放，互不覆盖（上游只读，仓库可写）。

### DuckDB 查询层 (`data/duckdb_store.py`)

事实源仍是 `MarketWarehouse`（PIT / 原子写 / 校验拒收只实现一次），
DuckDB 是**只读查询加速层**，可随时 `sync(force=True)` 从仓库重建：

```
free-stockdb 引擎 → import_free_stockdb.py → MarketWarehouse
                  → sync_duckdb.py → DuckDB → 选股 / 回测按 SQL 取数
```

```bash
cd python
python scripts/sync_duckdb.py --stats       # 库状态
python scripts/sync_duckdb.py --freq daily # 增量同步（rows/end 未变则跳过）
python scripts/sync_duckdb.py --force      # 从仓库全量重建
```

- `bars` 表固定 schema + `PRIMARY KEY (symbol, freq, date)`；缺失的可选列填
  **NULL 而非 0**（0 会把「无成交额」画成「零成交」）。
- `sync()` 是唯一写入口，`query()` 拒绝写 SQL —— 防止绕过仓库校验纪律。
- 单标的原子替换（DELETE + INSERT + 状态更新同一事务），失败逐项留痕。
- `load()` 返回与 `warehouse.get()` 同口径的 `{symbol: DataFrame}`，
  `date` 统一为 pandas datetime，可直接喂给 screening / backtest。
- 依赖：`pip install finhack-pro[data]`（pyarrow + duckdb）。

### 既有工程约定（持续生效）

- 提交前必跑 `cd python && python -m ruff check finhack_pro/ tests/`（CI Lint 会拦）。
- 日志风格按模块分清：`utils/logger.get_logger` 是 loguru（`{}` 占位符）；
  `data/sources.py` 用 std logging（`%s` 占位符）。不可混用。
- 测试执行：`tests/` 全量约 95s，`test_pipeline_resume.py` /
  `test_evidence_binding.py` 另需 ~115s，需单独跑避免前台超时。

---

## 安全与可靠性

### 密钥安全管理 (`utils/security.py`)

| 组件 | 说明 |
|------|------|
| `SecretManager` | XOR+Base64 混淆存储密钥，支持环境变量加载，自动识别敏感字段（api_key/secret/token/password） |
| `mask_secrets(text)` | 正则脱敏文本中的密钥（OpenAI `sk-xxx`、Anthropic `sk-ant-xxx`、Tushare hex32、Bearer JWT） |
| `LogSanitizer` | 日志脱敏过滤器，集成 loguru，防止密钥泄露到日志 |

```python
from finhack_pro.utils import SecretManager, mask_secrets, LogSanitizer

# 密钥管理
sm = SecretManager()
sm.set("openai_key", "sk-abc123secret")
key = sm.get("openai_key")  # 自动解密

# 文本脱敏
safe = mask_secrets("API key is sk-abc123secret")
# 输出: "API key is sk-***3secret"

# 日志脱敏
sanitizer = LogSanitizer()
clean = sanitizer.sanitize("password=12345 and sk-ant-key789")
```

### LLM 调用保护 (`utils/circuit_breaker.py`)

三重防护机制，防止 LLM API 异常导致系统不可控：

| 组件 | 功能 | 关键参数 |
|------|------|----------|
| `CircuitBreaker` | 熔断器：连续失败达阈值自动熔断，超时后半开探测 | `fail_max=5`, `reset_timeout=60s` |
| `TokenBucket` | 令牌桶限流：平滑控制请求速率 | `rate=10/s`, `capacity=20` |
| `CostController` | 成本控制：追踪每日/每月 LLM 调用成本，超预算自动拒绝 | `daily_budget`, `monthly_budget` |

```python
from finhack_pro.utils import LLMProtection, get_llm_protection

# 使用统一保护器
protection = LLMProtection(
    circuit_fail_max=5,       # 连续失败5次熔断
    rate_limit=10,            # 每秒10个请求
    daily_budget=10.0,        # 每日预算$10
    monthly_budget=200.0,     # 每月预算$200
)

# 调用前检查
if protection.check_before_call():
    try:
        result = await llm.chat(...)
        protection.on_success(cost=0.05)
    except Exception:
        protection.on_failure()

# 或使用装饰器
breaker = CircuitBreaker(fail_max=3, reset_timeout=30)

@breaker.protect
async def call_llm(prompt):
    return await client.chat(prompt)
```

### 优雅降级 (`agents/coordinator.py`)

非关键 Agent 失败不会导致系统崩溃：

| 级别 | Agent | 失败处理 |
|------|-------|----------|
| **CRITICAL** | strategy_generator, risk_manager, trade_executor | 启动失败 → 系统报错退出 |
| NON_CRITICAL | market_analyzer, news_analyst, fundamental_analyst, micro_event_monitor | 启动失败 → 记录警告，系统继续运行 |

### 并发安全 (`agents/shared_memory.py`)

| 优化 | 说明 |
|------|------|
| `ShardedLock` | 分片锁（16片），按 `hash(key) % 16` 分配，减少并发竞争 |
| 原子写入 | `tempfile + os.replace` 实现崩溃安全的文件持久化 |

### 信号过滤器状态隔离 (`strategies/signal_filters.py`)

所有 7 种滤波器（异常检测、卡尔曼、自适应加权、KAMA、FRAMA、粒子滤波、Transformer）均实现**按标的独立状态**，通过 `BaseFilter._states[symbol]` 隔离，防止多标的回测时状态交叉污染。

---

## 回测引擎系统

### 设计目标

从物理层面消除**未来函数 (Look-ahead Bias)**，提供两种回测模式冷启动切换。

### 时间切片层 (`backtest/time_slice.py`)

| 组件 | 说明 |
|------|------|
| `DataBarrier` | 数据屏障：按截止时间隔离数据访问，拦截非法未来访问，抛出 `LookAheadError` |
| `PortfolioSnapshot` | 不可变组合快照：深拷贝 + SHA256 哈希校验，确保状态传递不可篡改 |
| `EngineSnapshot` | 不可变引擎完整状态快照（portfolio, bar, signals, orders, fills, data_barrier） |
| `LatencyConfig` | 延迟配置：data/compute/order/fill 四阶段延迟，自动计算总延迟 |
| `LatencySimulator` | 延迟模拟器：`get_fill_time()` 计算成交时间，`get_fill_price()` 使用成交时刻行情+滑点 |
| `TimeSliceContext` | 安全数据访问上下文：替代 `Context.data_feed`，提供 `get_history()` / `get_latest_bar()` |
| `LookAheadError` | 未来函数访问异常（含 access_time / current_time 用于调试） |

**隔离模式说明**：`DataBarrier` 支持两种隔离模式——

- **逻辑隔离（lazy，默认）**：构造 O(1)，访问时通过二分定位（`np.searchsorted`）按截止时间截取，
  单标的回测总复杂度 O(N log N)。时间序列未排序时自动降级为物理隔离。
- **物理隔离（lazy=False）**：构造时立即切片并复制，返回的数据在物理上不包含未来行，内存开销 O(N²)。

> ⚠️ 无论哪种模式，策略只能通过 `TimeSliceContext` 访问历史数据，时间上不可能拿到未来 bar。
> 注意：Python 无法阻止策略在 `on_bar` 之外自行持有完整数据引用（语言限制），
> 请勿在策略中缓存外部 DataFrame 后再用 `iloc`/`loc` 索引未来行。

### 双模式引擎

| 模式 | 引擎 | 特点 | 适用场景 |
|------|------|------|----------|
| `VECTORIZED` | `VectorizedEngine` | 逻辑隔离时间切片（O(N log N)），性能开销低 | 快速参数扫描、大规模回测 |
| `ASYNC_EVENT` | `AsyncEventEngine` | 完整延迟模拟 + 不可变快照 + 事件溯源 | 策略验证、合规审计 |

**关键设计差异**：异步引擎中 `signal_time ≠ fill_time`，信号产生后经过延迟模拟才成交，使用成交时刻的价格执行。

**性能实测**（DualThrust 策略，5 分钟线，本机基准）：
时间切片保护开启相比关闭的额外开销约 40%~70%（3,000 bars 耗时 0.35s），
相比旧的逐 bar 物理切片实现（O(N²)，3,000 bars 耗时 6.2s）加速约 18 倍。
保护成本换来的是物理上不可能产生未来函数的结果可信度。

### 撮合精度约束 (`backtest/execution.py`)

> **回测保真度**：防未来函数解决"数据污染"，撮合约束解决"成交失真"。
> 两者互补，共同决定回测结果是否可信。

`ExecutionGate` 提供 A 股真实交易规则约束。**2026-12 起默认全部开启**——这些不是
"可选精度"，而是交易制度；关掉任何一条都会得到一条不可实盘的漂亮曲线。

| 约束 | 开关 | 说明 |
|------|------|------|
| 涨跌停 | `enable_limit_up_down` | 涨停拒买 / 跌停拒卖。幅度按「板块 × ST」查表：主板 10%、主板 ST 5%、创业板科创板 20%（含其 ST）、北交所 30% |
| T+1 | `enable_t1` | 当日买入次日才可卖出（持仓记录 `available_date`） |
| 停牌 | `enable_suspension` | 停牌 bar（`trading_status=suspended` 或零成交）跳过全部成交 |
| 最小变动价位 | `enable_price_tick` | 成交价对齐 0.01 元 |
| 流动性上限 | `max_participation` | 单笔成交 ≤ 该 bar 成交量的 10%（不足则部分成交）。市价单不能假设无限流动性：1000 万买日成交 3000 万的小盘股 = 吃掉 30%，现实中会推动价格 |
| 滑点模型 | `slippage_model` | `fixed`（固定比例）/ `volume_proportional`（成交量比例）/ `impact_cost`（平方根冲击） |

### 回测成交时序（2026-12 修订，最重要的一条）

`BacktestRunner` 旧实现是「`on_bar` 里看到 `bar.close` → 用同一根 `bar.close` 成交」，
等于白送 T→T+1 的全部收益：日线突破/动量策略年化虚高 10~30 个百分点。

现在的时序是硬约束：

```
第 T 根 bar 收盘 → strategy.on_bar() 出信号 → 只入队
第 T+1 根 bar 开盘 → 用 open 撮合（过 ExecutionGate）
```

配套改动：

- `_EXTRA_COLUMNS` 增加 `pre_close / is_st / limit_pct / trading_status`，
  否则闸门拿不到昨收会**静默跳过**涨跌停约束
- `signal.stop_loss / take_profit` 由**引擎**逐 bar 用 `low`/`high` 判定执行，
  跳空时按更差的 `open` 成交（旧实现只有一句注释"由策略自身管理"→ 止损永不触发）
- 每股持仓成本含买入佣金，平仓 `pnl` 才算得准
- `strict_mode` 下策略抛异常直接 `raise`，不再吞掉变成"零成交但测试通过"

**开启后收益会明显下降、回撤会明显上升——那是修复成功，不是回归。**

### 成本模型 (`backtest/costs.py`)

**单一实现，五个引擎共用**（`runner` / `vectorized` / `async` / `accelerated` / `portfolio`）。
此前五份内联实现互不一致：只有 `runner` 算了「佣金最低 5 元」，全部都没有过户费，
印花税一律按 0.1%（2023-08-28 起已减半为 0.05%）。成本算错的方向不一定虚高，
但一定**不可比**——同一策略换引擎跑能差几个点，而这几个点会被误读成策略差异。

| 项目 | 默认 | 说明 |
|---|---|---|
| 佣金 | 万三，**单笔最低 5 元** | 小资金高频时最低佣金是主要成本 |
| 印花税 | **卖出单边 0.05%**，按成交日查表 | 2023-08-28 前为 0.1%，跨该日的回测自动分段 |
| 过户费 | 双向 0.001% | |
| 整手 | 买入必须 100 股整数倍 | 不取整会让资金利用率虚高到 100.0% |

### 绩效口径

- 年化按 **252 个交易日**（不再用自然日 365.25，长假/停牌区间会被稀释）
- 夏普**扣无风险利率**（默认 2%），`std` 用 `ddof=1` 与组合引擎对齐
- 样本 < 半年时 `annual_return_reliable=False` 并告警——旧实现 `max(years, 0.01)`
  会让 3 天赚 1% 算出年化 237% 且毫无提示
- 基准改**真指数**（默认沪深300）：此前把「标的自身买入持有」当基准，
  等于只衡量择时、完全测不出选股能力；`_fetch_index_daily()` 走
  `ak.stock_zh_index_daily`（`000300.SH → sh000300`）；取不到时退化并标记
  `benchmark_is_fallback=True`，`excess_return`/`alpha`/`beta` 置 `None`，
  前端不展示这些相对指标
- 新增 `alpha` / `beta` / `excess_return` / `benchmark_return` / `benchmark_name`

**小样本诚实护栏（避免"假漂亮数字"）**——回测结果 `BacktestResult` 新增以下字段，
Web 端回测页据此给出醒目告警：

| 字段 | 含义 | 前端行为 |
|---|---|---|
| `sample_days` | 有效交易日数 | < 半年时告警"年化/夏普不可靠" |
| `annual_return_reliable` | 年化是否可信 | `False` 时告警样本不足 |
| `signal_count` | 策略产生的信号总数（含未成交） | < 10 时红色告警"信号过少，建议调低 k1/k2 或缩短 lookback" |
| `profit_loss_ratio` / `profit_loss_reliable` | 盈亏比及其可信度 | 无亏损样本时盈亏比置 0、标记不可信，前端显示"—"（旧实现 `avg_loss=1` 占位会算出 48335.7 的假盈亏比） |
| `run_config` / `data_fingerprint` / `risk_free_rate` | 回测配置 / 数据指纹 / 无风险利率 | 随结果返回，用于复现与对比 |

> 提示：DualThrust 默认 `k1=k2=0.5` 对茅台等低波动大盘股全年可能只触发 1~2 次信号，
> 这是策略参数特性而非 bug（k=0.2 时约 37 次）。Web 端回测页「策略参数（临时调整）」
> 每个参数下方有小字指引（含义 + 调整方向 + 建议区间），可直接行内改值重跑对比。

```python
from finhack_pro.backtest.vectorized_engine import VectorizedEngine, VectorizedEngineConfig

cfg = VectorizedEngineConfig(
    enable_limit_up_down=True,   # 涨停拒买、跌停拒卖
    enable_t1=True,              # 当日买次日卖
    enable_suspension=True,      # 停牌不成交
    slippage_model="volume_proportional",  # 大单滑点更大
)
result = VectorizedEngine(cfg).run(strategy, "600519.SH", data)
```

- 涨跌停幅度按标的自动识别：`bar.extra['limit_pct']` / `bar.extra['is_st']` /
  代码前缀（300/301/688/689 → 20%），默认主板 10%
- 昨收通过 `bar.extra['pre_close']` 传入（数据层可预先填充 `pre_close` 列）
- 拒绝原因通过 `reject_reason` 记录（`limit_up` / `limit_down` / `suspended` / `t1_frozen`），
  便于审计"哪些信号为什么没成交"

Rust 加速层同样支持涨跌停约束：`finhack_pyo3.backtest_ma_constrained()`
（详见「Rust 加速层」章节），保证 Python/Rust 两条路径撮合规则一致。

### 引擎工厂 (`backtest/engine_factory.py`)

```python
from finhack_pro.backtest import create_engine, run_backtest, compare_modes, BacktestMode

# 方式一：创建引擎
engine = create_engine(BacktestMode.VECTORIZED, config={"strict_mode": True})
result = engine.run(strategy, "600519.SH", data, params)

# 方式二：一键回测（自动处理同步/异步差异）
result = run_backtest(strategy, "600519.SH", data, mode="async_event")

# 方式三：双模式对比（自动诊断未来函数）
comparison = compare_modes(strategy, "600519.SH", data)
# 如果 vectorized_return > async_return * 1.05，输出未来函数警告
```

### 策略验证配置 (`strategies/strategy_validator.py`)

预定义 5 种验证配置，覆盖不同交易风格：

| 配置 | 最低交易次数 | 夏普比率 | 最大回撤 | Calmar | 适用场景 |
|------|-------------|----------|----------|--------|----------|
| `default` | 100 | ≥ 0.5 | ≤ 20% | ≥ 0.3 | 通用 |
| `conservative` | 200 | ≥ 1.0 | ≤ 10% | ≥ 0.5 | 稳健型 |
| `aggressive` | 50 | ≥ 0.3 | ≤ 30% | ≥ 0.2 | 激进型 |
| `high_frequency` | 500 | ≥ 0.8 | ≤ 15% | ≥ 0.4 | 高频 |
| `low_frequency` | 30 | ≥ 0.4 | ≤ 25% | ≥ 0.2 | 低频 |

```python
from finhack_pro.strategies import StrategyValidator

# 使用预定义配置
validator = StrategyValidator.from_profile("conservative")
result = validator.validate(performance_data)

# 或自定义配置
validator = StrategyValidator.from_config({
    "min_trades": 150,
    "min_sharpe": 0.8,
    "max_drawdown": 0.15,
})
```

---

## 性能加速模块

### NumPy 向量化引擎 (`backtest/accelerated.py`)

预提取 DataFrame 列为 NumPy 数组，预计算 BarData 对象，避免逐行 iterrows 开销：

```python
from finhack_pro.backtest import NumPyVectorizedEngine, NumPyEngineConfig

config = NumPyEngineConfig(
    initial_capital=1_000_000,
    enable_time_slice=True,
    strict_mode=True,
)
engine = NumPyVectorizedEngine(config)
result = engine.run(strategy, "600519.SH", data, {"fast": 5, "slow": 20})
```

### 多标的并行回测

使用 `asyncio.gather` + `Semaphore` 控制并发，支持同步和异步两种调用方式：

```python
from finhack_pro.backtest import run_multi_symbol_backtest, run_multi_symbol_async

# 同步调用
results = run_multi_symbol_backtest(
    strategy_factory=lambda: MyStrategy(),
    data_dict={"600519.SH": df1, "000858.SZ": df2, "601318.SH": df3},
    max_concurrent=3,
)

# 异步调用
results = await run_multi_symbol_async(
    strategy_factory=lambda: MyStrategy(),
    data_dict=data_dict,
    max_concurrent=5,
)
```

### Numba JIT 加速（可选）

热路径函数可选编译加速，无 Numba 时自动回退纯 NumPy：

```python
from finhack_pro.backtest import numba_jit_available, _calculate_drawdown_numpy

print(f"Numba可用: {numba_jit_available()}")

# 无论Numba是否安装，接口一致
max_dd, dd_curve = _calculate_drawdown_numpy(equity_array)
```

> **安装 Numba**：`pip install numba`，安装后自动启用 JIT 编译，无需修改代码。

---

## Rust 加速层

Rust 加速有两条路径，按性能优先顺序自动选择：

### 路径一：PyO3 零拷贝绑定（`finhack-pyo3`，推荐）

```
Python (finhack_pro)                 Rust (finhack-pyo3)
┌──────────────────────┐            ┌──────────────────────────┐
│ PyO3Isolated (子进程) │──共享内存──→│ RSI/MACD/BB/ATR 指标计算   │
│ 自动检测/自动降级     │←──结果──────│ 批量回测 (rayon 并行策略)   │
│                      │            │ 并行信号 (rayon 并行标的)   │
└──────────────────────┘            │ 最大回撤 / 夏普比率        │
                                    └──────────────────────────┘
```

- 通过 `maturin` 编译为原生扩展模块（`pip install maturin && maturin develop --release`）
- `PyO3Isolated` 将模块加载到**独立子进程**，Rust panic 只杀子进程不崩主进程，
  数据经共享内存传输，避免 Python↔Rust 序列化开销
- 子进程崩溃自动重启，最多 3 次
- 模块不可用时自动降级（见下方三级降级）

### 路径二：HTTP 桥接服务（`finhack-bridge`）

```
Python (finhack_pro)                    Rust (finhack-bridge)
┌─────────────────┐                    ┌──────────────────┐
│ RustCoreBridge  │ ─── HTTP/JSON ──→ │ /health          │
│                 │                    │ /bridge/indicators│
│ 自动检测Rust    │ ←── 响应 ──────── │ /bridge/backtest  │
│ 不可用时回退    │                    │ /bridge/signals   │
└─────────────────┘                    └──────────────────┘
                                              ↑
                                        rayon 数据并行
```

HTTP 路径端到端包含 Python→JSON→HTTP 序列化开销，适合 bridge 独立部署（如桌面端打包场景）；
Python 进程内计算优先走 PyO3。

### 三级降级策略

```
Rust 加速
  ├── finhack_pyo3 可用？ → 共享内存直连（零拷贝，最快）
  ├── finhack-bridge 可用？ → HTTP 调用（毫秒级计算）
  └── 都不可用？       → Python 回退（ta 库 → 纯 NumPy）
```

### 桥接接口

| 接口 | 方法 | 说明 | Rust 内部实现 |
|------|------|------|---------------|
| `calculate_indicators()` | 共享内存 | 批量技术指标（RSI/MACD/BB/ATR） | rayon 并行计算多指标 |
| `batch_backtest()` | 共享内存 | 批量回测（多策略并行） | rayon par_iter 并行策略 |
| `backtest_ma_constrained()` | 共享内存 | 带涨跌停约束的双均线回测 | 撮合时检查涨跌停，记录拒绝数 |
| `parallel_signal_compute()` | 共享内存 | 并行信号计算（分治-聚合） | rayon par_iter 并行标的 |
| `calculate_max_drawdown()` | 共享内存 | 最大回撤 | 单遍扫描 O(N) |
| `calculate_sharpe_ratio()` | 共享内存 | 夏普比率 | 单遍统计 O(N) |

### 指标缓存（`backtest/rust_accelerator.py`）

参数扫描 / 多策略复用同一份行情数据时，指标计算是重复劳动。
`calculate_indicators_cached()` 内置 **LRU 缓存**（数据指纹 + 指标名 → 结果），
同一数据二次请求直接命中，参数扫描场景可省去 60~80% 计算：

```python
from finhack_pro.backtest.rust_accelerator import calculate_indicators_cached

# 第一次计算（Rust 优先）
r1 = calculate_indicators_cached(closes, indicators=["rsi", "macd"], use_cache=True)
# 同一数据再次计算 → 命中缓存，几乎零耗时
r2 = calculate_indicators_cached(closes, indicators=["rsi", "macd"], use_cache=True)
```

- 缓存键 = 数据指纹（长度 + 首尾值 + 前 256 字节哈希）+ 排序后的指标名列表
- 容量上限 64 条，超过自动淘汰最久未使用项；`_clear_indicator_cache()` 可清空（测试用）
- 单次计算路径与缓存无关：Rust 优先，NumPy 回退，数值一致

### 使用方式

```python
from finhack_pro.backtest import get_pyo3_isolated, get_rust_bridge

# PyO3（优先）：指标计算走 Rust，返回 (status, result)
rust = get_pyo3_isolated()
if rust.is_available:
    status, result = rust.calculate_indicators(
        df["close"].to_numpy(),
        df["high"].to_numpy(),
        df["low"].to_numpy(),
        ["rsi", "macd", "bollinger", "atr"],
    )
    print(f"Rust指标计算: {status}, rsi={len(result.get('rsi', []))} 个值")

# HTTP bridge（降级路径）
bridge = get_rust_bridge()
if bridge.is_rust_available:
    result_df = bridge.batch_calculate_indicators(data, ["rsi", "macd"])
```

### 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `FINHACK_BRIDGE_URL` | `http://localhost:8080` | 桥接服务地址 |
| `BRIDGE_HOST` | `0.0.0.0` | Rust 服务监听地址 |
| `BRIDGE_PORT` | `8080` | Rust 服务监听端口 |

### 性能实测（10000 bars，本机 12 核）

| 操作 | Rust 计算 | Python 回退 | 加速比 |
|------|-----------|-------------|--------|
| RSI/MACD/BB/ATR 并行计算 | 2.4ms | 159ms | **~67x** |
| 50 策略批量回测（rayon） | 2.7ms | 5611ms | **~2000x** |
| 10 标的并行信号 | <1ms/标的 | ~250ms/标的 | ~250x |
| 最大回撤 / 夏普比率 | 0.06ms | 0.17ms | ~2.7x（数值一致 ✓） |

运行方式：`python scripts/benchmark_rust.py --bars 10000 --strategies 50`

> **注意**：PyO3 通过共享内存+子进程隔离传输数据，无 HTTP 序列化开销。
> 若 Rust 层不可用，系统自动降级到 Python 实现，功能不受影响。

---

## 可观测性模块

### Prometheus 指标 (`utils/metrics.py`)

内置 9 个系统指标，支持 Prometheus 文本格式导出：

| 指标 | 类型 | 标签 | 说明 |
|------|------|------|------|
| `finhack_agent_calls_total` | Counter | agent | Agent 调用次数 |
| `finhack_agent_call_duration_seconds` | Histogram | agent | Agent 调用耗时 |
| `finhack_agent_errors_total` | Counter | agent | Agent 错误次数 |
| `finhack_llm_calls_total` | Counter | model, provider | LLM 调用次数 |
| `finhack_llm_tokens_total` | Counter | model, type | Token 用量 |
| `finhack_llm_cost_total` | Counter | model | LLM 调用成本 |
| `finhack_signals_total` | Counter | strategy, direction | 信号数量 |
| `finhack_memory_entries` | Gauge | type | 记忆条目数 |
| `finhack_websocket_connections` | Gauge | channel | WebSocket 连接数 |

```python
from finhack_pro.utils import get_metrics, track_agent_call, track_llm_call

metrics = get_metrics()

# 方式一：上下文管理器（自动记录次数和耗时）
with track_agent_call("market_analyzer"):
    result = await agent.analyze(...)

with track_llm_call("gpt-4o", "openai"):
    response = await client.chat(...)

# 方式二：手动记录
metrics.counter("custom_events").inc()
metrics.gauge("current_position").set(0.85)
metrics.histogram("order_size").observe(1000)

# 导出 Prometheus 格式
text = metrics.export_prometheus()
```

### WebSocket 心跳 (`webui/services.py`)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `heartbeat_interval` | 30s | 心跳发送间隔 |
| `heartbeat_timeout` | 90s | 超时断开阈值（3次未响应） |

自动检测僵尸连接并清理，防止 WebSocket 连接泄漏。

---

## 信号处理流水线

信号处理是连接智能体分析与交易决策的关键桥梁，提供从原始信号到可执行交易的完整处理链。

### 处理流程

```
原始信号 → 标准化 → 滤波管道 → 去重 → 加权投票 → L2正则化 → 置信度校准 → 仓位计算 → 聚合信号
```

### 信号聚合器 (SignalAggregator)

| 步骤 | 说明 |
|------|------|
| 信号标准化 | 统一不同来源的信号格式（base.Signal / StrategySignal） |
| 滤波管道处理 | 通过 SignalFilterPipeline 进行降噪 |
| 按标的分组 | 每个标的独立聚合 |
| 策略权重 | 支持手动指定或基于夏普比率/胜率自动计算 |
| 信号去重 | 相关系数 > 0.7 视为冗余（贪心算法保留高置信度） |
| L2正则化 | `confidence / (1 + λ * confidence²)` 防止过度自信 |
| 加权投票 | 确定最终方向（BUY/SELL/HOLD） |
| 置信度校准 | Sigmoid 温度缩放 |
| 仓位计算 | 最大单标的 30% |
| 风险因素识别 | 自动检测 6 类风险 |

### 信号滤波器 (7种)

| 滤波器 | 优先级 | 默认开启 | 性能开销 | 说明 |
|--------|--------|----------|----------|------|
| **异常检测** (AnomalyDetector) | 5 | ✅ | 低 | Z-Score/IQR/MAD 三种方法检测异常信号 |
| **卡尔曼滤波** (KalmanFilterFusion) | 10 | ✅ | 低 | 多源信号最优融合，动态噪声估计 |
| **自适应加权** (AdaptiveWeightedAverage) | 20 | ✅ | 低 | 基于历史 IC 的自适应权重分配 |
| **KAMA** (KAMAFilter) | 30 | ✅ | 低 | Kaufman 自适应移动平均，趋势/震荡自动切换 |
| **FRAMA** (FRAMAFilter) | 31 | ✅ | 低 | 分形自适应移动平均，基于分形维度的快慢切换 |
| **粒子滤波** (ParticleFilter) | 15 | ❌ | **高** | 蒙特卡洛粒子滤波，适合非线性非高斯场景 |
| **Transformer注意力** (TransformerAttentionFusion) | 50 | ❌ | **高** | Transformer 多头注意力信号融合 |

> **设计原则**：P1（卡尔曼+自适应加权）和 P2（KAMA/FRAMA+异常检测）默认开启，性能开销低；P3（Transformer+粒子滤波）默认关闭，需要时手动启用。

### 策略验证框架 (StrategyValidator)

每次策略信号生成后，自动进行 7 项验证：

| 检查项 | 默认门槛 | 说明 |
|--------|----------|------|
| 最低交易次数 | ≥ 100 | 防止样本过少导致统计不显著 |
| 夏普比率 | ≥ 0.5 | 风险调整后的收益水平 |
| 最大回撤 | ≤ 20% | 风险控制能力 |
| Calmar 比率 | ≥ 0.3 | 年化收益与最大回撤的比值 |
| Walk-Forward 分析 | WF得分 > 0.5 | 5窗口滚动验证，检测过拟合 |
| Monte Carlo 模拟 | 盈利占比 ≥ 60% | 1000次随机重采样，检验稳健性 |
| 策略相关性 | < 0.5 | 与现有策略的低相关性 |

### 使用示例

```python
from finhack_pro.strategies import (
    SignalAggregator, SignalFilterPipeline, create_default_pipeline,
    StrategyValidator, KalmanFilterFusion, KAMAFilter
)

# 创建滤波管道（默认配置：P1+P2开启，P3关闭）
pipeline = create_default_pipeline()

# 或自定义配置
pipeline = SignalFilterPipeline()
pipeline.add_filter(KalmanFilterFusion())       # 卡尔曼滤波
pipeline.add_filter(KAMAFilter(period=10))       # KAMA
# pipeline.add_filter(TransformerAttentionFusion())  # 需手动开启

# 创建聚合器
aggregator = SignalAggregator(filter_pipeline=pipeline)

# 聚合信号
result = aggregator.aggregate(signals, apply_filters=True)
print(f"方向: {result.direction}, 置信度: {result.confidence:.2%}")

# 策略验证
validator = StrategyValidator()
validation = validator.validate(strategy_performance)
print(f"验证通过: {validation.passed}, 得分: {validation.overall_score}")
```

---

## 差异化策略框架

> 核心理念：**机构做广度，个人做深度** —— 聚焦机构看不上的微观机会。

### 5种差异化策略

| 策略 | 适用场景 | 核心逻辑 |
|------|----------|----------|
| **小市值策略** (MICRO_CAP) | 小盘股放量突破 | 放量突破 + 市值/换手率约束，捕捉小盘股流动性溢价 |
| **事件驱动策略** (EVENT_DRIVEN) | 公告/停复牌/业绩预告 | 基于微观事件的快速响应，抢跑机构研报 |
| **情绪反转策略** (SENTIMENT_REVERSAL) | 极端舆情 | 极度悲观买入/极度乐观卖出，逆向投资 |
| **龙虎榜跟随** (DRAGON_TIGER_FOLLOW) | 游资/机构异动 | 跟踪知名游资席位和机构动向 |
| **另类数据交叉** (ALTERNATIVE_CROSS) | 多维度共振 | 北向资金+融资融券+大宗交易+行业热度 ≥ 3个信号共振 |

### 使用示例

```python
from finhack_pro.strategies import create_niche_strategy, NicheType

# 创建小市值策略
strategy = create_niche_strategy(NicheType.MICRO_CAP, config={
    "max_position_ratio": 0.1,    # 单标的最大仓位10%
    "max_market_cap": 100,         # 最大市值100亿
    "min_confidence": 0.6,         # 最低置信度60%
})

# 创建另类数据交叉策略
strategy = create_niche_strategy(NicheType.ALTERNATIVE_CROSS, config={
    "min_signals": 3,              # 至少3个信号共振
    "signal_weights": {
        "north_flow": 0.3,
        "margin_trading": 0.25,
        "block_trade": 0.2,
        "industry_hot": 0.15,
        "sentiment": 0.1,
    },
})
```

---

## WebUI 管理界面

FinHack Pro 内置了一个现代化的 Web 管理界面，提供可视化的系统管理和监控能力。

### 功能概览

| 页面 | 功能 |
|------|------|
| **仪表盘** | 系统概览、Agent状态、最近执行记录、快速操作 |
| **API配置** | LLM API Key管理、数据源配置、风控参数、连接测试 |
| **回测面板** | 策略选择、参数配置、实时权益曲线、回测结果展示 |
| **Agent监控** | 7个Agent实时状态、**LLM思考过程流式展示**、多空辩论可视化 |
| **记忆浏览器** | 共享记忆搜索/浏览/管理、记忆统计、类型分布 |
| **策略工坊** | AI辅助生成策略和因子、策略模板库、可视化因子编辑器 |

### 界面特色

- **深色主题**：专为量化交易场景设计的暗色界面
- **实时推送**：WebSocket 连接，回测进度和 Agent 思考过程实时更新
- **思考过程可视化**：类似 ChatGPT 的对话界面，实时展示每个 Agent 的分析推理过程
- **多空辩论展示**：多头论点（绿色）vs 空头论点（红色）对比展示
- **Markdown 渲染**：Agent 输出的结构化分析报告支持完整 Markdown 渲染
- **响应式设计**：适配桌面和平板设备

### Agent 思考过程展示

```
┌──────────────────────────────────────────────────────────┐
│  🤖 市场分析Agent                              2.3s ✓   │
│  ──────────────────────────────────────────────────────  │
│  分析 600519.SH 的技术面...                               │
│  RSI(14) = 65.3，处于中性偏强区域                         │
│  MACD：DIF上穿DEA形成金叉，多头信号明确                    │
│  布林带：价格接近上轨，短期有回调压力                       │
│  结论：短期看多，中期震荡偏强                              │
├──────────────────────────────────────────────────────────┤
│  🔍 微观事件Agent                              1.5s ✓   │
│  ──────────────────────────────────────────────────────  │
│  龙虎榜：机构净买入 2300万，游资席位活跃                   │
│  北向资金：连续3日净流入，今日+1.2亿                       │
│  融资融券：融资余额增加 3.2%，杠杆资金看多                  │
│  结论：资金面偏多，微观信号积极                            │
├──────────────────────────────────────────────────────────┤
│  ⚔️ 多空辩论                                  4.1s ✓    │
│  ──────────────────────────────────────────────────────  │
│  🟢 多头论点：                                            │
│  · 营收超预期增长，基本面改善                              │
│  · MACD金叉确认，技术面转多                                │
│  · 北向资金持续流入，机构看好                              │
│  🔴 空头论点：                                            │
│  · 估值处于历史高位(PE>35)，存在回调风险                   │
│  · 行业政策不确定性增加                                    │
│  ⚖️ 裁决：看多(置信度72%)，建议轻仓参与                    │
└──────────────────────────────────────────────────────────┘
```

### WebUI API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/system/info` | 系统信息 |
| GET | `/api/config` | 获取配置 |
| GET | `/api/config/full` | 获取完整配置（含明文 key，编辑用） |
| PUT | `/api/config` | 更新配置（含 `agents` per-Agent 段） |
| POST | `/api/config/test-connection` | 测试API连接 |
| POST | `/api/config/save` | 保存配置到文件，保存后自动重建 Agent 系统 |
| POST | `/api/config/reload-agents` | 显式重建 Agent 系统（per-Agent 配置生效） |
| POST | `/api/backtest/run` | 启动回测 |
| GET | `/api/backtest/{id}/result` | 回测结果 |
| GET | `/api/agents/list` | Agent列表 |
| POST | `/api/agents/run-pipeline` | 运行分析流水线（支持 `run_id`/`resume` 断点恢复） |
| GET | `/api/memory/search` | 搜索记忆 |
| WS | `/ws/agents` | Agent思考流 |
| WS | `/ws/backtest` | 回测进度 |
| WS | `/ws/system` | 系统事件 |

---

## 创意工坊（Workshop）

策略包分享与安装系统，让用户之间的策略、指标、Agent 配置可以流通。

### 策略包格式

每个策略包是一个标准 zip，包含：

```
my-strategy-v1.2.0.zip
├── manifest.yaml        # 元数据（id / name / version / author / type / entry）
├── strategy.py          # 策略实现（继承 BaseStrategy）
├── params_schema.json   # 参数 JSON Schema（WebUI 自动生成配置表单）
├── preview.png          # 封面图（可选）
└── benchmark.json       # 作者提交的回测报告（可选）
```

### 安全机制

| 防护 | 实现 | 说明 |
|------|------|------|
| 静态扫描 | `workshop/security.py` | AST 级检测：禁 `os`/`subprocess`/`socket`/`eval`/`exec`/`__import__` 等危险调用 |
| zip 穿越防护 | `packager.py` | 解压前校验路径，拒绝 `../` 越界文件 |
| 白名单信任 | `allowlist_scope` | 内置策略包（`finhack` 作用域）跳过扫描 |
| 子进程隔离 | `pyo3_isolated` | 高风险场景可在独立子进程执行策略 |

> ⚠️ 静态扫描是"减轻风险"而非"绝对防护"，任意 Python 代码理论上可绕过。
> 对社区上传的策略，建议配合子进程隔离 + 人工审核。

### 使用方式

```python
from finhack_pro.workshop import PackageManager, StrategyManifest

manager = PackageManager(
    workshop_dir="data/workshop",
    strategies_dir="finhack_pro/strategies",
)

# 打包（内置策略：dual_thrust / momentum / mean_reversion 已内置打包脚本）
#   python scripts/build_workshop_packages.py
pkg = manager.pack(strategy_dir="finhack_pro/strategies", manifest=manifest)

# 安装（自动安全扫描）
installed = manager.install("data/workshop/dual_thrust-v1.0.0.zip")
print(installed.manifest.package_id)  # dual_thrust@1.0.0

# 查询 / 卸载
manager.list_installed()
manager.uninstall("dual_thrust")
```

### WebUI 集成

| API | 方法 | 说明 |
|-----|------|------|
| `/api/workshop/packages` | GET | 列出已安装策略包 |
| `/api/workshop/install` | POST | 安装本地 zip 包 |
| `/api/workshop/install/upload` | POST | 上传 zip 并安装 |
| `/api/workshop/share-generated` | POST | **分享策略工坊生成的策略代码** |
| `/api/workshop/pack` | POST | 打包策略目录为 zip |
| `/api/workshop/scan` | POST | 安全扫描（仅检测） |
| `/api/workshop/{id}/uninstall` | POST | 卸载 |

### 生成即分享（策略工坊 → 创意工坊闭环）

在 WebUI「策略工坊」中通过 LLM 生成策略后，可以直接一键分享到创意工坊：

```
策略工坊 generate ──→ strategy_id + 代码 ──→ /api/workshop/share-generated
                                                 │ 安全扫描（高危调用拒绝）
                                                 ▼
                                         产出标准 zip 包
                                                 │
                                    ┌────────────┴────────────┐
                                    ▼                        ▼
                              本机创意工坊                分发他人安装
                          （可安装/升级/卸载）        （upload 或 install）
```

- `generate` 接口现在会返回 `strategy_id` 并把代码保存到 `data/generated_strategies/`
- `share-generated` 接收代码 → 安全扫描 → 生成 `manifest.yaml` + `strategy.py` 标准 zip
- 含高危调用（`os.system`/`eval`/`subprocess` 等）的代码**拒绝分享**
- 分享产物与内置策略包同格式，安装方通过工坊页面或 `PackageManager.install()` 直接使用

### 云端市场（CloudBase 已接入 ✅）

工坊已接入 CloudBase 云端（**云函数 API + 云数据库 + 云存储**），实现跨用户策略市场：

```
本地客户端 (WorkshopCloud)  ←→  CloudBase HTTP 云函数 workshop-api
                                 │  GET  /api/packages          浏览/搜索/分页
                                 │  GET  /api/packages/:id      详情
                                 │  POST /api/packages          上传（zip→云存储）
                                 │  GET  /api/packages/:id/download  临时下载 URL
                                 │  POST /api/packages/:id/reviews   评分/评论
                                 └─ 云数据库 workshop_packages / workshop_reviews
```

```python
from finhack_pro.workshop import WorkshopCloud

cloud = WorkshopCloud()  # 默认指向 FinHack Pro 官方市场

# 浏览云端
market = cloud.list_packages(keyword="动量")
for pkg in market["items"]:
    print(pkg["name"], pkg["version"], f"评分 {pkg['rating_avg']}")

# 一键下载安装
cloud.download_and_install("dual_thrust")

# 分享本地策略到云端
cloud.upload_package("data/workshop/my_strat-v1.0.0.zip")

# 评分
cloud.rate_package("dual_thrust", 5, "经典策略，稳健")
```

WebUI 云端接口（`/api/workshop/cloud/*`）：浏览市场 / 详情 / 云端安装 / 云端上传。

**云端部署**：后端为 `cloudfunctions/workshop-api`（Node.js HTTP 云函数，监听 9000），
数据存 `workshop_packages` / `workshop_reviews` 集合，策略包存云存储 `workshop/` 目录。
部署步骤见 `cloudfunctions/workshop-api/README.md`。

---

## 接口文档

### Python 模块导出索引

#### `finhack_pro.utils` — 工具模块（22 个导出）

| 接口 | 类型 | 说明 |
|------|------|------|
| `SecretManager` | class | 密钥管理器（XOR 混淆存储） |
| `get_secret_manager()` | function | 全局密钥管理器单例 |
| `mask_secrets(text)` | function | 正则脱敏密钥文本 |
| `LogSanitizer` | class | 日志脱敏过滤器 |
| `sanitize_log(message)` | function | 便捷日志脱敏 |
| `CircuitBreaker` | class | 熔断器（CLOSED/OPEN/HALF_OPEN） |
| `CircuitBreakerOpenError` | exception | 熔断开启异常 |
| `TokenBucket` | class | 令牌桶限流器 |
| `CostController` | class | 成本控制器（日/月预算） |
| `LLMProtection` | class | LLM 调用保护（熔断+限流+预算） |
| `RateLimitExceededError` | exception | 限流异常 |
| `BudgetExceededError` | exception | 预算超限异常 |
| `get_llm_protection()` | function | 全局 LLM 保护器单例 |
| `MetricsCollector` | class | Prometheus 指标收集器 |
| `get_metrics()` | function | 全局指标收集器单例 |
| `track_agent_call(name)` | contextmanager | 追踪 Agent 调用 |
| `track_llm_call(model, provider)` | contextmanager | 追踪 LLM 调用 |
| `track_llm_tokens(model, prompt, completion, cost)` | function | 记录 Token 用量 |
| `track_signal_processing(strategy, count, duration)` | function | 记录信号处理 |
| `track_memory_operation(op, success)` | function | 记录记忆操作 |
| `update_memory_entries(count, type)` | function | 更新记忆条目数 |
| `update_websocket_connections(channel, count)` | function | 更新 WebSocket 连接数 |

#### `finhack_pro.backtest` — 回测引擎（22 个导出）

| 接口 | 类型 | 说明 |
|------|------|------|
| `BacktestRunner` | class | 原有回测运行器 |
| `BacktestResult` | class | 回测结果 |
| `BacktestMode` | enum | 回测模式（VECTORIZED / ASYNC_EVENT） |
| `DataBarrier` | class | 数据屏障（物理切片防未来函数） |
| `TimeSliceContext` | class | 时间切片安全上下文 |
| `PortfolioSnapshot` | dataclass | 不可变组合快照 |
| `EngineSnapshot` | dataclass | 不可变引擎快照 |
| `LatencyConfig` | dataclass | 延迟配置（4 阶段） |
| `LatencySimulator` | class | 延迟模拟器 |
| `LookAheadError` | exception | 未来函数访问异常 |
| `EngineResult` | dataclass | 引擎回测结果 |
| `create_engine(mode, config)` | function | 创建回测引擎 |
| `run_backtest(strategy, symbol, data, ...)` | function | 一键运行回测 |
| `compare_modes(strategy, symbol, data, ...)` | function | 双模式对比（诊断未来函数） |
| `NumPyVectorizedEngine` | class | NumPy 向量化引擎 |
| `NumPyEngineConfig` | dataclass | NumPy 引擎配置 |
| `run_multi_symbol_backtest(factory, data, concurrent)` | function | 多标的并行回测（同步） |
| `run_multi_symbol_async(factory, data, concurrent)` | function | 多标的并行回测（异步） |
| `MultiSymbolResult` | dataclass | 多标的回测结果 |
| `numba_jit_available()` | function | 检查 Numba 可用性 |
| `RustCoreBridge` | class | Rust 核心桥接接口 |
| `get_rust_bridge()` | function | 获取全局桥接实例 |

#### `finhack_pro.strategies` — 策略库（29 个导出）

| 接口 | 类型 | 说明 |
|------|------|------|
| `BaseStrategy` | class | 策略基类 |
| `Context` | class | 策略上下文 |
| `Signal` | class | 交易信号 |
| `SignalAggregator` | class | 信号聚合器 |
| `SignalFilterPipeline` | class | 信号滤波管线 |
| `create_default_pipeline()` | function | 创建默认滤波管线 |
| `StrategyValidator` | class | 策略验证器 |
| `StrategyValidator.from_profile(name)` | classmethod | 从预定义配置创建 |
| `StrategyValidator.from_config(config)` | classmethod | 从自定义配置创建 |
| `VALIDATION_PROFILES` | dict | 预定义验证配置（5 种） |
| `KalmanFilterFusion` | class | 卡尔曼滤波融合 |
| `AdaptiveWeightedAverage` | class | 自适应加权平均 |
| `KAMAFilter` | class | KAMA 滤波器 |
| `FRAMAFilter` | class | FRAMA 滤波器 |
| `AnomalyDetector` | class | 异常检测器 |
| `ParticleFilter` | class | 粒子滤波器 |
| `TransformerAttentionFusion` | class | Transformer 注意力融合 |
| `NicheType` | class | 差异化策略类型枚举 |
| `create_niche_strategy(type, config)` | function | 差异化策略工厂 |
| `DualThrustStrategy` | class | Dual Thrust 突破策略 |
| `MomentumStrategy` | class | 动量策略 |
| `MeanReversionStrategy` | class | 均值回归策略 |

#### `finhack_pro.agents` — Agent 系统（20 个导出）

| 接口 | 类型 | 说明 |
|------|------|------|
| `AgentCoordinator` | class | Agent 协调器 |
| `BaseAgent` | class | Agent 基类 |
| `LLMClient` | class | LLM 客户端（已集成 LLMProtection） |
| `AgentRole` | class | Agent 角色枚举 |
| `AgentMessage` | class | Agent 消息 |
| `MarketAnalyzerAgent` | class | 市场分析 Agent |
| `MicroEventAgent` | class | 微观事件 Agent |
| `StrategyGeneratorAgent` | class | 策略生成 Agent |
| `RiskManagerAgent` | class | 风险管理 Agent |
| `TradeExecutorAgent` | class | 交易执行 Agent |

### Rust 桥接服务 HTTP API

| 方法 | 路径 | 请求体 | 响应 | 说明 |
|------|------|--------|------|------|
| GET | `/health` | — | `{code, data: {status, version, rust_version, rayon_threads}}` | 健康检查 |
| POST | `/bridge/indicators` | `{data: [{open,high,low,close,volume}], indicators: ["rsi","macd","bollinger","atr"]}` | `{code, data: {rsi, macd, bb_upper, bb_middle, bb_lower, atr, computation_time_ms}}` | 批量指标计算 |
| POST | `/bridge/batch_backtest` | `{strategy_configs: [{name, fast_period, slow_period}], data: [...], initial_capital}` | `{code, data: {results: [{strategy_name, total_return, max_drawdown, sharpe_ratio, total_trades}], total_time_ms}}` | 批量回测 |
| POST | `/bridge/parallel_signals` | `{symbols_data: [{symbol, bars}], fast_period, slow_period}` | `{code, data: {results: [{symbol, total_return, sharpe_ratio, total_trades}], total_time_ms}}` | 并行信号计算 |

> 所有响应格式：`{code: 0, message: "success", data: {...}}`，`code=0` 表示成功。

---

## 数据管道

### 数据验证 (`data/validator.py`)

自动校验 OHLCV 数据质量，检测异常并自动修复：

| 组件 | 说明 |
|------|------|
| `DataValidator` | 验证必需列、类型、NaN、high≥low、价格>0、日期排序、重复日期 |
| `ValidationResult` | 验证结果：`is_valid`、`errors`、`warnings`、`stats` |
| `DataAnomaly` | 异常记录：类型、位置、值、预期范围、严重级别 |
| `DataQualityReport` | 格式化的数据质量报告 |

```python
from finhack_pro.data import DataValidator, DataQualityReport

validator = DataValidator()
result = validator.validate_ohlcv(df)
print(f"数据有效: {result.is_valid}, 错误: {len(result.errors)}")

# 异常检测（价格缺口>20%、量突增>10x、零成交量、停滞价格）
anomalies = validator.detect_anomalies(df)

# 自动修复（填充NaN、修正high<low、去重、排序）
cleaned = validator.clean_ohlcv(df)

# 生成质量报告
report = DataQualityReport(df, validator)
print(report.generate())
```

### 数据缓存 (`data/cache.py`)

基于文件的智能缓存，支持 TTL 过期和完整性校验：

| 组件 | 说明 |
|------|------|
| `DataCache` | 缓存管理：get/set/invalidate/cleanup，gzip 压缩，MD5 校验 |
| `CacheStats` | 缓存统计：总大小、条目数、最旧/最新条目 |

```python
from finhack_pro.data import DataCache

cache = DataCache(cache_dir="data/cache", max_size_mb=500, ttl_seconds=86400)
cache.set("600519.SH", df)
cached = cache.get("600519.SH", start_date="2024-01-01", end_date="2024-12-31")
stats = cache.get_stats()
cache.cleanup(max_age_days=30)  # 清理30天前的缓存
```

### 数据版本管理 (`data/versioning.py`)

数据集版本控制，支持回滚和差异比较：

| 组件 | 说明 |
|------|------|
| `DataVersionManager` | 注册/加载/比较/回滚数据版本 |
| `DataVersion` | 版本元数据：ID、标的、时间范围、行数、哈希 |
| `VersionDiff` | 版本差异：行数变化、日期范围变化、哈希匹配 |

```python
from finhack_pro.data import DataVersionManager

vm = DataVersionManager(versions_dir="data/versions")
version = vm.register_version(df, symbol="600519.SH", source="tushare", notes="日线数据")

# 回滚到指定版本
old_data = vm.rollback("600519.SH", version.version_id)

# 比较两个版本
diff = vm.compare_versions(v1_id, v2_id)
```

---

## 组合回测与风控

### 多标的组合回测 (`backtest/portfolio.py`)

支持多标的组合级别的回测，内置等权和风险平价两种分配方式：

| 组件 | 说明 |
|------|------|
| `PortfolioEngine` | 组合回测引擎：等权/风险平价/自定义权重 |
| `PortfolioBacktestConfig` | 配置：标的列表、再平衡频率（日/周/月）、分配方法 |
| `PortfolioMetrics` | 组合指标：总收益、年化、夏普、最大回撤、Calmar、Sortino、波动率 |

```python
from finhack_pro.backtest import PortfolioEngine, PortfolioBacktestConfig

config = PortfolioBacktestConfig(
    symbols=["600519.SH", "000858.SZ", "601318.SH"],
    initial_capital=1_000_000,
    rebalance_freq="monthly",
    allocation_method="risk_parity",  # 逆波动率风险平价
)
engine = PortfolioEngine(config)
result = engine.run(data_dict)
print(f"组合夏普: {result.metrics.sharpe_ratio:.2f}")
print(f"最大回撤: {result.metrics.max_drawdown:.2%}")
```

### 回测报告可视化 (`backtest/report.py`)

生成自包含 HTML 报告，内嵌图表（权益曲线、回撤、月度热力图、交易分布）：

```python
from finhack_pro.backtest import BacktestReport, ReportConfig

report = BacktestReport(result, output_dir="reports")
html_path = report.generate_html_report()  # 自包含HTML，可直接浏览器打开
summary = report.generate_summary()         # 文本摘要
```

### 风控闭环 (`backtest/risk_control.py`)

交易前/后风控检查，支持 VaR/CVaR 计算和回撤监控：

| 组件 | 说明 |
|------|------|
| `RiskController` | 风控控制器：前检/后检、VaR/CVaR、回撤监控、集中度检查 |
| `RiskConfig` | 风控参数：最大仓位、最大回撤、日亏损限制、止损止盈 |
| `RiskAction` | 风控动作：减仓/清仓/暂停交易/警告 |

```python
from finhack_pro.backtest import RiskController, RiskConfig

config = RiskConfig(max_position_pct=0.3, max_drawdown_pct=0.15, stop_loss_pct=0.05)
controller = RiskController(config)

# 交易前检查
result = controller.pre_trade_check("600519.SH", "buy", 1800, 100, portfolio_state)
if not result.passed:
    print(f"风控拒绝: {result.violations}")

# 创建回调集成到回测引擎
callback = controller.create_risk_callback()
```

---

## 策略参数优化

### 参数优化框架 (`strategies/optimizer.py`)

三种优化算法 + Walk-Forward 验证，零外部依赖（GP 从零实现）：

| 优化器 | 说明 | 适用场景 |
|--------|------|----------|
| `GridSearchOptimizer` | 网格搜索（笛卡尔积），支持并行 | 参数空间小、需要全局最优 |
| `RandomSearchOptimizer` | 随机采样，可设种子保证可复现 | 参数空间大、快速探索 |
| `BayesianOptimizer` | 贝叶斯优化（RBF核GP + EI采集函数） | 参数空间大、评估成本高 |
| `WalkForwardValidator` | Walk-Forward 验证（IS/OOS分割） | 检测过拟合 |

```python
from finhack_pro.strategies import (
    ParamSpace, GridSearchOptimizer, BayesianOptimizer, WalkForwardValidator
)

# 定义参数空间
param_space = [
    ParamSpace("fast_period", "int", low=3, high=20),
    ParamSpace("slow_period", "int", low=10, high=60),
    ParamSpace("threshold", "float", low=0.1, high=1.0, step=0.1),
]

# 网格搜索
optimizer = GridSearchOptimizer(param_space, metric="sharpe_ratio")
result = optimizer.optimize(MyStrategy, data)

# 贝叶斯优化
bayesian = BayesianOptimizer(param_space, n_trials=50)
result = bayesian.optimize(MyStrategy, data)

# Walk-Forward 验证（检测过拟合）
wf = WalkForwardValidator(n_splits=5, train_pct=0.7)
wf_result = wf.validate(MyStrategy, param_space, data)
print(f"IS/OOS相关性: {wf_result.is_oos_correlation:.2f}")  # <0.5 可能过拟合
```

---

## 实盘交易集成

### 模拟交易 (`execution/live_trader.py`)

内置 PaperBroker 模拟券商，支持实盘接口扩展：

| 组件 | 说明 |
|------|------|
| `LiveTrader` | 统一交易接口：下单/撤单/持仓/账户/行情订阅 |
| `PaperBroker` | 模拟券商：订单簿、持仓跟踪、滑点模拟、部分成交 |
| `LiveTradingConfig` | 配置：broker类型、API地址、密钥、最大仓位、dry_run |

```python
from finhack_pro.execution import LiveTrader, LiveTradingConfig, PaperBroker

# 模拟交易
config = LiveTradingConfig(broker_type="paper", dry_run=True)
trader = LiveTrader(config)
trader.connect()

order = trader.submit_order("600519.SH", "buy", 1800.0, 100)
print(f"成交状态: {order.status}, 成交量: {order.filled_volume}")

positions = trader.get_positions()
account = trader.get_account_info()
print(f"总权益: {account.total_equity}, 现金: {account.available_cash}")
```

> **安全设计**：所有真实券商调用在 `dry_run=True` 保护下，默认仅模拟交易。

---

## 监控与告警

### 监控服务 (`utils/monitoring.py`)

Prometheus 格式指标服务器 + 告警规则 + Grafana Dashboard：

| 组件 | 说明 |
|------|------|
| `MonitoringService` | 指标注册/查询、告警规则管理、Prometheus导出 |
| `MetricsServer` | HTTP 指标服务器（`/metrics` 端点，基于 stdlib） |
| `AlertRule` | 告警规则：条件函数、冷却期、级别 |
| `MonitoringConfig` | 配置：主机、端口、检查间隔、保留时长 |

**内置 5 个告警规则：**

| 规则 | 条件 | 级别 |
|------|------|------|
| 高回撤 | drawdown > 15% | CRITICAL |
| API 错误率 | error_rate > 5% | WARNING |
| 内存使用 | memory > 80% | WARNING |
| 持仓集中度 | position > 30% | WARNING |
| 日亏损限制 | daily_loss > 5% | CRITICAL |

```python
from finhack_pro.utils import MonitoringService, MonitoringConfig, MetricsServer

svc = MonitoringService()
svc.register_metric("equity", "gauge", "当前权益")
svc.set_gauge("equity", 1050000)

# 检查告警
alerts = svc.check_alerts({"drawdown": 0.18, "error_rate": 0.02})
for alert in alerts:
    print(f"[{alert.level}] {alert.title}: {alert.message}")

# 启动 Prometheus 指标服务器
server = MetricsServer(port=9090)
server.start()

# 导出 Grafana Dashboard JSON
dashboard = svc.export_grafana_dashboard()
```

---

## API文档自动化

### OpenAPI 文档生成 (`api/openapi.py`)

从 FastAPI 应用自动生成 OpenAPI 3.0 规范和文档：

| 组件 | 说明 |
|------|------|
| `APIDocGenerator` | 生成 OpenAPI spec、Markdown/HTML 文档、客户端 SDK 代码 |

```python
from finhack_pro.api import APIDocGenerator
from finhack_pro.webui.app import create_app

app = create_app()
gen = APIDocGenerator(app)

# 生成 OpenAPI 规范
spec = gen.generate_openapi_spec()
gen.export_openapi_json("docs/api/openapi.json")
gen.export_openapi_yaml("docs/api/openapi.yaml")

# 生成 Markdown 文档
md = gen.generate_markdown_docs(spec)

# 生成客户端 SDK 代码
python_code = gen.generate_client_code(spec, language="python")
js_code = gen.generate_client_code(spec, language="javascript")
```

---

## CI/CD流水线

### Python CI (`.github/workflows/ci.yml`)

每次推送到 main/master 或 PR 时自动运行：

| Job | 说明 | 矩阵 |
|-----|------|------|
| **Lint (ruff)** | 代码风格检查 | Python 3.12 |
| **Type Check (mypy)** | 静态类型检查 | Python 3.12 |
| **Test** | 单元测试 + 覆盖率 | Python 3.10, 3.11, 3.12 |

```
push/PR → Lint → Type Check → Test (3.10/3.11/3.12) → Coverage Report
```

### Release Build (`.github/workflows/release.yml`)

手动触发，支持语义化版本号和自动日期模式：

| 参数 | 说明 | 示例 |
|------|------|------|
| `version` | 手动指定版本号 | `2.2.0` |
| `release_type` | 自动递增类型 | `major` / `minor` / `patch` / `auto` |

**版本命名规则：**
- 手动模式：`2.2.0`
- 自动递增：读取当前版本，按类型递增
- 日期模式（auto）：`2.2.0+20250509.1830`

### 测试覆盖

当前共 **558 个测试**，覆盖所有核心模块：

| 测试文件 | 测试数 | 覆盖模块 |
|----------|--------|----------|
| `test_agents.py` | ~60 | Agent系统、共享记忆、工具集 |
| `test_agent_config.py` | 13 | per-Agent 配置、服务商预置、多空辩论 |
| `test_pipeline_resume.py` | 13 | 步骤级断点恢复、环境指纹、终态恢复 |
| `test_agent_thinking.py` | 5 | 思维链（CoT）传递 |
| `test_api.py` | 29 | Rust核心API客户端 |
| `test_backtest.py` | ~30 | 回测引擎、时间切片、加速模块 |
| `test_data.py` | ~20 | 技术指标、特征工程 |
| `test_data_pipeline.py` | 48 | 数据验证、缓存、版本管理 |
| `test_live_trading.py` | 65 | 模拟交易、监控告警 |
| `test_optimizer.py` | 45 | 参数优化、Walk-Forward |
| `test_portfolio.py` | 43 | 组合回测、风控、报告 |
| `test_strategies.py` | ~20 | 策略库、信号处理 |
| `test_utils.py` | ~20 | 安全、熔断、指标 |
| `test_webui.py` | 87 | WebUI服务层和模型 |

### 版本记录

| 版本 | 主要变更 |
|------|----------|
| 未发布 | 因子生成同步 IC/IR 检验（在线 MCP 面板 + 内存缓存 + 沙箱执行），独立因子复检接口，FinHack Pro MCP 服务端（stdio / 9 工具 / 分级确认 / 审计），在线因子实证研究（`docs/FACTOR_RESEARCH.md`）；因子筛查四关（G0 自洽 / G1 统计 / G2 结构 / G3 归因）+ 因子层 α/β 归因 + 统一 `GateReport`（`docs/FACTOR_EVAL.md`），数据落点迁至 D 盘 |
| **v2.5.0** | 回测可信度护栏（真指数基准 / 小样本告警 / 盈亏比口径修复 / 信号计数），Web 端策略参数行内修改指引，桌面端打包前硬校验与 CI 产物路径统一 |
| v2.4.0 | 数据源模式切换（api/local/online）、在线 MCP 可选源、幸存者偏差名单级修正、PIT 选股漏斗、因子 IC/ICIR 检验、桌面端 Electron P0（安全边界/单实例/端口顺延/日志） |
| **v2.3.3** | per-Agent 独立 LLM 配置（多模型/多 Key）、多空辩论实现、三层上下文架构、步骤级断点恢复、思维链 CoT 传递、OrcaRouter 服务商预置、WebUI run_id/resume 支持 |
| v2.3.2 | 修复流水线致命 bug（SharedMemory 枚举别名、LLM 必填字段兜底） |
| v2.3.1 | 桌面版四问题修复（Bridge 启动、akshare 数据、预置 key、配置同步） |

---

## 部署教程

### 方式一：Python 纯模式（推荐）

只需 Python 3.10+，无需编译 Rust，5 分钟上手。

```bash
# 1. 克隆仓库
git clone https://github.com/Docking666/finhack-pro.git
cd finhack-pro/python

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置 API Key
cp ../.env.example ../.env
# 编辑 .env，填入 OPENAI_API_KEY=sk-xxx

# 4. 启动 WebUI（推荐，含流水线/回测/工坊全功能）
python -m finhack_pro.webui.app
# 浏览器访问 http://localhost:8000，在流水线页面输入 600519.SH 运行分析
```

### 方式二：完整模式（Rust + Python）

编译 Rust 核心并启动桥接服务，获得最佳计算性能。

```bash
# 1. 克隆仓库
git clone https://github.com/Docking666/finhack-pro.git
cd finhack-pro

# 2. 安装 Rust 工具链
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env

# 3. 编译 Rust 核心（Release 模式）
cargo build --release

# 4. 编译桥接服务
cargo build -p finhack-bridge --release

# 5. 启动桥接服务（可选，后台运行）
BRIDGE_PORT=8080 ./target/release/finhack-bridge &

# 6. 安装 Python 依赖
cd python
pip install -r requirements.txt
pip install httpx  # 桥接通信依赖

# 7. 配置并运行
cp ../.env.example ../.env
# 编辑 .env，填入 OPENAI_API_KEY
python -m finhack_pro.webui.app
```

### 方式三：国内镜像加速

如果 Rust 下载缓慢，使用国内镜像：

```bash
# 使用清华镜像安装 Rust
export RUSTUP_DIST_SERVER=https://mirrors.ustc.edu.cn/rust-static
export RUSTUP_UPDATE_ROOT=https://mirrors.ustc.edu.cn/rust-static/rustup
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# 编译时也使用镜像
export RUSTUP_DIST_SERVER=https://mirrors.ustc.edu.cn/rust-static
cargo build --release
```

### 环境变量汇总

| 变量 | 必需 | 默认值 | 说明 |
|------|------|--------|------|
| `OPENAI_API_KEY` | 是 | — | OpenAI API Key |
| `OPENAI_API_BASE` | 否 | — | 自定义 API 地址（支持 Ollama） |
| `ANTHROPIC_API_KEY` | 否 | — | Anthropic API Key |
| `TUSHARE_TOKEN` | 否 | — | Tushare 数据源 Token |
| `FINHACK_BRIDGE_URL` | 否 | `http://localhost:8080` | Rust 桥接服务地址 |
| `BRIDGE_HOST` | 否 | `0.0.0.0` | 桥接服务监听地址 |
| `BRIDGE_PORT` | 否 | `8080` | 桥接服务监听端口 |
| `RUST_LOG` | 否 | `info` | Rust 日志级别 |

### 依赖版本要求

| 组件 | 最低版本 | 推荐版本 |
|------|----------|----------|
| Python | 3.10 | 3.11+ |
| Rust | 1.75 | 1.95+ |
| Node.js（桌面版） | 18 | 20 LTS |
| pip 依赖 | 见 `requirements.txt` | 最新稳定版 |

### 可选增强

```bash
# Numba JIT 加速（回测热路径编译优化）
pip install numba

# Prometheus 监控集成
# 将 metrics.export_prometheus() 接入 Prometheus scrape 端点

# PDF/Excel 导出
pip install reportlab openpyxl xlsxwriter
```

---

## 详细教程

### 教程一：配置数据源

#### Tushare 配置（可选）

Tushare 是A股数据的主要来源，需要注册获取 Token：

```bash
# 1. 访问 https://tushare.pro 注册账号
# 2. 在个人中心获取 Token
# 3. 设置环境变量
export TUSHARE_TOKEN=your_token
```

#### AKShare（免费备选，无需配置）

系统默认使用 AKShare 作为免费数据源，无需任何配置即可使用：

```python
from finhack_pro.data.fetcher import DataFetcher

fetcher = DataFetcher()
df = fetcher.get_daily("600519.SH", "2024-01-01", "2024-12-31")
```

### 教程二：运行回测

```python
from finhack_pro.strategies.dual_thrust import DualThrustStrategy
from finhack_pro.backtest.runner import BacktestRunner

# 创建策略
strategy = DualThrustStrategy({
    "symbols": ["600519.SH"],
    "k1": 0.5, "k2": 0.5, "lookback": 20,
})

# 运行回测
runner = BacktestRunner()
result = runner.run(
    strategy=strategy,
    start_date="2023-01-01",
    end_date="2024-12-31",
    initial_capital=1000000,
)

print(f"总收益率: {result.total_return:.2%}")
print(f"夏普比率: {result.sharpe_ratio:.2f}")
print(f"最大回撤: {result.max_drawdown:.2%}")
```

### 教程三：使用智能体系统

```python
from finhack_pro.agents.coordinator import AgentCoordinator
import asyncio

async def main():
    config = {
        # 全局 LLM 配置（未单独配置的 Agent 跟随此设置）
        "llm": {
            "provider": "openai",
            "openai_api_key": "sk-xxx",
            "openai_base_url": "https://api.deepseek.com/v1",
            "model": "deepseek-chat",
        },
        # per-Agent 独立 LLM 配置（v2.3.3）：留空字段跟随全局
        "agents": {
            "market_analyzer": {"model": "gpt-4o", "temperature": 0.3},
            "strategy_generator": {
                "model": "orcarouter/auto",          # OrcaRouter 单 key 多模型
                "openai_api_key": "sk-orca",
                "openai_base_url": "https://api.orcarouter.ai/v1",
            },
            "risk_manager": {"model": "gpt-4o-mini"},
        },
        "shared_memory": {
            "enabled": True,
            "persist_dir": "./data/memory",
        },
        # 流水线产物目录（断点恢复/三层架构落盘位置）
        "pipeline": {"output_dir": "data/pipeline"},
        "tool_registry": {"enabled": True},
    }

    coordinator = AgentCoordinator(config)
    await coordinator.start()

    # 运行分析流水线（Phase 1 四个Agent并行执行 + 多空辩论 + 断点恢复）
    result = await coordinator.run_analysis_pipeline(
        symbol="600519.SH",
        market_data=df,
        run_id="my_run_001",   # v2.3.3：显式 run_id，重复调用同 id 可断点续跑
        resume=True,
    )

    print(f"策略信号: {result['signal']}")
    print(f"风控决策: {result['risk_decision']}")
    print(f"执行报告: {result['execution']}")
    print(f"报告目录: {result['report_dir']}")  # 三层架构 md 落盘位置

    await coordinator.stop()

asyncio.run(main())
```

### 教程四：共享记忆系统

```python
from finhack_pro.agents.shared_memory import SharedMemory, MemoryType, MemoryImportance

memory = SharedMemory(persist_dir="./data/memory")

# 存储记忆
memory_id = await memory.store(
    agent_id="market_analyzer",
    memory_type=MemoryType.ANALYSIS_REPORT,
    content="贵州茅台技术面分析：突破2000元关口，MACD金叉",
    structured_data={"signal": "bullish", "confidence": 0.85},
    importance=MemoryImportance.HIGH,
    tags=["600519.SH", "breakout", "macd"],
)

# 检索记忆
reports = await memory.retrieve(
    memory_type=MemoryType.MICRO_EVENT,
    keywords=["龙虎榜", "北向"],
    limit=10,
)
```

### 教程五：自定义工具

```python
from finhack_pro.agents.tool_registry import BaseTool, ToolDefinition, ToolCategory, ToolParameter

class MyTool(BaseTool):
    def define(self) -> ToolDefinition:
        return ToolDefinition(
            name="my_tool",
            description="我的自定义工具",
            category=ToolCategory.UTILITY,
            parameters=[
                ToolParameter("input", "string", "输入参数"),
            ],
        )

    async def execute(self, **kwargs) -> Any:
        return {"result": f"处理结果: {kwargs['input']}"}

# 注册到工具集
registry.register(MyTool())
```

### 教程六：自定义策略

```python
from finhack_pro.strategies.base import BaseStrategy, Signal, Context
import pandas as pd

class MyStrategy(BaseStrategy):
    def on_init(self, context: Context) -> None:
        self.fast_ma = 5
        self.slow_ma = 20

    def on_bar(self, context: Context, bar: pd.DataFrame) -> list:
        signals = []
        df = context.data_feed.get_bars(self.symbols[0], 30)
        df['ma5'] = df['close'].rolling(self.fast_ma).mean()
        df['ma20'] = df['close'].rolling(self.slow_ma).mean()

        # 金叉买入
        if df['ma5'].iloc[-1] > df['ma20'].iloc[-1] and \
           df['ma5'].iloc[-2] <= df['ma20'].iloc[-2]:
            signals.append(Signal(
                symbol=self.symbols[0],
                direction=1, price=bar['close'], volume=100,
            ))
        return signals
```

---

### 教程七：断点恢复与三层上下文（v2.3.3）

分析流水线支持**步骤级断点恢复**：崩溃后以相同 `run_id` 重跑，只跳过已完成步骤，绝不从中途续算（保证结果可复现、无未来函数）。

```python
async def main():
    coordinator = AgentCoordinator(config)
    await coordinator.start()

    # 首次运行（显式 run_id）
    result1 = await coordinator.run_analysis_pipeline(
        symbol="600519.SH",
        market_data=df,
        run_id="run_600519_001",
        resume=True,
    )

    # 若中途崩溃/中断，同 run_id 重跑 → 自动跳过已完成步骤
    result2 = await coordinator.run_analysis_pipeline(
        symbol="600519.SH",
        run_id="run_600519_001",
        resume=True,
    )
    assert result2["resumed_from_checkpoint"]  # 终态恢复时直接重建返回
```

**断点恢复机制：**

| 组件 | 说明 |
|------|------|
| `run_id` | 显式运行 ID；不传则生成新 run（向后兼容） |
| `resume=True` | 允许复用已完成产物；`False` 遇已存在 run_id 抛 `RunIdConflictError` |
| `input_snapshot.json` | 输入数据快照（point-in-time），恢复时复用，禁止重拉数据 |
| `env_fingerprint.json` | 环境指纹（7 Agent 模型/温度 + prompt hash）；漂移默认抛 `EnvironmentDriftError`，设 `pipeline.resume_on_drift=true` 可降级 |
| `step{N}.done` | 原子提交标记（提交顺序 json → md → done） |
| `pipeline_state.json` | 终态记录（hold / risk_rejected / executed），已完成 run 直接重建返回 |

**三层上下文架构**（跨 Agent / 跨模型信息传递）：

1. **结构化对象**：信号/评分/方向等经 Pydantic 参数直传（类型安全）
2. **Markdown 落盘**：每步完整报告写 `data/pipeline/{run_id}/step{n}_{name}.md`，跨模型可读全文
3. **SharedMemory 引用**：报告路径以 `SYSTEM_EVENT` 记忆写入，存"摘要 + 文件路径"

**思维链（CoT）传递**：各分析 Agent 报告含 `thinking` 字段（推理摘要），下游辩论 Agent 在 prompt 中可见上游推理过程，报告 md 天然包含推理内容。

---

## 配置说明

### LLM API 配置教程

FinHack Pro 支持所有兼容 OpenAI 格式的 LLM API，包括 OpenAI、SiliconFlow、DeepSeek、智谱 AI 等。

#### 推荐服务商（国内可用）

| 服务商 | 特点 | Base URL | 免费额度 |
|--------|------|----------|----------|
| **SiliconFlow** | 国内直连，延迟低 | `https://api.siliconflow.cn/v1` | 注册即送 14 元 |
| **DeepSeek** | 推理能力强 | `https://api.deepseek.com/v1` | 注册即送 10 元 |
| **智谱 AI** | GLM 系列模型 | `https://open.bigmodel.cn/api/paas/v4` | 新用户免费 |
| **OpenAI** | 原版 GPT | `https://api.openai.com/v1` | 需海外支付 |

#### 配置步骤（以 SiliconFlow 为例）

1. **注册账号**
   - 访问 https://cloud.siliconflow.cn/
   - 使用手机号注册并完成验证

2. **获取 API Key**
   - 登录后进入「API 密钥」页面
   - 点击「创建 API 密钥」
   - 复制生成的 Key（格式：`sk-xxxxxxxx`）

3. **配置到 FinHack**

   **桌面版/WebUI：**
   - 打开「API配置」页面
   - API Key: 粘贴你的 `sk-xxx`
   - Base URL: `https://api.siliconflow.cn/v1`
   - 模型名称: `deepseek-ai/DeepSeek-V3`（或其他可用模型）
   - 点击「测试连接」验证
   - 保存配置

   **配置文件方式（`config/default.yaml`）：**
   ```yaml
   llm:
     provider: "openai"
     openai_api_key: "sk-your-api-key"
     openai_base_url: "https://api.siliconflow.cn/v1"
     model: "deepseek-ai/DeepSeek-V3"
     temperature: 0.7
     max_tokens: 4096
   ```

4. **验证配置**
   ```bash
   # 测试 LLM 连接
   curl -X POST http://localhost:8000/api/config/test-connection \
     -H "Content-Type: application/json" \
     -d '{
       "provider": "openai",
       "api_key": "sk-your-api-key",
       "base_url": "https://api.siliconflow.cn/v1"
     }'
   ```

#### 常用模型推荐

| 模型 | 适用场景 | 价格 |
|------|----------|------|
| `deepseek-ai/DeepSeek-V3` | 综合分析 | 超低价 |
| `deepseek-ai/DeepSeek-R1` | 深度推理 | 低价 |
| `THUDM/glm-4-9b-chat` | 快速响应 | 免费 |
| `Pro/moonshotai/Kimi-K2.6` | 长文本分析 | 中等 |

#### 服务商预置（v2.3.3）

配置页提供 4 家预置服务商 + 自定义，选中自动填充 Base URL 与推荐模型：

| 预置 | Base URL | 默认模型 | 说明 |
|------|----------|----------|------|
| **OrcaRouter** | `https://api.orcarouter.ai/v1` | `orcarouter/auto` | 中转站：一个 Key 通过 model 名切换任意模型 |
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` | 国内低价高性价比 |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o` | 官方端点 |
| 智谱AI | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-plus` | 中文优化 |

> OrcaRouter 为 OpenAI 兼容端点，同一 Key 修改 `model` 名称即可调用不同模型，适合多 Agent 多模型架构。

#### per-Agent 独立配置（v2.3.3）

7 个 Agent 各自可独立设置 provider / API Key / Base URL / 模型名，**留空跟随全局 LLM 配置**——多 Agent 可多模型、多 API 来源：

```yaml
# config/default.yaml
llm:
  provider: "openai"
  openai_api_key: "sk-global"
  openai_base_url: "https://api.deepseek.com/v1"
  model: "deepseek-chat"

agents:                      # per-Agent 覆盖（只写要覆盖的字段）
  market_analyzer:
    model: "gpt-4o-mini"     # 仅覆盖模型，key/base_url 跟随全局
  strategy_generator:
    model: "orcarouter/auto" # 独立 API 来源
    openai_api_key: "sk-orca"
    openai_base_url: "https://api.orcarouter.ai/v1"
```

配置保存后 Agent 系统自动重建，per-Agent 配置立即生效（也可手动调用 `POST /api/config/reload-agents`）。

#### 故障排查

| 问题 | 解决方案 |
|------|----------|
| 连接超时 | 检查网络，国内用户建议使用 SiliconFlow/DeepSeek |
| 401 认证失败 | API Key 错误或已过期，重新生成 |
| 模型不存在 | 检查模型名称拼写，参考服务商文档 |
| 余额不足 | 充值或切换到免费模型 |

### 最小配置（只需 LLM API Key）

```yaml
# config/default.yaml
agents:
  market_analyzer:
    model: "gpt-4o"          # 或其他兼容模型
    temperature: 0.3
  news_analyst:
    model: "gpt-4o"
    temperature: 0.3
  fundamental_analyst:
    model: "gpt-4o"
    temperature: 0.2
  micro_event_monitor:
    model: "gpt-4o"
    temperature: 0.3
  strategy_generator:
    model: "gpt-4o"
    temperature: 0.5
    enable_debate: true       # 启用多空辩论
  risk_manager:
    enabled: true
  trade_executor:
    enabled: true

shared_memory:
  enabled: true
  persist_dir: "./data/memory"
```

### 完整配置

```yaml
system:
  name: "FinHack Pro"
  version: "1.0.0"
  mode: "backtest"           # backtest / paper / live

data:
  storage_type: "csv"
  data_dir: "./data"
  sources:
    - name: "tushare"
      token: "${TUSHARE_TOKEN}"
      priority: 1
    - name: "akshare"        # 免费备选，无需Token
      priority: 2

risk:
  max_position_pct: 0.2      # 单标的最大仓位20%
  max_drawdown: 0.15         # 最大回撤15%
  var_limit: 0.05            # 日VaR限制5%
  max_leverage: 2.0
  daily_loss_limit: 0.03     # 日亏损限制3%

execution:
  algorithm: "twap"          # TWAP / VWAP / iceberg
  slippage_bps: 2
  commission_rate: 0.0003    # 佣金万三
  stamp_tax_rate: 0.001      # 印花税千一

backtest:
  initial_capital: 1000000
  start_date: "2023-01-01"
  end_date: "2024-12-31"
  benchmark: "000300.SH"

# 信号滤波配置
signal_filters:
  enable_high_cost: false    # 是否开启高开销滤波器（Transformer/粒子滤波）
  anomaly_method: "mad"      # 异常检测方法: zscore / iqr / mad
  kama_period: 10
  frama_period: 20
```

---

## 桌面版

FinHack Pro 提供开箱即用的桌面版应用，无需配置开发环境。

### 下载

> 桌面版通过 GitHub Actions 自动构建，前往 [Releases](https://github.com/Docking666/finhack-pro/releases) 页面下载最新版本。

| 平台 | 文件 | 说明 |
|------|------|------|
| Windows | `FinHack-Pro-*-x64-setup.exe` | Windows 64位安装包 |
| macOS (Intel) | `FinHack-Pro-*-x64.dmg` | macOS Intel芯片 |
| macOS (Apple Silicon) | `FinHack-Pro-*-arm64.dmg` | macOS M1/M2/M3芯片 |

### 自动构建

项目已配置 GitHub Actions CI/CD，每次推送代码到 main 分支时自动构建：

1. 进入仓库 **Actions** 页面
2. 选择 **Release Build** 工作流
3. 点击 **Run workflow**
4. 等待构建完成（约15-20分钟）
5. 构建产物会自动上传到 [Releases](https://github.com/Docking666/finhack-pro/releases)

### 功能特点

- 双击启动，无需命令行
- 预置茅台、平安银行等热门标的数据
- 可视化配置界面（4 家服务商预置 + 自定义）
- per-Agent 独立模型/API Key 配置（多模型多来源）
- 一键回测和结果导出
- 7个Agent思考过程实时展示（含多空辩论 + 思维链 CoT）
- 流水线断点恢复（崩溃后自动跳过已完成步骤续跑）
- 策略工坊：AI辅助生成策略和因子 + 云端共享市场

### 首次使用

1. 下载并安装应用
2. 启动后在"API配置"页面选择服务商（OrcaRouter / DeepSeek / OpenAI / 智谱），填入 API Key
3. 可选：为每个 Agent 单独配置模型与 Key
4. 开始体验回测和 Agent 分析

---

## 常见问题

### Q1: 必须配置 Tushare Token 吗？

**不需要。** 系统默认使用 AKShare 免费数据源，无需任何配置。Tushare 是可选的高级数据源，提供更丰富的数据。

### Q2: 必须编译 Rust 吗？

**不需要。** Python 纯模式可以独立运行所有智能体和策略功能。Rust 核心层是可选的性能增强，适合需要极致回测速度的场景。

### Q3: LLM API 费用如何？

- 每次完整分析流水线约消耗 8000-15000 tokens（7个Agent + 多空辩论）
- 使用 GPT-4o 每次分析约 $0.05-0.10
- 建议设置预算限制或使用本地模型（如 Ollama + Qwen）

### Q4: 如何使用本地 LLM 替代 OpenAI？

```yaml
agents:
  market_analyzer:
    model: "http://localhost:11434/v1/qwen2.5"  # Ollama 本地模型
    temperature: 0.3
```

或设置环境变量：
```bash
export OPENAI_API_BASE=http://localhost:11434/v1
export OPENAI_API_KEY=ollama  # Ollama 不需要真实Key
```

### Q5: 如何接入实盘交易？

目前支持模拟交易，实盘接口需要：
1. 开通券商 API（如中泰XTP、迅投QMT）
2. 在 `execution` 模块实现对应接口
3. 配置 `mode: live` 并设置风控参数

### Q6: 如何调试智能体？

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# 查看共享记忆
stats = await coordinator.get_memory_stats()
print(stats)

# 查看工具调用日志
tool_stats = coordinator.get_tool_stats()
print(tool_stats)
```

### Q7: 流水线中断后如何续跑？（v2.3.3）

使用相同 `run_id` 重新调用即可，系统自动跳过已完成步骤：

```python
# 首次运行后中断 → 重跑同 run_id
result = await coordinator.run_analysis_pipeline(
    symbol="600519.SH",
    run_id="my_run_001",
    resume=True,
)
```

- 若提示 `EnvironmentDriftError`：检测到模型/温度/prompt 变更，无法安全续跑——改用新 run_id 或设 `pipeline.resume_on_drift: true`
- 若提示 `RunIdConflictError`：run_id 已存在且 `resume=False`——传 `resume=True` 续跑
- 断点恢复**只跳过已完成步骤**，绝不在 LLM 调用中途续算（保证结果可复现）

---

## 贡献指南

欢迎提交 Issue 和 PR！

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feature/my-feature`
3. 提交更改：`git commit -am 'Add some feature'`
4. 推送分支：`git push origin feature/my-feature`
5. 提交 Pull Request

---

## 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件

---

## 致谢

- [FinHack](https://github.com/FinHackCN/finhack) - 原版 FinHack 框架
- [Barter](https://github.com/barter-rs/barter-rs) - Rust 量化交易框架参考
- [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) - 架构设计参考

---

## 策略工坊

策略工坊是 FinHack Pro 的低代码策略开发平台，大幅降低量化策略和因子的开发门槛。

### AI辅助生成

用自然语言描述你的交易想法，AI自动生成可运行的策略代码：

```
用户输入: "当RSI低于30且MACD金叉时买入，RSI高于70且死叉时卖出，适合A股短线交易"
AI输出:   完整的Python策略类代码，包含参数配置、入场/出场逻辑、风控规则
```

**支持的生成类型：**
- 策略生成 - 描述交易逻辑，生成完整策略代码
- 因子生成 - 描述因子逻辑，生成因子计算函数
- 支持A股/港股/美股市场
- 支持短线/中线/长线风格
- 自动代码验证和语法检查

> **因子生成即检验（2026-12）**：因子生成后默认同步计算 **Rank IC / ICIR / t 值 /
> 分层单调性**（在线 MCP 面板，48 只蓝筹 × 2 年，带内存缓存避免重复消耗额度），
> 结果直接展示在生成卡片上，未通过会明确标注。可用 `evaluate=false` 关闭。
> 独立复检入口 `POST /api/strategy/factors/evaluate` 可对任意因子代码复测。
> 注意：实测 25 个候选/内置因子**无一通过 ICIR≥0.3**（见 `docs/FACTOR_RESEARCH.md`），
> 所以这个数字大概率难看 —— 这是诚实的检验，不是 bug。系统提示已禁止生成代码用
> `0` 表示"数据不足"（会污染 IC），必须返回 `None`。

### 策略模板库

内置6个经典策略模板，开箱即用：

| 策略 | 类型 | 难度 | 说明 |
|------|------|------|------|
| Dual Thrust 突破 | 趋势跟踪 | ⭐⭐ | 经典N日突破策略 |
| RSI 均值回归 | 均值回归 | ⭐⭐ | 超买超卖反转策略 |
| MACD 金叉死叉 | 趋势跟踪 | ⭐ | 最经典的趋势策略 |
| 布林带突破 | 波动率 | ⭐⭐ | 基于布林带通道的突破 |
| 动量轮动 | 多因子 | ⭐⭐⭐ | 多标的动量排名轮动 |
| 海龟交易法则 | 趋势跟踪 | ⭐⭐⭐ | ATR动态止损+金字塔加仓 |

### 可视化因子编辑器

无需编写代码，通过表单配置即可创建自定义因子：

1. 设置因子名称和类别
2. 添加输入参数（如周期、阈值等）
3. 输入计算公式（如 `bars[-1].close / bars[-21].close - 1`）
4. 添加过滤条件（如 `volume > avg_volume * 1.5`）
5. 一键生成Python因子代码

---

**免责声明**：本系统仅供学习和研究使用，不构成投资建议。量化交易有风险，入市需谨慎。
