"""基于参与率（Participation Rate, PR）的流动性测算框架。

为什么需要这一层
----------------
回测里最容易自欺的一句话是"按开盘价全部成交"。真实约束是**你只能吃到当日
成交量的一部分**，而且吃得越多、价格推得越远。本项目已有 ``ExecutionGate``
负责涨跌停/停牌/T+1/整手，但冲击成本用的是 ``slippage*(1+sqrt(pr)*2)``
这种 ad-hoc 形式，且没有熔断与拆单。本模块补三件事：

1. **动态参与率熔断** —— 需求 PR 超过硬阈值时直接拒绝，而不是"缩小一点继续买"；
   市场整体流动性枯竭（全市场 ADV 处于自身历史低分位）时暂停开新仓。
2. **算法拆单** —— 大单按 PR 上限切到多日执行（TWAP），未完成部分顺延；
   顺延有上限，超时未成交则放弃，不无限挂着。
3. **冲击成本动态惩罚** —— 平方根定律 ``impact = η·σ·sqrt(PR)``，
   σ 用标的自身上下文波动率，PR 越高惩罚非线性上升。

口径约定
--------
- ``PR = 当日成交金额 / 日均成交额(ADV)``。用金额而非股数：拆股/低价股用股数
  会失真，金额口径跨标的可比。
- ADV 用**过去 N 日**（默认 20）滚动均值，不含未来。停牌日按 0 计入，
  这会让复牌后的容量估计偏保守——这是对的。
- 所有成本以 **基点(bp)** 返回，1bp = 0.01%。

引用关系
--------
``backtest/execution.py`` 负责制度性约束（涨跌停价、整手、T+1）；
本模块负责**容量与成本**。两者互补，不互相覆盖。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)

#: 平方根冲击的经验系数。0.5-1.0 是文献常见区间，取 0.6 偏中性。
DEFAULT_IMPACT_COEF = 0.6
#: 单日参与率硬上限。超过这个比例，市场冲击已经不是"成本"而是"事件"。
DEFAULT_HARD_PR = 0.25


@dataclass
class LiquidityConfig:
    """流动性约束参数。默认值按 A 股中小盘的实际体验取，偏保守。"""

    adv_window: int = 20              #: ADV 滚动窗口（交易日）
    #: 单票单日参与率上限（软约束）：超过部分顺延到下一日
    max_pr: float = 0.10
    #: 单票单日参与率硬上限（熔断）：超过直接拒绝，不顺延
    hard_pr: float = DEFAULT_HARD_PR
    #: 组合层面单日参与率上限：所有买单金额之和 / 组合 ADV 之和
    portfolio_max_pr: float = 0.15
    #: 平方根冲击系数 η
    impact_coef: float = DEFAULT_IMPACT_COEF
    #: 买卖价差（bp，单边）
    spread_bp: float = 5.0
    #: 冲击成本封顶（bp），防止极端 PR 把成本算成天文数字
    max_impact_bp: float = 300.0
    #: 拆单最大天数：超过仍未成交则放弃剩余部分
    schedule_days: int = 3
    #: 单笔最小成交金额（元），低于此不下单（避免碎单）
    min_fill_amount: float = 10_000.0
    #: 市场流动性枯竭判定：全市场成交额 / 其自身滚动均值 低于此比例
    halt_ratio: float = 0.60
    market_regime_window: int = 60
    #: 熔断触发后暂停开新仓的交易日数
    halt_cooldown_days: int = 5


@dataclass
class LiquiditySnapshot:
    """单只标的在某日的流动性快照。"""

    symbol: str
    adv_amount: float = 0.0     #: 日均成交额（元）
    adv_shares: float = 0.0     #: 日均成交量（股）
    sigma_daily: float = 0.0    #: 日收益率标准差
    last_amount: float = 0.0    #: 当日成交额（元）

    @property
    def tradable_amount(self) -> float:
        return self.adv_amount

    def capacity(self, max_pr: float) -> float:
        """在给定参与率上限下，单日可成交金额。"""
        return max(0.0, self.adv_amount * max_pr)

    def pr_of(self, amount: float) -> float:
        """某笔金额对应的参与率。ADV 为 0 时返回 inf（不可交易）。"""
        if self.adv_amount <= 0:
            return float("inf") if amount > 0 else 0.0
        return amount / self.adv_amount


@dataclass
class OrderPlan:
    """拆单计划：把一个目标金额切成若干日。"""

    symbol: str
    side: str                     #: buy / sell
    total_amount: float
    slices: List[float] = field(default_factory=list)  #: 每日可执行金额
    rejected_reason: str = ""

    @property
    def scheduled(self) -> float:
        return float(sum(self.slices))

    @property
    def deferred(self) -> float:
        return max(0.0, self.total_amount - self.scheduled)


class LiquidityModel:
    """PR 测算 + 成本 + 容量。所有方法都是纯函数式的（无状态），便于单测。"""

    def __init__(self, config: Optional[LiquidityConfig] = None) -> None:
        self.config = config or LiquidityConfig()

    # ------------------------------------------------------------------
    # 指标
    # ------------------------------------------------------------------
    def advance(self, df: pd.DataFrame) -> pd.DataFrame:
        """预计算每只标的的 ADV / 波动率序列（一次性，避免逐日重算）。

        缺列（不同数据源字段不一致，腾讯端点就没有 volume）时按 NaN 处理，
        后续容量会判为 0 而不是抛异常 —— **缺数据要显式表现为"不可交易"**，
        不能让整个回测崩掉，也不能静默当成有流动性。
        """
        out = pd.DataFrame(index=df.index)

        def _col(name: str) -> pd.Series:
            if name in df.columns:
                return pd.to_numeric(df[name], errors="coerce")
            return pd.Series(np.nan, index=df.index, dtype=float)

        amt = _col("amount")
        vol = _col("volume")
        close = _col("close")
        w = max(1, int(self.config.adv_window))
        # min_periods 取窗口一半：新上市标的不要一上来就判"不可交易"，
        # 但样本不足时容量会被高估，所以这里用较严的半个窗口。
        out["adv_amount"] = amt.rolling(w, min_periods=max(3, w // 2)).mean()
        out["adv_shares"] = vol.rolling(w, min_periods=max(3, w // 2)).mean()
        rets = close.pct_change()
        out["sigma_daily"] = rets.rolling(w, min_periods=max(3, w // 2)).std()
        out["last_amount"] = amt
        return out

    def snapshot(self, symbol: str, row: pd.Series) -> LiquiditySnapshot:
        def _f(key: str) -> float:
            v = row.get(key)
            return float(v) if v is not None and np.isfinite(v) else 0.0

        return LiquiditySnapshot(
            symbol=symbol,
            adv_amount=_f("adv_amount"),
            adv_shares=_f("adv_shares"),
            sigma_daily=_f("sigma_daily"),
            last_amount=_f("last_amount"),
        )

    # ------------------------------------------------------------------
    # 成本
    # ------------------------------------------------------------------
    def impact_bp(self, pr: float, sigma_daily: float) -> float:
        """平方根冲击成本（bp，单边）。

        ``impact = η · σ · sqrt(PR)``，σ 为日波动率（小数），结果转 bp。
        PR≤0 或 σ 缺失时返回 0 —— **不编造惩罚**。
        """
        cfg = self.config
        if pr <= 0 or not np.isfinite(pr):
            return 0.0
        if not np.isfinite(sigma_daily) or sigma_daily <= 0:
            return 0.0
        raw = cfg.impact_coef * sigma_daily * math.sqrt(min(pr, 1.0)) * 1e4
        return float(min(raw, cfg.max_impact_bp))

    def cost_bp(self, pr: float, sigma_daily: float) -> float:
        """总交易成本（bp，单边）= 冲击 + 价差。佣金/印花税在组合层另计。"""
        return self.impact_bp(pr, sigma_daily) + self.config.spread_bp

    def cost_rate(self, amount: float, snap: LiquiditySnapshot) -> float:
        """按成交金额算单边成本比例（可直接乘以金额）。"""
        pr = snap.pr_of(amount)
        if not np.isfinite(pr):
            return float("inf")
        return self.cost_bp(pr, snap.sigma_daily) / 1e4

    # ------------------------------------------------------------------
    # 容量与拆单
    # ------------------------------------------------------------------
    def plan_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        snap: LiquiditySnapshot,
        *,
        days: Optional[int] = None,
    ) -> OrderPlan:
        """把一个目标金额切成多日可执行计划。

        规则（按顺序）：
        1. ADV 为 0 或金额为 0 → 拒绝
        2. 总 PR = amount / ADV > hard_pr × days → 拒绝（整单都吃不下，拆也没用）
        3. 每日上限 = ADV × max_pr，按 TWAP 均匀切
        4. 切不满的天数留空，剩余记入 ``deferred``
        """
        cfg = self.config
        plan = OrderPlan(symbol=symbol, side=side, total_amount=float(max(0.0, amount)))
        if plan.total_amount <= 0:
            plan.rejected_reason = "zero_amount"
            return plan
        if snap.adv_amount <= 0:
            plan.rejected_reason = "no_liquidity"
            return plan

        horizon = max(1, int(days if days is not None else cfg.schedule_days))
        total_pr = plan.total_amount / snap.adv_amount
        # 硬熔断：即便拆到 horizon 天也装不下 → 直接放弃，
        # 而不是"能买多少买多少"（那会让回测在极端不流动的票上产生虚假收益）
        if total_pr > cfg.hard_pr * horizon:
            plan.rejected_reason = (
                f"pr_circuit_breaker: 总PR={total_pr:.1%} > "
                f"硬上限 {cfg.hard_pr:.0%}×{horizon}日"
            )
            return plan

        per_day_cap = min(snap.adv_amount * cfg.max_pr, plan.total_amount / horizon)
        if per_day_cap < cfg.min_fill_amount:
            plan.rejected_reason = (
                f"below_min_fill: 单日容量 {per_day_cap:.0f} < {cfg.min_fill_amount:.0f}"
            )
            return plan

        remain = plan.total_amount
        for _ in range(horizon):
            if remain <= 0:
                break
            take = min(per_day_cap, remain)
            if take < cfg.min_fill_amount:
                break
            plan.slices.append(float(take))
            remain -= take
        return plan


class MarketRegimeBreaker:
    """市场级流动性熔断器（有状态，按日推进）。

    判定：**当日全市场成交额 / 其自身滚动均值** 低于 ``halt_ratio``（默认 0.6）
    时，认为流动性枯竭，暂停开新仓 ``halt_cooldown_days`` 个交易日。

    为什么用"相对水位"而不是"历史分位"：成交额有长期水平漂移（2020 年日均
    万亿、2024 年可能只有七千亿），按绝对分位判会把整段低水位时期都判成熔断
    ——实测 1212 个交易日里误熔断 466 天，直接把策略掐死。相对水位只捕捉
    **骤降**，不惩罚趋势。

    为什么用成交额而不是指数涨跌：崩盘当天成交额往往放大，但那是**抛售驱动的
    流动性**，买方实际吃不到；成交额相对萎缩才是真正的"没人接盘"。
    """

    def __init__(self, config: Optional[LiquidityConfig] = None) -> None:
        self.config = config or LiquidityConfig()
        self._history: List[float] = []
        self._cooldown = 0
        self.halt_days: List[Any] = []

    def update(self, day: Any, market_adv: float) -> bool:
        """推进一天，返回今日是否允许开新仓。"""
        cfg = self.config
        value = float(market_adv) if np.isfinite(market_adv) else 0.0
        self._history.append(value)

        if self._cooldown > 0:
            self._cooldown -= 1
            self.halt_days.append(day)
            return False

        window = self._history[-cfg.market_regime_window :]
        if len(window) < max(10, cfg.market_regime_window // 3):
            return True  # 样本不足不熔断（宁可放过，不可误杀）
        mean = float(np.mean(window))
        if mean > 0 and value < mean * cfg.halt_ratio:
            self._cooldown = cfg.halt_cooldown_days
            self.halt_days.append(day)
            logger.debug(
                f"流动性熔断触发: {day} 成交额={value:,.0f} < {mean:,.0f}×{cfg.halt_ratio}"
            )
            return False
        return True


class LiquidityReport:
    """一次组合的流动性体检结果（不改仓位，只出报告）。"""

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def add(self, **kw: Any) -> None:
        self.rows.append(kw)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def summary(self) -> Dict[str, Any]:
        if not self.rows:
            return {"positions": 0}
        df = self.to_frame()
        breach = df[df["pr"] > self._max_pr] if "pr" in df else df.iloc[0:0]
        return {
            "positions": int(len(df)),
            "total_amount": round(float(df["amount"].sum()), 2),
            "weighted_pr": round(
                float((df["pr"] * df["amount"]).sum() / max(df["amount"].sum(), 1e-9)), 4
            ),
            "max_pr": round(float(df["pr"].max()), 4),
            "breach_count": int(len(breach)),
            "breach_symbols": breach["symbol"].head(10).tolist() if len(breach) else [],
            "est_cost_bp": round(float((df["cost_bp"] * df["amount"]).sum()
                                       / max(df["amount"].sum(), 1e-9)), 2),
            "days_to_clear": round(float(df["days_to_clear"].max()), 1)
            if "days_to_clear" in df
            else None,
        }

    _max_pr: float = 0.10


def check_portfolio_liquidity(
    holdings: Dict[str, float],
    snapshots: Dict[str, LiquiditySnapshot],
    model: LiquidityModel,
    *,
    max_pr: Optional[float] = None,
) -> LiquidityReport:
    """对一组目标持仓做流动性体检。

    ``holdings`` 为 ``{symbol: 目标金额}``。缺快照的标的记为 ``no_liquidity``，
    **不跳过**——看不见的风险比看得见的大。
    """
    cfg = model.config
    cap_pr = max_pr if max_pr is not None else cfg.max_pr
    report = LiquidityReport()
    report._max_pr = cap_pr

    for sym, amount in holdings.items():
        snap = snapshots.get(sym)
        if snap is None or snap.adv_amount <= 0:
            report.add(
                symbol=sym, amount=round(float(amount), 2), pr=float("inf"),
                cost_bp=float("inf"), days_to_clear=float("inf"),
                status="no_liquidity",
            )
            continue
        pr = snap.pr_of(amount)
        days = math.ceil(pr / cap_pr) if cap_pr > 0 else float("inf")
        report.add(
            symbol=sym,
            amount=round(float(amount), 2),
            adv_amount=round(snap.adv_amount, 2),
            pr=round(pr, 4),
            cost_bp=round(model.cost_bp(pr, snap.sigma_daily), 2),
            days_to_clear=days,
            status="ok" if pr <= cap_pr else "pr_breach",
        )
    return report


__all__ = [
    "LiquidityConfig",
    "LiquiditySnapshot",
    "LiquidityModel",
    "OrderPlan",
    "MarketRegimeBreaker",
    "LiquidityReport",
    "check_portfolio_liquidity",
    "DEFAULT_IMPACT_COEF",
    "DEFAULT_HARD_PR",
]
