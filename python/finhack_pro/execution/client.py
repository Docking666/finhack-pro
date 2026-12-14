"""统一执行客户端：让回测与实盘走**同一条策略代码路径**。

为什么需要这一层
----------------
现状是两套流程：

- 回测：``BacktestRunner`` → ``ExecutionGate``（涨跌停/停牌/T+1/整手/成本）
- 实盘：``LiveTrader`` → ``BrokerAdapter``（QMT / PTrade / Paper）

两套流程各自维护撮合与记账，于是出现三个必然问题：

1. **同一份策略在两条路径上行为不同**：回测里能成交的单，实盘可能被拒（或反之），
   差异无法归因，回测可信度无从谈起。
2. ``LiveTrader._trading_loop`` 只做随机走价 + 回调，**根本不驱动 ``BaseStrategy.on_bar``**
   —— 实盘跑的不是回测里那个策略。
3. 适配器层（QMT 629 行、PTrade 521 行）只被数据模型测试覆盖，没有一条
   从信号到成交的集成测试。

本模块的做法：定义 ``ExecutionClient`` 协议，把"撮合与记账"抽成可替换实现，
策略与驱动只依赖协议。

- ``BacktestExecutionClient``：包 ``ExecutionGate``，复用已有的制度约束
- ``BrokerExecutionClient``：包 ``BrokerAdapter``，实盘/模拟券商
- 两者共享同一个 ``StrategyRunner``，策略代码零修改

安全边界
--------
实盘客户端默认 ``dry_run=True``：只记录不下单。要真正发单必须显式关闭，
并由 ``RiskGate`` 检查。这不是"防止误操作"的口号，是代码里的默认值。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

import pandas as pd

from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Fill:
    """一次成交。字段与 ``backtest.execution.FillResult`` 保持同构。"""

    symbol: str
    datetime: Any
    side: str                 #: buy / sell
    price: float
    volume: int
    commission: float = 0.0
    tax: float = 0.0
    slippage: float = 0.0
    reason: str = ""

    @property
    def amount(self) -> float:
        return float(self.price * self.volume)

    @property
    def cost(self) -> float:
        return float(self.commission + self.tax)


@dataclass
class ExecutionReport:
    """一次提交的结果。被拒也是结果，必须显式返回原因。"""

    fills: List[Fill] = field(default_factory=list)
    rejected_reason: str = ""
    accepted_volume: int = 0

    @property
    def accepted(self) -> bool:
        return bool(self.fills)


@runtime_checkable
class ExecutionClient(Protocol):
    """撮合客户端的唯一契约。回测与实盘都实现它。"""

    name: str

    def submit(
        self,
        *,
        symbol: str,
        side: str,
        volume: int,
        bar: Any,
        position: Dict[str, Any],
        cash: float,
        price: Optional[float] = None,
    ) -> ExecutionReport:
        """提交一笔委托，返回成交或拒绝原因。"""
        ...

    def account_equity(self, bar: Any) -> float:
        """当前总权益（用于仓位计算）。"""
        ...


class BacktestExecutionClient:
    """回测撮合：直接复用 ``ExecutionGate``，不另写一套规则。

    ``price`` 传下一根 bar 的开盘价即为 T+1 成交；不传则回落到 bar.close
    （等价于当根收盘成交，属于未来函数，只在做简化实验时使用）。
    """

    name = "backtest"

    def __init__(self, gate: Any, cost_model: Any = None) -> None:
        self._gate = gate
        self._cost = cost_model

    def submit(
        self,
        *,
        symbol: str,
        side: str,
        volume: int,
        bar: Any,
        position: Dict[str, Any],
        cash: float,
        price: Optional[float] = None,
    ) -> ExecutionReport:
        from finhack_pro.strategies.base import Signal, SignalDirection

        direction = (
            SignalDirection.BUY if side.lower() == "buy" else SignalDirection.SELL
        )
        signal = Signal(
            symbol=symbol,
            direction=direction,
            price=float(price if price is not None else bar.close),
            volume=int(volume),
        )
        result = self._gate.check_and_fill(
            bar=bar,
            signal=signal,
            position=position,
            cash=cash,
            direction=direction,
            fill_price=price,
        )
        if not result.executed:
            return ExecutionReport(rejected_reason=result.reject_reason or "rejected")

        fill = Fill(
            symbol=symbol,
            datetime=getattr(bar, "datetime", None),
            side=side.lower(),
            price=float(result.fill_price),
            volume=int(result.fill_volume),
            slippage=float(result.slippage_used or 0.0),
            reason=result.note or "",
        )
        if self._cost is not None:
            # CostModel 的接口是 buy/sell(notional)，不是 calculate(price, volume)
            notional = fill.price * fill.volume
            fee = (
                self._cost.buy(notional)
                if direction == SignalDirection.BUY
                else self._cost.sell(notional, on_date=getattr(bar, "datetime", None))
            )
            fill.commission = float(getattr(fee, "commission", 0.0))
            fill.tax = float(getattr(fee, "stamp_tax", 0.0))
        return ExecutionReport(fills=[fill], accepted_volume=fill.volume)

    def account_equity(self, bar: Any) -> float:
        # 回测里权益由引擎维护，客户端不需要知道
        return float("nan")


class BrokerExecutionClient:
    """实盘/模拟券商撮合：把信号翻译成 ``BrokerAdapter.submit_order``。

    ``dry_run`` 默认 True —— **只记录不下单**。要真正发单必须显式传 False，
    且调用方应已通过风控闸（``RiskGate``）。默认值是安全边界，不是注释。
    """

    name = "broker"

    def __init__(self, adapter: Any, *, dry_run: bool = True) -> None:
        self._adapter = adapter
        self._dry_run = dry_run

    def submit(
        self,
        *,
        symbol: str,
        side: str,
        volume: int,
        bar: Any,
        position: Dict[str, Any],
        cash: float,
        price: Optional[float] = None,
    ) -> ExecutionReport:
        px = float(price if price is not None else bar.close)
        if self._dry_run:
            logger.info(
                f"[dry_run] 拒绝真实下单: {side} {symbol} {volume}@{px:.3f} "
                f"（dry_run=True，仅记录）"
            )
            return ExecutionReport(rejected_reason="dry_run")

        try:
            order_id = self._adapter.submit_order(
                symbol=symbol,
                direction=side.upper(),
                price=px,
                volume=int(volume),
            )
        except Exception as e:  # 券商接口异常必须显式失败，不吞
            logger.error(f"券商下单失败: {e}")
            return ExecutionReport(rejected_reason=f"broker_error:{e}")

        # 实盘成交是异步回调，这里不伪造成交
        return ExecutionReport(
            fills=[],
            accepted_volume=int(volume),
            rejected_reason="" if order_id else "no_order_id",
        )

    def account_equity(self, bar: Any) -> float:
        try:
            acct = self._adapter.get_account()
            return float(getattr(acct, "total_asset", 0.0) or 0.0)
        except Exception as e:
            logger.warning(f"查询账户失败，返回 NaN: {e}")
            return float("nan")


__all__ = [
    "Fill",
    "ExecutionReport",
    "ExecutionClient",
    "BacktestExecutionClient",
    "BrokerExecutionClient",
]
