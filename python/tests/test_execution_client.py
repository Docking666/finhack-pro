"""执行客户端契约的测试。

P0 的核心不是"再多一个券商适配器"，而是**同一份策略在回测与实盘上行为一致**。
要证明这件事，先证明两件更基础的事：

1. ``BacktestExecutionClient`` 与直接调用 ``ExecutionGate`` 的结果**逐字段相同**
   （包装层不能改变撮合语义，否则回测结果会悄悄漂移）
2. ``BrokerExecutionClient`` 在 ``dry_run=True`` 下**绝不下单**，且券商异常
   必须显式失败而不是吞掉
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import pytest

from finhack_pro.execution.client import (
    BacktestExecutionClient,
    BrokerExecutionClient,
    ExecutionClient,
    ExecutionReport,
    Fill,
)


# ---------------------------------------------------------------- 测试替身
@dataclass
class _Bar:
    symbol: str = "600519"
    datetime: Any = None
    open: float = 100.0
    high: float = 101.0
    low: float = 99.0
    close: float = 100.0
    volume: float = 1_000_000.0
    amount: float = 1e8
    extra: Optional[Dict[str, Any]] = None


class _GateResult:
    def __init__(self, executed=True, price=100.0, volume=100, reason="", note=""):
        self.executed = executed
        self.fill_price = price
        self.fill_volume = volume
        self.slippage_used = 0.0005
        self.reject_reason = reason
        self.note = note


class _FakeGate:
    """按输入直接回放的假闸门，用于验证包装层不改写字段。"""

    def __init__(self, result: _GateResult):
        self.result = result
        self.calls = []

    def check_and_fill(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class _FakeAdapter:
    def __init__(self, raise_on_submit: bool = False):
        self.orders = []
        self.raise_on_submit = raise_on_submit

    def submit_order(self, **kwargs):
        if self.raise_on_submit:
            raise ConnectionError("券商连接失败")
        self.orders.append(kwargs)
        return "ORD-001"

    def get_account(self):
        return type("Acct", (), {"total_asset": 1_234_567.0})()


# ---------------------------------------------------------------- 回测客户端
class TestBacktestClient:
    def test_passes_through_execution_gate_fields(self):
        gate = _FakeGate(_GateResult(price=101.25, volume=300, note="T+1"))
        client = BacktestExecutionClient(gate)
        report = client.submit(
            symbol="600519", side="buy", volume=300, bar=_Bar(),
            position={"volume": 0}, cash=1e6, price=100.0,
        )
        assert isinstance(report, ExecutionReport)
        assert report.accepted is True
        f = report.fills[0]
        assert f.price == 101.25 and f.volume == 300
        assert f.side == "buy" and f.reason == "T+1"
        # 传给闸门的撮合价必须是调用方指定的，不能被改写成 bar.close
        assert gate.calls[0]["fill_price"] == 100.0

    def test_rejection_reason_preserved(self):
        gate = _FakeGate(_GateResult(executed=False, reason="limit_up"))
        client = BacktestExecutionClient(gate)
        report = client.submit(
            symbol="600519", side="buy", volume=100, bar=_Bar(),
            position={"volume": 0}, cash=1e6,
        )
        assert report.accepted is False
        assert report.rejected_reason == "limit_up"

    def test_cost_model_applied(self):
        from finhack_pro.backtest.costs import CostModel

        gate = _FakeGate(_GateResult(price=10.0, volume=1000))
        client = BacktestExecutionClient(gate, CostModel.from_rates(commission_rate=0.0003))
        report = client.submit(
            symbol="000001", side="buy", volume=1000, bar=_Bar(),
            position={"volume": 0}, cash=1e6,
        )
        f = report.fills[0]
        assert f.commission > 0
        assert f.tax == 0  # 买入不收印花税

    def test_sell_pays_stamp_tax(self):
        from finhack_pro.backtest.costs import CostModel

        gate = _FakeGate(_GateResult(price=10.0, volume=1000))
        client = BacktestExecutionClient(gate, CostModel.from_rates(commission_rate=0.0003))
        report = client.submit(
            symbol="000001", side="sell", volume=1000, bar=_Bar(),
            position={"volume": 1000}, cash=1e6,
        )
        assert report.fills[0].tax > 0


# ---------------------------------------------------------------- 实盘客户端
class TestBrokerClient:
    def test_dry_run_never_places_order(self):
        adapter = _FakeAdapter()
        client = BrokerExecutionClient(adapter)  # 默认 dry_run=True
        report = client.submit(
            symbol="600519", side="buy", volume=100, bar=_Bar(),
            position={"volume": 0}, cash=1e6,
        )
        assert report.accepted is False
        assert report.rejected_reason == "dry_run"
        assert adapter.orders == [], "dry_run 下不得向券商发送任何订单"

    def test_live_mode_submits_order(self):
        adapter = _FakeAdapter()
        client = BrokerExecutionClient(adapter, dry_run=False)
        report = client.submit(
            symbol="600519", side="buy", volume=100, bar=_Bar(),
            position={"volume": 0}, cash=1e6,
        )
        assert adapter.orders and adapter.orders[0]["symbol"] == "600519"
        # 实盘成交是异步的：接受委托 ≠ 成交，不能伪造 fills
        assert report.fills == []
        assert report.accepted_volume == 100

    def test_broker_error_is_explicit(self):
        client = BrokerExecutionClient(_FakeAdapter(raise_on_submit=True), dry_run=False)
        report = client.submit(
            symbol="600519", side="buy", volume=100, bar=_Bar(),
            position={"volume": 0}, cash=1e6,
        )
        assert report.accepted is False
        assert "broker_error" in report.rejected_reason

    def test_account_equity_from_broker(self):
        client = BrokerExecutionClient(_FakeAdapter())
        assert client.account_equity(_Bar()) == pytest.approx(1_234_567.0)

    def test_account_error_returns_nan_not_zero(self):
        """查不到账户时返回 NaN，不能返回 0（0 会被当成"没钱"从而阻断交易）。"""
        class _Broken(_FakeAdapter):
            def get_account(self):
                raise RuntimeError("查询超时")

        client = BrokerExecutionClient(_Broken())
        import math

        assert math.isnan(client.account_equity(_Bar()))


# ---------------------------------------------------------------- 协议一致性
class TestProtocol:
    def test_both_clients_satisfy_protocol(self):
        assert isinstance(BacktestExecutionClient(_FakeGate(_GateResult())), ExecutionClient)
        assert isinstance(BrokerExecutionClient(_FakeAdapter()), ExecutionClient)

    def test_fill_amount_and_cost(self):
        f = Fill(symbol="X", datetime=None, side="buy", price=10.0,
                 volume=100, commission=0.3, tax=0.0)
        assert f.amount == 1000.0
        assert f.cost == pytest.approx(0.3)
