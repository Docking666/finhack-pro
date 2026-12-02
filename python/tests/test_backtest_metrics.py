"""回测绩效指标口径回归测试。

这三个 bug 的共同特征是「测试全绿但数字是假的」，所以断言必须钉在**数值**上，
而不是「函数能跑通」：

1. 胜率曾用 `value > 0` 判盈亏（value 是成交金额，恒为正）→ 恒等于 100%；
2. 盈亏比从未被赋值 → 恒等于 0；
3. Sortino 分母已年化（×√252）又整体乘一次 √252 → 被缩小 252 倍。

任何一条回归都会让整份绩效报告失去意义，因此单独成文件、单独看住。
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from finhack_pro.backtest.portfolio import (
    PortfolioBacktestConfig,
    PortfolioEngine,
    _match_closed_trades,
)
from finhack_pro.webui.models import BacktestRequest, BacktestStatus
from finhack_pro.webui.services import BacktestService, _calc_sortino


def _trade(symbol: str, side: str, shares: float, price: float, commission: float = 0.0) -> dict:
    """构造与 _rebalance 输出同构的交易记录。"""
    return {
        "symbol": symbol,
        "side": side,
        "shares": shares,
        "price": price,
        "value": shares * price,
        "commission": commission,
    }


class TestClosedTradeMatching:
    """FIFO 买卖配对：胜率/盈亏比必须来自已实现盈亏。"""

    def test_one_win_one_loss_gives_half_win_rate(self):
        trades = [
            _trade("A", "buy", 100, 10.0),
            _trade("A", "sell", 100, 12.0),   # +200
            _trade("B", "buy", 100, 10.0),
            _trade("B", "sell", 100, 8.0),    # -200
        ]
        win_rate, plr, closed = _match_closed_trades(trades)

        assert closed == 2
        assert win_rate == pytest.approx(0.5)
        assert plr == pytest.approx(1.0)
        # 关键回归断言：旧实现 (value>0) 会让这两个值分别是 1.0 和 0.0
        assert win_rate != 1.0
        assert plr != 0.0

    def test_unrealized_position_not_counted(self):
        """只有买入、尚未卖出 → 没有平仓样本，胜率不得凭空变成 100%。"""
        trades = [_trade("A", "buy", 100, 10.0)]
        win_rate, plr, closed = _match_closed_trades(trades)

        assert closed == 0
        assert win_rate == 0.0
        assert plr == 0.0

    def test_fifo_matches_oldest_lot_first(self):
        """两笔买入价不同，卖出必须按先进先出配对，盈亏应为 0（10+20 vs 15+15）。"""
        trades = [
            _trade("A", "buy", 100, 10.0),
            _trade("A", "buy", 100, 20.0),
            _trade("A", "sell", 100, 15.0),
            _trade("A", "sell", 100, 15.0),
        ]
        win_rate, plr, closed = _match_closed_trades(trades)

        assert closed == 2
        # 第一笔 +500（15-10），第二笔 -500（15-20）
        assert win_rate == pytest.approx(0.5)
        assert plr == pytest.approx(1.0)

    def test_partial_fill_keeps_remaining_lot(self):
        """部分卖出后剩余持仓仍不计入平仓，后续卖出继续按同一 lot 配对。"""
        trades = [
            _trade("A", "buy", 200, 10.0),
            _trade("A", "sell", 100, 11.0),   # 已实现 +100
            _trade("A", "sell", 100, 9.0),    # 已实现 -100
        ]
        win_rate, plr, closed = _match_closed_trades(trades)

        assert closed == 2
        assert win_rate == pytest.approx(0.5)
        assert plr == pytest.approx(1.0)

    def test_commission_enters_cost(self):
        """佣金必须计入成本：毛价打平时有费用就应记为亏损，而不是胜。"""
        trades = [
            _trade("A", "buy", 100, 10.0, commission=5.0),
            _trade("A", "sell", 100, 10.0, commission=5.0),
        ]
        win_rate, _, closed = _match_closed_trades(trades)

        assert closed == 1
        assert win_rate == 0.0, "含费用打平/亏损不得算作盈利笔"

    def test_sell_without_matching_buy_is_ignored(self):
        """卖出多于买入（数据异常）时不臆造盈亏，只统计可配对部分。"""
        trades = [_trade("A", "sell", 100, 10.0)]
        win_rate, plr, closed = _match_closed_trades(trades)

        assert closed == 0
        assert win_rate == 0.0
        assert plr == 0.0


class TestPortfolioMetricsIntegration:
    """走真实 _calculate_portfolio_metrics 路径，确认假指标不会复现。"""

    def _equity(self) -> pd.DataFrame:
        idx = pd.date_range("2024-01-01", periods=6, freq="D")
        return pd.DataFrame(
            {"equity": [1_000_000, 1_010_000, 990_000, 1_020_000, 1_005_000, 1_030_000]},
            index=idx,
        )

    def test_win_rate_is_not_always_one(self):
        engine = PortfolioEngine(PortfolioBacktestConfig(symbols=["A", "B", "C"]))
        trades = [
            _trade("A", "buy", 100, 10.0),
            _trade("A", "sell", 100, 12.0),
            _trade("B", "buy", 100, 10.0),
            _trade("B", "sell", 100, 8.0),
            _trade("C", "buy", 100, 10.0),
            _trade("C", "sell", 100, 7.0),
        ]
        m = engine._calculate_portfolio_metrics(self._equity(), trades)

        assert m.closed_trades == 3
        assert m.win_rate == pytest.approx(1 / 3)
        assert m.profit_loss_ratio == pytest.approx(200 / 500)

    def test_no_closed_trades_reports_zero_basis(self):
        engine = PortfolioEngine(PortfolioBacktestConfig(symbols=["A", "B", "C"]))
        m = engine._calculate_portfolio_metrics(self._equity(), [_trade("A", "buy", 100, 10.0)])

        assert m.closed_trades == 0
        assert m.win_rate == 0.0


class TestSortino:
    """Sortino 必须与「日均超额 / 日下行波动 * √252」一致。"""

    def test_matches_reference_formula(self):
        rets = [0.01, -0.005, 0.02, -0.01, 0.003, -0.002, 0.008]
        expected = (
            np.mean(rets) / np.std([r for r in rets if r < 0], ddof=1) * np.sqrt(252)
        )
        assert _calc_sortino(rets) == pytest.approx(expected, rel=1e-9)

    def test_not_deflated_by_double_annualization(self):
        """旧实现结果恰为正确值的 1/√252，这里显式排除。"""
        rets = [0.01, -0.005, 0.02, -0.01, 0.003, -0.002, 0.008]
        correct = _calc_sortino(rets)
        buggy = correct / np.sqrt(252)

        assert correct > 0
        assert abs(correct - buggy) > 1.0

    def test_all_positive_returns_is_zero(self):
        assert _calc_sortino([0.01, 0.02, 0.03]) == 0.0

    def test_empty_and_single_return_is_zero(self):
        assert _calc_sortino([]) == 0.0
        assert _calc_sortino([0.01]) == 0.0


class TestBacktestRequestGuard:
    """多标的请求必须显式失败，不能静默只跑第一只。"""

    def _service_with(self, symbols):
        svc = BacktestService()
        request = BacktestRequest(
            symbols=symbols,
            start_date="2024-01-01",
            end_date="2024-06-01",
        )
        task_id = "guard-task"
        svc._tasks[task_id] = {
            "request": request,
            "status": BacktestStatus(task_id=task_id),
        }
        return svc, task_id

    def test_multi_symbol_fails_loudly(self):
        svc, task_id = self._service_with(["600519.SH", "000001.SZ"])
        asyncio.run(svc.run_task(task_id))

        status = svc.get_task_status(task_id)
        assert status.status == "failed"
        assert "仅支持单标的" in status.message
        assert "2" in status.message

    def test_empty_symbols_fails_loudly(self):
        svc, task_id = self._service_with([])
        asyncio.run(svc.run_task(task_id))

        status = svc.get_task_status(task_id)
        assert status.status == "failed"
        assert "至少选择 1 个" in status.message


class TestRunnerMetricsBasis:
    """年化/夏普口径：252 交易日、扣无风险利率、短样本必须标记不可信。"""

    def _run(self, prices, rf=0.02):
        from finhack_pro.backtest.runner import BacktestRunner
        from finhack_pro.strategies.base import BaseStrategy, Signal, SignalDirection

        class BuyOnce(BaseStrategy):
            strategy_name = "buy_once"

            def on_init(self, context):
                self.n = -1

            def on_bar(self, context, bar):
                self.n += 1
                if self.n == 1:
                    return [Signal(symbol=bar.symbol, direction=SignalDirection.BUY, price=bar.close)]
                return []

        n = len(prices)
        df = pd.DataFrame({
            "date": pd.bdate_range("2024-01-02", periods=n),
            "open": prices,
            "high": [p * 1.002 for p in prices],
            "low": [p * 0.998 for p in prices],
            "close": prices,
            "volume": [1e8] * n,
        })
        return BacktestRunner().run(BuyOnce(), "600519.SH", df, risk_free_rate=rf)

    def test_sample_days_recorded(self):
        r = self._run([10, 10.1, 9.9, 10.2, 10.0, 10.3])
        assert r.sample_days == 6

    def test_short_sample_flagged_unreliable(self):
        """3 天赚 1% 年化会爆表，必须显式标记不可信。"""
        r = self._run([10, 10.1, 10.2, 10.3])
        assert r.annual_return_reliable is False

    def test_long_sample_is_reliable(self):
        prices = [10 * (1.0005 ** i) for i in range(300)]
        r = self._run(prices)
        assert r.sample_days == 300
        assert r.annual_return_reliable is True

    def test_sharpe_subtracts_risk_free(self):
        prices = [10, 10.2, 10.1, 10.4, 10.3, 10.6, 10.5, 10.8, 10.7, 11.0]
        with_rf = self._run(prices, rf=0.02)
        without_rf = self._run(prices, rf=0.0)

        assert with_rf.risk_free_rate == pytest.approx(0.02)
        assert without_rf.risk_free_rate == 0.0
        assert with_rf.sharpe_ratio < without_rf.sharpe_ratio


class TestReproducibility:
    """结果必须能说清"用哪份数据、按什么参数跑出来的"。"""

    def _run(self, prices):
        from finhack_pro.backtest.runner import BacktestRunner
        from finhack_pro.strategies.base import BaseStrategy

        class Nop(BaseStrategy):
            strategy_name = "nop"

            def on_init(self, context):
                pass

            def on_bar(self, context, bar):
                return []

        n = len(prices)
        df = pd.DataFrame({
            "date": pd.bdate_range("2024-01-02", periods=n),
            "open": prices, "high": prices, "low": prices, "close": prices,
            "volume": [1e8] * n,
        })
        return BacktestRunner().run(Nop(), "600519.SH", df, params={"fast": 5})

    def test_run_config_snapshot(self):
        r = self._run([10.0] * 10)
        assert r.run_config["enable_t1"] is True
        assert r.run_config["stamp_tax_rate"] == "schedule"
        assert r.run_config["strategy_params"] == {"fast": 5}

    def test_fingerprint_stable_for_same_data(self):
        a = self._run([10.0 + i for i in range(10)])
        b = self._run([10.0 + i for i in range(10)])
        assert a.data_fingerprint and a.data_fingerprint == b.data_fingerprint

    def test_fingerprint_changes_with_data(self):
        a = self._run([10.0 + i for i in range(10)])
        b = self._run([10.0 + i * 2 for i in range(10)])
        assert a.data_fingerprint != b.data_fingerprint
