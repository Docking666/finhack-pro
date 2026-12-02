"""BacktestRunner（WebUI 实际使用的回测引擎）硬约束测试。

这个文件存在的理由是：tests/test_backtest.py 曾长期"全绿但零成交"——
策略抛异常被引擎静默吞掉，于是 0 笔交易也能断言通过，导致
「同 bar 收盘价成交」「止损从不生效」「涨停照样买」三个致命缺陷无人发现。

因此这里只钉三件"错了就会误导实盘"的事：
  1. T 日收盘产生的信号，必须在 T+1 开盘成交（不能同 bar 收盘成交）
  2. 一字涨停日买不进、跌停日卖不出
  3. 止损必须真的触发，且 T+1 当日买入当日不可卖
"""

from __future__ import annotations

import pandas as pd
import pytest

from finhack_pro.backtest.runner import BacktestRunner
from finhack_pro.strategies.base import (
    BarData,
    BaseStrategy,
    Signal,
    SignalDirection,
)


def _bars(prices, *, opens=None, highs=None, lows=None, volumes=None) -> pd.DataFrame:
    """按给定收盘价构造 OHLCV，默认 open=close、high/low=close±0.5%。"""
    n = len(prices)
    opens = opens or list(prices)
    highs = highs or [p * 1.005 for p in prices]
    lows = lows or [p * 0.995 for p in prices]
    volumes = volumes or [1_000_000.0] * n
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="D"),
        "open": opens,
        "high": highs,
        "low": lows,
        "close": list(prices),
        "volume": volumes,
        # 涨跌停判定依赖昨收；缺这一列时闸门会静默跳过涨跌停约束
        "pre_close": [prices[0]] + list(prices[:-1]),
    })


class _Scripted(BaseStrategy):
    """在指定 bar 序号的收盘时刻返回固定信号。"""

    strategy_name = "scripted"

    def __init__(self, plan):
        # plan: {bar_index: (direction, stop_loss或None)}
        self.plan = plan
        self.n = -1

    def on_init(self, context):
        self.n = -1

    def on_bar(self, context, bar):
        self.n += 1
        item = self.plan.get(self.n)
        if not item:
            return []
        direction, stop = item
        kwargs = {"stop_loss": stop} if stop is not None else {}
        return [Signal(symbol=bar.symbol, direction=direction, price=bar.close, **kwargs)]


class TestSignalFillTiming:
    def test_signal_fills_next_bar_open(self):
        """T 日收盘出信号 -> T+1 开盘成交，价格取 T+1 的 open。"""
        prices = [10.0 + i for i in range(10)]
        opens = [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5]
        df = _bars(prices, opens=opens)

        # 第 2 根 bar（索引 2）收盘产生买入信号
        result = BacktestRunner().run(_Scripted({2: (SignalDirection.BUY, None)}), "600519.SH", df)

        assert len(result.trades) == 1
        trade = result.trades[0]
        assert trade["action"] == "buy"
        # 成交日必须是下一根 bar
        assert str(df["date"].iloc[3].date()) in trade["date"]
        assert str(df["date"].iloc[2].date()) not in trade["date"]
        # 成交价基准是 T+1 开盘 11.5，加 0.1% 滑点
        assert trade["price"] == pytest.approx(round(11.5 * 1.001, 2), abs=0.01)
        assert trade["reason"] == "signal"

    def test_no_trade_on_signal_bar(self):
        """信号那根 bar 本身绝不能产生任何成交（未来函数的判定标准）。"""
        df = _bars([10.0 + i for i in range(6)])
        result = BacktestRunner().run(_Scripted({1: (SignalDirection.BUY, None)}), "600519.SH", df)

        assert result.trades
        signal_day = str(df["date"].iloc[1].date())
        assert all(signal_day not in t["date"] for t in result.trades)


class TestTradabilityConstraints:
    def test_limit_up_blocks_buy(self):
        """T+1 一字涨停：买单必须被拒（实盘买不进）。"""
        prices = [10.0, 10.2, 10.4, 11.44, 11.6, 11.8]  # 11.44 = 10.4*1.1 封板
        opens = [10.0, 10.2, 10.4, 11.44, 11.6, 11.8]
        df = _bars(prices, opens=opens)

        result = BacktestRunner().run(_Scripted({2: (SignalDirection.BUY, None)}), "600519.SH", df)

        assert result.trades == [], "涨停日不得成交"

    def test_suspended_bar_blocks_fill(self):
        """停牌（成交量为 0）：不得成交。"""
        prices = [10.0, 10.2, 10.4, 10.6, 10.8]
        df = _bars(prices, volumes=[1e6, 1e6, 1e6, 0.0, 1e6])

        result = BacktestRunner().run(_Scripted({2: (SignalDirection.BUY, None)}), "600519.SH", df)

        assert result.trades == [], "停牌 bar 不得成交"

    def test_lot_size_is_hundred(self):
        """买入必须是 100 股整数倍。"""
        df = _bars([10.0 + i for i in range(6)])
        result = BacktestRunner().run(_Scripted({1: (SignalDirection.BUY, None)}), "600519.SH", df)

        assert result.trades[0]["volume"] % 100 == 0


class TestStopLoss:
    def test_stop_loss_triggers(self):
        """跌破止损价必须真的平仓——旧实现这段是空注释，永不触发。"""
        # 买入成交在索引 3（open=10.0），策略给 5% 止损 -> 9.5
        # 索引 4 的 low 击穿 9.5
        prices = [10.0, 10.0, 10.0, 10.0, 9.2, 9.0, 8.8]
        opens = [10.0, 10.0, 10.0, 10.0, 9.4, 9.0, 8.8]
        lows = [9.9, 9.9, 9.9, 9.9, 9.1, 8.9, 8.7]
        df = _bars(prices, opens=opens, lows=lows)

        result = BacktestRunner().run(
            _Scripted({2: (SignalDirection.BUY, 9.5)}), "600519.SH", df
        )

        sells = [t for t in result.trades if t["action"] == "sell"]
        assert sells, "止损未触发"
        assert sells[0]["reason"] == "stop_loss"
        # 开盘 9.4 已在止损价下方（跳空），按更差的开盘价成交
        assert sells[0]["price"] == pytest.approx(round(9.4 * 0.999, 2), abs=0.02)

    def test_t1_blocks_same_day_exit(self):
        """T+1：买入当日即使击穿止损也不能卖。"""
        prices = [10.0, 10.0, 10.0, 10.0, 9.0, 8.5]
        opens = [10.0, 10.0, 10.0, 10.0, 9.6, 8.5]
        lows = [9.9, 9.9, 9.9, 9.9, 8.9, 8.4]
        df = _bars(prices, opens=opens, lows=lows)

        result = BacktestRunner().run(
            _Scripted({2: (SignalDirection.BUY, 9.5)}), "600519.SH", df
        )

        buy_date = next(t["date"] for t in result.trades if t["action"] == "buy")
        same_day_sells = [
            t for t in result.trades if t["action"] == "sell" and t["date"] == buy_date
        ]
        assert same_day_sells == [], "T+1 当日买入当日不可卖"

    def test_no_stop_when_stop_loss_zero(self):
        """未设置止损时不得凭空平仓。"""
        prices = [10.0, 10.0, 10.0, 6.0, 5.0]
        df = _bars(prices)

        result = BacktestRunner().run(
            _Scripted({1: (SignalDirection.BUY, None)}), "600519.SH", df
        )

        assert [t for t in result.trades if t["action"] == "sell"] == []


class TestLiquidityCap:
    """市价单不能假设无限流动性：单笔成交不得超过该 bar 成交量的 10%。"""

    def test_big_order_is_capped_by_bar_volume(self):
        # 日成交量只有 5000 股，10% = 500 股；100 万资金想买 10 元票约 9 万股
        df = _bars([10.0] * 6, volumes=[5000.0] * 6)
        result = BacktestRunner().run(
            _Scripted({1: (SignalDirection.BUY, None)}), "600519.SH", df
        )

        assert result.trades, "应有成交（但被流动性截断）"
        assert result.trades[0]["volume"] == 500

    def test_small_order_not_capped(self):
        # 日成交量 1 亿股，10% = 1000 万股，远大于 100 万资金能买的量
        df = _bars([10.0] * 6, volumes=[1e8] * 6)
        result = BacktestRunner().run(
            _Scripted({1: (SignalDirection.BUY, None)}), "600519.SH", df
        )

        assert result.trades[0]["volume"] > 10_000

    def test_zero_volume_bar_rejects_as_illiquid(self):
        df = _bars([10.0] * 6, volumes=[1e6, 1e6, 0.0, 1e6, 1e6, 1e6])
        result = BacktestRunner().run(
            _Scripted({1: (SignalDirection.BUY, None)}), "600519.SH", df
        )

        # 成交日（索引 2）零成交 -> 停牌判定优先，但无论走哪个分支都不能成交
        assert result.trades == []


class TestSmallSampleGuardrails:
    """根因2：信号过少/无亏损样本时，指标不能呈现为荒谬的"漂亮数字"。"""

    def test_signal_count_accumulated(self):
        """signal_count 统计策略产生的全部信号（含未成交）。"""
        df = _bars([10.0 + i for i in range(10)])
        # 3 个买入信号
        result = BacktestRunner().run(
            _Scripted({1: (SignalDirection.BUY, None), 3: (SignalDirection.BUY, None),
                       5: (SignalDirection.BUY, None)}),
            "600519.SH", df,
        )
        assert result.signal_count == 3

    def test_profit_loss_unreliable_when_no_losing_trade(self):
        """只有盈利卖出（无亏损样本）→ 盈亏比不可信、置 0，绝不产生 avg_loss=1 占位假数。"""
        # 买入后价格一路上涨，最后卖出，pnl 恒 > 0
        prices = [10.0, 10.0, 11.0, 12.0, 13.0, 14.0]
        df = _bars(prices)
        result = BacktestRunner().run(
            _Scripted({0: (SignalDirection.BUY, None), 4: (SignalDirection.SELL, None)}),
            "600519.SH", df,
        )
        sells = [t for t in result.trades if t["action"] == "sell"]
        assert len(sells) == 1
        assert sells[0]["pnl"] > 0
        assert result.profit_loss_reliable is False
        assert result.profit_loss_ratio == 0.0
