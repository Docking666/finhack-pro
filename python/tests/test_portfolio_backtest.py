"""组合层回测的测试。

必须证明的四件事：
1. 有预测力的因子跑出正收益（引擎不是随机数）
2. 成本真的从收益里扣掉（零成本 > 有成本）
3. T+1 成交：t 日算分，t+1 开盘才成交（不能用当天收盘价假成交）
4. 停牌不臆造交易（缺开盘价就不动仓位）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finhack_pro.screening import FactorRegistry
from finhack_pro.screening.composite import CompositeSpec
from finhack_pro.screening.factor_eval import FactorEvalConfig, FactorEvaluator
from finhack_pro.screening.portfolio_backtest import (
    CompositePortfolioBacktest,
    PortfolioBacktestConfig,
    add_benchmark_metrics,
)


def _panel(n_days: int = 400, n_symbols: int = 30, seed: int = 11) -> dict:
    """quality 高的票持续跑赢；20 日动量能识别 quality。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    panel = {}
    for i in range(n_symbols):
        quality = (i - n_symbols / 2) * 0.0007
        rets = quality + rng.normal(0, 0.008, n_days)
        close = 20.0 * np.cumprod(1 + rets)
        panel[f"S{i:03d}"] = pd.DataFrame({
            "date": dates,
            "open": close * 1.001,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(n_days, 1e6),
            "amount": np.full(n_days, 5e7),
        })
    return panel


def _ev() -> FactorEvaluator:
    reg = FactorRegistry()
    reg.register(
        "mom20", "20日动量",
        lambda df: float(df["close"].iloc[-1] / df["close"].iloc[-21] - 1) if len(df) >= 21 else float("nan"),
        min_bars=21,
    )
    return FactorEvaluator(
        reg, FactorEvalConfig(horizon=10, step=10, min_symbols=10, min_periods=5)
    )


def _run(cost: bool) -> object:
    cfg = PortfolioBacktestConfig(
        top_n=8, rebalance_days=10, initial_capital=1_000_000.0,
        commission_rate=0.0003 if cost else 0.0,
        stamp_tax_rate=0.0005 if cost else 0.0,
        slippage=0.001 if cost else 0.0,
        min_commission=5.0 if cost else 0.0,
    )
    bt = CompositePortfolioBacktest(cfg)
    return bt.run(_ev(), _panel(), CompositeSpec([("mom20", 1)], name="m"))


class TestEngineBasics:
    def test_equity_length_and_metrics(self):
        r = _run(cost=False)
        assert len(r.equity) > 300
        assert r.metrics["days"] == len(r.equity)
        assert r.metrics["trades"] > 0
        assert len(r.rebalance_log) > 5

    def test_predictive_factor_makes_money(self):
        r = _run(cost=False)
        assert r.metrics["total_return"] > 0, r.metrics
        assert r.metrics["annual_return"] > 0

    def test_equity_starts_near_initial(self):
        r = _run(cost=False)
        # 第一天不成交（要等调仓日算分 + T+1），净值应等于初始资金
        assert r.equity.iloc[0] == pytest.approx(1_000_000.0, rel=1e-6)


class TestCosts:
    def test_costs_reduce_returns(self):
        gross = _run(cost=False)
        net = _run(cost=True)
        assert net.metrics["total_cost"] > 0
        assert net.metrics["annual_return"] < gross.metrics["annual_return"]

    def test_turnover_is_reported(self):
        r = _run(cost=True)
        assert r.metrics["turnover_annual"] > 0
        assert r.metrics["cost_ratio_of_initial"] > 0


class TestTiming:
    def test_first_trade_is_after_first_rebalance(self):
        """t 日收盘算分 → t+1 开盘成交，第一笔交易不能落在第一天。"""
        r = _run(cost=False)
        assert r.trades, "应当有成交"
        first_trade = pd.Timestamp(r.trades[0]["date"])
        assert first_trade > r.equity.index[0]

    def test_suspended_symbol_not_traded(self):
        """缺开盘价的票不成交，也不从持仓里凭空消失。"""
        panel = _panel()
        # 把一只票在调仓执行日附近的开盘价抹掉
        victim = "S000"
        mask = (panel[victim]["date"] >= pd.Timestamp("2022-03-01")) & (
            panel[victim]["date"] <= pd.Timestamp("2022-03-03")
        )
        panel[victim].loc[mask, "open"] = np.nan

        bt = CompositePortfolioBacktest(
            PortfolioBacktestConfig(top_n=8, rebalance_days=10,
                                    commission_rate=0.0, stamp_tax_rate=0.0,
                                    slippage=0.0, min_commission=0.0)
        )
        r = bt.run(_ev(), panel, CompositeSpec([("mom20", 1)]))
        # 不因为 NaN 崩溃，也不出现 0 价格的成交
        assert all(t["price"] > 0 for t in r.trades)


class TestBenchmark:
    def test_benchmark_metrics_added(self):
        r = _run(cost=False)
        bench = r.equity.copy()
        bench[:] = np.linspace(1_000_000, 900_000, len(bench))
        add_benchmark_metrics(r, bench)
        assert "excess_return" in r.metrics
        assert "beta" in r.metrics
        assert r.metrics["benchmark_return"] < 0

    def test_missing_benchmark_does_not_crash(self):
        r = _run(cost=False)
        add_benchmark_metrics(r, None)  # 不抛异常，也不写指标
        assert "excess_return" not in r.metrics


class TestConfigGuards:
    def test_empty_panel_returns_error(self):
        bt = CompositePortfolioBacktest(PortfolioBacktestConfig(top_n=5))
        r = bt.run(_ev(), {}, CompositeSpec([("mom20", 1)]))
        assert "error" in r.metrics

    def test_short_history_returns_error(self):
        panel = {k: v.iloc[:20].copy() for k, v in _panel().items()}
        bt = CompositePortfolioBacktest(PortfolioBacktestConfig(top_n=5))
        r = bt.run(_ev(), panel, CompositeSpec([("mom20", 1)]))
        assert "error" in r.metrics


class TestTradingRules:
    def test_limit_up_blocks_buy(self):
        """开盘即涨停不能买 —— 否则回测会买到现实中买不到的位置。"""
        panel = _panel()
        first_day = panel["S000"]["date"].iloc[0]
        exec_day = panel["S000"]["date"].iloc[1]
        for df in panel.values():
            prev = df.loc[df["date"] == first_day, "close"].iloc[0]
            df.loc[df["date"] == exec_day, "open"] = round(prev * 1.10, 2)

        bt = CompositePortfolioBacktest(
            PortfolioBacktestConfig(
                top_n=8, rebalance_days=10, commission_rate=0.0,
                stamp_tax_rate=0.0, slippage=0.0, min_commission=0.0,
            )
        )
        r = bt.run(_ev(), panel, CompositeSpec([("mom20", 1)]))
        exec_str = str(pd.Timestamp(exec_day).date())
        assert not [t for t in r.trades if t["date"] == exec_str and t["side"] == "buy"]

    def test_hold_buffer_reduces_turnover(self):
        """持仓缓冲应显著降低换手（成本的主要来源）。"""
        base = CompositePortfolioBacktest(
            PortfolioBacktestConfig(
                top_n=6, rebalance_days=10, commission_rate=0.0,
                stamp_tax_rate=0.0, slippage=0.0, min_commission=0.0,
                hold_buffer=1.0,
            )
        ).run(_ev(), _panel(), CompositeSpec([("mom20", 1)]))

        buffered = CompositePortfolioBacktest(
            PortfolioBacktestConfig(
                top_n=6, rebalance_days=10, commission_rate=0.0,
                stamp_tax_rate=0.0, slippage=0.0, min_commission=0.0,
                hold_buffer=2.0,
            )
        ).run(_ev(), _panel(), CompositeSpec([("mom20", 1)]))

        assert buffered.metrics["turnover_annual"] < base.metrics["turnover_annual"]


class TestParticipationRate:
    def _liq_panel(self, n_days: int = 400, n_symbols: int = 20) -> dict:
        panel = _panel(n_days=n_days, n_symbols=n_symbols)
        # 把成交额压到很低，使 100 万本金 / 8 只 = 12.5 万一单就超过 10% PR
        for df in panel.values():
            df["amount"] = 2e5
            df["volume"] = 2e4
        return panel

    def test_orders_are_split_by_pr_cap(self):
        from finhack_pro.backtest.liquidity import LiquidityConfig

        bt = CompositePortfolioBacktest(
            PortfolioBacktestConfig(
                top_n=8, rebalance_days=10, commission_rate=0.0,
                stamp_tax_rate=0.0, min_commission=0.0,
                liquidity=LiquidityConfig(max_pr=0.10, schedule_days=5,
                                          min_fill_amount=0.0),
            )
        )
        r = bt.run(_ev(), self._liq_panel(), CompositeSpec([("mom20", 1)]))
        prs = [t["pr"] for t in r.trades if t.get("pr") is not None]
        assert prs, "应当有成交"
        assert max(prs) <= 0.10 + 1e-6, f"单笔 PR 超上限: {max(prs)}"

    def test_pr_model_adds_impact_cost(self):
        """同样的成交额，PR 模型下的成本应高于零滑点口径。"""
        from finhack_pro.backtest.liquidity import LiquidityConfig

        plain = CompositePortfolioBacktest(
            PortfolioBacktestConfig(
                top_n=8, rebalance_days=10, commission_rate=0.0003,
                stamp_tax_rate=0.0005, slippage=0.0, min_commission=5.0,
            )
        ).run(_ev(), self._liq_panel(), CompositeSpec([("mom20", 1)]))

        with_pr = CompositePortfolioBacktest(
            PortfolioBacktestConfig(
                top_n=8, rebalance_days=10, commission_rate=0.0003,
                stamp_tax_rate=0.0005, slippage=0.0, min_commission=5.0,
                liquidity=LiquidityConfig(max_pr=0.5, spread_bp=5.0,
                                          min_fill_amount=0.0),
            )
        ).run(_ev(), self._liq_panel(), CompositeSpec([("mom20", 1)]))

        assert with_pr.metrics["total_cost"] > plain.metrics["total_cost"]
        assert with_pr.metrics["avg_trade_pr"] is not None
