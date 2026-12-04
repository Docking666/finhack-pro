"""PR（参与率）流动性框架的测试。

要证明的四件事：
1. 冲击成本随 PR 单调上升、按 sqrt 缩放，σ=0 时不编造成本
2. 拆单能把大单切成多日，且硬熔断线之上整单拒绝（不是"能买多少买多少"）
3. 市场流动性枯竭时熔断，冷却期过后自动恢复
4. 流动性体检报告能识别超限标的与"无流动性"标的
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finhack_pro.backtest.liquidity import (
    LiquidityConfig,
    LiquidityModel,
    LiquiditySnapshot,
    MarketRegimeBreaker,
    check_portfolio_liquidity,
)


def _snap(adv: float = 1e8, sigma: float = 0.02, symbol: str = "X") -> LiquiditySnapshot:
    return LiquiditySnapshot(
        symbol=symbol, adv_amount=adv, adv_shares=adv / 10.0,
        sigma_daily=sigma, last_amount=adv,
    )


class TestImpactCost:
    def test_zero_pr_no_cost(self):
        m = LiquidityModel()
        assert m.impact_bp(0.0, 0.02) == 0.0

    def test_zero_sigma_no_fabrication(self):
        """没有波动率数据就不该编一个冲击成本出来。"""
        m = LiquidityModel()
        assert m.impact_bp(0.1, 0.0) == 0.0
        assert m.impact_bp(0.1, float("nan")) == 0.0

    def test_monotone_in_pr(self):
        m = LiquidityModel()
        costs = [m.impact_bp(pr, 0.02) for pr in (0.001, 0.01, 0.05, 0.1, 0.2)]
        assert all(b > a for a, b in zip(costs, costs[1:]))

    def test_sqrt_scaling(self):
        """PR 放大 4 倍，成本应约为 2 倍（sqrt 关系）。"""
        m = LiquidityModel()
        c1 = m.impact_bp(0.01, 0.02)
        c2 = m.impact_bp(0.04, 0.02)
        assert c2 == pytest.approx(c1 * 2, rel=0.02)

    def test_capped(self):
        m = LiquidityModel(LiquidityConfig(max_impact_bp=50.0))
        assert m.impact_bp(0.9, 0.10) <= 50.0

    def test_cost_includes_spread(self):
        m = LiquidityModel(LiquidityConfig(spread_bp=3.0, impact_coef=0.0))
        assert m.cost_bp(0.1, 0.02) == pytest.approx(3.0)


class TestADV:
    def _df(self, n: int = 60) -> pd.DataFrame:
        return pd.DataFrame({
            "date": pd.bdate_range("2024-01-01", periods=n),
            "close": np.linspace(10, 12, n),
            "volume": np.full(n, 1e6),
            "amount": np.full(n, 1e8),
        })

    def test_adv_is_rolling_mean(self):
        m = LiquidityModel(LiquidityConfig(adv_window=20))
        adv = m.advance(self._df())
        assert adv["adv_amount"].iloc[-1] == pytest.approx(1e8)
        # min_periods = 窗口一半（10），前 9 个点没有值
        assert adv["adv_amount"].iloc[:9].isna().all()
        assert np.isfinite(adv["adv_amount"].iloc[9])

    def test_pit_no_future(self):
        """把最后一天的成交额改掉，之前的 ADV 不得变化。"""
        m = LiquidityModel(LiquidityConfig(adv_window=5))
        df = self._df()
        before = m.advance(df)["adv_amount"].iloc[-5]
        df2 = df.copy()
        df2.loc[df2.index[-1], "amount"] = 1e12
        after = m.advance(df2)["adv_amount"].iloc[-5]
        assert before == pytest.approx(after)


class TestOrderPlan:
    def test_split_into_days(self):
        m = LiquidityModel(LiquidityConfig(max_pr=0.1, schedule_days=3, min_fill_amount=0))
        plan = m.plan_order("X", "buy", 2.4e7, _snap(adv=1e8))
        # 每日上限 1e7，总量 2.4e7 → 应切成 1e7/1e7/4e6
        assert len(plan.slices) == 3
        assert sum(plan.slices) == pytest.approx(2.4e7)
        assert max(plan.slices) <= 1e7 * 1.0001

    def test_defers_when_capacity_short(self):
        m = LiquidityModel(LiquidityConfig(max_pr=0.1, schedule_days=2, min_fill_amount=0))
        plan = m.plan_order("X", "buy", 5e7, _snap(adv=1e8))
        assert plan.scheduled < plan.total_amount
        assert plan.deferred > 0

    def test_hard_breaker_rejects(self):
        """总 PR 超过硬上限×天数 → 整单拒绝，不许部分成交。"""
        m = LiquidityModel(LiquidityConfig(max_pr=0.1, hard_pr=0.25, schedule_days=2))
        plan = m.plan_order("X", "buy", 8e7, _snap(adv=1e8))
        assert plan.slices == []
        assert "circuit_breaker" in plan.rejected_reason

    def test_no_liquidity_rejected(self):
        m = LiquidityModel()
        plan = m.plan_order("X", "buy", 1e6, _snap(adv=0.0))
        assert plan.rejected_reason == "no_liquidity"

    def test_below_min_fill(self):
        m = LiquidityModel(LiquidityConfig(min_fill_amount=1e6))
        plan = m.plan_order("X", "buy", 5e5, _snap(adv=1e8))
        assert plan.rejected_reason.startswith("below_min_fill")

    def test_zero_amount(self):
        m = LiquidityModel()
        assert m.plan_order("X", "buy", 0.0, _snap()).rejected_reason == "zero_amount"


class TestMarketBreaker:
    def test_halts_on_liquidity_collapse(self):
        cfg = LiquidityConfig(market_regime_window=20, halt_ratio=0.6,
                              halt_cooldown_days=3)
        b = MarketRegimeBreaker(cfg)
        for i in range(20):
            assert b.update(i, 1e10) is True       # 正常期
        assert b.update(20, 1e8) is False          # 骤降 → 熔断
        assert b.update(21, 1e10) is False         # 冷却期内仍停
        assert b.update(22, 1e10) is False
        assert b.update(23, 1e10) is False         # 冷却最后一天
        assert b.update(24, 1e10) is True          # 恢复

    def test_cold_start_does_not_halt(self):
        """样本不足时不熔断（宁可放过，不可误杀）。"""
        b = MarketRegimeBreaker(LiquidityConfig())
        assert b.update(0, 1.0) is True


class TestPortfolioCheck:
    def test_detects_breach(self):
        m = LiquidityModel(LiquidityConfig(max_pr=0.10))
        report = check_portfolio_liquidity(
            {"A": 3e7, "B": 1e6},
            {"A": _snap(adv=1e8, symbol="A"), "B": _snap(adv=1e8, symbol="B")},
            m,
        )
        df = report.to_frame()
        row_a = df[df["symbol"] == "A"].iloc[0]
        assert row_a["pr"] == pytest.approx(0.30)
        assert row_a["status"] == "pr_breach"
        assert row_a["days_to_clear"] == 3

    def test_missing_snapshot_is_flagged(self):
        """查不到流动性的标的不能跳过 —— 看不见的风险更大。"""
        m = LiquidityModel()
        report = check_portfolio_liquidity({"A": 1e6, "GHOST": 1e6},
                                           {"A": _snap(symbol="A")}, m)
        df = report.to_frame()
        ghost = df[df["symbol"] == "GHOST"].iloc[0]
        assert ghost["status"] == "no_liquidity"

    def test_summary(self):
        m = LiquidityModel(LiquidityConfig(max_pr=0.10))
        report = check_portfolio_liquidity(
            {"A": 3e7, "B": 1e6},
            {"A": _snap(adv=1e8, symbol="A"), "B": _snap(adv=1e8, symbol="B")},
            m,
        )
        s = report.summary()
        assert s["positions"] == 2
        assert s["breach_count"] == 1
        assert s["max_pr"] == pytest.approx(0.30)
