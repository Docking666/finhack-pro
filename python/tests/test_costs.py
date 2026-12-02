"""成本模型口径测试。

成本是回测里唯一"改一个数字，所有策略排名都变"的部分，所以断言钉死在数值上：
佣金下限、印花税单边与分段、过户费双向、总费用可加。
"""

from __future__ import annotations

import pytest

from finhack_pro.backtest.costs import CostModel


class TestCommission:
    def test_rate_applies_above_floor(self):
        m = CostModel(min_commission=5.0)
        # 10 万 × 万三 = 30 元 > 5 元下限
        assert m.commission_on(100_000) == pytest.approx(30.0)

    def test_floor_applies_on_small_notional(self):
        m = CostModel(min_commission=5.0)
        # 1 万 × 万三 = 3 元 -> 按下限 5 元
        assert m.commission_on(10_000) == pytest.approx(5.0)

    def test_zero_notional_costs_nothing(self):
        assert CostModel().buy(0).total == 0.0


class TestStampTax:
    def test_sell_only(self):
        m = CostModel()
        assert m.buy(100_000).stamp_tax == 0.0
        assert m.sell(100_000, "2024-06-01").stamp_tax == pytest.approx(50.0)

    def test_current_rate_is_half_of_old(self):
        """2023-08-28 起减半：0.05% vs 0.1%。"""
        m = CostModel()
        assert m.stamp_rate_on("2024-06-01") == pytest.approx(0.0005)
        assert m.stamp_rate_on("2023-01-04") == pytest.approx(0.001)

    def test_boundary_day_uses_new_rate(self):
        m = CostModel()
        assert m.stamp_rate_on("2023-08-28") == pytest.approx(0.0005)
        assert m.stamp_rate_on("2023-08-27") == pytest.approx(0.001)

    def test_explicit_rate_disables_schedule(self):
        m = CostModel.from_rates(stamp_tax_rate=0.001)
        assert m.stamp_rate_on("2024-06-01") == pytest.approx(0.001)

    def test_missing_date_falls_back_to_current_rate(self):
        m = CostModel()
        assert m.stamp_rate_on(None) == pytest.approx(0.0005)


class TestTransferFee:
    def test_charged_on_both_sides(self):
        m = CostModel()
        assert m.buy(100_000).transfer_fee == pytest.approx(1.0)
        assert m.sell(100_000, "2024-06-01").transfer_fee == pytest.approx(1.0)


class TestTotal:
    def test_buy_total_is_commission_plus_transfer(self):
        m = CostModel()
        cb = m.buy(100_000)
        assert cb.commission == pytest.approx(30.0)
        assert cb.transfer_fee == pytest.approx(1.0)
        assert cb.total == pytest.approx(31.0)

    def test_sell_total_includes_stamp(self):
        m = CostModel()
        cb = m.sell(100_000, "2024-06-01")
        assert cb.total == pytest.approx(30.0 + 50.0 + 1.0)

    def test_round_trip_cost_is_realistic(self):
        """10 万买卖一轮 ≈ 万三×2 + 印花税 0.05% + 过户费×2 ≈ 0.116%。"""
        m = CostModel()
        total = m.buy(100_000).total + m.sell(100_000, "2024-06-01").total
        assert 110 < total < 125
