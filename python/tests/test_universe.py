"""历史股票池（PIT）测试 —— 幸存者偏差防线。

核心命题：回测 2020 年，候选池里不能出现 2023 年才上市的票（未来信息），
也不能出现 2019 年就退市的票（当天根本无法成交）。
"""

from __future__ import annotations

import pandas as pd
import pytest

from finhack_pro.data.warehouse import MarketWarehouse


def _bars(start: str, end: str, price: float = 10.0) -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    n = len(dates)
    return pd.DataFrame({
        "date": dates,
        "open": [price] * n,
        "high": [price * 1.01] * n,
        "low": [price * 0.99] * n,
        "close": [price] * n,
        "volume": [1e6] * n,
    })


@pytest.fixture()
def wh(tmp_path) -> MarketWarehouse:
    w = MarketWarehouse(tmp_path / "wh")
    w.put("OLD", _bars("2018-01-02", "2024-12-31"))       # 全程在市
    w.put("IPO2023", _bars("2023-06-01", "2024-12-31"))   # 2023 年上市
    w.put("DEAD", _bars("2018-01-02", "2019-06-28"))      # 2019 年退市
    w.put("GAP", _bars("2018-01-02", "2021-03-31"))       # 2021 年后无行情（长停）
    return w


class TestUniversePit:
    def test_excludes_not_yet_listed(self, wh):
        """2020 年回测不能把 2023 年上市的票算进候选池。"""
        pool = wh.universe("2020-01-02")
        assert "IPO2023" not in pool
        assert "OLD" in pool

    def test_excludes_delisted(self, wh):
        """2019 年退市的票，在 2020 年已无行情可成交。"""
        pool = wh.universe("2020-01-02")
        assert "DEAD" not in pool

    def test_includes_still_trading(self, wh):
        pool = wh.universe("2020-01-02")
        assert "OLD" in pool
        assert "GAP" in pool   # 2020 年时仍在交易

    def test_later_date_includes_ipo(self, wh):
        pool = wh.universe("2024-06-03")
        assert "IPO2023" in pool
        assert "OLD" in pool

    def test_later_date_excludes_stopped(self, wh):
        pool = wh.universe("2024-06-03")
        assert "GAP" not in pool
        assert "DEAD" not in pool

    def test_union_of_all_dates_is_not_same_as_today(self, wh):
        """关键回归：历史池必须与"今天的全量列表"不同，否则等于没做 PIT。"""
        assert set(wh.universe("2020-01-02")) != set(wh.symbols())

    def test_empty_warehouse(self, tmp_path):
        assert MarketWarehouse(tmp_path / "empty").universe("2024-01-02") == []

    def test_max_stale_days_tunable(self, wh):
        """容忍窗口调大后，刚停不久的标的可以留下（由调用方按策略决定）。"""
        pool_strict = wh.universe("2021-05-03", max_stale_days=5)
        pool_loose = wh.universe("2021-05-03", max_stale_days=200)
        assert "GAP" not in pool_strict
        assert "GAP" in pool_loose


class TestUniverseStats:
    def test_counts_are_consistent(self, wh):
        stats = wh.universe_stats("2020-01-02")
        assert stats["warehouse_total"] == 4
        assert stats["universe_size"] == len(wh.universe("2020-01-02"))
        assert stats["excluded_not_listed"] >= 1     # IPO2023
        assert stats["excluded_not_trading"] >= 1    # DEAD
        assert stats["warehouse_total"] == (
            stats["universe_size"]
            + stats["excluded_not_listed"]
            + stats["excluded_not_trading"]
        )

    def test_declares_unfixable_bias(self, wh):
        """仓库只有"采到过"的标的：退市股若从未入库，过滤不掉，必须标注。"""
        assert wh.universe_stats("2020-01-02")["delisted_never_ingested_risk"] is True
