"""仓库复权口径的回归测试。

核心命题：**仓库只存不复权原始价 + 累计复权因子，复权在读取时折算。**

为什么这是硬要求：
    前复权价 = 原始价 × f_i / f_latest，其中 f_latest 是"抓取当日"的最新因子。
    每次分红送股，f_latest 就变，整段历史价都要重算。而仓库是"只增不改 + 永久"，
    配合 first-write-wins，结果是：旧 bar 按旧 f_latest 折算、新 bar 按新 f_latest 折算，
    在接缝处留下一个人为跳空（幅度 = 期间累计除权幅度）。回测会把这根跳空
    当成真实暴跌 bar，污染动量、收益率、支撑阻力。

这里钉四件事：
    1. raw 读出来就是原始价（不经任何折算）
    2. qfq 折算公式正确，且区间末日因子归一为 1
    3. qfq 对固定区间可重复：追加新数据后重读同一区间，结果不变
    4. 缺因子列 / 不支持的口径 → 显式报错，不静默降级
"""

from __future__ import annotations

import pandas as pd
import pytest

from finhack_pro.data.warehouse import MarketWarehouse


def _raw_bars(n: int = 6, base: float = 10.0) -> pd.DataFrame:
    """构造原始价 + 单调递增的累计复权因子（模拟多次分红）。"""
    dates = pd.bdate_range("2024-01-02", periods=n)
    # 原始价恒定 10 元，因子逐步上升：等价于"每次分红后原始价不变、复权价上移"
    return pd.DataFrame({
        "date": dates,
        "open": [base] * n,
        "high": [base * 1.01] * n,
        "low": [base * 0.99] * n,
        "close": [base] * n,
        "volume": [1_000_000.0] * n,
        "adj_factor": [1.00, 1.05, 1.05, 1.10, 1.10, 1.20][:n],
    })


@pytest.fixture()
def wh(tmp_path) -> MarketWarehouse:
    w = MarketWarehouse(tmp_path / "wh")
    w.put("600519.SH", _raw_bars())
    return w


class TestRawIsDefault:
    def test_default_get_returns_raw_prices(self, wh):
        df = wh.get("600519.SH")
        assert df["close"].nunique() == 1
        assert df["close"].iloc[0] == pytest.approx(10.0)
        # 默认不做任何折算，也不产生 adj_mode 标记
        assert "adj_mode" not in df.columns

    def test_explicit_raw_matches_default(self, wh):
        assert wh.get("600519.SH", adjust="raw").equals(wh.get("600519.SH"))


class TestQfqAtReadTime:
    def test_last_bar_factor_normalized_to_one(self, wh):
        df = wh.get("600519.SH", adjust="qfq")
        # 区间末日 adj_factor = 1.20，归一后末日价格 == 原始价
        assert df["close"].iloc[-1] == pytest.approx(10.0)
        assert df["adj_factor"].iloc[-1] / df["adj_factor"].iloc[-1] == pytest.approx(1.0)

    def test_earlier_bars_scaled_down(self, wh):
        df = wh.get("600519.SH", adjust="qfq")
        # 首日因子 1.00 / 1.20 -> 价格 × 0.8333
        assert df["close"].iloc[0] == pytest.approx(10.0 * 1.00 / 1.20)
        assert df["close"].iloc[1] == pytest.approx(10.0 * 1.05 / 1.20)

    def test_ohlc_all_scaled_volume_untouched(self, wh):
        df = wh.get("600519.SH", adjust="qfq")
        assert df["high"].iloc[0] == pytest.approx(10.0 * 1.01 * 1.00 / 1.20)
        assert df["low"].iloc[0] == pytest.approx(10.0 * 0.99 * 1.00 / 1.20)
        # 成交量是"量"，不参与价格折算
        assert df["volume"].iloc[0] == pytest.approx(1_000_000.0)

    def test_adjust_mode_marked(self, wh):
        assert wh.get("600519.SH", adjust="qfq")["adj_mode"].iloc[0] == "qfq"


class TestDeterminism:
    def test_same_window_is_stable_after_new_data_appended(self, wh):
        """追加新数据后，重读同一历史区间必须得到完全一样的 qfq 价。

        这正是"存 qfq"做不到的：新数据到来会让整段历史价平移。
        """
        window = ("2024-01-02", "2024-01-05")
        before = wh.get("600519.SH", start=window[0], end=window[1], adjust="qfq")

        # 追加 3 根新 bar（因子更高，模拟又分了一次红）
        extra = _raw_bars(n=3).iloc[:3].copy()
        extra["date"] = pd.bdate_range("2024-01-09", periods=3)
        extra["adj_factor"] = [1.30, 1.30, 1.40]
        wh.put("600519.SH", extra)

        after = wh.get("600519.SH", start=window[0], end=window[1], adjust="qfq")
        pd.testing.assert_series_equal(before["close"], after["close"])

    def test_reading_sub_window_differs_only_by_scale(self, wh):
        """子区间的 qfq 价只差一个常数倍（收益/形态完全一致）。"""
        full = wh.get("600519.SH", adjust="qfq")
        sub = wh.get("600519.SH", start="2024-01-02", end="2024-01-04", adjust="qfq")

        overlap = sub["close"] / full["close"].iloc[: len(sub)]
        assert overlap.nunique() == pytest.approx(1, abs=1e-9) or overlap.std() < 1e-9


class TestExplicitFailures:
    def test_missing_factor_column_raises(self, tmp_path):
        w = MarketWarehouse(tmp_path / "wh2")
        df = _raw_bars().drop(columns=["adj_factor"])
        w.put("000001.SZ", df)
        with pytest.raises(ValueError, match="adj_factor"):
            w.get("000001.SZ", adjust="qfq")

    def test_unsupported_mode_raises(self, wh):
        with pytest.raises(ValueError, match="不支持的复权口径"):
            wh.get("600519.SH", adjust="hfq")

    def test_empty_symbol_returns_empty_not_raise(self, wh):
        out = wh.get("NOT_EXIST", adjust="qfq")
        assert out.empty


class TestFunnelUsesAdjustedPrices:
    """选股漏斗必须读 qfq：因子全是价格比率，遇送转会凭空出现 -50% 假跌幅。"""

    def test_funnel_reports_zero_fallback_when_factor_present(self, wh):
        from finhack_pro.screening import (
            FactorRegistry,
            FunnelConfig,
            StockFunnel,
            build_default_factor_registry,
        )

        factors: FactorRegistry = build_default_factor_registry()
        funnel = StockFunnel(wh, factors, config=FunnelConfig(min_bars=3, min_avg_amount=0.0))
        report = funnel.run(as_of="2024-01-09")

        assert report.stages[0].detail["adjust"] == "qfq"
        assert report.stages[0].detail["adjust_fallback"] == 0

    def test_funnel_falls_back_and_reports_when_factor_missing(self, tmp_path):
        from finhack_pro.screening import FunnelConfig, StockFunnel, build_default_factor_registry

        w = MarketWarehouse(tmp_path / "wh3")
        w.put("000001.SZ", _raw_bars().drop(columns=["adj_factor"]))

        funnel = StockFunnel(
            w, build_default_factor_registry(), config=FunnelConfig(min_bars=3, min_avg_amount=0.0)
        )
        report = funnel.run(as_of="2024-01-09")

        # 降级必须可见：数量写进 detail，而不是静默用原始价
        assert report.stages[0].detail["adjust_fallback"] == 1


class TestPutWarnsOnMixedConvention:
    def test_mixing_factor_and_non_factor_data_warns(self, wh):
        """同一标的一批含因子、一批不含 → 必须告警（否则会二次复权）。"""
        naive = _raw_bars().drop(columns=["adj_factor"])
        naive["date"] = pd.bdate_range("2024-01-15", periods=len(naive))
        res = wh.put("600519.SH", naive)

        assert any("复权口径混用" in w for w in res.warnings), res.warnings

    def test_first_write_wins_keeps_original_price(self, wh):
        """重复写入同一日期时保留旧值（PIT 纪律），不因新数据篡改历史。"""
        patched = _raw_bars()
        patched["close"] = 99.0
        wh.put("600519.SH", patched)

        df = wh.get("600519.SH")
        assert df["close"].iloc[0] == pytest.approx(10.0)
