"""基准与相对指标（alpha / beta / 超额）测试。

旧实现把"标的自身的买入持有"当基准，等于只衡量择时、完全测不出选股能力，
而请求里的 `benchmark` 字段（默认沪深300）从未被读取。这里钉住：
    1. 有真基准时用它，且超额收益 = 策略 - 基准
    2. 基准取不到时退化并**显式标记**，不能静默把自身当基准
"""

from __future__ import annotations

import pandas as pd
import pytest

from finhack_pro.webui import services as _svc
from finhack_pro.webui.services import _build_benchmark

# 顶层保存真实函数引用（在 autouse fixture patch 之前导入），供 TestIndexFetch 直接测
from finhack_pro.webui.services import _fetch_index_daily as _real_fetch_index_daily


@pytest.fixture(autouse=True)
def _no_live_index(monkeypatch):
    """默认禁用真指数 HTTP 取数，让下列基准计算测试走 fetcher mock（确定性）。

    真指数取数路径由专门的 TestIndexFetch 用 mock akshare 单独覆盖。
    """
    monkeypatch.setattr(_svc, "_fetch_index_daily", lambda *a, **k: None)


class _Req:
    benchmark = "000300.SH"
    start_date = "2024-01-01"
    end_date = "2024-03-01"
    initial_capital = 1_000_000.0


class _Fetcher:
    def __init__(self, df=None, raises: bool = False):
        self._df = df
        self._raises = raises
        self.calls: list[str] = []

    def get_daily(self, symbol, start_date=None, end_date=None):
        self.calls.append(symbol)
        if self._raises:
            raise RuntimeError("网络不可用")
        return self._df


def _bars(n: int = 20, start: float = 100.0, step: float = 0.5) -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.bdate_range("2024-01-02", periods=n),
        "close": [start + step * i for i in range(n)],
    })


def _equity_from(close: pd.Series, capital: float = 1_000_000.0) -> list:
    base = float(close.iloc[0])
    return [
        {"date": str(d.date()), "equity": capital * float(c) / base}
        for d, c in zip(pd.bdate_range("2024-01-02", periods=len(close)), close)
    ]


class TestRealBenchmark:
    def test_uses_requested_benchmark(self):
        bench = _bars()
        fetcher = _Fetcher(bench)
        data = _bars()

        curve, stats = _build_benchmark(_Req(), fetcher, data, _equity_from(data["close"]), 1e6)

        assert fetcher.calls == ["000300.SH"], "必须真的去取 request.benchmark"
        assert stats["benchmark_is_fallback"] is False
        assert len(curve) == len(bench)

    def test_benchmark_return_matches_price_change(self):
        bench = _bars(n=20, start=100.0, step=1.0)   # 100 -> 119 = +19%
        fetcher = _Fetcher(bench)
        data = _bars()

        _, stats = _build_benchmark(_Req(), fetcher, data, _equity_from(data["close"]), 1e6)

        assert stats["benchmark_return"] == pytest.approx(19.0, abs=0.01)

    def test_beta_one_when_strategy_tracks_benchmark(self):
        bench = _bars(n=20, start=100.0, step=1.0)
        fetcher = _Fetcher(bench)
        data = _bars()
        # 策略净值曲线与基准完全同形 -> beta≈1, alpha≈0
        equity = _equity_from(bench["close"])

        _, stats = _build_benchmark(_Req(), fetcher, data, equity, 1e6)

        assert stats["beta"] == pytest.approx(1.0, abs=0.01)
        assert abs(stats["alpha"]) < 1.0   # 单位是百分点，应接近 0

    def test_alpha_positive_when_strategy_outperforms(self):
        """同 beta（跟随基准波动）但每天多赚 0.2% -> 正 alpha。

        注意不能用"更陡的直线"构造：等步长价格序列的日收益率是递减的，
        涨幅越大波动反而越大，beta>1 会把超额吃掉，alpha 反而不为正。
        """
        rb = [0.01, -0.01] * 10
        rs = [r + 0.002 for r in rb]          # beta=1，日均多 0.2%

        def _prices(rets):
            p, out = 100.0, [100.0]
            for r in rets:
                p *= 1 + r
                out.append(p)
            return out

        bench = pd.DataFrame({
            "date": pd.bdate_range("2024-01-02", periods=len(rb) + 1),
            "close": _prices(rb),
        })
        strat_prices = pd.Series(_prices(rs))
        fetcher = _Fetcher(bench)
        data = _bars()

        _, stats = _build_benchmark(_Req(), fetcher, data, _equity_from(strat_prices), 1e6)

        assert stats["beta"] == pytest.approx(1.0, abs=0.05)
        assert stats["alpha"] > 10   # 单位百分点：0.2%/日 × 252 ≈ 50


class TestFallback:
    def test_fetch_failure_marks_fallback(self):
        fetcher = _Fetcher(raises=True)
        data = _bars()

        curve, stats = _build_benchmark(_Req(), fetcher, data, _equity_from(data["close"]), 1e6)

        assert stats["benchmark_is_fallback"] is True
        assert curve, "退化时仍要给出曲线（用标的自身），否则前端空图"

    def test_empty_benchmark_marks_fallback(self):
        fetcher = _Fetcher(pd.DataFrame())
        data = _bars()

        _, stats = _build_benchmark(_Req(), fetcher, data, _equity_from(data["close"]), 1e6)

        assert stats["benchmark_is_fallback"] is True

    def test_empty_data_returns_empty_curve(self):
        fetcher = _Fetcher(pd.DataFrame())
        curve, stats = _build_benchmark(_Req(), fetcher, pd.DataFrame(), [], 1e6)

        assert curve == []
        assert stats["benchmark_is_fallback"] is True


class TestIndexFetch:
    """修复验证：基准必须走指数专用接口，且 fallback 时抹除相对指标。"""

    def test_to_index_symbol(self):
        from finhack_pro.webui.services import _to_index_symbol
        assert _to_index_symbol("000300.SH") == "sh000300"
        assert _to_index_symbol("399006.SZ") == "sz399006"
        assert _to_index_symbol("000905.SH") == "sh000905"
        assert _to_index_symbol("sh000300") == "sh000300"

    def test_index_fetch_uses_index_api_and_filters_dates(self, monkeypatch):
        """_fetch_index_daily 调 stock_zh_index_daily 并按区间过滤。"""
        import types
        full = pd.DataFrame({
            "date": pd.to_datetime(["2023-12-01", "2024-01-02", "2024-02-01", "2024-05-01"]),
            "open": [1, 2, 3, 4], "high": [1, 2, 3, 4], "low": [1, 2, 3, 4],
            "close": [100, 110, 120, 130], "volume": [1, 1, 1, 1],
        })
        captured = {}

        def fake_index_daily(symbol):
            captured["symbol"] = symbol
            return full

        fake_ak = types.SimpleNamespace(stock_zh_index_daily=fake_index_daily)
        monkeypatch.setitem(__import__("sys").modules, "akshare", fake_ak)

        out = _real_fetch_index_daily("000300.SH", "2024-01-01", "2024-03-01")

        assert captured["symbol"] == "sh000300"
        assert len(out) == 2  # 只保留 01-02、02-01
        assert list(out["close"]) == [110, 120]

    def test_fallback_stats_drop_relative_metrics(self):
        """退化为标的自身时，stats 不含 alpha/beta，且带可读的基准名称。"""
        fetcher = _Fetcher(raises=True)
        _, stats = _build_benchmark(_Req(), fetcher, _bars(), _equity_from(_bars()["close"]), 1e6)
        assert stats["benchmark_is_fallback"] is True
        assert "alpha" not in stats and "beta" not in stats
        assert "自身买入持有" in stats["benchmark_name"]

    def test_real_index_stats_keep_relative_metrics(self, monkeypatch):
        """真指数路径保留 alpha/beta，benchmark_name 为代码本身。"""
        bench = _bars(n=20, start=100.0, step=1.0)
        monkeypatch.setattr(_svc, "_fetch_index_daily", lambda *a, **k: bench)
        _, stats = _build_benchmark(_Req(), _Fetcher(), _bars(), _equity_from(bench["close"]), 1e6)
        assert stats["benchmark_is_fallback"] is False
        assert stats["benchmark_name"] == "000300.SH"
        assert "alpha" in stats and "beta" in stats


class TestGuardrailFields:
    """可信度护栏字段必须能进入 API 响应模型（否则前端拿不到）。"""

    def test_backtest_metrics_accepts_guardrail_fields(self):
        from finhack_pro.webui.models import BacktestMetrics
        m = BacktestMetrics(
            benchmark_name="000300.SH",
            sample_days=242,
            annual_return_reliable=True,
            risk_free_rate=0.02,
            run_config={"slippage": 0.001},
            data_fingerprint="abc123",
            benchmark_is_fallback=False,
        )
        d = m.model_dump()
        assert d["sample_days"] == 242
        assert d["annual_return_reliable"] is True
        assert d["benchmark_name"] == "000300.SH"
        assert d["data_fingerprint"] == "abc123"
        assert d["run_config"] == {"slippage": 0.001}
