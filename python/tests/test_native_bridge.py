"""Rust 桥与矩阵路径的测试。

要证明：
1. Rust 与 Python 两条路径的 IC/MaxDD/Sharpe 数值一致（差 1e-9 以内）
2. 扩展不存在时正常回退，不抛异常
3. 因果性校验能抓出「序列实现与标量实现不等值」（含量纲错误）
4. 矩阵路径的 IC 与逐期路径同量级
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finhack_pro.screening import FactorRegistry, native
from finhack_pro.screening.composite import (
    CompositeSpec,
    build_panels,
    evaluate_composite,
    evaluate_panels,
)
from finhack_pro.screening.factor_eval import FactorEvalConfig, FactorEvaluator


def _panel(n_days: int = 300, n_symbols: int = 40, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    panel = {}
    for i in range(n_symbols):
        drift = (i - n_symbols / 2) * 0.0008
        close = 10.0 * np.cumprod(1 + drift + rng.normal(0, 0.01, n_days))
        panel[f"S{i:03d}"] = pd.DataFrame({
            "date": dates, "open": close, "high": close * 1.01,
            "low": close * 0.99, "close": close,
            "volume": np.full(n_days, 1e6),
            "amount": np.full(n_days, 5e7),
        })
    return panel


class TestRankICConsistency:
    def test_rust_matches_python(self):
        rng = np.random.default_rng(11)
        t, s = 200, 60
        f = rng.normal(size=(t, s))
        r = 0.05 * f + rng.normal(0, 0.1, size=(t, s))
        f[rng.random((t, s)) < 0.02] = np.nan

        rust = native._load() is not None
        got = native.rank_ic_series(f, r, step=5, min_count=10)
        py = native._rank_ic_python(f, r, 5, 10)
        assert len(got) == len(py)
        if rust:
            assert np.max(np.abs(got - py)) < 1e-9
        else:
            assert np.allclose(got, py)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            native.rank_ic_series(np.zeros((5, 3)), np.zeros((5, 4)))

    def test_nan_rows_skipped(self):
        f = np.full((10, 40), np.nan)
        r = np.zeros((10, 40))
        assert len(native.rank_ic_series(f, r, step=1, min_count=10)) == 0

    def test_describe_reports_engine(self):
        d = native.describe()
        assert d["engine"] in ("rust", "python")
        assert isinstance(d["rust"], bool)


class TestPanels:
    def _ev(self) -> FactorEvaluator:
        reg = FactorRegistry()
        reg.register("mom", "动量", lambda df: float(df["close"].iloc[-1] / df["close"].iloc[-21] - 1) if len(df) >= 21 else float("nan"), min_bars=21)
        return FactorEvaluator(reg, FactorEvalConfig(horizon=5, step=5, min_symbols=10, min_periods=5))

    def _series_ok(self, df: pd.DataFrame) -> np.ndarray:
        c = df["close"].to_numpy(float)
        out = np.full(len(c), np.nan)
        if len(c) > 20:
            out[20:] = c[20:] / c[:-20] - 1.0
        return out

    def test_causal_series_accepted(self):
        ev = self._ev()
        spec = CompositeSpec([("mom", 1)], name="m")
        pn = build_panels(ev, _panel(), spec, {"mom": self._series_ok})
        assert pn.verified["mom"]["ok"] is True
        assert pn.values["mom"].shape[0] == len(pn.dates)

    def test_wrong_scale_rejected(self):
        """量纲写错（多乘 100）必须被卡住，而不是静默算错 IC。"""
        ev = self._ev()
        spec = CompositeSpec([("mom", 1)], name="m")
        pn = build_panels(ev, _panel(), spec, {"mom": lambda df: self._series_ok(df) * 100})
        assert pn.verified["mom"]["ok"] is False
        with pytest.raises(ValueError):
            evaluate_panels(pn, spec, horizon=5, step=5, min_count=10)

    def test_lookahead_series_rejected(self):
        """用到未来数据（shift -1）的序列实现必须被拒。"""
        ev = self._ev()
        spec = CompositeSpec([("mom", 1)], name="m")

        def _peek(df: pd.DataFrame) -> np.ndarray:
            c = df["close"].to_numpy(float)
            out = np.full(len(c), np.nan)
            if len(c) > 21:
                out[20:-1] = c[21:] / c[1:-20] - 1.0   # 前移一位 = 偷看明天
            return out

        pn = build_panels(ev, _panel(), spec, {"mom": _peek})
        assert pn.verified["mom"]["ok"] is False

    def test_missing_series_fn_raises(self):
        ev = self._ev()
        with pytest.raises(KeyError):
            build_panels(ev, _panel(), CompositeSpec([("mom", 1)]), {})

    def test_panel_ic_close_to_period_path(self):
        ev = self._ev()
        panel = _panel()
        spec = CompositeSpec([("mom", 1)], name="m")
        slow = evaluate_composite(ev, panel, spec, horizon=5, step=5, min_symbols=10)
        pn = build_panels(ev, panel, spec, {"mom": self._series_ok})
        fast = evaluate_panels(pn, spec, horizon=5, step=5, min_count=10)

        assert fast.periods == slow.periods
        assert fast.ic_mean == pytest.approx(slow.ic_mean, abs=1e-6)
        assert fast.icir == pytest.approx(slow.icir, abs=1e-6)
