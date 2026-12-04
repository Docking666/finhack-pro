"""自洽性检查 / IC 衰减 / 因子相关性 / 面板复用 的测试。

四个必须证明的东西：

1. 随机因子与有状态因子会被 G0 挡住（否则 IC 数字全是幻觉）
2. 正常因子不会被误判（误伤比放过更糟：会把好因子永久丢掉）
3. IC 衰减能给出可解释的半衰期
4. 面板只准备一次不改变任何结果（性能优化不得改口径）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finhack_pro.screening import FactorRegistry
from finhack_pro.screening.factor_eval import (
    FactorEvalConfig,
    FactorEvaluator,
    factor_correlation,
)


def _panel(n_days: int = 260, n_symbols: int = 30, seed: int = 7) -> dict:
    """每只票有固定日漂移 + 噪声，使动量与未来收益天然正相关。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    panel = {}
    for i in range(n_symbols):
        drift = (i - n_symbols / 2) * 0.0008
        rets = drift + rng.normal(0, 0.01, n_days)
        close = 10.0 * np.cumprod(1 + rets)
        panel[f"S{i:03d}"] = pd.DataFrame({
            "date": dates,
            "open": close, "high": close * 1.005, "low": close * 0.995,
            "close": close,
            "volume": np.full(n_days, 1e7),
        })
    return panel


def _mom5(df: pd.DataFrame) -> float:
    if len(df) < 6:
        return float("nan")
    return float(df["close"].iloc[-1] / df["close"].iloc[-6] - 1.0)


def _cfg(**kw) -> FactorEvalConfig:
    base = dict(horizon=5, step=5, min_symbols=20, min_periods=10)
    base.update(kw)
    return FactorEvalConfig(**base)


class TestSelfCheck:
    def test_random_factor_is_caught(self):
        reg = FactorRegistry()
        reg.register("rand", "随机因子", lambda df: float(np.random.rand()), min_bars=1)
        r = FactorEvaluator(reg, _cfg()).evaluate(_panel(), "rand")

        assert r.selfcheck["deterministic"] is False
        assert r.passed is False
        assert "结果不同" in r.reason

    def test_stateful_closure_is_caught(self):
        """闭包里累加计数 —— 典型 LLM 写法，结果随调用顺序漂移。"""
        reg = FactorRegistry()
        state = {"n": 0}

        def _stateful(df: pd.DataFrame) -> float:
            state["n"] += 1
            return float(df["close"].iloc[-1]) + state["n"]

        reg.register("stateful", "有状态因子", _stateful, min_bars=1)
        r = FactorEvaluator(reg, _cfg()).evaluate(_panel(), "stateful")

        assert r.selfcheck["deterministic"] is False
        assert r.passed is False

    def test_clean_factor_passes_selfcheck(self):
        reg = FactorRegistry()
        reg.register("mom5", "5日动量", _mom5, min_bars=6)
        r = FactorEvaluator(reg, _cfg()).evaluate(_panel(), "mom5")

        assert r.selfcheck["deterministic"] is True
        assert r.selfcheck["isolated"] is True
        assert r.selfcheck["violations"] == []

    def test_selfcheck_can_be_disabled(self):
        reg = FactorRegistry()
        reg.register("rand", "随机因子", lambda df: float(np.random.rand()), min_bars=1)
        r = FactorEvaluator(reg, _cfg(selfcheck=False)).evaluate(_panel(), "rand")

        assert r.selfcheck == {}

    def test_selfcheck_result_is_serialisable(self):
        reg = FactorRegistry()
        reg.register("mom5", "5日动量", _mom5, min_bars=6)
        d = FactorEvaluator(reg, _cfg()).evaluate(_panel(), "mom5").to_dict()

        assert "selfcheck" in d and "direction" in d and "rank_autocorr" in d
        assert d["selfcheck"]["deterministic"] is True


class TestDirection:
    def test_negative_ic_reports_direction_without_flipping(self):
        """反向因子必须标 direction=-1 且**不通过**，不能被自动翻成"有效"。"""
        reg = FactorRegistry()
        reg.register("neg_mom", "反向动量", lambda df: -_mom5(df), min_bars=6)
        r = FactorEvaluator(reg, _cfg()).evaluate(_panel(), "neg_mom")

        assert r.direction == -1
        assert r.passed is False
        assert "direction=-1" in r.reason
        # 关键：IC 仍是负的，没有被悄悄取反
        assert r.ic_mean < 0

    def test_positive_factor_direction(self):
        reg = FactorRegistry()
        reg.register("mom5", "5日动量", _mom5, min_bars=6)
        r = FactorEvaluator(reg, _cfg()).evaluate(_panel(), "mom5")
        assert r.direction == 1


class TestDecay:
    def test_decay_returns_all_horizons(self):
        reg = FactorRegistry()
        reg.register("mom5", "5日动量", _mom5, min_bars=6)
        ev = FactorEvaluator(reg, _cfg())
        d = ev.ic_decay(_panel(), "mom5", horizons=(1, 5, 10))

        assert set(d.ic_by_horizon) == {"1", "5", "10"}
        assert all(np.isfinite(v) for v in d.ic_by_horizon.values())
        # 合成面板是永久漂移，IC 不会衰减 —— 半衰期应为 None 而不是编一个数
        assert d.half_life is None
        assert d.to_dict()["factor"] == "mom5"

    def test_decay_on_empty_panel_is_honest(self):
        reg = FactorRegistry()
        reg.register("mom5", "5日动量", _mom5, min_bars=6)
        ev = FactorEvaluator(reg, _cfg())
        d = ev.ic_decay({}, "mom5")

        assert d.ic_by_horizon == {}
        assert d.half_life is None


class TestCorrelation:
    def test_self_correlation_is_one(self):
        reg = FactorRegistry()
        reg.register("mom5", "5日动量", _mom5, min_bars=6)
        ev = FactorEvaluator(reg, _cfg())
        corr = factor_correlation(ev, _panel(), ["mom5"])

        # 只有单个因子时会退回空表（无法两两比较），不得抛错
        assert corr.empty or corr.shape == (1, 1)

    def test_identical_factors_correlate_one(self):
        reg = FactorRegistry()
        reg.register("a", "动量A", _mom5, min_bars=6)
        reg.register("b", "动量B", lambda df: _mom5(df), min_bars=6)
        ev = FactorEvaluator(reg, _cfg())
        corr = factor_correlation(ev, _panel(), ["a", "b"])

        assert corr.shape == (2, 2)
        assert corr.loc["a", "b"] == pytest.approx(1.0, abs=1e-9)
        assert corr.loc["a", "a"] == pytest.approx(1.0, abs=1e-9)

    def test_opposite_factors_correlate_negative_one(self):
        reg = FactorRegistry()
        reg.register("a", "动量A", _mom5, min_bars=6)
        reg.register("b", "反向动量", lambda df: -_mom5(df), min_bars=6)
        ev = FactorEvaluator(reg, _cfg())
        corr = factor_correlation(ev, _panel(), ["a", "b"])

        assert corr.loc["a", "b"] == pytest.approx(-1.0, abs=1e-9)

    def test_empty_input_does_not_crash(self):
        reg = FactorRegistry()
        ev = FactorEvaluator(reg, _cfg())
        assert factor_correlation(ev, _panel(), []).empty
        assert factor_correlation(ev, {}, ["x"]).empty


class TestPanelReuse:
    def test_evaluate_all_matches_sequential(self):
        """批量评估与逐个评估必须完全同值 —— 复用面板不得改变任何口径。"""
        reg = FactorRegistry()
        reg.register("mom5", "5日动量", _mom5, min_bars=6)
        reg.register("neg_mom", "反向动量", lambda df: -_mom5(df), min_bars=6)
        panel = _panel()

        batch = {
            r.factor: r
            for r in FactorEvaluator(reg, _cfg()).evaluate_all(panel)
        }
        seq = {
            n: FactorEvaluator(reg, _cfg()).evaluate(panel, n)
            for n in ("mom5", "neg_mom")
        }
        for name in seq:
            assert batch[name].ic_mean == pytest.approx(seq[name].ic_mean, abs=1e-12)
            assert batch[name].icir == pytest.approx(seq[name].icir, abs=1e-12)
            assert batch[name].periods == seq[name].periods

    def test_prepared_panel_reuse(self):
        reg = FactorRegistry()
        reg.register("mom5", "5日动量", _mom5, min_bars=6)
        ev = FactorEvaluator(reg, _cfg())
        panel = _panel()
        prep = ev._prepare(panel)

        a = ev.evaluate(panel, "mom5")
        b = ev.evaluate(panel, "mom5", prepared=prep)
        assert a.ic_mean == pytest.approx(b.ic_mean, abs=1e-12)
