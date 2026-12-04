"""多因子合成打分的测试。

三个必须证明的东西：
1. 有真实信号的成分合成后 IC 明显高于纯噪声成分（合成不是凑数）
2. 缺任一成分的标的不参与打分（不补中性值，防"算不出"伪装成"中性"）
3. 打分严格 PIT：同一 as_of 下只用该日及之前的数据
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finhack_pro.screening import FactorRegistry
from finhack_pro.screening.composite import (
    CompositeSpec,
    composite_scores,
    evaluate_composite,
)
from finhack_pro.screening.factor_eval import FactorEvalConfig, FactorEvaluator


def _panel(n_days: int = 320, n_symbols: int = 40, seed: int = 5) -> dict:
    """quality 高的股票未来收益高；quality 同时驱动一个可观测因子。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    panel = {}
    for i in range(n_symbols):
        quality = (i - n_symbols / 2) * 0.0009
        rets = quality + rng.normal(0, 0.008, n_days)
        close = 10.0 * np.cumprod(1 + rets)
        panel[f"S{i:03d}"] = pd.DataFrame({
            "date": dates,
            "open": close, "high": close * 1.005, "low": close * 0.995,
            "close": close,
            # 成交量与 quality 无关（打乱序号），否则"噪声"因子会带上微弱信号
            "volume": np.full(n_days, 1e6 * (1 + ((i * 7) % 40) * 0.05)),
        })
    return panel


def _registry() -> FactorRegistry:
    reg = FactorRegistry()
    # 有信息：近 20 日收益（与 quality 同向）
    reg.register(
        "good", "近20日收益",
        lambda df: float(df["close"].iloc[-1] / df["close"].iloc[-21] - 1) if len(df) >= 21 else float("nan"),
        min_bars=21,
    )
    # 噪声：价格的循环小数部分，与 quality 无关
    reg.register(
        "noise", "价格小数部分",
        lambda df: float(df["close"].iloc[-1] % 1.0),
        min_bars=1,
    )
    # 缺数据的因子：永远返回 None
    reg.register("empty", "永远算不出", lambda df: None, min_bars=1)
    return reg


def _ev() -> FactorEvaluator:
    return FactorEvaluator(
        _registry(), FactorEvalConfig(horizon=5, step=5, min_symbols=20, min_periods=10)
    )


class TestCompositeEvaluation:
    def test_signal_component_beats_noise(self):
        ev = _ev()
        panel = _panel()
        good = evaluate_composite(
            ev, panel, CompositeSpec([("good", 1)], name="g"), horizon=5, step=5, min_periods=10
        )
        noise = evaluate_composite(
            ev, panel, CompositeSpec([("noise", 1)], name="n"), horizon=5, step=5, min_periods=10
        )
        assert good.ic_mean > 0.05
        # 噪声因子在有限样本里也可能蹭到零点几的 IC，只要求信号明显更强
        assert good.ic_mean > 2 * abs(noise.ic_mean)
        assert good.passed is True

    def test_mixing_noise_does_not_invert_signal(self):
        """掺入噪声成分后信号方向不能反，只是被稀释。"""
        ev = _ev()
        panel = _panel()
        mixed = evaluate_composite(
            ev, panel,
            CompositeSpec([("good", 1), ("noise", 1)], name="mix"),
            horizon=5, step=5, min_periods=10,
        )
        assert mixed.ic_mean > 0
        assert mixed.periods > 0

    def test_missing_component_excluded(self):
        """含永远算不出的成分 → 没有标的能打分，不得静默补值。"""
        ev = _ev()
        r = evaluate_composite(
            ev, _panel(),
            CompositeSpec([("good", 1), ("empty", 1)], name="bad"),
            horizon=5, step=5, min_periods=10,
        )
        assert r.periods == 0
        assert "没有可用" in r.note

    def test_insufficient_symbols_reported(self):
        ev = _ev()
        r = evaluate_composite(
            ev, _panel(n_symbols=10), CompositeSpec([("good", 1)]),
            horizon=5, step=5, min_symbols=30,
        )
        assert r.passed is False
        assert "可用标的" in r.note

    def test_result_serialisation(self):
        ev = _ev()
        r = evaluate_composite(
            ev, _panel(), CompositeSpec([("good", 1), ("noise", -1)], name="x"),
            horizon=5, step=5, min_periods=10,
        )
        d = r.to_dict()
        assert d["name"] == "x"
        assert d["components"] == ["good+", "noise-"]
        assert isinstance(d["icir"], float)


class TestCompositeScores:
    def test_scores_sorted_desc(self):
        ev = _ev()
        panel = _panel()
        prep = ev._prepare(panel)
        as_of = prep["S000"]["dates"][-1]
        s = composite_scores(ev, panel, CompositeSpec([("good", 1)]), as_of, prepared=prep)

        assert len(s) == len(panel)
        assert list(s.values) == sorted(s.values, reverse=True)

    def test_missing_component_symbol_excluded(self):
        ev = _ev()
        panel = _panel()
        # 把一只标的的历史截短，使其 early as_of 算不出 good
        panel["SHORT"] = panel["S000"].iloc[:3].copy()
        prep = ev._prepare(panel)
        as_of = prep["S000"]["dates"][0]
        s = composite_scores(
            ev, panel, CompositeSpec([("good", 1)]), as_of, prepared=prep
        )
        # 第 0 天谁都没 21 根 bar → 空，而不是返回一堆 0
        assert s.empty or "SHORT" not in s.index

    def test_pit_uses_only_past_bars(self):
        """t 日的得分不得用到 t 之后的数据：把未来价格改掉，得分必须不变。"""
        ev = _ev()
        panel = _panel()
        prep = ev._prepare(panel)
        as_of = prep["S000"]["dates"][100]

        before = composite_scores(ev, panel, CompositeSpec([("good", 1)]), as_of, prepared=prep)

        tampered = {k: v.copy() for k, v in panel.items()}
        for k, df in tampered.items():
            idx = df.index[df["date"] == as_of]
            if len(idx):
                df.loc[idx[0] + 1 :, "close"] *= 5.0  # 未来价格翻五倍
        prep2 = ev._prepare(tampered)
        after = composite_scores(ev, tampered, CompositeSpec([("good", 1)]), as_of, prepared=prep2)

        pd.testing.assert_series_equal(before, after)


class TestSpecValidation:
    def test_empty_components_rejected(self):
        with pytest.raises(ValueError):
            CompositeSpec([])

    def test_unknown_method_rejected(self):
        with pytest.raises(ValueError):
            CompositeSpec([("good", 1)], method="magic")

    def test_rank_method_works(self):
        ev = _ev()
        r = evaluate_composite(
            ev, _panel(), CompositeSpec([("good", 1)], method="rank"),
            horizon=5, step=5, min_periods=10,
        )
        assert r.periods > 0
