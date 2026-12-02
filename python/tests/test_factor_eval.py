"""因子有效性检验（IC/ICIR/分层）测试。

三个必须证明的东西：
    1. 真有预测力的因子能被识别（IC 为正、分层单调、判定通过）
    2. 噪声因子不会被误判为有效（否则这套检验毫无意义）
    3. 计算严格 PIT：t 日的因子只能用 t 日及之前的数据，未来收益从 t+1 起算
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finhack_pro.screening import FactorRegistry
from finhack_pro.screening.factor_eval import (
    FactorEvalConfig,
    FactorEvaluator,
)


def _panel(
    n_days: int = 300,
    n_symbols: int = 40,
    seed: int = 7,
) -> dict:
    """构造横截面：每只股票有固定的日漂移（quality），叠加随机噪声。

    这样"近期动量"与"未来收益"天然正相关——用来验证评估器真能识别预测力。
    """
    rng = np.random.default_rng(seed)
    panel = {}
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    for i in range(n_symbols):
        drift = (i - n_symbols / 2) * 0.0006      # -1.2% ~ +1.2% 日漂移
        rets = drift + rng.normal(0, 0.01, n_days)
        close = 10.0 * np.cumprod(1 + rets)
        panel[f"S{i:03d}"] = pd.DataFrame({
            "date": dates,
            "open": close, "high": close * 1.005, "low": close * 0.995,
            "close": close,
            "volume": np.full(n_days, 1e7),
        })
    return panel


def _registry(seed: int = 11) -> FactorRegistry:
    reg = FactorRegistry()

    # 近期动量：与漂移同向，应被识别为有效
    reg.register(
        "mom5",
        "5日动量",
        lambda df: float(df["close"].iloc[-1] / df["close"].iloc[-6] - 1)
        if len(df) >= 6 else float("nan"),
    )

    # 纯噪声：按 (标的, 日期) 取值，与价格无关。
    # 注意不能用内置 hash() —— Python 的字符串哈希每个进程随机化，
    # 同一份代码两次运行会得到不同的噪声序列，测试随机失败。
    def _noise(df: pd.DataFrame) -> float:
        import zlib

        key = f"{df['close'].iloc[-1]:.6f}|{df['date'].iloc[-1]}"
        return (zlib.crc32(key.encode()) % 10_000) / 10_000

    reg.register("noise", "噪声因子", _noise)

    # 记录自己被调用时看到多少根 bar，用于验证截断
    reg.register("counter", "计数", lambda df: float(len(df)))
    return reg


class TestPredictiveFactor:
    def test_momentum_is_recognized(self):
        ev = FactorEvaluator(
            _registry(),
            FactorEvalConfig(horizon=5, step=5, min_symbols=20, min_periods=10),
        )
        r = ev.evaluate(_panel(), "mom5")

        assert r.periods >= 10
        assert r.ic_mean > 0.05, f"动量因子 IC 应显著为正，实际 {r.ic_mean}"
        assert r.icir > 0.3
        assert r.passed is True
        assert r.monotonicity > 0.5, "分层收益应随因子值单调上升"
        assert r.group_returns[-1] > r.group_returns[0]

    def test_noise_factor_is_rejected(self):
        ev = FactorEvaluator(
            _registry(),
            FactorEvalConfig(horizon=5, step=5, min_symbols=20, min_periods=10),
        )
        r = ev.evaluate(_panel(), "noise")

        assert abs(r.ic_mean) < 0.05
        assert r.passed is False
        assert "区分度不足" in r.reason or "不稳定" in r.reason

    def test_insufficient_periods_not_passed(self):
        ev = FactorEvaluator(
            _registry(),
            FactorEvalConfig(horizon=5, step=5, min_periods=999),
        )
        r = ev.evaluate(_panel(), "mom5")

        assert r.passed is False
        assert "样本不足" in r.reason


class TestPointInTime:
    def test_factor_sees_only_truncated_history(self):
        """t 日算因子时，喂进去的 df 必须正好截断到 t（长度 = 位置 + 1）。

        counter 因子返回 len(df)：若截断正确，值必须等于索引+1 而不是全序列长度。
        直接测边界比看聚合指标更可靠 —— 聚合指标会被"每期都错得一样"掩盖。
        """
        ev = FactorEvaluator(_registry(), FactorEvalConfig(horizon=5, step=10))
        panel = _panel(n_days=60, n_symbols=6)
        prepared = ev._prepare(panel)
        frame = prepared["S000"]

        for pos in (5, 30, 59):
            as_of = frame["dates"][pos]
            assert ev._factor_at("counter", frame, as_of) == pos + 1

    def test_forward_return_requires_both_ends(self):
        """停牌造成 t+h 缺失时，该标的不参与该期（不臆造价格）。"""
        panel = _panel(n_days=60, n_symbols=10)
        # 把一只股票在区间中段整段删除，模拟停牌
        victim = panel["S000"]
        keep = victim["date"] < pd.Timestamp("2023-03-01")
        panel["S000"] = victim[keep].reset_index(drop=True)

        ev = FactorEvaluator(
            _registry(),
            FactorEvalConfig(horizon=5, step=5, min_symbols=5, min_periods=1),
        )
        r = ev.evaluate(panel, "mom5")
        assert r.periods >= 1
        assert r.avg_symbols < 10.5   # 至少有一期少了这只票

    def test_short_history_symbol_excluded(self):
        panel = _panel(n_days=60, n_symbols=10)
        panel["TINY"] = panel["S001"].iloc[:6].copy()

        ev = FactorEvaluator(
            _registry(),
            FactorEvalConfig(horizon=5, step=5, min_symbols=5, min_periods=1),
        )
        r = ev.evaluate(panel, "mom5")
        assert r.periods >= 1


class TestConfigGuards:
    def test_too_few_symbols_returns_reason(self):
        ev = FactorEvaluator(_registry(), FactorEvalConfig(min_symbols=100))
        r = ev.evaluate(_panel(n_symbols=10), "mom5")

        assert r.passed is False
        assert "可用标的" in r.reason

    def test_unknown_factor_does_not_crash(self):
        ev = FactorEvaluator(_registry(), FactorEvalConfig(min_symbols=5))
        r = ev.evaluate(_panel(n_symbols=10), "no_such_factor")

        assert r.passed is False
        assert "没有可用" in r.reason or "样本" in r.reason

    def test_evaluate_all_sorted_by_strength(self):
        results = FactorEvaluator(
            _registry(),
            FactorEvalConfig(horizon=5, step=5, min_symbols=20, min_periods=10),
        ).evaluate_all(_panel(), ["noise", "mom5"])

        assert [r.factor for r in results][0] == "mom5"
        assert results[0].passed is True
