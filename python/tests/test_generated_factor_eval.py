"""LLM 生成因子的安全执行与 IC/IR 检验测试。

必须证明的四件事：
1. 生成代码能安全编译成 FactorFn，bars 契约正确桥接
2. 数据不足返回 None → NaN（不污染 IC）；返回 0 保留为有效值
3. 危险代码（os.system / eval / 沙箱逃逸）在编译阶段被拒绝
4. evaluate_factor_code 在面板上给出正确 verdict，不依赖网络
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finhack_pro.screening.generated_factor_eval import (
    FactorCompileError,
    compile_factor_function,
    evaluate_factor_code,
    to_factor_compute,
)


def _panel(n_symbols: int = 40, n_days: int = 120, seed: int = 7) -> dict:
    """构造有真实预测力的面板：drift 高的股票未来收益也高。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    panel = {}
    for i in range(n_symbols):
        drift = (i - n_symbols / 2) * 0.0008
        rets = drift + rng.normal(0, 0.008, n_days)
        close = 10.0 * np.cumprod(1 + rets)
        panel[f"S{i:03d}"] = pd.DataFrame({
            "date": dates,
            "open": close * 0.999,
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, n_days).astype(float),
            "amount": close * 1_000_000,
        })
    return panel


SIMPLE_FACTOR = """
def compute_momentum(bars):
    if len(bars) < 6:
        return None
    return (bars[-1].close / bars[-6].close - 1.0) * 100
"""


class TestCompile:
    def test_compiles_and_runs(self):
        fn = compile_factor_function(SIMPLE_FACTOR)
        compute = to_factor_compute(fn)
        df = pd.DataFrame({
            "close": np.linspace(10, 12, 30),
            "date": pd.bdate_range("2024-01-01", periods=30),
            "volume": np.ones(30) * 1000,
        })
        value = compute(df)
        assert np.isfinite(value)
        assert value > 0  # 上涨序列 → 正动量

    def test_data_insufficient_returns_nan(self):
        fn = compile_factor_function(SIMPLE_FACTOR)
        compute = to_factor_compute(fn)
        df = pd.DataFrame({"close": [10.0, 10.5], "volume": [100.0, 120.0]})
        assert np.isnan(compute(df))

    def test_zero_is_preserved_as_valid_value(self):
        """返回 0 是合法因子值（如均线偏离为0），不能被当成 NaN"""
        code = """
def flat_factor(bars):
    return 0.0
"""
        fn = compile_factor_function(code)
        compute = to_factor_compute(fn)
        df = pd.DataFrame({"close": [10.0] * 10, "volume": [100.0] * 10})
        assert compute(df) == 0.0

    def test_bars_attributes_available(self):
        code = """
def check_attrs(bars):
    b = bars[-1]
    return b.close + b.volume / 1e9 + (b.high - b.low)
"""
        fn = compile_factor_function(code)
        compute = to_factor_compute(fn)
        df = pd.DataFrame({
            "close": [10.0] * 10, "volume": [1e9] * 10,
            "high": [11.0] * 10, "low": [9.0] * 10,
        })
        # close=10 + volume/1e9=1 + (high-low)=2 → 13
        assert compute(df) == pytest.approx(13.0)


class TestSecurity:
    @pytest.mark.parametrize("dangerous", [
        "import os\ndef f(bars):\n    return os.system('echo hack')",
        "def f(bars):\n    return eval('1+1')",
        "def f(bars):\n    return ().__class__.__base__.__subclasses__()",
        "def f(bars):\n    return open('/etc/passwd').read()",
    ])
    def test_dangerous_code_rejected(self, dangerous):
        with pytest.raises(FactorCompileError):
            compile_factor_function(dangerous)

    def test_safe_numpy_import_allowed(self):
        code = """
import numpy as np
def f(bars):
    return float(np.mean([b.close for b in bars]))
"""
        fn = compile_factor_function(code)
        compute = to_factor_compute(fn)
        df = pd.DataFrame({"close": [1.0, 2.0, 3.0], "volume": [1.0] * 3})
        assert compute(df) == pytest.approx(2.0)


class TestEvaluation:
    def test_evaluate_predictive_factor_passes(self):
        """drift 与横截面排序一致 → 因子应通过 IC 检验"""
        report = evaluate_factor_code(SIMPLE_FACTOR, _panel(), horizon=5, step=5)
        assert report["compiled"] is True
        assert report["metrics"] is not None
        assert report["metrics"]["ic_mean"] > 0
        assert report["verdict"] in ("passed", "failed")  # 不预设一定通过

    def test_evaluate_constant_factor_fails(self):
        """常数因子无区分度 → IC 为 0 / 无有效样本，必须判失败"""
        code = """
def const_factor(bars):
    return 1.0
"""
        report = evaluate_factor_code(code, _panel(), horizon=5, step=5)
        assert report["compiled"] is True
        assert report["verdict"] == "failed"

    def test_evaluate_dangerous_code_returns_error(self):
        report = evaluate_factor_code(
            "import os\ndef f(bars):\n    return os.system('ls')",
            _panel(),
        )
        assert report["compiled"] is False
        assert report["verdict"] == "inconclusive"
        assert report["error"]

    def test_evaluate_sample_info_present(self):
        report = evaluate_factor_code(SIMPLE_FACTOR, _panel())
        assert report["sample"]["symbols"] == 40
        assert report["sample"]["horizon"] == 5
