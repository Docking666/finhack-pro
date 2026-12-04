"""筛查关卡（G0→G3）与因子层归因的测试。

要证明的六件事：

1. 干净因子能一路过到 G3，且报告可序列化、带 schema 版本
2. 缺基准时 G3 记 skipped 而**不是** failed（"不知道"不等于"不行"）
3. 明确要求归因时，缺基准才算失败
4. 弱因子在 G1 就短路，不浪费后面两关的算力
5. 负 IC 因子能过 G1，但必须带 direction=-1 与"样本外复核"的告警
6. 关卡不得改调用方 evaluator 的配置（隐蔽的状态污染）
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from finhack_pro.screening import FactorRegistry
from finhack_pro.screening import factor_attribution as attr_mod
from finhack_pro.screening import gates as gates_mod
from finhack_pro.screening.factor_attribution import (
    AttributionConfig,
    AttributionResult,
    LegStats,
    attribute_factor,
)
from finhack_pro.screening.factor_eval import (
    FactorEvalConfig,
    FactorEvalResult,
    FactorEvaluator,
)
from finhack_pro.screening.gates import (
    SCHEMA_VERSION,
    GateConfig,
    dump_reports,
    run_gates,
    run_gates_batch,
)


def _market_panel(n_days: int = 320, n_symbols: int = 30, seed: int = 3) -> dict:
    """带共同市场因子的面板：r_i = r_mkt + quality_i + 噪声。

    quality 从低到高排，使"动量"类因子天然带 α —— 用来验证归因能识别真 α。
    volume 按标的不同而不同，且与收益无关 —— 用来构造"纯 β"因子。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    mkt = rng.normal(0.0001, 0.010, n_days)
    panel = {}
    for i in range(n_symbols):
        quality = (i - n_symbols / 2) * 0.0005
        rets = mkt + quality + rng.normal(0, 0.006, n_days)
        close = 10.0 * np.cumprod(1 + rets)
        panel[f"S{i:03d}"] = pd.DataFrame({
            "date": dates,
            "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close,
            "volume": np.full(n_days, 1e6 * (1 + ((i * 7) % 31) * 0.05)),
        })
    return panel


def _bench(n_days: int = 320, seed: int = 3) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    return pd.Series(100.0 * np.cumprod(1 + rng.normal(0.0001, 0.010, n_days)), index=dates)


def _mom20(df: pd.DataFrame) -> float:
    if len(df) < 21:
        return float("nan")
    return float(df["close"].iloc[-1] / df["close"].iloc[-21] - 1.0)


def _registry() -> FactorRegistry:
    reg = FactorRegistry()
    reg.register("mom20", "20日动量", _mom20, min_bars=21)
    reg.register("neg_mom", "反向动量", lambda df: -_mom20(df), min_bars=21)
    reg.register("vol_level", "成交量水平", lambda df: float(df["volume"].iloc[-1]), min_bars=1)
    return reg


EVAL_CFG = dict(horizon=5, step=5, min_symbols=20, min_periods=10)
GATE_CFG = GateConfig(min_periods=10)
ATTR_CFG = AttributionConfig(horizon=5, step=5, min_periods=10)


def _evaluator() -> FactorEvaluator:
    return FactorEvaluator(_registry(), FactorEvalConfig(**EVAL_CFG))


class TestGateFlow:
    def test_clean_factor_passes_all_gates(self):
        r = run_gates(
            _evaluator(), _market_panel(), "mom20",
            benchmark=_bench(), benchmark_name="合成基准",
            config=GATE_CFG, attribution_config=ATTR_CFG,
        )

        assert r.verdict == "pass"
        assert [g.id for g in r.gates] == ["G0", "G1", "G2", "G3"]
        assert all(g.status == "passed" for g in r.gates)
        assert r.failed_at is None
        assert r.direction == 1

    def test_missing_benchmark_skips_attribution_not_fails(self):
        r = run_gates(_evaluator(), _market_panel(), "mom20", config=GATE_CFG)

        assert r.verdict == "pass"
        assert r.gate("G3").status == "skipped"
        assert any("G3" in c for c in r.caveats)

    def test_require_attribution_fails_without_benchmark(self):
        r = run_gates(
            _evaluator(), _market_panel(), "mom20",
            config=GateConfig(min_periods=10, require_attribution=True),
        )

        assert r.verdict == "fail"
        assert r.failed_at == "G3"

    def test_weak_factor_short_circuits_at_g1(self):
        """无预测力的因子不该消耗 G2/G3 的算力。"""
        panel = _market_panel()
        reg = FactorRegistry()
        # 收盘价的小数部分：横截面有差异、逐期变化、但与未来收益无关
        reg.register("frac_price", "价格小数部分", lambda df: float(df["close"].iloc[-1] % 1.0), min_bars=1)
        r = run_gates(
            FactorEvaluator(reg, FactorEvalConfig(**EVAL_CFG)),
            panel, "frac_price", config=GATE_CFG,
        )

        assert r.verdict == "fail"
        assert r.failed_at == "G1"
        assert len(r.gates) == 2  # 短路：G2/G3 未执行

    def test_negative_ic_passes_g1_with_warning(self):
        r = run_gates(_evaluator(), _market_panel(), "neg_mom", config=GATE_CFG)

        assert r.direction == -1
        assert r.gate("G1").status == "passed"
        assert any("样本外" in c for c in r.caveats)

    def test_gate_does_not_mutate_evaluator_config(self):
        ev = _evaluator()
        before = (ev.config.min_periods, ev.config.min_ic, ev.config.min_icir, ev.config.t_stat_min)
        run_gates(ev, _market_panel(), "mom20", config=GateConfig(min_periods=99))
        after = (ev.config.min_periods, ev.config.min_ic, ev.config.min_icir, ev.config.t_stat_min)

        assert before == after

    def test_report_schema_and_serialisation(self):
        r = run_gates(_evaluator(), _market_panel(), "mom20", config=GATE_CFG)
        d = r.to_dict()

        assert d["schema_version"] == SCHEMA_VERSION
        assert d["factor"] == "mom20"
        assert isinstance(d["gates"], list) and len(d["gates"]) == 4
        json.dumps(d, ensure_ascii=False)  # 必须可直接落盘

    def test_dump_reports_roundtrip(self, tmp_path):
        reports = run_gates_batch(
            _evaluator(), _market_panel(), ["mom20", "neg_mom"], config=GATE_CFG
        )
        path = dump_reports(reports, tmp_path / "gates.json")
        payload = json.loads(path.read_text(encoding="utf-8"))

        assert payload["schema_version"] == SCHEMA_VERSION
        assert payload["count"] == 2
        assert payload["reports"][0]["verdict"] == "pass"

    def test_batch_sorted_by_verdict_then_icir(self):
        reports = run_gates_batch(
            _evaluator(), _market_panel(), ["neg_mom", "mom20"], config=GATE_CFG
        )
        assert reports[0].verdict == "pass"


class TestStructureGate:
    def _result_with(self, **kw) -> FactorEvalResult:
        base = dict(
            factor="x", ic_mean=0.06, icir=0.8, t_stat=3.0, periods=50,
            monotonicity=0.9, rank_autocorr=0.8,
            group_returns=[-0.01, -0.005, 0.0, 0.005, 0.01],
        )
        base.update(kw)
        return FactorEvalResult(**base)

    def test_high_turnover_rejected(self):
        g = gates_mod._gate_structure(
            self._result_with(rank_autocorr=0.02), GATE_CFG, None, "x"
        )
        assert g.status == "failed"
        assert "换手过高" in g.reason

    def test_low_monotonicity_rejected(self):
        g = gates_mod._gate_structure(
            self._result_with(monotonicity=0.2), GATE_CFG, None, "x"
        )
        assert g.status == "failed"
        assert "单调性" in g.reason

    def test_collinear_only_warns(self):
        corr = pd.DataFrame([[1.0, 0.95], [0.95, 1.0]], index=["x", "y"], columns=["x", "y"])
        g = gates_mod._gate_structure(self._result_with(), GATE_CFG, corr, "x")

        assert g.status == "passed"   # 只看不杀
        assert "相关" in g.reason

    def test_nan_monotonicity_skips(self):
        g = gates_mod._gate_structure(
            self._result_with(monotonicity=float("nan")), GATE_CFG, None, "x"
        )
        assert g.status == "skipped"


class TestAttribution:
    def test_has_alpha_for_quality_factor(self):
        r = attribute_factor(
            _evaluator(), _market_panel(), "mom20", _bench(),
            benchmark_name="合成基准", config=ATTR_CFG,
        )

        assert r.available is True
        assert r.verdict == "has_alpha"
        assert r.long_short is not None and r.long_short.alpha_t > 2
        assert r.long_leg is not None and r.long_leg.beta == pytest.approx(1.0, abs=0.3)
        assert r.long_leg.r2 > 0.5   # 多头腿收益大头来自市场 → 归因确实在起作用

    def test_pure_beta_classification(self):
        """分类逻辑直接单测：用合成 LegStats 覆盖四种标签。

        为什么不拿真实面板去凑：固定分组 + 固定质量的合成数据会让组间价差
        恒定，回归残差极小 → α 的 t 值天然虚高，凑不出"纯 β"的样本。
        分类逻辑本身是可独立验证的，就该直接测它。
        """
        def _leg(name: str, alpha_t: float, beta: float, beta_t: float) -> LegStats:
            return LegStats(name=name, alpha_t=alpha_t, beta=beta, beta_t=beta_t)

        def _verdict_of(ls: LegStats, lg: LegStats) -> str:
            return attr_mod._verdict(
                AttributionResult(factor="x", available=True, long_short=ls, long_leg=lg)
            )

        assert _verdict_of(
            _leg("ls", 3.0, 0.5, 3.0), _leg("lg", 1.0, 1.0, 20.0)
        ) == "exposure_skewed"
        assert _verdict_of(
            _leg("ls", 3.0, 0.02, 0.1), _leg("lg", 2.5, 1.0, 20.0)
        ) == "has_alpha"
        # 多头腿显著、多空腿不显著 → 只多可用、多空不可用
        assert _verdict_of(
            _leg("ls", 1.98, 0.02, 0.1), _leg("lg", 2.49, 1.04, 15.3)
        ) == "long_only_alpha"
        assert _verdict_of(
            _leg("ls", 0.4, 0.02, 0.1), _leg("lg", 0.6, 1.02, 22.0)
        ) == "pure_beta"
        assert _verdict_of(
            _leg("ls", 0.4, 0.02, 0.1), _leg("lg", 1.5, 0.45, 8.0)
        ) == "insignificant"
        # 按给定方向仍显著为负 → 方向标错，绝不能算"有 α"
        assert _verdict_of(
            _leg("ls", -2.4, 0.02, 0.1), _leg("lg", -1.0, 0.9, 20.0)
        ) == "inverted"

    def test_negative_ic_factor_flipped_by_direction(self):
        """负 IC 因子：direction=-1 时 α 应为正，按 +1 归因则为负。

        这是实盘会亏钱的坑：用 |α t| 判定会把"反向用才赚"当成"正向有 α"。
        """
        ev = _evaluator()
        panel = _market_panel()
        bench = _bench()

        # neg_mom 是 mom20 的相反数 → IC 为负
        r_neg = ev.evaluate(panel, "neg_mom")
        assert r_neg.direction == -1

        flipped = attribute_factor(
            ev, panel, "neg_mom", bench, config=ATTR_CFG, direction=-1
        )
        raw = attribute_factor(
            ev, panel, "neg_mom", bench, config=ATTR_CFG, direction=1
        )
        assert flipped.available and raw.available
        assert flipped.long_short.alpha_annual > 0
        assert raw.long_short.alpha_annual < 0
        assert flipped.long_short.alpha_annual == pytest.approx(
            -raw.long_short.alpha_annual, rel=0.05
        )

    def test_fixed_rank_factor_still_returns_numbers(self):
        """成交量水平与收益无关，但仍应产出可解释的回归结果（机制正确性）。"""
        r = attribute_factor(
            _evaluator(), _market_panel(), "vol_level", _bench(), config=ATTR_CFG
        )

        assert r.available is True
        assert r.long_short is not None and r.long_short.obs > 0
        assert r.long_leg is not None and r.long_leg.r2 == pytest.approx(
            r.long_leg.r2
        )  # 非 NaN

    def test_no_benchmark_is_unavailable(self):
        r = attribute_factor(_evaluator(), _market_panel(), "mom20", None)
        assert r.available is False
        assert "未提供基准" in r.reason
        assert r.long_leg is None

    def test_low_coverage_rejected(self):
        r = attribute_factor(
            _evaluator(), _market_panel(), "mom20", _bench().iloc[:40], config=ATTR_CFG
        )
        assert r.available is False
        assert "覆盖率" in r.reason

    def test_zero_variance_benchmark_rejected(self):
        flat = pd.Series(
            100.0, index=pd.bdate_range("2023-01-02", periods=320)
        )
        r = attribute_factor(
            _evaluator(), _market_panel(), "mom20", flat, config=ATTR_CFG
        )
        assert r.available is False
        assert "方差" in r.reason

    def test_insufficient_periods(self):
        r = attribute_factor(
            _evaluator(), _market_panel(), "mom20", _bench(),
            config=AttributionConfig(min_periods=999, horizon=5, step=5),
        )
        assert r.available is False
        assert "样本不足" in r.reason

    def test_result_serialisation(self):
        r = attribute_factor(
            _evaluator(), _market_panel(), "mom20", _bench(),
            benchmark_name="合成基准", config=ATTR_CFG,
        )
        d = r.to_dict()
        assert d["long_leg"]["obs"] > 0
        json.dumps(d, ensure_ascii=False)
