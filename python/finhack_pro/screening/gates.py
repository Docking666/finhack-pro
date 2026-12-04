"""因子筛查关卡（G0 自洽 → G1 统计 → G2 结构 → G3 归因）。

为什么要有这一层
----------------
``FactorEvaluator`` 只给"通过/不通过 + 一句原因"。研究、Web、MCP 三处各自再拼
一套判定，就会出现"同一个因子在报告里通过、在页面上不通过"的口径分裂。
本模块把判定策略**收在一处**，输出带版本的 ``GateReport``，三处共用。

与 ``FactorEvaluator.passed`` 的区别（重要）
-------------------------------------------
两者口径**故意不同**，别混用：

- ``passed``：能否**直接正向**用于打分。负 IC 一律不给过，因为生产端不知道该取反。
- ``GateReport.verdict``：是否**值得进入下一关**。负 IC 会给 ``pass``，但带
  ``direction=-1`` 和"须样本外复核"的 caveat —— 这类因子不是垃圾，
  是"方向待定"，直接丢掉会系统性错杀 A 股反转类因子。

关卡设计
--------
- **G0 自洽性**：确定性（同一输入两次同值）+ 隔离性（别处调用不污染）。
  随机因子、有状态闭包在这一关就该死，不该浪费后面三关的算力。
- **G1 统计层**：期数 / |IC| / |ICIR| / |t|。用 ``|IC|`` 而非 ``IC``，
  方向交给 ``direction`` 处理。
- **G2 结构层**：分层单调性 + 换手代理（因子秩自相关）。
  IC 好看但分组乱、或者每天换一遍仓的因子，到实盘都会被成本吃光。
- **G3 归因层**：α/β。见 ``factor_attribution``。基准缺失时记 ``skipped``
  —— **不计为失败**：我们不能因为没给基准就说因子无效。

门槛值不是真理，是默认值。要改就在 ``GateConfig`` 里改，别在调用处散落魔法数。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from finhack_pro.screening.factor_attribution import (
    AttributionConfig,
    AttributionResult,
    attribute_factor,
)
from finhack_pro.screening.factor_eval import FactorEvalResult, FactorEvaluator
from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)

#: 报告结构版本。字段增删时递增 —— 落盘的 JSON 要能被旧版本识别出来。
SCHEMA_VERSION = "1.0"


@dataclass
class GateConfig:
    """关卡门槛。改这里，别在调用处写魔法数。"""

    # ---- G0 自洽性 ----
    require_selfcheck: bool = True

    # ---- G1 统计层 ----
    min_periods: int = 20
    min_ic: float = 0.02
    min_icir: float = 0.30
    min_t: float = 2.0

    # ---- G2 结构层 ----
    min_monotonicity: float = 0.60
    #: 因子秩自相关下限。0.1 意味着隔一期排序几乎完全打乱 —— 换手极高，
    #: 双边成本轻松吃掉全部超额。低换手因子通常在 0.7 以上。
    min_rank_autocorr: float = 0.10
    #: 因子共线阈值。只标注不淘汰（尾部分位可能互补，必须人工判断）
    corr_warn: float = 0.85

    # ---- G3 归因层 ----
    min_alpha_t: float = 2.0
    max_ls_beta: float = 0.30
    #: 未提供基准时是否算失败。默认 False＝记 skipped
    require_attribution: bool = False


@dataclass
class Gate:
    """单关结果。``status`` 只有 passed / failed / skipped 三种。"""

    id: str
    title: str
    status: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "metrics": self.metrics,
            "reason": self.reason,
        }


@dataclass
class GateReport:
    """一个因子的完整关卡报告。可直接 JSON 落盘。"""

    factor: str
    verdict: str = "fail"          #: pass / fail
    direction: int = 0             #: +1 正向，-1 反向候选
    gates: List[Gate] = field(default_factory=list)
    caveats: List[str] = field(default_factory=list)
    summary: str = ""
    schema_version: str = SCHEMA_VERSION

    @property
    def failed_at(self) -> Optional[str]:
        for g in self.gates:
            if g.status == "failed":
                return g.id
        return None

    def gate(self, gate_id: str) -> Optional[Gate]:
        for g in self.gates:
            if g.id == gate_id:
                return g
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "factor": self.factor,
            "verdict": self.verdict,
            "direction": self.direction,
            "failed_at": self.failed_at,
            "gates": [g.to_dict() for g in self.gates],
            "caveats": self.caveats,
            "summary": self.summary,
        }


def run_gates(
    evaluator: FactorEvaluator,
    panel: Dict[str, pd.DataFrame],
    name: str,
    *,
    benchmark: Optional[pd.Series] = None,
    benchmark_name: str = "",
    correlation: Optional[pd.DataFrame] = None,
    config: Optional[GateConfig] = None,
    attribution_config: Optional[AttributionConfig] = None,
    prepared: Optional[Dict[str, Dict[str, Any]]] = None,
) -> GateReport:
    """跑完四关，返回带版本号的报告。

    任一关 failed 立即短路（后面的计算白费）。G3 skipped 不短路也不判死。
    """
    cfg = config or GateConfig()
    frames = prepared if prepared is not None else evaluator._prepare(panel)
    report = GateReport(factor=name)

    # 用一份"门槛已对齐"的评估器跑，**不改调用方的 config**
    # （原地改 config 会让后续直调 evaluate 的代码拿到被污染的阈值）
    strict = FactorEvaluator(
        evaluator.factors,
        replace(
            evaluator.config,
            min_periods=cfg.min_periods,
            min_ic=cfg.min_ic,
            min_icir=cfg.min_icir,
            t_stat_min=cfg.min_t,
        ),
    )
    ev: FactorEvalResult = strict.evaluate(panel, name, prepared=frames)
    report.direction = ev.direction

    # ---------------- G0 自洽性 ----------------
    g0 = _gate_selfcheck(ev, cfg)
    report.gates.append(g0)
    if g0.status == "failed":
        return _finish(report)

    # ---------------- G1 统计层 ----------------
    g1 = _gate_statistics(ev, cfg)
    report.gates.append(g1)
    if g1.status == "failed":
        return _finish(report)

    # ---------------- G2 结构层 ----------------
    g2 = _gate_structure(ev, cfg, correlation, name)
    report.gates.append(g2)
    if g2.status == "failed":
        return _finish(report)

    # ---------------- G3 归因层 ----------------
    attr: Optional[AttributionResult] = None
    if benchmark is None and cfg.require_attribution:
        report.gates.append(
            Gate("G3", "归因层", "failed", {}, "需要基准指数才能做 α/β 归因，但未提供")
        )
        return _finish(report)
    attr = attribute_factor(
        evaluator,
        panel,
        name,
        benchmark,
        benchmark_name=benchmark_name,
        config=attribution_config,
        prepared=frames,
        # 负 IC 因子必须按反向使用来归因，否则 α 符号是反的
        direction=report.direction or 1,
    )
    report.gates.append(_gate_attribution(attr, cfg, report.direction or 1))
    if attr.available:
        report.caveats.extend(attr.notes)
        if attr.verdict == "exposure_skewed":
            report.caveats.append("多空腿 β 显著偏离 0：分组本身带系统性暴露")
        elif attr.verdict == "long_only_alpha":
            report.caveats.append(
                "仅多头腿有 α：只可用于只多选股，不可用于多空对冲，且需样本外复核"
            )

    return _finish(report)


def run_gates_batch(
    evaluator: FactorEvaluator,
    panel: Dict[str, pd.DataFrame],
    names: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> List[GateReport]:
    """批量跑关卡。面板只准备一次，避免 N 次深拷贝。"""
    prepared = kwargs.pop("prepared", None) or evaluator._prepare(panel)
    correlation = kwargs.pop("correlation", None)
    all_names = list(names) if names is not None else evaluator._registered_names()
    reports = [
        run_gates(
            evaluator,
            panel,
            n,
            prepared=prepared,
            correlation=correlation,
            **kwargs,
        )
        for n in all_names
    ]
    reports.sort(
        key=lambda r: (
            r.verdict == "pass",
            abs(float((r.gate("G1").metrics or {}).get("icir", 0.0))) if r.gate("G1") else 0.0,
        ),
        reverse=True,
    )
    return reports


# ----------------------------------------------------------------------
# 各关
# ----------------------------------------------------------------------
def _gate_selfcheck(ev: FactorEvalResult, cfg: GateConfig) -> Gate:
    info = ev.selfcheck or {}
    metrics = {
        "deterministic": info.get("deterministic"),
        "isolated": info.get("isolated"),
        "checked_symbols": info.get("checked_symbols"),
    }
    violations = info.get("violations") or []
    if violations:
        return Gate(
            "G0", "自洽性", "failed", metrics,
            "; ".join(str(v) for v in violations[:2]),
        )
    if not info:
        # 因子在整个区间内没有有效横截面（例如各标的取值完全相同），
        # 自洽性无从检查 —— 此时判"未执行"比判"失败"更准确，
        # 真正的死因由 G1 的"有效期数 0"给出。
        if ev.periods == 0:
            return Gate("G0", "自洽性", "skipped", metrics, "无有效横截面，未执行自洽性检查")
        if cfg.require_selfcheck:
            return Gate("G0", "自洽性", "failed", metrics, "未执行自洽性检查")
        return Gate("G0", "自洽性", "skipped", metrics, "自洽性检查未启用")
    return Gate("G0", "自洽性", "passed", metrics, "确定性 / 隔离性均通过")


def _gate_statistics(ev: FactorEvalResult, cfg: GateConfig) -> Gate:
    metrics = {
        "periods": ev.periods,
        "ic_mean": round(ev.ic_mean, 4),
        "icir": round(ev.icir, 3),
        "t_stat": round(ev.t_stat, 2),
        "positive_ratio": round(ev.positive_ratio, 3),
        "avg_symbols": round(ev.avg_symbols, 1),
        "direction": ev.direction,
    }
    if ev.periods < cfg.min_periods:
        return Gate("G1", "统计层", "failed", metrics,
                    f"有效期数 {ev.periods} < {cfg.min_periods}")
    if abs(ev.ic_mean) < cfg.min_ic:
        return Gate("G1", "统计层", "failed", metrics,
                    f"|IC|={abs(ev.ic_mean):.3f} < {cfg.min_ic}，区分度不足")
    if abs(ev.icir) < cfg.min_icir:
        return Gate("G1", "统计层", "failed", metrics,
                    f"|ICIR|={abs(ev.icir):.2f} < {cfg.min_icir}，预测能力不稳定")
    if abs(ev.t_stat) < cfg.min_t:
        return Gate("G1", "统计层", "failed", metrics,
                    f"|t|={abs(ev.t_stat):.2f} < {cfg.min_t}，统计不显著")
    direction_note = "方向正向" if ev.direction > 0 else "方向为负，须样本外复核后才可反向使用"
    return Gate("G1", "统计层", "passed", metrics, direction_note)


def _gate_structure(
    ev: FactorEvalResult,
    cfg: GateConfig,
    correlation: Optional[pd.DataFrame],
    name: str,
) -> Gate:
    metrics: Dict[str, Any] = {
        "monotonicity": (
            round(ev.monotonicity, 3) if ev.monotonicity == ev.monotonicity else None
        ),
        "rank_autocorr": (
            round(ev.rank_autocorr, 3) if ev.rank_autocorr is not None else None
        ),
        "group_returns": [round(x, 4) for x in ev.group_returns],
    }
    if ev.monotonicity != ev.monotonicity:  # NaN
        return Gate("G2", "结构层", "skipped", metrics, "分层收益不足，无法评估单调性")
    # 单调性必须与 IC 方向一致：IC 为正却分组递减，说明关系非单调（或有异常值主导），
    # 不能因为"取绝对值也单调"就放过。反向候选（direction=-1）则要求同为递减。
    if ev.direction >= 0:
        if ev.monotonicity < cfg.min_monotonicity:
            return Gate("G2", "结构层", "failed", metrics,
                        f"分层单调性 {ev.monotonicity:.2f} < {cfg.min_monotonicity}")
    else:
        if ev.monotonicity > -cfg.min_monotonicity:
            return Gate("G2", "结构层", "failed", metrics,
                        f"IC 为负但分层单调性 {ev.monotonicity:.2f}，"
                        f"未达反向单调要求（≤ -{cfg.min_monotonicity}）")
    if ev.rank_autocorr is not None and ev.rank_autocorr < cfg.min_rank_autocorr:
        return Gate("G2", "结构层", "failed", metrics,
                    f"因子秩自相关 {ev.rank_autocorr:.2f} < {cfg.min_rank_autocorr}，换手过高")

    reason = "分层单调且换手可控"
    if correlation is not None and not correlation.empty and name in correlation.columns:
        others = correlation.loc[name].drop(labels=[name], errors="ignore").dropna()
        if not others.empty:
            top_name = str(others.abs().idxmax())
            top_val = float(others.loc[top_name])
            metrics["max_corr"] = round(top_val, 3)
            metrics["most_correlated_with"] = top_name
            if abs(top_val) >= cfg.corr_warn:
                # 只标注不淘汰：高相关未必冗余，尾部分位可能互补
                reason += f"；与 {top_name} 相关 {top_val:.2f}，需人工确认是否冗余"
    return Gate("G2", "结构层", "passed", metrics, reason)


def _gate_attribution(
    attr: AttributionResult, cfg: GateConfig, direction: int = 1
) -> Gate:
    if not attr.available:
        # 缺基准是"不知道"，不是"不行"。判死会让所有离线场景全部失败。
        return Gate("G3", "归因层", "skipped", {"reason": attr.reason}, attr.reason)

    ls = attr.long_short
    lg = attr.long_leg
    metrics: Dict[str, Any] = {
        "verdict": attr.verdict,
        "periods": attr.periods,
        "benchmark": attr.benchmark_name,
        "long_short": ls.to_dict() if ls else None,
        "long_leg": lg.to_dict() if lg else None,
    }
    if ls is None:
        return Gate("G3", "归因层", "skipped", metrics, "多空腿收益不足，无法回归")

    if abs(ls.beta) > cfg.max_ls_beta and abs(ls.beta_t) >= 2:
        return Gate("G3", "归因层", "failed", metrics,
                    f"多空腿 β={ls.beta:.2f}（t={ls.beta_t:.1f}），分组带系统性暴露而非纯选股")
    if ls.alpha_t <= -cfg.min_alpha_t:
        return Gate("G3", "归因层", "failed", metrics,
                    f"按 direction={direction} 使用后多空腿 α 显著为负"
                    f"（{ls.alpha_annual:+.1%}/yr，t={ls.alpha_t:.2f}）：方向可能相反")
    if ls.alpha_t < cfg.min_alpha_t:
        if attr.verdict == "long_only_alpha" and lg is not None:
            # 只多选股场景下仍然可用，但必须写明局限
            return Gate("G3", "归因层", "passed", metrics,
                        f"仅多头腿有 α（{lg.alpha_annual:+.1%}/年，t={lg.alpha_t:.1f}），"
                        f"空头腿无区分力（多空 t={ls.alpha_t:.2f}）："
                        "只可用于只多选股，不可用于多空对冲")
        if attr.verdict == "pure_beta" and lg is not None:
            return Gate("G3", "归因层", "failed", metrics,
                        f"多头腿 β={lg.beta:.2f}、α 不显著（t={lg.alpha_t:.2f}）："
                        "收益只是市场暴露，换因子名不改本质")
        return Gate("G3", "归因层", "failed", metrics,
                    f"多空腿 α 不显著（t={ls.alpha_t:.2f} < {cfg.min_alpha_t}），"
                    "扣掉市场后没有独立超额")
    return Gate("G3", "归因层", "passed", metrics,
                f"多空腿 α={ls.alpha_annual:+.1%}/年（t={ls.alpha_t:.1f}），β={ls.beta:.2f}")


# ----------------------------------------------------------------------
# 收尾与输出
# ----------------------------------------------------------------------
def _finish(report: GateReport) -> GateReport:
    failed = [g for g in report.gates if g.status == "failed"]
    if failed:
        report.verdict = "fail"
        report.summary = f"{failed[0].id} {failed[0].title}未通过：{failed[0].reason}"
        return report

    skipped = [g.id for g in report.gates if g.status == "skipped"]
    report.verdict = "pass"
    if report.direction < 0:
        report.caveats.append(
            "IC 为负：仅在样本外复核通过后才可反向使用，禁止样本内直接取反"
        )
    if skipped:
        report.caveats.append(f"未执行的关卡：{', '.join(skipped)}")
    g1 = report.gate("G1")
    report.summary = g1.reason if g1 else "全部关卡通过"
    return report


def dump_reports(reports: Sequence[GateReport], path: str | Path) -> Path:
    """把报告落盘为 JSON（含 schema_version，便于未来迁移）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "count": len(reports),
        "reports": [r.to_dict() for r in reports],
    }
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return target


__all__ = [
    "SCHEMA_VERSION",
    "GateConfig",
    "Gate",
    "GateReport",
    "run_gates",
    "run_gates_batch",
    "dump_reports",
]
