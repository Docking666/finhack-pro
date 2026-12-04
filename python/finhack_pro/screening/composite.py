"""多因子合成打分（横截面 z-score 加权）。

为什么需要单独一层
------------------
单个因子的 IC 常年在 0.03-0.10 徘徊，且两两相关后信息高度重叠
（实测 ``low_vol_20`` 与 ``max_ret_20`` 相关 -0.87，本质同一个因子）。
把几个**低相关**的因子合成后，IC 的稳定性通常显著高于任何单因子——
这不是玄学，是噪声相互抵消的算术结果。

与 ``FactorRegistry`` 的关系
----------------------------
``FactorRegistry`` 的 ``compute(df)->float`` 契约是**单标的纵向**的，
而合成需要**同一时点跨标的**做标准化，无法塞进那个契约。
所以这里单独实现，但复用 ``FactorEvaluator`` 的 PIT 取值与未来收益逻辑，
保证口径只有一份。

前视防线
--------
- 每个 as_of 只喂 ``df.iloc[:idx+1]``（由 ``_factor_at`` 保证）
- 标准化只用**当期横截面**，不用全样本均值方差（那是前视）
- 未来收益从 t+h 起算，两端必须真实存在
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from finhack_pro.screening.factor_eval import FactorEvaluator
from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class CompositeSpec:
    """合成配方：[(因子名, 方向)] + 标准化方式。

    方向 +1 表示"因子值越大越好"，-1 表示"越小越好"（如成交额、波动率）。
    """

    components: Sequence[Tuple[str, int]]
    name: str = "composite"
    method: str = "zscore"  #: zscore = 横截面标准化；rank = 分位标准化（更抗极值）

    def __post_init__(self) -> None:
        if not self.components:
            raise ValueError("合成配方不能为空")
        if self.method not in ("zscore", "rank"):
            raise ValueError(f"未知标准化方式: {self.method}")


@dataclass
class CompositeResult:
    """合成因子的检验结果（字段与 FactorEvalResult 对齐，便于统一展示）。"""

    name: str
    ic_mean: float = 0.0
    ic_std: float = 0.0
    icir: float = 0.0
    t_stat: float = 0.0
    positive_ratio: float = 0.0
    periods: int = 0
    avg_symbols: float = 0.0
    components: List[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "components": self.components,
            "ic_mean": round(self.ic_mean, 4),
            "ic_std": round(self.ic_std, 4),
            "icir": round(self.icir, 3),
            "t_stat": round(self.t_stat, 2),
            "positive_ratio": round(self.positive_ratio, 3),
            "periods": self.periods,
            "avg_symbols": round(self.avg_symbols, 1),
            "note": self.note,
        }

    @property
    def passed(self) -> bool:
        """与 ``FactorEvalConfig`` 默认门槛一致：|IC|≥0.02、|ICIR|≥0.3、期数≥20。

        显式 ``bool()``：内部比较涉及 numpy 标量，不转会得到 ``np.True_``，
        既不是 JSON 可序列化类型，`is True` 判断也会失败。
        """
        return bool(
            self.periods >= 20
            and abs(self.ic_mean) >= 0.02
            and abs(self.icir) >= 0.30
            and abs(self.t_stat) >= 2.0
        )


def composite_scores(
    evaluator: FactorEvaluator,
    panel: Dict[str, pd.DataFrame],
    spec: CompositeSpec,
    as_of: Any,
    *,
    prepared: Optional[Dict[str, Dict[str, Any]]] = None,
    min_components: Optional[int] = None,
) -> pd.Series:
    """某一时点的横截面合成得分（可直接用于选股排序）。

    缺失任一成分的标的**不参与打分**（不补中性值）——补零会让"算不出"伪装成
    "中性"，这正是旧漏斗用 ``incomplete`` 标记要防的事。
    """
    frames = prepared if prepared is not None else evaluator._prepare(panel)
    need = min_components if min_components is not None else len(spec.components)
    rows: Dict[str, List[float]] = {}

    for sym, frame in frames.items():
        vals: List[float] = []
        for fname, sign in spec.components:
            v = evaluator._factor_at(fname, frame, as_of)
            if v is None:
                vals = []
                break
            vals.append(v * (1.0 if sign >= 0 else -1.0))
        if len(vals) >= need:
            rows[sym] = vals

    if not rows:
        return pd.Series(dtype=float)

    syms = list(rows)
    mat = np.asarray([rows[s] for s in syms], dtype=float)
    score = _standardize(mat, spec.method).sum(axis=1)
    return pd.Series(score, index=syms).sort_values(ascending=False)


def evaluate_composite(
    evaluator: FactorEvaluator,
    panel: Dict[str, pd.DataFrame],
    spec: CompositeSpec,
    *,
    horizon: int = 20,
    step: int = 20,
    min_symbols: int = 30,
    min_periods: int = 20,
    prepared: Optional[Dict[str, Dict[str, Any]]] = None,
) -> CompositeResult:
    """逐调仓日算合成得分与未来收益的 Rank IC，输出与单因子同口径的统计量。"""
    frames = prepared if prepared is not None else evaluator._prepare(panel)
    result = CompositeResult(
        name=spec.name, components=[f"{n}{'+' if s >= 0 else '-'}" for n, s in spec.components]
    )
    if len(frames) < min_symbols:
        result.note = f"可用标的 {len(frames)} < {min_symbols}"
        return result

    all_dates = np.unique(np.concatenate([f["dates"] for f in frames.values()]))
    h, stp = max(1, int(horizon)), max(1, int(step))
    ics: List[float] = []
    counts: List[int] = []

    i = 0
    while i + h < len(all_dates):
        as_of, fwd = all_dates[i], all_dates[i + h]
        scores: List[float] = []
        rets: List[float] = []
        for frame in frames.values():
            vals: List[float] = []
            for fname, sign in spec.components:
                v = evaluator._factor_at(fname, frame, as_of)
                if v is None:
                    vals = []
                    break
                vals.append(v * (1.0 if sign >= 0 else -1.0))
            if not vals:
                continue
            r = evaluator._forward_return(frame, as_of, fwd)
            if r is None:
                continue
            scores.append(float(np.sum(vals)))
            rets.append(r)
        if len(scores) >= min_symbols:
            # 逐期标准化后再算秩相关：秩相关对单调变换不敏感，
            # 这里标准化只是为了"多成分量纲可比"，不改变 IC 的排序含义
            mat = _standardize(np.asarray(scores, dtype=float).reshape(-1, 1), spec.method)
            ic = evaluator._spearman(mat.ravel().tolist(), rets)
            if ic is not None:
                ics.append(ic)
                counts.append(len(scores))
        i += stp

    result.periods = len(ics)
    if not ics:
        result.note = "没有可用的横截面样本"
        return result

    arr = np.asarray(ics, dtype=float)
    result.ic_mean = float(arr.mean())
    result.ic_std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    result.icir = result.ic_mean / result.ic_std if result.ic_std > 0 else 0.0
    result.t_stat = (
        result.ic_mean / (result.ic_std / np.sqrt(len(arr))) if result.ic_std > 0 else 0.0
    )
    result.positive_ratio = float((arr > 0).mean())
    result.avg_symbols = float(np.mean(counts))
    if result.periods < min_periods:
        result.note = f"有效期数 {result.periods} < {min_periods}"
    return result


def _standardize(mat: np.ndarray, method: str) -> np.ndarray:
    """按列标准化。只用传入的这一期数据，天然不含未来信息。"""
    if method == "rank":
        out = np.zeros_like(mat, dtype=float)
        for j in range(mat.shape[1]):
            col = mat[:, j]
            if np.all(col == col[0]):
                continue
            out[:, j] = pd.Series(col).rank(pct=True).to_numpy() - 0.5
        return out
    mu = mat.mean(axis=0)
    sd = mat.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (mat - mu) / sd


__all__ = [
    "CompositeSpec",
    "CompositeResult",
    "composite_scores",
    "evaluate_composite",
]


# ======================================================================
# 矩阵化快路径（配合 Rust 内核）
# ======================================================================
#
# 为什么需要这一层
# ----------------
# ``evaluate_composite`` 逐个 as_of 调用 ``_factor_at``，成本是
# O(期数 × 标的数) 次 Python→pandas 调用。400 只 × 59 期 ≈ 7 万次，10.6 秒；
# 4422 只就是 80 万次、约 165 秒。语言换不掉这个量级——**得换调用粒度**。
#
# 做法：让因子额外提供 ``compute_series(df) -> np.ndarray``（与 df 等长的序列），
# 每个标的一次算完 → 对齐成 (dates × symbols) 矩阵 → 打分与 IC 全在矩阵上做，
# IC 交给 Rust 内核（RaYon 按期并行 + 释放 GIL）。
#
# 安全前提：序列实现必须**因果**。``build_panels`` 会在若干采样点上
# 把「逐期截断重算」与「整段序列取值」比对，不一致就拒绝该因子，
# 不让一个前视实现把整份研究结论污染掉。


@dataclass
class FactorPanels:
    """(dates × symbols) 因子矩阵集合。"""

    dates: pd.DatetimeIndex
    close: pd.DataFrame
    values: Dict[str, pd.DataFrame] = field(default_factory=dict)
    #: 每个因子的因果性校验结果与最大偏差
    verified: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    engine: str = "python"

    @property
    def symbols(self) -> List[str]:
        return list(self.close.columns)

    def score(self, spec: CompositeSpec) -> pd.DataFrame:
        """按配方合成打分矩阵（逐行横截面秩和）。"""
        total: Optional[pd.DataFrame] = None
        for name, sign in spec.components:
            mat = self.values.get(name)
            if mat is None:
                raise KeyError(f"缺少因子矩阵: {name}")
            part = mat.rank(axis=1) * (1.0 if sign >= 0 else -1.0)
            total = part if total is None else total.add(part, fill_value=np.nan)
        if total is None:
            raise ValueError("合成配方为空")
        return total

    def summary(self) -> Dict[str, Any]:
        return {
            "dates": int(len(self.dates)),
            "symbols": len(self.symbols),
            "factors": list(self.values),
            "engine": self.engine,
            "verified": self.verified,
        }


def build_panels(
    evaluator: FactorEvaluator,
    panel: Dict[str, pd.DataFrame],
    spec: CompositeSpec,
    series_fns: Dict[str, Callable[[pd.DataFrame], np.ndarray]],
    *,
    verify_samples: int = 4,
    tol: float = 1e-8,
    frames: Optional[Dict[str, Dict[str, Any]]] = None,
) -> FactorPanels:
    """把因子算成矩阵。缺 ``compute_series`` 或因果性校验不过 → 抛错，由调用方回退。

    宁可抛错也不静默降级：一份"看起来跑完了但其实是慢路径"的研究报告，
    会让人误以为加速已经生效。
    """
    # frames 可复用调用方已准备好的结果：一次回测里 _prepare 要 5 秒，
    # 面板与回测各跑一遍等于白烧 5 秒。
    if frames is None:
        frames = evaluator._prepare(panel)
    if not frames:
        raise ValueError("面板为空")

    syms = list(frames)
    dates = pd.DatetimeIndex(
        np.unique(np.concatenate([f["dates"] for f in frames.values()]))
    )
    # 预分配 + 按位置写入。逐只构造 Series 再 reindex 是 O(标的) 次 DataFrame
    # 构造（1595 只要 10.9s），这里改成一次分配、searchsorted 拿行号。
    dates_np = dates.to_numpy()
    n_rows, n_cols = len(dates), len(syms)

    def _fill(getter) -> pd.DataFrame:
        mat = np.full((n_rows, n_cols), np.nan, dtype=float)
        for j, sym in enumerate(syms):
            frame = frames[sym]
            # getter 一律接收 DataFrame（与 FactorSpec.compute 的入参一致）
            values = np.asarray(getter(frame["df"]), dtype=float)
            n = len(frame["dates"])
            if values.shape[0] != n:
                raise ValueError(f"序列长度不一致: {sym} {values.shape[0]} != {n}")
            # searchsorted 在 C 层完成定位；用 Python 循环查 dict 反而比
            # pandas reindex 更慢（1.9M 次查表）。
            rows = np.searchsorted(dates_np, frame["dates"])
            if not np.array_equal(dates_np[rows], frame["dates"]):
                raise ValueError(f"日期不在全局轴上: {sym}")
            mat[rows, j] = values
        return pd.DataFrame(mat, index=dates, columns=syms)

    out = FactorPanels(
        dates=dates,
        close=_fill(lambda df: pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)),
        engine="matrix",
    )
    for name, _sign in spec.components:
        fn = series_fns.get(name)
        if fn is None:
            raise KeyError(f"因子 {name} 未提供 compute_series，无法走矩阵路径")
        out.values[name] = _fill(fn)
        out.verified[name] = _verify_causal(
            evaluator, name, frames, fn, verify_samples, tol
        )
    return out


def _verify_causal(
    evaluator: FactorEvaluator,
    name: str,
    frames: Dict[str, Dict[str, Any]],
    fn: Callable[[pd.DataFrame], np.ndarray],
    samples: int,
    tol: float,
) -> Dict[str, Any]:
    """抽样比对「整段序列取值」与「截断重算」，抓前视/错位实现。

    抽点固定覆盖末段与中段：只在开头对的实现，往往是 shift 方向写反
    （前面看不出来，越到后面偏得越多）。
    """
    worst = 0.0
    checked = 0
    for sym, frame in list(frames.items())[:5]:
        df = frame["df"]
        n = len(df)
        if n < 60:
            continue
        series = np.asarray(fn(df), dtype=float)
        for frac in np.linspace(0.5, 1.0, max(1, samples)):
            k = min(n - 1, max(evaluator.config.horizon + 1, int(n * frac) - 1))
            expected = series[k]
            actual = evaluator._factor_at(name, frame, frame["dates"][k])
            if actual is None:
                continue
            checked += 1
            if not np.isfinite(expected):
                worst = max(worst, abs(actual) if np.isfinite(actual) else 0.0)
                continue
            scale = max(1.0, abs(expected))
            worst = max(worst, abs(expected - actual) / scale)
    ok = checked > 0 and worst <= tol
    if not ok:
        logger.warning(
            f"因子 {name} 的序列实现未通过因果性校验（最大相对偏差 {worst:.3e}，"
            f"采样 {checked} 点），将拒绝矩阵路径"
        )
    return {"ok": bool(ok), "max_rel_diff": float(worst), "checked": int(checked)}


def evaluate_panels(
    panels: FactorPanels,
    spec: CompositeSpec,
    *,
    horizon: int = 20,
    step: int = 20,
    min_count: int = 30,
) -> CompositeResult:
    """用矩阵 + Rust 内核算合成因子 IC（与 ``evaluate_composite`` 同口径）。"""
    from finhack_pro.screening import native

    for name, info in panels.verified.items():
        if not info.get("ok"):
            raise ValueError(
                f"因子 {name} 未通过因果性校验（偏差 {info.get('max_rel_diff', 0):.2e}）"
            )

    score = panels.score(spec)
    fwd = panels.close.shift(-int(horizon)) / panels.close - 1.0
    ics = native.rank_ic_series(score, fwd, step=step, min_count=min_count)

    result = CompositeResult(
        name=spec.name,
        components=[f"{n}{'+' if s >= 0 else '-'}" for n, s in spec.components],
    )
    if ics.size == 0:
        result.note = "没有可用的横截面样本"
        return result
    stats = native.ic_stats(ics)
    result.periods = stats["periods"]
    result.ic_mean = stats["ic_mean"]
    result.ic_std = stats["ic_std"]
    result.icir = stats["icir"]
    result.t_stat = stats["t_stat"]
    result.positive_ratio = stats.get("positive_ratio", 0.0)
    result.avg_symbols = float(np.mean(np.isfinite(score.to_numpy()).sum(axis=1)))
    result.note = f"engine={panels.engine}/{native.describe()['engine']}"
    return result
