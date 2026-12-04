"""因子层收益归因（α / β / R²）。

为什么因子层也要做归因
----------------------
IC 只回答"排序有没有预测力"，不回答"这份收益是不是市场白送的"。
A 股尤其容易把 β 当 α：牛市里任何多头因子都好看，拆开看 β 接近 1、α 接近 0，
扣掉市场暴露后什么都不剩。因子层归因就是把这个混淆拆开——

    r_p - r_f = α + β·(r_m - r_f) + ε

- ``β`` 高、``α`` 统计不显著 → 这个因子本质是市场暴露的搬运，不提供独立信息
- ``α`` 显著 → 扣掉市场后有真超额，值得进入完整回测

两个归因对象，问的是两个不同问题
--------------------------------
- **多头腿（long_leg，最高分组）**：``β≈1 且 α≈0`` 说明"选出好股票的收益，
  其实来自满仓吃市场"。这是评价**多头选股**的正确口径。
- **多空腿（long_short，最高组减低组）**：天然接近零市场暴露，``β`` 理论上应≈0。
  它的 ``α`` 才是"纯粹的横截面选股能力"。若这里 ``β`` 显著不为 0，
  说明分组本身带了系统性偏斜（例如因子实际在选高 β 股票）。

为什么用 Newey-West
-------------------
因子收益序列有自相关（尤其 ``step < horizon`` 时窗口重叠更严重），
普通 OLS 标准误会低估方差、把 ``α`` 的 t 值吹高。这里默认按
``4·(T/100)^(2/9)`` 取滞后阶数做 Bartlett 加权修正。宁可给保守的 t。

数据缺失时的纪律
----------------
基准缺失、区间不匹配、样本不足 —— 一律返回 ``available=False`` 并写明原因，
**不出数字**。用标的自身当基准算出来的 α/β 是"自己和自己比"，
比不报更糟（这是 webui 层已经踩过的坑，这里沿用同一纪律）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from finhack_pro.screening.factor_eval import FactorEvaluator
from finhack_pro.utils.dates import coerce_datetime
from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)

#: 一年交易日数。年化统一用这个，与回测层保持一致。
TRADING_DAYS = 252


@dataclass
class AttributionConfig:
    """归因参数。默认与 ``FactorEvalConfig`` 对齐，保证两处口径一致。"""

    n_groups: int = 5
    horizon: int = 5
    step: int = 5
    risk_free_annual: float = 0.0   #: 年化无风险利率（如 0.02 表示 2%）
    min_periods: int = 20           #: 少于这个期数不给结论
    min_benchmark_coverage: float = 0.8  #: 基准在样本期内的覆盖率下限
    nw_lag: Optional[int] = None    #: Newey-West 滞后阶数；None＝按样本量自动


@dataclass
class LegStats:
    """单条收益腿的回归结果（周期口径的 α 已年化）。"""

    name: str
    alpha_annual: float = 0.0   #: 年化 α（小数，0.05 = 5%）
    alpha_t: float = 0.0        #: Newey-West 修正后的 t
    beta: float = 0.0
    beta_t: float = 0.0
    r2: float = 0.0
    mean_return_annual: float = 0.0  #: 该腿自身的年化收益
    beta_contribution_annual: float = 0.0  #: 其中来自 β 暴露的部分
    obs: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "alpha_annual": round(self.alpha_annual, 4),
            "alpha_t": round(self.alpha_t, 2),
            "beta": round(self.beta, 3),
            "beta_t": round(self.beta_t, 2),
            "r2": round(self.r2, 3),
            "mean_return_annual": round(self.mean_return_annual, 4),
            "beta_contribution_annual": round(self.beta_contribution_annual, 4),
            "obs": self.obs,
        }


@dataclass
class AttributionResult:
    """因子层归因结果。``available=False`` 时所有数字均为占位 0，不得展示。"""

    factor: str
    available: bool = False
    reason: str = ""
    benchmark_name: str = ""
    long_leg: Optional[LegStats] = None
    long_short: Optional[LegStats] = None
    periods: int = 0
    #: 结论标签：pure_beta / has_alpha / insignificant / unknown
    verdict: str = "unknown"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor": self.factor,
            "available": self.available,
            "reason": self.reason,
            "benchmark_name": self.benchmark_name,
            "periods": self.periods,
            "verdict": self.verdict,
            "long_leg": self.long_leg.to_dict() if self.long_leg else None,
            "long_short": self.long_short.to_dict() if self.long_short else None,
            "notes": self.notes,
        }


def attribute_factor(
    evaluator: FactorEvaluator,
    panel: Dict[str, pd.DataFrame],
    name: str,
    benchmark: Optional[pd.Series] = None,
    *,
    benchmark_name: str = "",
    config: Optional[AttributionConfig] = None,
    prepared: Optional[Dict[str, Dict[str, Any]]] = None,
    direction: int = 1,
) -> AttributionResult:
    """对单个因子做 α/β 归因。

    ``benchmark`` 为基准收盘价序列（index 为日期，或 DataFrame 含 date/close 列）。
    缺失时**直接返回不可用**，不回退到"标的自身"——那会把 β 恒等于 1、
    α 恒等于 0 的假结论当成真归因。

    ``direction`` 为该因子的使用方向（+1 正向 / -1 反向）。**必须传**：
    负 IC 因子若不翻转分组，多空腿的 α 会是负的，用绝对值判定会得出
    "有 α"的相反结论（实盘按正向用会稳定亏钱）。翻转后 α 恒为"按正确方向使用"
    的收益。
    """
    cfg = config or AttributionConfig()
    result = AttributionResult(factor=name, benchmark_name=benchmark_name)

    if benchmark is None or (hasattr(benchmark, "empty") and benchmark.empty):
        result.reason = "未提供基准指数序列，无法做 α/β 归因（不臆造数字）"
        return result

    frames = prepared if prepared is not None else evaluator._prepare(panel)
    if len(frames) < cfg.n_groups * 2:
        result.reason = f"可用标的 {len(frames)} 过少，无法分组归因"
        return result

    bench = _as_close_series(benchmark)
    if bench is None or len(bench) < 2:
        result.reason = "基准序列无法解析为收盘价"
        return result

    periods = _period_returns(evaluator, frames, name, cfg, direction)
    result.periods = len(periods)
    if len(periods) < cfg.min_periods:
        result.reason = (
            f"有效归因期数 {len(periods)} < {cfg.min_periods}，样本不足以下结论"
        )
        return result

    # 基准与样本期对齐：缺任何一端就丢弃该期，不插值、不前向填充
    rf_period = cfg.risk_free_annual / (TRADING_DAYS / max(1, cfg.step))
    rows: List[Tuple[float, float, float]] = []  # (long, short, bench)
    for as_of, fwd_date, long_ret, short_ret in periods:
        b = _bench_return(bench, as_of, fwd_date)
        if b is None:
            continue
        rows.append((long_ret, short_ret, b))

    coverage = len(rows) / len(periods) if periods else 0.0
    if coverage < cfg.min_benchmark_coverage:
        result.reason = (
            f"基准在样本期内的覆盖率仅 {coverage:.0%}，"
            f"低于 {cfg.min_benchmark_coverage:.0%}，归因结果不可信"
        )
        return result
    if len(rows) < cfg.min_periods:
        result.reason = f"基准对齐后仅剩 {len(rows)} 期，样本不足"
        return result

    arr = np.asarray(rows, dtype=float)
    long_ret, short_ret, bench_ret = arr[:, 0], arr[:, 1], arr[:, 2]
    if float(np.var(bench_ret)) <= 1e-12:
        result.reason = "基准收益方差为 0（区间内无波动），无法估计 β"
        return result

    ppy = TRADING_DAYS / max(1, cfg.step)  # 每年期数
    result.long_leg = _regress(
        "多头腿（最高分组）", long_ret, bench_ret, rf_period, ppy, cfg
    )
    result.long_short = _regress(
        "多空腿（高减低）", long_ret - short_ret, bench_ret, rf_period, ppy, cfg
    )
    result.available = True
    result.verdict = _verdict(result)
    if coverage < 1.0:
        result.notes.append(
            f"基准覆盖 {coverage:.0%}，缺失期已剔除（未插值）"
        )
    return result


# ----------------------------------------------------------------------
# 门槛判定
# ----------------------------------------------------------------------
def _verdict(result: AttributionResult) -> str:
    """把回归数字翻译成一句人话。阈值取业内惯用的粗线，不做精细调参。

    判定顺序很重要：先看分组建构有没有偏斜，再看有没有真 α，
    最后才判断"是不是纯市场暴露"。反过来会出现"β≈1 就判纯 β"的误判。
    """
    ls = result.long_short
    lg = result.long_leg
    if ls is None:
        return "unknown"
    # 多空腿 β 明显偏离 0：分组本身带系统性暴露，α 的解读不再干净
    if abs(ls.beta) > 0.3 and abs(ls.beta_t) >= 2:
        return "exposure_skewed"
    if ls.alpha_t >= 2.0:
        return "has_alpha"
    # 按给定方向仍显著为负：要么方向标错了，要么样本内关系翻转。不能算"有 α"。
    if ls.alpha_t <= -2.0:
        return "inverted"
    # 多头腿显著、多空腿不显著：能选出好股票但选不出差股票。
    # 对只做多的选股流程仍然有价值（本项目的漏斗就是只多），
    # 但不能用于多空对冲——必须把用途标清楚，不能笼统判"无效"。
    if lg is not None and lg.alpha_t >= 2.0:
        return "long_only_alpha"
    # 多空都没 α，且多头腿 β≈1 → 这个因子只是把市场收益换了个包装
    if lg is not None and abs(lg.beta - 1.0) < 0.3 and abs(lg.alpha_t) < 2.0:
        return "pure_beta"
    return "insignificant"


# ----------------------------------------------------------------------
# 组合收益构造
# ----------------------------------------------------------------------
def _period_returns(
    evaluator: FactorEvaluator,
    frames: Dict[str, Dict[str, Any]],
    name: str,
    cfg: AttributionConfig,
    direction: int = 1,
) -> List[Tuple[Any, Any, float, float]]:
    """逐调仓日构造等权分组收益。返回 (as_of, fwd_date, 最高组收益, 最低组收益)。

    ``direction=-1`` 时因子值取反后再分组，使"最高组"始终是**按正确方向**看好的
    那一端。否则负 IC 因子的多空腿 α 会是负数，判定会得出相反结论。
    """
    all_dates = sorted(set().union(*[set(f["dates"]) for f in frames.values()]))
    h = max(1, int(cfg.horizon))
    step = max(1, int(cfg.step))
    n = max(2, int(cfg.n_groups))
    sign = -1.0 if direction < 0 else 1.0
    out: List[Tuple[Any, Any, float, float]] = []

    i = 0
    while i + h < len(all_dates):
        as_of, fwd_date = all_dates[i], all_dates[i + h]
        pairs: List[Tuple[float, float]] = []
        for frame in frames.values():
            fv = evaluator._factor_at(name, frame, as_of)
            ret = evaluator._forward_return(frame, as_of, fwd_date)
            if fv is None or ret is None:
                continue
            pairs.append((fv * sign, ret))
        # 每组至少要 3 只，否则组均值就是一个人的收益，没有横截面含义
        if len(pairs) >= n * 3:
            pairs.sort(key=lambda x: x[0])
            groups = np.array_split(np.asarray([r for _, r in pairs], dtype=float), n)
            out.append(
                (as_of, fwd_date, float(groups[-1].mean()), float(groups[0].mean()))
            )
        i += step
    return out


# ----------------------------------------------------------------------
# 回归
# ----------------------------------------------------------------------
def _regress(
    leg_name: str,
    y_raw: np.ndarray,
    bench: np.ndarray,
    rf_period: float,
    periods_per_year: float,
    cfg: AttributionConfig,
) -> LegStats:
    """单变量超额收益回归：``r - rf = α + β·(r_m - rf) + ε``，NW 修正标准误。"""
    y = np.asarray(y_raw, dtype=float) - rf_period
    x = np.asarray(bench, dtype=float) - rf_period
    T = len(y)
    X = np.column_stack([np.ones(T), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    se = _newey_west_se(X, resid, cfg.nw_lag)

    alpha_period, beta = float(coef[0]), float(coef[1])
    alpha_t = alpha_period / se[0] if se[0] > 0 else 0.0
    beta_t = beta / se[1] if se[1] > 0 else 0.0
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else 0.0

    # 注意：alpha_period 是"每期"超额，年化要乘期数（不是乘 252）
    return LegStats(
        name=leg_name,
        alpha_annual=alpha_period * periods_per_year,
        alpha_t=alpha_t,
        beta=beta,
        beta_t=beta_t,
        r2=r2,
        mean_return_annual=float(y.mean()) * periods_per_year,
        beta_contribution_annual=beta * float(x.mean()) * periods_per_year,
        obs=T,
    )


def _newey_west_se(X: np.ndarray, resid: np.ndarray, lag: Optional[int]) -> np.ndarray:
    """Newey-West（Bartlett 核）标准误。自相关存在时不修正会把 t 吹高。"""
    T, k = X.shape
    if lag is None:
        lag = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
    lag = max(0, min(int(lag), T - 1))

    xtx_inv = np.linalg.pinv(X.T @ X)
    weighted = X * resid[:, None]
    omega = weighted.T @ weighted
    for lag_i in range(1, lag + 1):
        w = 1.0 - lag_i / (lag + 1.0)
        gamma = weighted[lag_i:].T @ weighted[:-lag_i]
        omega += w * (gamma + gamma.T)
    cov = xtx_inv @ omega @ xtx_inv
    diag = np.diag(cov).astype(float)
    return np.sqrt(np.clip(diag, 0.0, None))


# ----------------------------------------------------------------------
# 基准工具
# ----------------------------------------------------------------------
def _as_close_series(benchmark: Any) -> Optional[pd.Series]:
    """把各种形状的基准输入统一成「日期索引的收盘价 Series」。"""
    if isinstance(benchmark, pd.DataFrame):
        df = benchmark.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"]).set_index("date")
        if "close" not in df.columns:
            return None
        s = pd.to_numeric(df["close"], errors="coerce")
    elif isinstance(benchmark, pd.Series):
        s = pd.to_numeric(benchmark, errors="coerce")
    else:
        return None

    s = s[~s.index.isna()]
    try:
        # 基准索引可能是整数 YYYYMMDD（CSV/在线源常见），不能直接交给 to_datetime
        s.index = coerce_datetime(pd.Series(list(s.index))).to_numpy()
    except (TypeError, ValueError):
        return None
    s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
    return s if len(s) >= 2 else None


def _bench_return(bench: pd.Series, t: Any, t_plus_h: Any) -> Optional[float]:
    """基准在 [t, t+h] 的持有期收益。两端都必须真实存在。"""
    try:
        p0 = bench.get(pd.Timestamp(t))
        p1 = bench.get(pd.Timestamp(t_plus_h))
    except (TypeError, ValueError):
        return None
    if p0 is None or p1 is None:
        return None
    if not np.isfinite(p0) or not np.isfinite(p1) or p0 <= 0:
        return None
    return float(p1 / p0 - 1.0)


__all__ = [
    "AttributionConfig",
    "AttributionResult",
    "LegStats",
    "attribute_factor",
]
