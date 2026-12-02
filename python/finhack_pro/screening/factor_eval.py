"""因子有效性检验（IC / ICIR / 分层单调性）。

为什么必须有这一层
------------------
``screening/`` 里的因子（ret_5/20/60、vol_ratio、dist_to_ma20…）此前**没有任何
有效性检验**就被直接用于生产选股，综合打分的权重（0.4/0.3/0.2/0.1）也是拍的经验值。
后果不是"跑得慢"，而是**无法回答某个因子到底有没有用**：策略实盘变差时，
分不清是因子失效、执行滑点、还是本来就无效。

本模块提供量化研究里最低标准的三个检验：

1. **Rank IC**：每个调仓日做横截面 Spearman 相关（因子值 vs 未来 h 日收益）。
   用 rank 而非 pearson，是因为因子分布普遍有极端值/厚尾。
2. **ICIR**：``mean(IC) / std(IC)``。衡量"这次的预测能力是否稳定"，
   比单看 IC 均值更抗运气。
3. **分层单调性**：按因子值分 N 组，看各组未来收益是否单调。
   IC 高但分组不单调，通常意味着因子在极端分位被少数异常值主导。

前视偏差的三道防线（这里最容易出错）
------------------------------------
- 因子值只用 ``df[date <= t]`` 计算（``compute`` 取最后一根 bar 的约定天然满足）
- 未来收益用 ``close[t+h] / close[t]``，**不含 t 当日**，且要求 t+h 真实存在
- 样本按 ``step`` 抽样，避免重叠窗口导致 IC 序列自相关、t 值虚高

调用方责任：``panel`` 必须是**同一复权口径**的价格序列（仓库用
``get(adjust="qfq")`` 读取），否则送转会凭空造出 -50% 的假收益。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class FactorEvalConfig:
    """评估参数。默认值偏向"稳健"而非"好看"："""

    horizon: int = 5        #: 预测窗口（交易日）。太短噪声大，太长与调仓频率脱节
    step: int = 5           #: 采样间隔=调仓间隔。1 会让重叠窗口自相关、t 值虚高
    n_groups: int = 5       #: 分层组数
    min_symbols: int = 30   #: 单期横截面最少标的数，不足则该期跳过（IC 不可信）
    min_periods: int = 20   #: 至少多少期有效 IC 才给结论
    min_ic: float = 0.02    #: |IC| 下限。A 股日频因子 0.02 已属可用
    min_icir: float = 0.3   #: ICIR 下限
    max_symbols: int = 800  #: 防御性上限：全市场逐标的算因子很吃 CPU


@dataclass
class FactorEvalResult:
    """单个因子的评估结果"""

    factor: str
    ic_mean: float = 0.0
    ic_std: float = 0.0
    icir: float = 0.0
    t_stat: float = 0.0
    positive_ratio: float = 0.0     #: IC > 0 的期数占比
    periods: int = 0                #: 有效横截面期数
    avg_symbols: float = 0.0        #: 每期平均标的数
    group_returns: List[float] = field(default_factory=list)
    monotonicity: float = 0.0       #: 分组序号与组均收益的 Spearman，1=完全单调
    passed: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor": self.factor,
            "ic_mean": round(self.ic_mean, 4),
            "ic_std": round(self.ic_std, 4),
            "icir": round(self.icir, 3),
            "t_stat": round(self.t_stat, 2),
            "positive_ratio": round(self.positive_ratio, 3),
            "periods": self.periods,
            "avg_symbols": round(self.avg_symbols, 1),
            "group_returns": [round(x, 4) for x in self.group_returns],
            "monotonicity": round(self.monotonicity, 3),
            "passed": self.passed,
            "reason": self.reason,
        }


class FactorEvaluator:
    """因子有效性评估器。

    Usage:
        ev = FactorEvaluator(registry)
        panel = {sym: wh.get(sym, adjust="qfq") for sym in wh.symbols()}
        results = ev.evaluate_all(panel)
    """

    def __init__(self, factors: Any, config: Optional[FactorEvalConfig] = None) -> None:
        self.factors = factors
        self.config = config or FactorEvalConfig()

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def evaluate_all(
        self, panel: Dict[str, pd.DataFrame], names: Optional[Sequence[str]] = None
    ) -> List[FactorEvalResult]:
        """批量评估，按 |ICIR| 降序返回（没通过的在后面）。"""
        names = list(names) if names is not None else self._registered_names()
        results = [self.evaluate(panel, n) for n in names]
        results.sort(key=lambda r: (r.passed, abs(r.icir), abs(r.ic_mean)), reverse=True)
        return results

    def evaluate(self, panel: Dict[str, pd.DataFrame], name: str) -> FactorEvalResult:
        cfg = self.config
        result = FactorEvalResult(factor=name)

        frames = self._prepare(panel)
        if len(frames) < cfg.min_symbols:
            result.reason = f"可用标的 {len(frames)} < {cfg.min_symbols}"
            return result

        # 统一交易日轴：取所有标的日期的并集（停牌股在个别日期缺席，横截面自动变窄）
        all_dates = sorted(set().union(*[set(f["dates"]) for f in frames.values()]))
        cfg_step = max(1, int(cfg.step))
        h = max(1, int(cfg.horizon))

        ics: List[float] = []
        group_buckets: List[List[float]] = [[] for _ in range(cfg.n_groups)]
        symbol_counts: List[int] = []

        # 逐调仓日扫，索引按 h 前进；末尾 h 期没有未来收益，直接不采
        i = 0
        while i + h < len(all_dates):
            as_of = all_dates[i]
            fwd_date = all_dates[i + h]
            factors_vals: List[float] = []
            fwd_rets: List[float] = []

            for frame in frames.values():
                fv = self._factor_at(name, frame, as_of)
                ret = self._forward_return(frame, as_of, fwd_date)
                if fv is None or ret is None:
                    continue
                factors_vals.append(fv)
                fwd_rets.append(ret)

            if len(factors_vals) >= cfg.min_symbols:
                ic = self._spearman(factors_vals, fwd_rets)
                if ic is not None:
                    ics.append(ic)
                    symbol_counts.append(len(factors_vals))
                    self._accumulate_groups(
                        factors_vals, fwd_rets, group_buckets
                    )

            i += cfg_step

        result.periods = len(ics)
        if not ics:
            result.reason = "没有可用的横截面样本（数据不足或因子全为空）"
            return result

        arr = np.asarray(ics, dtype=float)
        result.ic_mean = float(arr.mean())
        result.ic_std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        result.icir = (
            result.ic_mean / result.ic_std if result.ic_std > 0 else 0.0
        )
        result.t_stat = (
            result.ic_mean / (result.ic_std / np.sqrt(len(arr)))
            if result.ic_std > 0
            else 0.0
        )
        result.positive_ratio = float((arr > 0).mean())
        result.avg_symbols = float(np.mean(symbol_counts))

        result.group_returns = [
            float(np.mean(b)) if b else float("nan") for b in group_buckets
        ]
        result.monotonicity = self._monotonicity(result.group_returns)

        result.passed, result.reason = self._judge(result)
        return result

    # ------------------------------------------------------------------
    # 判定
    # ------------------------------------------------------------------
    def _judge(self, r: FactorEvalResult) -> Tuple[bool, str]:
        cfg = self.config
        if r.periods < cfg.min_periods:
            return False, f"有效期数 {r.periods} < {cfg.min_periods}，样本不足以下结论"
        if abs(r.ic_mean) < cfg.min_ic:
            return False, f"|IC|={abs(r.ic_mean):.3f} < {cfg.min_ic}，区分度不足"
        if abs(r.icir) < cfg.min_icir:
            return False, f"|ICIR|={abs(r.icir):.2f} < {cfg.min_icir}，预测能力不稳定"
        # IC 为负说明因子方向反了：这不算"有效"，除非调用方显式取反使用
        if r.ic_mean < 0:
            return False, (
                f"IC 为负（{r.ic_mean:.3f}）：因子与未来收益反向，"
                "需取反后重测，不能直接用于打分"
            )
        if not np.isnan(r.monotonicity) and r.monotonicity < 0:
            return False, "分层收益单调性为负：极端分位被少数异常值主导"
        return True, (
            f"IC={r.ic_mean:.3f} / ICIR={r.icir:.2f} / t={r.t_stat:.1f} / "
            f"正IC占比={r.positive_ratio:.0%}"
        )

    # ------------------------------------------------------------------
    # 数据准备
    # ------------------------------------------------------------------
    def _prepare(self, panel: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, Any]]:
        cfg = self.config
        out: Dict[str, Dict[str, Any]] = {}
        for sym, df in list(panel.items())[: cfg.max_symbols]:
            if df is None or len(df) == 0 or "date" not in df.columns or "close" not in df.columns:
                continue
            d = df.copy()
            d["date"] = pd.to_datetime(d["date"])
            d = d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
            if len(d) < self.config.horizon + 10:
                continue
            out[sym] = {
                "df": d,
                "dates": d["date"].to_numpy(),
                "close": pd.to_numeric(d["close"], errors="coerce").to_numpy(dtype=float),
                "pos": {ts: idx for idx, ts in enumerate(d["date"].to_numpy())},
            }
        return out

    def _factor_at(self, name: str, frame: Dict[str, Any], as_of: Any) -> Optional[float]:
        """在 as_of 当日计算因子值。传入的 df 必须截断到 as_of —— 这是 PIT 的关键。"""
        idx = frame["pos"].get(as_of)
        if idx is None or idx + 1 < self._min_bars(name):
            return None
        window = frame["df"].iloc[: idx + 1]
        try:
            value = self.factors.compute(name, window)
        except Exception as e:  # 单标的算失败不该毁掉整次评估
            logger.debug(f"因子 {name} 在 {as_of} 计算失败: {e}")
            return None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    def _min_bars(self, name: str) -> int:
        try:
            return int(getattr(self.factors.spec(name), "min_bars", 0) or 0)
        except Exception:
            return 0

    @staticmethod
    def _forward_return(frame: Dict[str, Any], t: Any, t_plus_h: Any) -> Optional[float]:
        """t → t+h 的收益。两端都必须真实存在（停牌/退市不臆造价格）。"""
        i = frame["pos"].get(t)
        j = frame["pos"].get(t_plus_h)
        if i is None or j is None or j <= i:
            return None
        p0, p1 = frame["close"][i], frame["close"][j]
        if not np.isfinite(p0) or not np.isfinite(p1) or p0 <= 0:
            return None
        return float(p1 / p0 - 1.0)

    @staticmethod
    def _spearman(x: List[float], y: List[float]) -> Optional[float]:
        """横截面秩相关。任一序列无非零方差时返回 None（该期无效）。"""
        if len(x) < 3:
            return None
        sx = pd.Series(x).rank()
        sy = pd.Series(y).rank()
        if sx.std() == 0 or sy.std() == 0:
            return None
        return float(np.corrcoef(sx, sy)[0, 1])

    def _accumulate_groups(
        self,
        factors_vals: List[float],
        fwd_rets: List[float],
        buckets: List[List[float]],
    ) -> None:
        n = self.config.n_groups
        if n < 2 or len(factors_vals) < n * 2:
            return
        order = np.argsort(np.asarray(factors_vals, dtype=float))
        rets = np.asarray(fwd_rets, dtype=float)[order]
        for g, chunk in enumerate(np.array_split(rets, n)):
            buckets[g].extend(chunk.tolist())

    @staticmethod
    def _monotonicity(group_returns: List[float]) -> float:
        """分组序号与组均收益的秩相关：1=完全单调递增，-1=完全反向。"""
        vals = [r for r in group_returns if not np.isnan(r)]
        if len(vals) < 3:
            return float("nan")
        ranks = list(range(len(vals)))
        return float(np.corrcoef(pd.Series(ranks).rank(), pd.Series(vals).rank())[0, 1])

    def _registered_names(self) -> List[str]:
        for attr in ("names", "list_names", "keys"):
            fn = getattr(self.factors, attr, None)
            if callable(fn):
                try:
                    return list(fn())
                except TypeError:
                    continue
        internal = getattr(self.factors, "_factors", {})
        return list(internal.keys())


__all__ = [
    "FactorEvaluator",
    "FactorEvalConfig",
    "FactorEvalResult",
]
