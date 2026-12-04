"""因子有效性检验（IC / ICIR / 分层单调性 / 自洽性）。

为什么必须有这一层
------------------
``screening/`` 里的因子（ret_5/20/60、vol_ratio、dist_to_ma20…）此前**没有任何
有效性检验**就被直接用于生产选股，综合打分的权重（0.4/0.3/0.2/0.1）也是拍的经验值。
后果不是"跑得慢"，而是**无法回答某个因子到底有没有用**：策略实盘变差时，
分不清是因子失效、执行滑点、还是本来就无效。

本模块提供量化研究里最低标准的检查：

1. **Rank IC**：每个调仓日做横截面 Spearman 相关（因子值 vs 未来 h 日收益）。
   用 rank 而非 pearson，是因为因子分布普遍有极端值/厚尾。
2. **ICIR**：``mean(IC) / std(IC)``。衡量"这次的预测能力是否稳定"，
   比单看 IC 均值更抗运气。
3. **分层单调性**：按因子值分 N 组，看各组未来收益是否单调。
   IC 高但分组不单调，通常意味着因子在极端分位被少数异常值主导。
4. **因子换手代理**：相邻调仓日因子秩的 Spearman 自相关。自相关低＝换手高，
   扣完成本常常归零。不建组合也能量出来。
5. **自洽性（确定性 / 隔离性）**：同一输入两次调用必须同值（挡住 ``random``、
   ``datetime.now()`` 这类不可复现因子）；被其他标的穿插调用后不得改变结果
   （挡住闭包里的全局可变状态）。LLM 生成的因子最容易踩这两个坑。

前视偏差的三道防线（这里最容易出错）
------------------------------------
- 因子值只用 ``df[date <= t]`` 计算（``compute`` 取最后一根 bar 的约定天然满足）
- 未来收益用 ``close[t+h] / close[t]``，**不含 t 当日**，且要求 t+h 真实存在
- 样本按 ``step`` 抽样，避免重叠窗口导致 IC 序列自相关、t 值虚高

注意：本模块的"截断"保证了因子**看不到 t 之后的行**，因此不存在时序前视。
但两类前视仍在模块之外，调用方需自负：

- 因子读取了**外部全局状态**（文件/网络/其他标的的数据）
- 行情本身是前视的（如用最新 ``adj_factor`` 给历史价格做前复权 —— 见 ``get`` 文档）

调用方责任：``panel`` 必须是**同一复权口径**的价格序列（仓库用
``get(adjust="qfq")`` 读取），否则送转会凭空造出 -50% 的假收益。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from finhack_pro.utils.dates import coerce_datetime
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

    #: t 值下限。默认 0＝不启用，保持历史判定口径不变；
    #: 更严的关卡策略放在 ``screening.gates`` 里显式开启，避免静默改变存量结论。
    t_stat_min: float = 0.0

    #: 自洽性检查（确定性 + 隔离性）。关掉可省约 20 次因子调用，
    #: 但 LLM 生成因子务必开启 —— 这是唯一能挡住随机/有状态因子的手段。
    selfcheck: bool = True
    selfcheck_symbols: int = 5


@dataclass
class FactorEvalResult:
    """单个因子的评估结果"""

    factor: str
    ic_mean: float = 0.0
    ic_std: float = 0.0
    icir: float = 0.0
    t_stat: float = 0.0
    positive_ratio: float = 0.0     #: IC > 0 的期数占比（原始方向，未按 direction 调整）
    periods: int = 0                #: 有效横截面期数
    avg_symbols: float = 0.0        #: 每期平均标的数
    group_returns: List[float] = field(default_factory=list)
    monotonicity: float = 0.0       #: 分组序号与组均收益的 Spearman，1=完全单调
    #: 因子方向：+1 正向使用，-1 需反向使用，0 无方向。**不自动取反**——
    #: 在样本内翻符号等于偷看答案，必须样本外确认后才可反向（见 gates）。
    direction: int = 0
    #: 相邻调仓日因子秩的自相关。1＝完全不换手，0＝完全换手。None＝样本不足
    rank_autocorr: Optional[float] = None
    #: 自洽性检查结果 {"deterministic", "isolated", "checked_symbols", "violations"}
    selfcheck: Dict[str, Any] = field(default_factory=dict)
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
            "direction": self.direction,
            "rank_autocorr": (
                round(self.rank_autocorr, 3) if self.rank_autocorr is not None else None
            ),
            "selfcheck": self.selfcheck,
            "passed": self.passed,
            "reason": self.reason,
        }


@dataclass
class DecayResult:
    """IC 衰减曲线。用来回答"该多久调一次仓"。"""

    factor: str
    ic_by_horizon: Dict[str, float] = field(default_factory=dict)
    #: 衰减半衰期（交易日）：|IC| 首次跌破 h=1 的一半时的 h。None＝未跌破
    half_life: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor": self.factor,
            "ic_by_horizon": {k: round(v, 4) for k, v in self.ic_by_horizon.items()},
            "half_life": (
                round(self.half_life, 2) if self.half_life is not None else None
            ),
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
        """批量评估，按 |ICIR| 降序返回（没通过的在后面）。

        面板**只准备一次**再分发给各因子：旧实现每个因子都重新 ``_prepare``，
        等于把整份面板深拷贝 N 次（25 因子 × 500 标的 ≈ 几十秒纯开销）。
        """
        names = list(names) if names is not None else self._registered_names()
        frames = self._prepare(panel)
        results = [self.evaluate(panel, n, prepared=frames) for n in names]
        results.sort(key=lambda r: (r.passed, abs(r.icir), abs(r.ic_mean)), reverse=True)
        return results

    def evaluate(
        self,
        panel: Dict[str, pd.DataFrame],
        name: str,
        *,
        prepared: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> FactorEvalResult:
        """评估单个因子。``prepared`` 传入 ``_prepare`` 的结果可省掉重复深拷贝。"""
        cfg = self.config
        result = FactorEvalResult(factor=name)

        frames = prepared if prepared is not None else self._prepare(panel)
        if len(frames) < cfg.min_symbols:
            result.reason = f"可用标的 {len(frames)} < {cfg.min_symbols}"
            return result

        h = max(1, int(cfg.horizon))
        ics, symbol_counts, buckets, vectors = self._ic_series(
            name, frames, h, max(1, int(cfg.step)), collect_vectors=True
        )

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
        result.direction = 1 if result.ic_mean > 0 else (-1 if result.ic_mean < 0 else 0)

        result.group_returns = [
            float(np.mean(b)) if b else float("nan") for b in buckets
        ]
        result.monotonicity = self._monotonicity(result.group_returns)
        result.rank_autocorr = self._rank_autocorr(vectors)

        if cfg.selfcheck:
            result.selfcheck = self.selfcheck(prepared=frames, name=name)
            violations = result.selfcheck.get("violations") or []
            if violations:
                result.reason = "; ".join(str(v) for v in violations[:2])
                result.passed = False
                return result

        result.passed, result.reason = self._judge(result)
        return result

    # ------------------------------------------------------------------
    # IC 序列（被 evaluate / ic_decay / 归因共用）
    # ------------------------------------------------------------------
    def _ic_series(
        self,
        name: str,
        frames: Dict[str, Dict[str, Any]],
        horizon: int,
        step: int,
        collect_vectors: bool = False,
    ) -> Tuple[
        List[float],
        List[int],
        List[List[float]],
        List[Tuple[Any, Dict[str, float]]],
    ]:
        """逐调仓日算 IC。返回 (IC 序列, 每期标的数, 分层桶, 因子值向量)。"""
        cfg = self.config
        if not frames:
            return [], [], [[] for _ in range(cfg.n_groups)], []

        all_dates = np.unique(np.concatenate([f["dates"] for f in frames.values()]))
        ics: List[float] = []
        symbol_counts: List[int] = []
        buckets: List[List[float]] = [[] for _ in range(cfg.n_groups)]
        vectors: List[Tuple[Any, Dict[str, float]]] = []

        # 逐调仓日扫，索引按 horizon 前进；末尾 horizon 期没有未来收益，直接不采
        i = 0
        while i + horizon < len(all_dates):
            as_of = all_dates[i]
            fwd_date = all_dates[i + horizon]
            factors_vals: List[float] = []
            fwd_rets: List[float] = []
            syms: List[str] = []

            for sym, frame in frames.items():
                fv = self._factor_at(name, frame, as_of)
                ret = self._forward_return(frame, as_of, fwd_date)
                if fv is None or ret is None:
                    continue
                factors_vals.append(fv)
                fwd_rets.append(ret)
                syms.append(sym)

            if len(factors_vals) >= cfg.min_symbols:
                ic = self._spearman(factors_vals, fwd_rets)
                if ic is not None:
                    ics.append(ic)
                    symbol_counts.append(len(factors_vals))
                    self._accumulate_groups(factors_vals, fwd_rets, buckets)
                    if collect_vectors:
                        vectors.append((as_of, dict(zip(syms, factors_vals))))

            i += step

        return ics, symbol_counts, buckets, vectors

    # ------------------------------------------------------------------
    # IC 衰减
    # ------------------------------------------------------------------
    def ic_decay(
        self,
        panel: Dict[str, pd.DataFrame],
        name: str,
        horizons: Sequence[int] = (1, 5, 10, 20),
        *,
        prepared: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> DecayResult:
        """计算不同预测窗口下的 IC，估计因子衰减半衰期。

        只在因子已通过初筛后调用 —— 每个 horizon 都要重扫一遍面板，
        不通过的因子不值得付这份成本。
        """
        frames = prepared if prepared is not None else self._prepare(panel)
        step = max(1, int(self.config.step))
        out: Dict[str, float] = {}
        for h in sorted({max(1, int(x)) for x in horizons}):
            ics, _, _, _ = self._ic_series(name, frames, h, step)
            if ics:
                out[str(h)] = float(np.mean(ics))

        result = DecayResult(factor=name, ic_by_horizon=out)
        base = out.get("1")
        if base is None or base == 0 or not out:
            return result
        target = abs(base) / 2.0
        prev_h, prev_abs = 1, abs(base)
        for h in sorted(int(k) for k in out):
            cur_abs = abs(out[str(h)])
            if cur_abs <= target:
                # 线性插值：半衰点落在两个采样 horizon 之间时给连续值
                span = prev_abs - cur_abs
                frac = (prev_abs - target) / span if span > 0 else 0.0
                result.half_life = prev_h + frac * (h - prev_h)
                return result
            prev_h, prev_abs = h, cur_abs
        return result

    # ------------------------------------------------------------------
    # 自洽性检查
    # ------------------------------------------------------------------
    def selfcheck(
        self,
        panel: Optional[Dict[str, pd.DataFrame]] = None,
        name: str = "",
        *,
        prepared: Optional[Dict[str, Dict[str, Any]]] = None,
        symbols: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """确定性 + 隔离性检查。

        - **确定性**：同一份输入连续算两次必须同值。挡 ``random`` / ``np.random`` /
          ``datetime.now()`` / 依赖外部可变状态的因子。
        - **隔离性**：算完别的标的后再回头算同一标的，结果不得变化。
          挡闭包里的全局累加器、模块级缓存等"串味"写法。

        返回 ``{"deterministic", "isolated", "checked_symbols", "violations"}``，
        不做通过/不通过判定 —— 由 ``_judge`` / ``gates`` 决定怎么用。
        """
        cfg = self.config
        if prepared is None:
            prepared = self._prepare(panel or {})
        frames = prepared
        syms = [
            s
            for s in (symbols or list(frames.keys())[: cfg.selfcheck_symbols])
            if s in frames
        ]
        out: Dict[str, Any] = {
            "deterministic": True,
            "isolated": True,
            "checked_symbols": len(syms),
            "violations": [],
        }
        if not syms:
            return out

        def _call(sym: str, k: int) -> Tuple[bool, Optional[float]]:
            frame = frames[sym]
            try:
                value = float(self.factors.compute(name, frame["df"].iloc[: k + 1]))
            except Exception:  # 单点算失败本身也是问题，记下来
                return False, None
            if not np.isfinite(value):
                return True, None
            return True, value

        failed_points = 0
        for sym in syms:
            n = len(frames[sym]["df"])
            for k in (n - 1, n // 2):
                if k < 0:
                    continue
                ok1, v1 = _call(sym, k)
                ok2, v2 = _call(sym, k)
                if not (ok1 and ok2):
                    failed_points += 1
                    out["violations"].append(f"{sym}@{k}: 因子计算抛异常")
                    continue
                if not _same_value(v1, v2):
                    out["deterministic"] = False
                    out["violations"].append(
                        f"{sym}@{k}: 同一输入两次结果不同（{v1} vs {v2}）"
                    )

        # 隔离性：A → B → A，A 的两次结果必须一致
        if len(syms) >= 2:
            a, b = syms[0], syms[1]
            ka = len(frames[a]["df"]) - 1
            kb = len(frames[b]["df"]) - 1
            _, before = _call(a, ka)
            _call(b, kb)
            _, after = _call(a, ka)
            if not _same_value(before, after):
                out["isolated"] = False
                out["violations"].append(
                    f"{a}: 被 {b} 穿插调用后结果改变（{before} vs {after}）"
                )

        if failed_points and not out["violations"]:
            out["violations"].append("部分采样点因子计算失败")
        return out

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
        if cfg.t_stat_min > 0 and abs(r.t_stat) < cfg.t_stat_min:
            return False, f"|t|={abs(r.t_stat):.2f} < {cfg.t_stat_min}，统计上不显著"
        # IC 为负说明因子方向反了：算出方向但不自动取反 —— 样本内翻符号等于
        # 偷看答案，必须样本外确认（这正是"因子越测越有效"的经典成因）。
        if r.ic_mean < 0:
            return False, (
                f"IC 为负（{r.ic_mean:.3f}，direction=-1）：可能需反向使用，"
                "但反向关系必须在样本外复核后才能落地，不能在此直接取反"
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
            d["date"] = coerce_datetime(d["date"])
            d = d.sort_values("date").drop_duplicates("date").reset_index(drop=True)
            if len(d) < self.config.horizon + 10:
                continue
            # 日期落在 1990 年之前基本只有一种可能：整数被当 epoch 纳秒解析了。
            # 这种错误下游无法自愈（基准对齐会静默失配），在这里显式喊一声。
            if d["date"].max() < pd.Timestamp("1990-01-01"):
                logger.warning(
                    "因子检验：%s 的日期最大值为 %s，疑似整数日期被当成 epoch 纳秒解析，"
                    "请检查数据源的 date 列是否经过 coerce_datetime",
                    sym,
                    d["date"].max(),
                )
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
    def _spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
        """横截面秩相关。任一序列无非零方差时返回 None（该期无效）。"""
        if len(x) < 3:
            return None
        sx = pd.Series(list(x)).rank()
        sy = pd.Series(list(y)).rank()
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

    @staticmethod
    def _rank_autocorr(
        vectors: List[Tuple[Any, Dict[str, float]]],
        min_overlap: int = 10,
    ) -> Optional[float]:
        """相邻调仓日因子秩的自相关 —— 换手率的免费代理。

        自相关 0.9 表示两次调仓的排序几乎没变（低换手）；0.3 表示大换血
        （高换手，扣完成本后常常归零）。不需要建组合，也不需要成本参数。
        """
        if len(vectors) < 2:
            return None
        vals: List[float] = []
        for (_, prev), (_, cur) in zip(vectors, vectors[1:]):
            common = [s for s in prev if s in cur]
            if len(common) < min_overlap:
                continue
            corr = FactorEvaluator._spearman(
                [prev[s] for s in common], [cur[s] for s in common]
            )
            if corr is not None:
                vals.append(corr)
        if not vals:
            return None
        return float(np.mean(vals))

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


def factor_correlation(
    evaluator: FactorEvaluator,
    panel: Dict[str, pd.DataFrame],
    names: Sequence[str],
    *,
    max_periods: int = 12,
    prepared: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """因子间横截面秩相关矩阵（回答"这两个因子是不是重复的"）。

    只采 ``max_periods`` 个调仓日：每个采样日要给 N 个因子各算一次全横截面，
    成本随 N 线性上升，全期扫会白烧几十秒。12 期足以看出结构。

    **只看不杀**：相关 0.85 的两个因子也可能在尾部分位互补，
    是否合并必须人工判断。所以这里只返回矩阵，不返回淘汰结论。
    """
    prepared_frames = prepared if prepared is not None else evaluator._prepare(panel)
    frames = prepared_frames
    if not frames or not names:
        return pd.DataFrame()

    all_dates = np.unique(np.concatenate([f["dates"] for f in frames.values()]))
    # all_dates 现在是 numpy 数组，不能用 `if not arr` 判断空
    if len(all_dates) == 0:
        return pd.DataFrame()
    span = max(1, len(all_dates) // max(1, max_periods))
    step = max(int(evaluator.config.step), span)
    sample_dates = all_dates[::step][:max_periods]

    acc: List[pd.DataFrame] = []
    for as_of in sample_dates:
        table: Dict[str, pd.Series] = {}
        for name in names:
            vals: Dict[str, float] = {}
            for sym, frame in frames.items():
                fv = evaluator._factor_at(name, frame, as_of)
                if fv is not None:
                    vals[sym] = fv
            table[name] = pd.Series(vals)
        block = pd.DataFrame(table)
        # 期间内至少要有 10 个共同标的，否则该期相关系数纯噪声
        if len(block) < 10:
            continue
        block = block.dropna(axis=1, how="all")
        if block.shape[1] < 2:
            continue
        acc.append(block.rank().corr())

    if not acc:
        return pd.DataFrame()
    # 按行分组求均值，而不是 sum(frames)/len：
    # 各期相关系数矩阵的列集可能不同（某期某因子全空 → 该列被 dropna 掉），
    # 直接相加会让 pandas 外扩成并集并填入 NaN，污染整个矩阵。
    stacked = pd.concat(acc)
    return stacked.groupby(level=0).mean()


def _same_value(a: Optional[float], b: Optional[float]) -> bool:
    """NaN 视为相等（都表示"算不出"），其余用紧容差比较。"""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if math.isnan(a) and math.isnan(b):
        return True
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


__all__ = [
    "FactorEvaluator",
    "FactorEvalConfig",
    "FactorEvalResult",
    "DecayResult",
    "factor_correlation",
]
