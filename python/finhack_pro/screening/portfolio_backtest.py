"""横截面选股组合回测（按因子打分轮动，含 A 股真实制度与 PR 流动性约束）。

为什么不复用 ``backtest/portfolio.py``
--------------------------------------
那个 ``PortfolioEngine`` 是**固定标的 + 固定权重**定期调仓，没有"按打分选股"
的环节。本模块补的是：每个调仓日用合成得分取前 N 只、等权持有，逐笔计成本，
并按**参与率（PR）**约束成交。

时序与制度纪律
--------------
- **t 日收盘算分**：只用 ``date <= t``（由 ``composite_scores`` 的 PIT 保证）
- **t+1 开盘成交**：A 股 T+1，且避免"用 t 日收盘价成交"的假成交
- **涨跌停**：开盘即涨停不买、跌停不卖（按板块与 ST 状态取正确幅度）
- **停牌**：执行日无开盘价 → 不动仓位，不假装成交
- **整手**：买入按 100 股取整
- **成本**：佣金（5 元下限）+ 印花税（卖出）+ 价差 + **平方根冲击**

PR 流动性（``liquidity`` 配置非空时启用）
---------------------------------------
- 单票单日参与率上限 → 超出部分**顺延到下一日**（算法拆单）
- 硬熔断线 → 整单拒绝，不"能买多少买多少"
- 组合层面参与率上限 → 当日总买入受限
- 市场流动性枯竭 → 暂停开新仓（卖单不受限）

关闭 ``liquidity`` 即退回"按开盘价全额成交"的旧口径，便于对照——
但那种口径的回测数字不可用于实盘决策。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from finhack_pro.backtest.execution import (
    LIMIT_PCT_CHINEXT,
    LIMIT_PCT_ST,
)
from finhack_pro.backtest.liquidity import (
    LiquidityConfig,
    LiquidityModel,
    LiquiditySnapshot,
    MarketRegimeBreaker,
)
from finhack_pro.screening.composite import CompositeSpec, composite_scores
from finhack_pro.screening.factor_eval import FactorEvaluator
from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)

TRADING_DAYS = 252
LOT = 100  #: A 股一手


@dataclass
class PortfolioBacktestConfig:
    top_n: int = 50
    rebalance_days: int = 20
    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.00025   #: 万 2.5（含规费，偏保守）
    stamp_tax_rate: float = 0.0005     #: 卖出单边
    slippage: float = 0.001            #: 价差/滑点（PR 模型启用时会被其价差替代）
    min_commission: float = 5.0
    invest_ratio: float = 0.98
    risk_free_annual: float = 0.0

    # ---- 选股规则 ----
    #: 持仓缓冲：只有跌出 top_n×buffer 名才卖。1.0=无缓冲，1.3=跌出 top65 才卖。
    #: 目的是压低换手——实测月频换手 11.7x/年，5 年成本吃掉本金 23%。
    hold_buffer: float = 1.0
    #: 剔除 ST：按标的近 60 日"从未触及 5% 涨跌幅"识别（PIT 代理，见 ``_st_like``）
    exclude_st: bool = False
    #: 涨停不买 / 跌停不卖
    enable_limit_filter: bool = True

    # ---- PR 流动性 ----
    liquidity: Optional[LiquidityConfig] = None


@dataclass
class PortfolioResult:
    equity: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    benchmark_equity: Optional[pd.Series] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    trades: List[Dict[str, Any]] = field(default_factory=list)
    rebalance_log: List[Dict[str, Any]] = field(default_factory=list)
    rejections: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metrics": self.metrics,
            "trade_count": len(self.trades),
            "rebalance_count": len(self.rebalance_log),
            "rejection_count": len(self.rejections),
            "rejection_samples": self.rejections[:5],
            "equity_head": {
                str(k.date()): round(float(v), 2) for k, v in self.equity.head(3).items()
            },
            "equity_tail": {
                str(k.date()): round(float(v), 2) for k, v in self.equity.tail(3).items()
            },
            "rebalance_log": self.rebalance_log[-5:],
        }


class CompositePortfolioBacktest:
    """按合成因子打分轮动的组合回测。"""

    def __init__(self, config: Optional[PortfolioBacktestConfig] = None) -> None:
        self.config = config or PortfolioBacktestConfig()
        self._liq = LiquidityModel(self.config.liquidity) if self.config.liquidity else None

    # ------------------------------------------------------------------
    def run(
        self,
        evaluator: FactorEvaluator,
        panel: Dict[str, pd.DataFrame],
        spec: CompositeSpec,
        *,
        start: str = "",
        end: str = "",
        panels: Any = None,
        frames: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> PortfolioResult:
        cfg = self.config
        if frames is None:
            frames = evaluator._prepare(panel)
        if not frames:
            return PortfolioResult(metrics={"error": "面板为空"})

        # 用 np.unique(concatenate) 代替 set().union：4422 只 × 1212 日 = 536 万次
        # Timestamp 哈希插入，实测占全量回测 2-8 秒；np.unique 在 C 层排序去重。
        dates = np.unique(np.concatenate([f["dates"] for f in frames.values()]))
        if start:
            dates = [d for d in dates if pd.Timestamp(d) >= pd.Timestamp(start)]
        if end:
            dates = [d for d in dates if pd.Timestamp(d) <= pd.Timestamp(end)]
        if len(dates) < 30:
            return PortfolioResult(metrics={"error": f"交易日仅 {len(dates)} 天，不足回测"})

        mats = self._build_matrices(frames, dates)
        # 预计算矩阵存在时，调仓日打分退化成"查一行"，省掉 O(期×标的×因子) 次调用
        score_matrix = panels.score(spec) if panels is not None else None
        breaker = MarketRegimeBreaker(cfg.liquidity) if cfg.liquidity else None

        cash = float(cfg.initial_capital)
        holdings: Dict[str, int] = {}
        last_close: Dict[str, float] = {}
        sell_q: Dict[str, int] = {}       # 待卖股数（可跨日）
        buy_q: Dict[str, float] = {}      # 待买金额（可跨日）
        queue_age: Dict[str, int] = {}    # 单只订单已挂天数，用于拆单超时
        target: Optional[Dict[str, float]] = None

        trades: List[Dict[str, Any]] = []
        logs: List[Dict[str, Any]] = []
        rejections: List[Dict[str, Any]] = []
        equity_vals: List[float] = []

        for i, day in enumerate(dates):
            ts = pd.Timestamp(day)

            # 1) 执行（T+1：用今日开盘价撮合昨日收盘产生的目标）
            allow_new = True
            if breaker is not None:
                allow_new = breaker.update(ts, self._market_adv(mats, ts))
            cash = self._execute(
                ts, cash, holdings, sell_q, buy_q, queue_age,
                mats, trades, rejections, allow_buys=allow_new,
            )

            # 2) 收盘估值
            self._mark_to_market(ts, mats["close"], holdings, last_close)
            equity = cash + sum(
                sh * last_close.get(sym, 0.0) for sym, sh in holdings.items()
            )
            equity_vals.append(equity)

            # 3) 调仓日：收盘算分（次日开盘执行）
            if i % cfg.rebalance_days == 0 and i + 1 < len(dates):
                if score_matrix is not None and ts in score_matrix.index:
                    row = score_matrix.loc[ts].dropna()
                    scores = row.sort_values(ascending=False)
                else:
                    scores = composite_scores(
                        evaluator, panel, spec, day, prepared=frames
                    )
                if not scores.empty:
                    scores = self._filter_universe(ts, scores, mats)
                if not scores.empty:
                    target = self._plan_orders(
                        scores, holdings, cash, last_close, ts, mats,
                        sell_q, buy_q, queue_age,
                    )
                    logs.append(
                        {
                            "date": str(ts.date()),
                            "target_count": len(target),
                            "top3": list(scores.index[:3]),
                            "equity": round(equity, 2),
                            "holdings": len(holdings),
                            "queued_buys": len(buy_q),
                        }
                    )

        equity_series = pd.Series(equity_vals, index=pd.to_datetime(dates))
        result = PortfolioResult(
            equity=equity_series, trades=trades,
            rebalance_log=logs, rejections=rejections,
        )
        result.metrics = self._metrics(equity_series, trades, len(frames), holdings)
        if breaker is not None:
            result.metrics["halt_days"] = len(breaker.halt_days)
        return result

    # ------------------------------------------------------------------
    # 数据准备
    # ------------------------------------------------------------------
    def _build_matrices(
        self, frames: Dict[str, Dict[str, Any]], dates: List[Any]
    ) -> Dict[str, pd.DataFrame]:
        """预分配 + searchsorted 构造 date×symbol 矩阵。

        旧实现是 `pd.DataFrame({sym: Series}).reindex(idx)`：4422 只 × 1212 日
        × 4 个字段 = 2140 万个单元格，reindex 的对齐开销占了全量回测近一半时间。
        这里改成一次分配、按行号写入（行号由 searchsorted 在 C 层算出）。
        逐列构造以压住峰值内存（单列 4422×1212×8B ≈ 43MB）。
        """
        idx = pd.DatetimeIndex(dates)
        dates_np = idx.to_numpy()
        syms = list(frames)
        n_rows, n_cols = len(idx), len(syms)

        # 预取每只标的的行号，避免每个字段都重算一次 searchsorted
        rows_of: Dict[str, np.ndarray] = {}
        for sym, frame in frames.items():
            rows = np.searchsorted(dates_np, frame["dates"])
            if rows.size and not np.array_equal(dates_np[rows], frame["dates"]):
                raise ValueError(f"日期不在全局轴上: {sym}")
            rows_of[sym] = rows

        out: Dict[str, pd.DataFrame] = {}
        for col in ("open", "close", "amount", "volume"):
            mat = np.full((n_rows, n_cols), np.nan, dtype=float)
            for j, sym in enumerate(syms):
                df = frames[sym]["df"]
                if col not in df.columns:
                    continue
                mat[rows_of[sym], j] = pd.to_numeric(
                    df[col], errors="coerce"
                ).to_numpy(dtype=float)
            out[col] = pd.DataFrame(mat, index=idx, columns=syms)

        if self._liq is not None:
            for key in ("adv_amount", "adv_shares", "sigma_daily"):
                mat = np.full((n_rows, n_cols), np.nan, dtype=float)
                for j, sym in enumerate(syms):
                    adv = self._liq.advance(frames[sym]["df"])
                    mat[rows_of[sym], j] = adv[key].to_numpy(dtype=float)
                out[key] = pd.DataFrame(mat, index=idx, columns=syms)

        out["prev_close"] = out["close"].shift(1)
        out["ret"] = out["close"].pct_change()
        return out

    def _market_adv(self, mats: Dict[str, pd.DataFrame], ts: pd.Timestamp) -> float:
        """全市场当日成交额合计，作为流动性景气度代理。"""
        amt = mats.get("amount")
        if amt is None or amt.empty or ts not in amt.index:
            return 0.0
        row = amt.loc[ts]
        return float(np.nansum(row.to_numpy(dtype=float)))

    def _snapshot(
        self, sym: str, ts: pd.Timestamp, mats: Dict[str, pd.DataFrame]
    ) -> Optional[LiquiditySnapshot]:
        if self._liq is None:
            return None
        try:
            row = pd.Series(
                {
                    "adv_amount": mats["adv_amount"].at[ts, sym],
                    "adv_shares": mats["adv_shares"].at[ts, sym],
                    "sigma_daily": mats["sigma_daily"].at[ts, sym],
                    "last_amount": mats["amount"].at[ts, sym],
                }
            )
        except (KeyError, IndexError):
            return None
        return self._liq.snapshot(sym, row)

    # ------------------------------------------------------------------
    # 选股规则
    # ------------------------------------------------------------------
    def _limit_pct(self, sym: str, ts: pd.Timestamp, mats: Dict[str, pd.DataFrame]) -> float:
        code = str(sym).split(".")[0].strip()
        if code.startswith(("300", "301", "688", "689")):
            return LIMIT_PCT_CHINEXT
        if self.config.exclude_st and self._st_like(sym, ts, mats):
            return LIMIT_PCT_ST
        return 0.10

    def _st_like(self, sym: str, ts: pd.Timestamp, mats: Dict[str, pd.DataFrame]) -> bool:
        """ST 代理判定：近 60 日**从未**出现超过 5.5% 的单日涨跌。

        真正的 ST 名单是时变的，公开数据源只给"当前名称"，用它回溯历史会把
        "当年不是 ST、现在是" 的票整段误剔。这里改为**数据驱动**：
        5% 涨跌停的制度特征会体现在收益分布上。代价是低波动股可能被误判，
        所以只在 ``exclude_st=True`` 时用于过滤，且报告里标注为代理指标。
        """
        ret = mats.get("ret")
        if ret is None or sym not in ret.columns:
            return False
        series = ret[sym]
        hist = series.loc[:ts].tail(60).dropna()
        if len(hist) < 40:
            return False
        return float(hist.abs().max()) <= 0.055

    def _filter_universe(
        self, ts: pd.Timestamp, scores: pd.Series, mats: Dict[str, pd.DataFrame]
    ) -> pd.Series:
        """剔除停牌（当日无开盘价）与（可选）ST 代理股。用布尔掩码，不逐只 get。"""
        open_ = mats["open"]
        if ts in open_.index:
            row = open_.loc[ts]
            tradable = row.notna() & (row > 0)
            keep = tradable.reindex(scores.index).fillna(False).to_numpy()
            scores = scores[keep]
        if self.config.exclude_st and not scores.empty:
            st_mask = np.array(
                [self._st_like(s, ts, mats) for s in scores.index], dtype=bool
            )
            scores = scores[~st_mask]
        return scores

    def _plan_orders(
        self,
        scores: pd.Series,
        holdings: Dict[str, int],
        cash: float,
        last_close: Dict[str, float],
        ts: pd.Timestamp,
        mats: Dict[str, pd.DataFrame],
        sell_q: Dict[str, int],
        buy_q: Dict[str, float],
        queue_age: Dict[str, int],
    ) -> Dict[str, float]:
        """把目标组合翻译成买卖队列（带持仓缓冲）。"""
        cfg = self.config
        n = max(1, cfg.top_n)
        keep_n = int(round(n * max(1.0, cfg.hold_buffer)))
        ranked = scores.index.tolist()
        target = ranked[:n]
        keep = set(ranked[:keep_n])

        equity = cash + sum(sh * last_close.get(s, 0.0) for s, sh in holdings.items())
        per_name = equity * cfg.invest_ratio / max(1, len(target))

        # 卖出：跌出缓冲区的
        for sym, sh in holdings.items():
            if sym in keep:
                continue
            sell_q[sym] = sh
            queue_age[sym] = 0

        # 买入：目标内、且当前市值低于目标
        for sym in target:
            px = last_close.get(sym, 0.0)
            cur_val = holdings.get(sym, 0) * px
            gap = per_name - cur_val
            if gap <= max(cfg.min_commission * 20, 5000):
                continue
            buy_q[sym] = gap
            queue_age[sym] = 0
        return {s: per_name for s in target}

    # ------------------------------------------------------------------
    # 撮合
    # ------------------------------------------------------------------
    def _execute(
        self,
        ts: pd.Timestamp,
        cash: float,
        holdings: Dict[str, int],
        sell_q: Dict[str, int],
        buy_q: Dict[str, float],
        queue_age: Dict[str, int],
        mats: Dict[str, pd.DataFrame],
        trades: List[Dict[str, Any]],
        rejections: List[Dict[str, Any]],
        *,
        allow_buys: bool,
    ) -> float:
        cfg = self.config
        open_ = mats["open"]
        if ts not in open_.index:
            return cash
        px_row = open_.loc[ts]
        prev_row = mats["prev_close"].loc[ts] if ts in mats["prev_close"].index else None

        def _px(sym: str) -> Optional[float]:
            v = px_row.get(sym)
            return float(v) if v is not None and np.isfinite(v) and v > 0 else None

        def _limit_up(sym: str) -> bool:
            if not cfg.enable_limit_filter or prev_row is None:
                return False
            pc = prev_row.get(sym)
            o = _px(sym)
            if pc is None or not np.isfinite(pc) or o is None:
                return False
            limit = round(float(pc) * (1 + self._limit_pct(sym, ts, mats)), 2)
            return o >= limit - 1e-9

        def _limit_down(sym: str) -> bool:
            if not cfg.enable_limit_filter or prev_row is None:
                return False
            pc = prev_row.get(sym)
            o = _px(sym)
            if pc is None or not np.isfinite(pc) or o is None:
                return False
            limit = round(float(pc) * (1 - self._limit_pct(sym, ts, mats)), 2)
            return o <= limit + 1e-9

        # ---------------- 卖 ----------------
        for sym in list(sell_q):
            shares = sell_q[sym]
            if shares <= 0:
                sell_q.pop(sym, None)
                continue
            px = _px(sym)
            if px is None or _limit_down(sym):
                queue_age[sym] = queue_age.get(sym, 0) + 1
                if queue_age[sym] > (cfg.liquidity.schedule_days if cfg.liquidity else 5):
                    rejections.append(
                        {"date": str(ts.date()), "symbol": sym, "side": "sell",
                         "reason": "unfillable", "shares_left": shares}
                    )
                    sell_q.pop(sym, None)
                continue

            cap_sh = self._pr_share_cap(sym, ts, mats)
            cap_amt_sell = self._pr_amount_cap(sym, ts, mats)
            exec_sh = float(shares)
            if cap_sh is not None:
                exec_sh = min(exec_sh, cap_sh)
            # 金额口径也要封顶：行情源的 amount 与 volume×price 未必严格一致
            # （复权价、成交额单位差异），只按股数封顶会在大涨后突破 PR 上限。
            if cap_amt_sell is not None:
                exec_sh = min(exec_sh, cap_amt_sell / px)
            exec_sh = int(exec_sh)
            if exec_sh < shares:
                exec_sh = int(exec_sh // LOT) * LOT
            if exec_sh <= 0:
                queue_age[sym] = queue_age.get(sym, 0) + 1
                continue

            gross = exec_sh * px
            cost = self._trade_cost(sym, ts, mats, gross, side="sell")
            cash += gross - cost
            holdings[sym] = holdings.get(sym, 0) - exec_sh
            if holdings[sym] <= 0:
                holdings.pop(sym, None)
            trades.append({
                "date": str(ts.date()), "symbol": sym, "side": "sell",
                "shares": exec_sh, "price": round(px, 3),
                "amount": round(gross, 2), "cost": round(cost, 2),
                "pr": self._pr(sym, ts, mats, gross),
            })
            shares -= exec_sh
            if shares <= 0:
                sell_q.pop(sym, None)
                queue_age.pop(sym, None)
            else:
                sell_q[sym] = shares
                queue_age[sym] = queue_age.get(sym, 0) + 1

        # ---------------- 买 ----------------
        if not allow_buys:
            return cash
        port_cap = self._portfolio_buy_cap(ts, mats, len(buy_q))
        spent = 0.0

        for sym in list(buy_q):
            amt = buy_q[sym]
            if amt <= 0:
                buy_q.pop(sym, None)
                continue
            px = _px(sym)
            if px is None or _limit_up(sym):
                queue_age[sym] = queue_age.get(sym, 0) + 1
                if queue_age[sym] > (cfg.liquidity.schedule_days if cfg.liquidity else 5):
                    rejections.append(
                        {"date": str(ts.date()), "symbol": sym, "side": "buy",
                         "reason": "limit_up_or_suspended", "amount_left": round(amt, 2)}
                    )
                    buy_q.pop(sym, None)
                continue

            cap_amt = self._pr_amount_cap(sym, ts, mats)
            budget = min(amt, cash - spent, port_cap - spent)
            if cap_amt is not None:
                budget = min(budget, cap_amt)
            if budget < max(cfg.min_commission * 20, 5000):
                queue_age[sym] = queue_age.get(sym, 0) + 1
                continue

            shares = int(budget // (px * LOT)) * LOT
            if shares <= 0:
                continue
            gross = shares * px
            cost = self._trade_cost(sym, ts, mats, gross, side="buy")
            if gross + cost > cash - spent:
                continue
            cash -= gross + cost
            spent += gross + cost
            holdings[sym] = holdings.get(sym, 0) + shares
            trades.append({
                "date": str(ts.date()), "symbol": sym, "side": "buy",
                "shares": shares, "price": round(px, 3),
                "amount": round(gross, 2), "cost": round(cost, 2),
                "pr": self._pr(sym, ts, mats, gross),
            })
            left = amt - gross
            if left < max(cfg.min_commission * 20, 5000):
                buy_q.pop(sym, None)
                queue_age.pop(sym, None)
            else:
                buy_q[sym] = left
                queue_age[sym] = queue_age.get(sym, 0) + 1
        return cash

    # ------------------------------------------------------------------
    # PR 工具
    # ------------------------------------------------------------------
    def _pr_share_cap(
        self, sym: str, ts: pd.Timestamp, mats: Dict[str, pd.DataFrame]
    ) -> Optional[float]:
        if self._liq is None:
            return None
        try:
            adv_sh = float(mats["adv_shares"].at[ts, sym])
        except (KeyError, IndexError):
            return None
        if not np.isfinite(adv_sh) or adv_sh <= 0:
            return 0.0
        return adv_sh * self._liq.config.max_pr

    def _pr_amount_cap(
        self, sym: str, ts: pd.Timestamp, mats: Dict[str, pd.DataFrame]
    ) -> Optional[float]:
        snap = self._snapshot(sym, ts, mats)
        if snap is None:
            return None
        if snap.adv_amount <= 0:
            return 0.0
        return snap.capacity(self._liq.config.max_pr)

    def _portfolio_buy_cap(
        self, ts: pd.Timestamp, mats: Dict[str, pd.DataFrame], n_buy: int
    ) -> float:
        if self._liq is None or n_buy <= 0:
            return float("inf")
        try:
            adv_sum = float(np.nansum(mats["adv_amount"].loc[ts].to_numpy(dtype=float)))
        except (KeyError, IndexError):
            return float("inf")
        if not np.isfinite(adv_sum) or adv_sum <= 0:
            return 0.0
        return adv_sum * self._liq.config.portfolio_max_pr

    def _pr(
        self, sym: str, ts: pd.Timestamp, mats: Dict[str, pd.DataFrame], amount: float
    ) -> Optional[float]:
        snap = self._snapshot(sym, ts, mats)
        if snap is None or snap.adv_amount <= 0:
            return None
        return round(float(amount / snap.adv_amount), 4)

    def _trade_cost(
        self,
        sym: str,
        ts: pd.Timestamp,
        mats: Dict[str, pd.DataFrame],
        gross: float,
        *,
        side: str,
    ) -> float:
        cfg = self.config
        commission = max(gross * cfg.commission_rate, cfg.min_commission)
        stamp = gross * cfg.stamp_tax_rate if side == "sell" else 0.0

        if self._liq is not None:
            snap = self._snapshot(sym, ts, mats)
            pr = snap.pr_of(gross) if snap is not None else 0.0
            sigma = snap.sigma_daily if snap is not None else 0.0
            # 冲击 + 价差（PR 模型自带价差，不再叠加固定 slippage）
            extra = gross * (self._liq.cost_bp(pr, sigma) / 1e4)
        else:
            extra = gross * cfg.slippage
        return commission + stamp + extra

    def _mark_to_market(
        self,
        ts: pd.Timestamp,
        close: pd.DataFrame,
        holdings: Dict[str, int],
        last_close: Dict[str, float],
    ) -> None:
        if ts not in close.index:
            return
        row = close.loc[ts]
        for sym in holdings:
            v = row.get(sym)
            if v is not None and np.isfinite(v) and v > 0:
                last_close[sym] = float(v)

    # ------------------------------------------------------------------
    def _metrics(
        self,
        equity: pd.Series,
        trades: List[Dict[str, Any]],
        n_symbols: int,
        holdings: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        cfg = self.config
        if len(equity) < 2:
            return {"error": "净值序列过短"}
        rets = equity.pct_change().dropna()
        total = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
        years = len(equity) / TRADING_DAYS
        annual = (1.0 + total) ** (1.0 / years) - 1.0 if years > 0 else 0.0
        vol = float(rets.std(ddof=1) * np.sqrt(TRADING_DAYS))
        rf_daily = cfg.risk_free_annual / TRADING_DAYS
        sharpe = (
            float((rets.mean() - rf_daily) / rets.std(ddof=1) * np.sqrt(TRADING_DAYS))
            if rets.std(ddof=1) > 0 else 0.0
        )
        cum = equity / equity.iloc[0]
        dd = float((cum / cum.cummax() - 1.0).min())

        buy_amt = sum(t["amount"] for t in trades if t["side"] == "buy")
        sell_amt = sum(t["amount"] for t in trades if t["side"] == "sell")
        cost_sum = sum(t["cost"] for t in trades)
        avg_equity = float(equity.mean())
        turnover = (
            (buy_amt + sell_amt) / 2.0 / avg_equity / years
            if years > 0 and avg_equity else 0.0
        )
        prs = [t["pr"] for t in trades if t.get("pr") is not None]
        return {
            "initial": round(float(equity.iloc[0]), 2),
            "final": round(float(equity.iloc[-1]), 2),
            "total_return": round(total, 4),
            "annual_return": round(annual, 4),
            "volatility": round(vol, 4),
            "sharpe": round(sharpe, 3),
            "max_drawdown": round(dd, 4),
            "trades": len(trades),
            "turnover_annual": round(turnover, 2),
            "total_cost": round(cost_sum, 2),
            "cost_ratio_of_initial": round(cost_sum / float(equity.iloc[0]), 4),
            "avg_trade_pr": round(float(np.mean(prs)), 4) if prs else None,
            "max_trade_pr": round(float(np.max(prs)), 4) if prs else None,
            "open_positions": len(holdings or {}),
            "universe_size": n_symbols,
            "days": len(equity),
        }


def add_benchmark_metrics(
    result: PortfolioResult, benchmark: pd.Series, risk_free_annual: float = 0.0
) -> None:
    """把基准对齐到策略净值区间，补超额收益与 α/β。"""
    if result.equity.empty or benchmark is None or len(benchmark) < 2:
        return
    bench = benchmark.copy()
    bench.index = pd.to_datetime(bench.index)
    bench = bench.reindex(result.equity.index).ffill().bfill()
    if bench.isna().all():
        return
    bench_norm = bench / bench.iloc[0] * result.equity.iloc[0]
    result.benchmark_equity = bench_norm

    s_ret = result.equity.pct_change().dropna()
    b_ret = bench_norm.pct_change().dropna()
    joined = pd.concat([s_ret, b_ret], axis=1, keys=["s", "b"]).dropna()
    if len(joined) < 20 or joined["b"].var() == 0:
        return
    rf_daily = risk_free_annual / TRADING_DAYS
    beta = float(joined["s"].cov(joined["b"]) / joined["b"].var())
    alpha_daily = float(
        (joined["s"].mean() - rf_daily) - beta * (joined["b"].mean() - rf_daily)
    )
    result.metrics.update(
        {
            "benchmark_return": round(
                float(bench_norm.iloc[-1] / bench_norm.iloc[0] - 1.0), 4
            ),
            "excess_return": round(
                float(result.equity.iloc[-1] / result.equity.iloc[0] - 1.0)
                - float(bench_norm.iloc[-1] / bench_norm.iloc[0] - 1.0),
                4,
            ),
            "alpha_annual": round(alpha_daily * TRADING_DAYS, 4),
            "beta": round(beta, 3),
        }
    )


__all__ = [
    "PortfolioBacktestConfig",
    "PortfolioResult",
    "CompositePortfolioBacktest",
    "add_benchmark_metrics",
]
