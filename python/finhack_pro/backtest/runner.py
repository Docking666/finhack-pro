"""
回测运行器

支持通过HTTP API调用Rust回测引擎，也支持纯Python回测(当Rust引擎不可用时)。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger
from rich.console import Console
from rich.table import Table

from finhack_pro.strategies.base import (
    BarData,
    BaseStrategy,
    Context,
    OrderData,
    Portfolio,
    Signal,
    SignalDirection,
    TradeData,
)
from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """回测结果

    Attributes:
        strategy_name: 策略名称
        symbol: 标的代码
        start_date: 开始日期
        end_date: 结束日期
        initial_capital: 初始资金
        final_capital: 最终资金
        total_return: 总收益率
        annual_return: 年化收益率
        max_drawdown: 最大回撤
        sharpe_ratio: 夏普比率
        win_rate: 胜率
        profit_loss_ratio: 盈亏比
        total_trades: 总交易次数
        winning_trades: 盈利交易次数
        losing_trades: 亏损交易次数
        trades: 交易记录列表
        daily_returns: 日收益率序列
        equity_curve: 权益曲线
    """
    strategy_name: str = ""
    symbol: str = ""
    start_date: str = ""
    end_date: str = ""
    initial_capital: float = 1_000_000.0
    final_capital: float = 1_000_000.0
    total_return: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    win_rate: float = 0.0
    profit_loss_ratio: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    trades: List[Dict[str, Any]] = field(default_factory=list)
    daily_returns: List[float] = field(default_factory=list)
    equity_curve: List[Dict[str, Any]] = field(default_factory=list)
    signal_log: List[Dict[str, Any]] = field(default_factory=list)
    #: 样本交易日数。年化/夏普都依赖它，短样本下年化会被极度放大。
    sample_days: int = 0
    #: True=年化收益可信（样本 >= 半年）；False=仅参考，报告须标注
    annual_return_reliable: bool = True
    #: 计算夏普时扣除的年化无风险利率
    risk_free_rate: float = 0.0
    #: 本次回测的实际运行参数（成本/撮合开关/滑点）。结果必须能说清"怎么跑出来的"。
    run_config: Dict[str, Any] = field(default_factory=dict)
    #: 数据指纹：行数 + 首末日期 + 收盘价校验和。用于判断两次回测是否同一份数据。
    data_fingerprint: str = ""
    #: 策略产生的信号总数（含未成交）。信号过少时回测不具统计意义，须在报告标注。
    signal_count: int = 0
    #: 盈亏比是否可信：无亏损样本时 avg_loss 不可得，盈亏比无意义 → False。
    profit_loss_reliable: bool = True


def _data_fingerprint(data: pd.DataFrame) -> str:
    """数据指纹：行数 + 首末日期 + 收盘价校验和。

    没有它就无法回答"这份报告是用哪版数据跑出来的" —— 数据重采、
    复权口径切换后，同一策略同一参数会得到不同结果，却无从判断差异来源。
    """
    import hashlib

    try:
        n = len(data)
        first = str(data["date"].iloc[0])[:10] if n else ""
        last = str(data["date"].iloc[-1])[:10] if n else ""
        checksum = float(pd.to_numeric(data["close"], errors="coerce").fillna(0).sum())
        raw = f"{n}|{first}|{last}|{checksum:.6f}"
    except Exception:
        return ""
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class BacktestRunner:
    """回测运行器

    支持两种回测模式:
    1. Rust引擎模式: 通过HTTP API调用Rust高性能回测引擎
    2. Python模式: 纯Python回测(当Rust引擎不可用时自动切换)

    Usage:
        runner = BacktestRunner()
        result = runner.run(
            strategy=DualThrustStrategy(),
            symbol="600519.SH",
            data=df,
            initial_capital=1_000_000,
        )
        runner.print_report(result)
    """

    def __init__(
        self,
        rust_api_url: str = "http://localhost:8080",
        rust_api_key: str = "",
        timeout: int = 300,
    ) -> None:
        """初始化回测运行器

        Args:
            rust_api_url: Rust引擎API地址
            rust_api_key: API密钥
            timeout: 请求超时(秒)
        """
        self.rust_api_url = rust_api_url
        self.rust_api_key = rust_api_key
        self.timeout = timeout
        self._console = Console()
        self._rust_available = False

    async def check_rust_engine(self) -> bool:
        """检查Rust引擎是否可用

        Returns:
            Rust引擎是否可用
        """
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self.rust_api_url}/health")
                self._rust_available = resp.status_code == 200
                logger.info(f"Rust引擎状态: {'可用' if self._rust_available else '不可用'}")
                return self._rust_available
        except Exception:
            self._rust_available = False
            logger.info("Rust引擎不可用，使用Python回测模式")
            return False

    # BarData.extra 可选列（差异化策略依赖；数据框含这些列时自动注入）
    # pre_close / is_st / limit_pct / trading_status 是撮合闸门的输入：
    # 缺 pre_close 时 ExecutionGate 无法算涨跌停价，会静默跳过涨跌停约束。
    _EXTRA_COLUMNS = (
        "volume_ratio", "ma20", "rsi", "macd_signal", "turnover", "market_cap", "net_inflow",
        "pre_close", "is_st", "limit_pct", "trading_status",
    )

    @classmethod
    def _extract_bar_extra(cls, row: pd.Series) -> Dict[str, Any]:
        """从数据行提取可选扩展字段注入 BarData.extra（NaN/缺失列安全跳过）"""
        extra: Dict[str, Any] = {}
        for col in cls._EXTRA_COLUMNS:
            if col in row.index:
                val = row[col]
                if val is not None and not (isinstance(val, float) and val != val):  # 非 NaN
                    extra[col] = float(val) if isinstance(val, (int, float)) else val
        return extra

    def run(
        self,
        strategy: BaseStrategy,
        symbol: str,
        data: pd.DataFrame,
        initial_capital: float = 1_000_000.0,
        commission_rate: float = 0.0003,
        stamp_tax_rate: Optional[float] = None,
        slippage: float = 0.001,
        risk_free_rate: float = 0.02,
        params: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[Callable[[int, str], None]] = None,
        enable_t1: bool = True,
        enable_limit_up_down: bool = True,
        enable_suspension: bool = True,
    ) -> BacktestResult:
        """运行回测

        Args:
            strategy: 策略实例
            symbol: 标的代码
            data: OHLCV DataFrame
            initial_capital: 初始资金
            commission_rate: 佣金费率
            stamp_tax_rate: 印花税率。None 表示按成交日查表（2023-08-28 起 0.05%）；
                显式传入则固定该值（复现历史报告时用）
            slippage: 滑点
            risk_free_rate: 年化无风险利率（夏普扣息用），默认 2%
            params: 策略参数
            progress_callback: 进度回调
            enable_t1: 强制 T+1（当日买入不可卖出），默认开启（A 股硬性制度）
            enable_limit_up_down: 涨停拒买 / 跌停拒卖，默认开启
            enable_suspension: 停牌 bar 拒绝成交，默认开启

        Returns:
            BacktestResult 回测结果
        """
        if data.empty:
            logger.error("回测数据为空")
            return BacktestResult()

        logger.info(
            f"开始回测: {strategy.strategy_name} @ {symbol}, "
            f"数据范围: {data['date'].iloc[0]} ~ {data['date'].iloc[-1]}, "
            f"初始资金: {initial_capital:,.0f}"
        )

        # 使用Python回测引擎
        return self._run_python_backtest(
            strategy=strategy,
            symbol=symbol,
            data=data,
            initial_capital=initial_capital,
            commission_rate=commission_rate,
            stamp_tax_rate=stamp_tax_rate,
            slippage=slippage,
            risk_free_rate=risk_free_rate,
            params=params,
            progress_callback=progress_callback,
            enable_t1=enable_t1,
            enable_limit_up_down=enable_limit_up_down,
            enable_suspension=enable_suspension,
        )

    def _run_python_backtest(
        self,
        strategy: BaseStrategy,
        symbol: str,
        data: pd.DataFrame,
        initial_capital: float,
        commission_rate: float,
        stamp_tax_rate: Optional[float],
        slippage: float,
        risk_free_rate: float,
        params: Optional[Dict[str, Any]],
        progress_callback: Optional[Callable[[int, str], None]] = None,
        enable_t1: bool = True,
        enable_limit_up_down: bool = True,
        enable_suspension: bool = True,
    ) -> BacktestResult:
        """纯Python回测引擎

        撮合时序（关键，决定回测是否可信）：
            第 T 根 bar 收盘后调用 strategy.on_bar 产生信号 → 只入队，不成交；
            第 T 根 bar 的 **下一根** 用该 bar 的 open 撮合（T+1 开盘成交）。
            这样同时消除了"用当日收盘价算信号、又用当日收盘价成交"的未来函数。
            成交前统一过 ExecutionGate：停牌 / 涨停拒买 / 跌停拒卖 / 整手 / 滑点。

        Args:
            strategy: 策略实例
            symbol: 标的代码
            data: OHLCV DataFrame
            initial_capital: 初始资金
            commission_rate: 佣金费率
            stamp_tax_rate: 印花税率。None 表示按成交日查表（2023-08-28 起 0.05%）；
                显式传入则固定该值（复现历史报告时用）
            slippage: 滑点
            risk_free_rate: 年化无风险利率（夏普扣息用），默认 2%
            params: 策略参数
            enable_t1: 强制 T+1
            enable_limit_up_down: 涨跌停约束
            enable_suspension: 停牌约束

        Returns:
            BacktestResult
        """
        from finhack_pro.backtest.costs import CostModel
        from finhack_pro.backtest.execution import ExecutionConfig, ExecutionGate

        cost_model = CostModel.from_rates(
            commission_rate=commission_rate,
            stamp_tax_rate=stamp_tax_rate,
            slippage=slippage,
        )

        gate = ExecutionGate(
            ExecutionConfig(
                enable_limit_up_down=enable_limit_up_down,
                enable_t1=enable_t1,
                enable_suspension=enable_suspension,
                enable_price_tick=True,
                slippage_model="fixed",
                slippage=slippage,
                max_position_pct=0.9,
            )
        )

        # 初始化组合
        portfolio = Portfolio(cash=initial_capital, total_value=initial_capital)
        position_volume = 0  # 持仓数量
        position_cost = 0.0  # 持仓成本（含买入费用，用于正确计算单笔盈亏）
        position_open_date = None  # 建仓日（T+1 用：当日买入当日不可卖）
        position_stop_loss = 0.0
        position_take_profit = 0.0
        # 建仓策略名：止损/止盈平仓属于"开仓策略"的绩效，归因必须落回它，
        # 而不是记成一个叫"止损"的虚构策略。
        position_strategy_name = ""
        pending: Optional[Dict[str, Any]] = None  # 待成交订单（下一根 bar 撮合）
        peak_value = initial_capital
        max_drawdown = 0.0

        # 初始化策略
        context = Context(
            portfolio=portfolio,
            params=params or {},
            config={"symbol": symbol},
        )
        strategy.on_init(context)

        # 交易记录
        trades: List[Dict[str, Any]] = []
        equity_curve: List[Dict[str, Any]] = []
        daily_returns: List[float] = []
        # 信号调试日志（阶段1）：逐 bar 记录指标值/信号/持仓，供"信号调试器"排查
        # 条件为何触发/未触发。B1 修复后 bar.extra 对普通策略也有值。
        signal_log: List[Dict[str, Any]] = []
        signal_count = 0  # 策略产生的信号总数（含未成交），用于标注"信号过少"

        prev_value = initial_capital

        # 逐K线回测
        total_bars = len(data)
        progress_step = max(total_bars // 100, 1)  # 每 1% 回调一次进度
        for bar_no, (idx, row) in enumerate(data.iterrows()):
            bar_date = row["date"]
            if isinstance(bar_date, str):
                bar_date = pd.to_datetime(bar_date)

            if progress_callback and bar_no % progress_step == 0:
                progress_callback(int(bar_no / total_bars * 100), str(bar_date))

            bar = BarData(
                symbol=symbol,
                datetime=bar_date,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                extra=self._extract_bar_extra(row),
            )

            context.current_time = bar_date

            # 成交上下文快照（阶段2 交易溯源）：撮合成交时写入 trade['context']
            # {bar_extra: 当日指标值, position_volume: 当时持仓, signal: 信号摘要}
            # 组合策略下 signal.extra 含 aggregated_confidence/reasoning（聚合器信息）
            def _trade_context(sig: Any) -> Dict[str, Any]:
                return {
                    "bar_extra": dict(bar.extra),
                    "position_volume": position_volume,
                    "signal": {
                        "direction": sig.direction.value,
                        "strategy_name": sig.strategy_name or "",
                        "price": round(sig.price, 2),
                        "extra": dict(sig.extra or {}),
                    },
                }

            def _position_state() -> Dict[str, Any]:
                """喂给 ExecutionGate 的持仓快照（available_date 用于 T+1 判定）。"""
                return {
                    "volume": position_volume,
                    "cost": position_cost,
                    "available_date": (
                        position_open_date.date()
                        if hasattr(position_open_date, "date")
                        else position_open_date
                    ),
                }

            def _do_buy(sig: Any, base_price: float, reason: str) -> bool:
                """按 base_price 撮合买入（已过闸门：停牌/涨停/整手/滑点）。"""
                nonlocal position_volume, position_cost, position_open_date
                nonlocal position_stop_loss, position_take_profit, position_strategy_name

                fill = gate.check_and_fill(
                    bar, sig, _position_state(), portfolio.cash,
                    SignalDirection.BUY, fill_price=base_price,
                )
                if not fill.executed:
                    logger.debug(f"[{symbol} {bar_date}] 买入被拒: {fill.reject_reason}")
                    return False

                price = fill.fill_price
                volume = fill.fill_volume
                cost = volume * price
                fees = cost_model.buy(cost)
                total_cost = cost + fees.total
                if total_cost > portfolio.cash:
                    # 费用挤占：退一手再试，仍不够则放弃（不制造负现金）
                    volume -= 100
                    if volume < 100:
                        return False
                    cost = volume * price
                    fees = cost_model.buy(cost)
                    total_cost = cost + fees.total
                    if total_cost > portfolio.cash:
                        return False

                _ctx = _trade_context(sig)
                portfolio.cash -= total_cost
                position_volume = volume
                # 每股成本含买入佣金：否则平仓 pnl 少扣买入费用，胜率被系统性抬高
                position_cost = total_cost / volume
                position_open_date = bar_date
                position_strategy_name = sig.strategy_name or ""
                position_stop_loss = float(getattr(sig, "stop_loss", 0) or 0)
                position_take_profit = float(getattr(sig, "take_profit", 0) or 0)
                trades.append({
                    "date": str(bar_date),
                    "action": "buy",
                    "price": round(price, 2),
                    "volume": volume,
                    "commission": round(fees.total, 2),
                    "strategy_name": sig.strategy_name or "策略信号",
                    "reason": reason,
                    "context": _ctx,
                })
                return True

            def _do_sell(sig: Any, base_price: float, reason: str) -> bool:
                """按 base_price 撮合卖出（已过闸门：停牌/跌停/T+1/滑点）。"""
                nonlocal position_volume, position_cost, position_open_date
                nonlocal position_stop_loss, position_take_profit, position_strategy_name

                # T+1：当日买入当日不可卖（闸门另有 available_date 校验，双保险）
                if position_open_date is not None and bar_date <= position_open_date:
                    return False

                fill = gate.check_and_fill(
                    bar, sig, _position_state(), portfolio.cash,
                    SignalDirection.SELL, fill_price=base_price,
                )
                if not fill.executed:
                    logger.debug(f"[{symbol} {bar_date}] 卖出被拒: {fill.reject_reason}")
                    return False

                price = fill.fill_price
                volume = min(fill.fill_volume, position_volume)
                if volume <= 0:
                    return False

                revenue = volume * price
                # 印花税按成交日查表（2023-08-28 起 0.05%），佣金含 5 元下限，
                # 过户费双向 —— 口径统一在 CostModel，不在此处内联。
                fees = cost_model.sell(revenue, bar_date)
                net_revenue = revenue - fees.total
                pnl = net_revenue - volume * position_cost

                _ctx = _trade_context(sig)
                portfolio.cash += net_revenue
                trades.append({
                    "date": str(bar_date),
                    "action": "sell",
                    "price": round(price, 2),
                    "volume": volume,
                    "commission": round(fees.total, 2),
                    "stamp_tax": round(fees.stamp_tax, 2),
                    "pnl": round(pnl, 2),
                    "strategy_name": sig.strategy_name or "策略信号",
                    "reason": reason,
                    "context": _ctx,
                })

                position_volume -= volume
                if position_volume <= 0:
                    position_volume = 0
                    position_cost = 0.0
                    position_open_date = None
                    position_stop_loss = 0.0
                    position_take_profit = 0.0
                    position_strategy_name = ""
                return True

            def _stop_signal(price: float, name: str) -> Signal:
                return Signal(
                    symbol=symbol,
                    direction=SignalDirection.SELL,
                    price=price,
                    strategy_name=name,
                )

            # ---------- 1) 先撮合上一根 bar 收盘生成的订单 ----------
            # 信号在 T 日收盘产生、T+1 开盘成交。这是消除"当日收盘价算信号 +
            # 当日收盘价成交"这一未来函数的唯一正确做法。
            if pending is not None:
                _order, pending = pending, None
                _base = float(row["open"]) if float(row["open"]) > 0 else float(row["close"])
                if _order["side"] == "buy":
                    _do_buy(_order["signal"], _base, "signal")
                else:
                    _do_sell(_order["signal"], _base, "signal")

            # ---------- 2) 盘中止损止盈 ----------
            # 旧实现里这段是空的（只有一句注释"由策略自身管理"），导致回测永不
            # 触发止损，单笔最大亏损被放大到信号反转时的真实跌幅，回撤被系统性低估。
            if position_volume > 0 and position_open_date is not None and bar_date > position_open_date:
                if position_stop_loss > 0 and bar.low <= position_stop_loss:
                    # 跳空低开时按开盘价成交（比止损价更差），否则按止损价
                    _do_sell(
                        _stop_signal(position_stop_loss, position_strategy_name or "止损"),
                        min(float(row["open"]), position_stop_loss),
                        "stop_loss",
                    )
                elif position_take_profit > 0 and bar.high >= position_take_profit:
                    _do_sell(
                        _stop_signal(position_take_profit, position_strategy_name or "止盈"),
                        max(float(row["open"]), position_take_profit),
                        "take_profit",
                    )

            # ---------- 3) 收盘后策略出信号 → 只入队 ----------
            signals = strategy.on_bar(context, bar)
            signal_count += len(signals)

            # 信号调试日志（阶段1）：快照指标值 + 信号摘要 + 持仓状态
            signal_log.append({
                "date": str(bar_date),
                "extra": dict(bar.extra),
                "signals": [
                    {
                        "direction": s.direction.value,
                        "strategy_name": s.strategy_name or "",
                        "price": round(s.price, 2),
                    }
                    for s in signals
                ],
                "position_volume": position_volume,
                "total_value": round(portfolio.total_value, 2),
            })

            for signal in signals:
                if pending is not None:
                    break
                if signal.direction == SignalDirection.BUY and position_volume == 0:
                    pending = {"side": "buy", "signal": signal}
                elif signal.direction == SignalDirection.SELL and position_volume > 0:
                    pending = {"side": "sell", "signal": signal}

            # 更新组合价值
            current_value = portfolio.cash + position_volume * bar.close
            portfolio.total_value = current_value

            # 计算回撤
            if current_value > peak_value:
                peak_value = current_value
            drawdown = (peak_value - current_value) / peak_value
            if drawdown > max_drawdown:
                max_drawdown = drawdown

            # 记录权益曲线
            equity_curve.append({
                "date": str(bar_date),
                "equity": round(current_value, 2),
                "cash": round(portfolio.cash, 2),
                "position_value": round(position_volume * bar.close, 2),
            })

            # 计算日收益率
            daily_return = (current_value - prev_value) / prev_value if prev_value > 0 else 0
            daily_returns.append(daily_return)
            prev_value = current_value

        # 策略结束回调
        strategy.on_finish(context)

        # 计算回测统计
        final_value = portfolio.cash + position_volume * data.iloc[-1]["close"]
        total_return = (final_value - initial_capital) / initial_capital

        # 年化收益率
        # 用交易日数而非自然日：日线回测里 1 年 = 252 个 bar，用 365.25 会让
        # 含长假/停牌的区间被系统性稀释。旧实现还有 max(years, 0.01) —— 3 天
        # 回测赚 1% 会算出年化 237%，且无任何提示。短样本现在会打标记。
        sample_days = len(daily_returns)
        if sample_days > 1:
            years = sample_days / 252.0
            annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else total_return
            annual_return_reliable = years >= 0.5
        else:
            annual_return = total_return
            annual_return_reliable = False

        if not annual_return_reliable:
            logger.warning(
                f"样本过短（{sample_days} 个交易日，约 {sample_days / 252:.2f} 年）："
                f"年化收益 {annual_return:.2%} 不可用于决策，请看总收益 {total_return:.2%}"
            )

        # 夏普比率：必须扣无风险利率，否则低波动策略的夏普会被系统性高估
        # （σ=20% 时，rf=2% 相当于虚高约 1.6）。std 用 ddof=1 与组合引擎对齐。
        if len(daily_returns) > 1:
            avg_return = float(np.mean(daily_returns))
            std_return = float(np.std(daily_returns, ddof=1))
            rf_daily = risk_free_rate / 252.0
            sharpe_ratio = (
                (avg_return - rf_daily) / std_return * np.sqrt(252) if std_return > 0 else 0.0
            )
        else:
            sharpe_ratio = 0.0

        # 胜率和盈亏比
        sell_trades = [t for t in trades if t["action"] == "sell" and "pnl" in t]
        winning = [t for t in sell_trades if t["pnl"] > 0]
        losing = [t for t in sell_trades if t["pnl"] <= 0]
        win_rate = len(winning) / len(sell_trades) if sell_trades else 0

        # 盈亏比需要"平均盈利/平均亏损"。无亏损样本时 avg_loss 不可得——
        # 旧实现用 avg_loss=1 占位，导致盈利 48335 元被算成盈亏比 48335.7 的假数字。
        # 正确做法：标记不可信并把盈亏比置 0，由报告/前端显示"—"而非荒谬值。
        profit_loss_reliable = bool(losing)
        if profit_loss_reliable:
            avg_win = float(np.mean([t["pnl"] for t in winning])) if winning else 0.0
            avg_loss = abs(float(np.mean([t["pnl"] for t in losing])))
            profit_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0.0
        else:
            profit_loss_ratio = 0.0

        result = BacktestResult(
            strategy_name=strategy.strategy_name,
            symbol=symbol,
            start_date=str(data["date"].iloc[0]),
            end_date=str(data["date"].iloc[-1]),
            initial_capital=initial_capital,
            final_capital=round(final_value, 2),
            total_return=round(total_return, 4),
            annual_return=round(annual_return, 4),
            max_drawdown=round(max_drawdown, 4),
            sharpe_ratio=round(sharpe_ratio, 4),
            win_rate=round(win_rate, 4),
            profit_loss_ratio=round(profit_loss_ratio, 4),
            total_trades=len(trades),
            winning_trades=len(winning),
            losing_trades=len(losing),
            trades=trades,
            daily_returns=[round(r, 6) for r in daily_returns],
            equity_curve=equity_curve,
            signal_log=signal_log,
            sample_days=sample_days,
            annual_return_reliable=annual_return_reliable,
            risk_free_rate=risk_free_rate,
            run_config={
                "commission_rate": commission_rate,
                "stamp_tax_rate": (
                    "schedule" if stamp_tax_rate is None else stamp_tax_rate
                ),
                "slippage": slippage,
                "risk_free_rate": risk_free_rate,
                "enable_t1": enable_t1,
                "enable_limit_up_down": enable_limit_up_down,
                "enable_suspension": enable_suspension,
                "max_participation": 0.10,
                "strategy_params": dict(params or {}),
            },
            data_fingerprint=_data_fingerprint(data),
            signal_count=signal_count,
            profit_loss_reliable=profit_loss_reliable,
        )

        logger.info(
            f"回测完成: 总收益率={total_return:.2%}, "
            f"最大回撤={max_drawdown:.2%}, 夏普比率={sharpe_ratio:.2f}, "
            f"胜率={win_rate:.2%}, 交易次数={len(trades)}"
        )

        return result

    def print_report(self, result: BacktestResult) -> None:
        """打印回测报告

        Args:
            result: 回测结果
        """
        console = self._console

        # 基本信息表格
        table = Table(title="回测报告", show_lines=True)
        table.add_column("指标", style="cyan", width=20)
        table.add_column("值", style="green", width=20)

        table.add_row("策略名称", result.strategy_name)
        table.add_row("标的", result.symbol)
        table.add_row("回测区间", f"{result.start_date} ~ {result.end_date}")
        table.add_row("初始资金", f"{result.initial_capital:,.2f}")
        table.add_row("最终资金", f"{result.final_capital:,.2f}")
        table.add_row("总收益率", f"{result.total_return:.2%}")
        table.add_row("年化收益率", f"{result.annual_return:.2%}")
        table.add_row("最大回撤", f"{result.max_drawdown:.2%}")
        table.add_row("夏普比率", f"{result.sharpe_ratio:.2f}")
        table.add_row("胜率", f"{result.win_rate:.2%}")
        table.add_row("盈亏比", f"{result.profit_loss_ratio:.2f}")
        table.add_row("总交易次数", str(result.total_trades))
        table.add_row("盈利次数", str(result.winning_trades))
        table.add_row("亏损次数", str(result.losing_trades))

        console.print(table)

        # 交易记录(最近10笔)
        if result.trades:
            trade_table = Table(title="最近交易记录", show_lines=True)
            trade_table.add_column("日期", width=12)
            trade_table.add_column("方向", width=6)
            trade_table.add_column("价格", width=10)
            trade_table.add_column("数量", width=8)
            trade_table.add_column("盈亏", width=10)

            for trade in result.trades[-10:]:
                pnl_str = f"{trade.get('pnl', 0):,.2f}" if "pnl" in trade else "-"
                trade_table.add_row(
                    trade["date"],
                    trade["action"],
                    f"{trade['price']:.2f}",
                    str(trade["volume"]),
                    pnl_str,
                )

            console.print(trade_table)

    def save_report(
        self,
        result: BacktestResult,
        output_path: str = "backtest_report.json",
    ) -> None:
        """保存回测报告到JSON文件

        Args:
            result: 回测结果
            output_path: 输出文件路径
        """
        report = {
            "strategy_name": result.strategy_name,
            "symbol": result.symbol,
            "start_date": result.start_date,
            "end_date": result.end_date,
            "initial_capital": result.initial_capital,
            "final_capital": result.final_capital,
            "total_return": result.total_return,
            "annual_return": result.annual_return,
            "max_drawdown": result.max_drawdown,
            "sharpe_ratio": result.sharpe_ratio,
            "win_rate": result.win_rate,
            "profit_loss_ratio": result.profit_loss_ratio,
            "total_trades": result.total_trades,
            "winning_trades": result.winning_trades,
            "losing_trades": result.losing_trades,
            "signal_count": getattr(result, "signal_count", 0),
            "profit_loss_reliable": getattr(result, "profit_loss_reliable", True),
            "sample_days": getattr(result, "sample_days", 0),
            "annual_return_reliable": getattr(result, "annual_return_reliable", True),
            "run_config": getattr(result, "run_config", {}),
            "data_fingerprint": getattr(result, "data_fingerprint", ""),
            "trades": result.trades,
            "equity_curve": result.equity_curve,
        }

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        logger.info(f"回测报告已保存: {output_path}")

    @staticmethod
    def load_strategy(name: str) -> BaseStrategy:
        """加载策略实例（内置或工坊保存的自有策略）

        Args:
            name: 策略名称。内置（dual_thrust/momentum/mean_reversion/ml_strategy）
                  或 data/generated_strategies/{name}/ 下工坊保存的策略（strategy.py）

        Returns:
            策略实例

        Raises:
            ValueError: 未知策略或自定义策略加载失败
        """
        strategies: Dict[str, type] = {
            "dual_thrust": __import__(
                "finhack_pro.strategies.dual_thrust", fromlist=["DualThrustStrategy"]
            ).DualThrustStrategy,
            "momentum": __import__(
                "finhack_pro.strategies.momentum", fromlist=["MomentumStrategy"]
            ).MomentumStrategy,
            "mean_reversion": __import__(
                "finhack_pro.strategies.mean_reversion", fromlist=["MeanReversionStrategy"]
            ).MeanReversionStrategy,
            "ml_strategy": __import__(
                "finhack_pro.strategies.ml_strategy", fromlist=["MLStrategy"]
            ).MLStrategy,
        }

        strategy_cls = strategies.get(name.lower())
        if strategy_cls:
            return strategy_cls()

        # 差异化策略（README Niche Strategy Framework："机构做广度，个人做深度"）
        niche_types = {
            "micro_cap", "event_driven", "sentiment_reversal",
            "dragon_tiger_follow", "alternative_cross",
        }
        if name.lower() in niche_types:
            from finhack_pro.strategies.niche_strategy import create_niche_strategy
            strategy = create_niche_strategy(name.lower())
            logger.info(f"加载差异化策略: {name} -> {strategy.config.niche_type.value}")
            return strategy

        # 自定义策略：工坊保存到 data/generated_strategies/{name}/strategy.py
        # 统一收敛到 WorkshopStrategyAdapter（AST 安全扫描 + 旧/新 API 桥接），
        # 不再裸 exec（此前空命名空间导致 BaseStrategy NameError / API 不兼容）
        gen_dir = Path("data/generated_strategies") / name
        strategy_file = gen_dir / "strategy.py"
        if strategy_file.exists():
            from finhack_pro.workshop.strategy_adapter import WorkshopStrategyAdapter
            code = strategy_file.read_text(encoding="utf-8")
            logger.info(f"加载自定义策略: {name} -> WorkshopStrategyAdapter")
            return WorkshopStrategyAdapter(code)

        raise ValueError(
            f"未知策略: {name}, 可用策略: {list(strategies.keys())}, "
            f"或 data/generated_strategies/ 下已保存的自有策略"
        )
