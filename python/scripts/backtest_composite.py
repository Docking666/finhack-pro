"""合成因子组合回测（读本地 parquet 面板，不联网）。

用法::

    # 全量面板（先跑 scripts/download_all.py）
    python scripts/backtest_composite.py --out docs/backtest-composite.json

    # 只看某段时间
    python scripts/backtest_composite.py --start 2021-01-01 --end 2024-12-31 --top 50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finhack_pro.config import get_config  # noqa: E402
from finhack_pro.screening import (  # noqa: E402
    CompositeSpec,
    FactorEvalConfig,
    FactorEvaluator,
    build_default_factor_registry,
)
from finhack_pro.screening.composite import evaluate_composite  # noqa: E402
from finhack_pro.screening.portfolio_backtest import (  # noqa: E402
    CompositePortfolioBacktest,
    PortfolioBacktestConfig,
    add_benchmark_metrics,
)

#: 与 mine_ashare.py 的 CANDIDATES 保持一致的三因子合成配方
DEFAULT_SPEC = [("amount", -1), ("max_ret_20", -1), ("rev_20", 1)]


def _panel_dir() -> Path:
    root = (get_config().data.data_root or "").strip()
    base = Path(root) if root else Path("data")
    return base / "cache" / "panels"


def load_panel(start: str, end: str, limit: int = 0) -> Dict[str, pd.DataFrame]:
    """优先读合并文件（4422 次 read_parquet ≈ 11.4s → 合并后 2.1s）。"""
    from finhack_pro.data import panel_store

    cdir = _panel_dir()
    try:
        panel_store.consolidate(cdir, start, end)
        return panel_store.load_panel(cdir, start, end, min_rows=250, limit=limit)
    except FileNotFoundError:
        pass

    panel: Dict[str, pd.DataFrame] = {}
    files = sorted(cdir.glob(f"*_{start}_{end}.parquet"))
    if limit:
        files = files[:limit]
    for f in files:
        try:
            df = pd.read_parquet(f)
        except Exception:
            continue
        if len(df) >= 250:
            panel[f.name.split("_")[0]] = df
    return panel


def build_registry():
    """注册三因子合成所需的成分因子（研究口径的因子实现）。"""
    from mine_ashare import CANDIDATES

    from finhack_pro.screening.factors import FactorRegistry

    reg = FactorRegistry()
    base = build_default_factor_registry()
    for name in base.names():
        spec = base.spec(name)
        if spec is not None:
            reg.register(
                name, spec.description, spec.compute,
                unit=spec.unit, min_bars=spec.min_bars,
            )
    for name, desc, fn, unit, hint, min_bars in CANDIDATES:
        reg.register(name, desc, fn, unit=unit, higher_means=hint,
                     min_bars=min_bars, origin="research")
    return reg


def _load_benchmark(path: str) -> Optional[pd.Series]:
    if not path or not Path(path).exists():
        return None
    from finhack_pro.utils.dates import coerce_datetime

    df = pd.read_csv(path)
    if "date" not in df.columns or "close" not in df.columns:
        return None
    dates = coerce_datetime(df["date"])
    return pd.Series(
        pd.to_numeric(df["close"], errors="coerce").to_numpy(), index=dates.to_numpy()
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="合成因子组合回测")
    ap.add_argument("--start", default="20200101")
    ap.add_argument("--end", default="20241231")
    ap.add_argument("--bt-start", default="")
    ap.add_argument("--bt-end", default="")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 只（0=全部缓存）")
    ap.add_argument("--top", type=int, default=50, help="持有只数")
    ap.add_argument("--capital", type=float, default=1e6,
                    help="初始资金；PR 约束只在资金相对 ADV 足够大时才绑定")
    ap.add_argument("--rebalance", type=int, default=20, help="调仓间隔（交易日）")
    ap.add_argument(
        "--max-symbols", type=int, default=6000,
        help="面板标的数上限。FactorEvalConfig 默认 800 会**静默截断**成全深市 000 开头，必须显式放开",
    )
    ap.add_argument("--slippage", type=float, default=0.001, help="单边滑点（0.001=10bp）")
    ap.add_argument("--commission", type=float, default=0.00025, help="佣金率")
    ap.add_argument("--min-amount", type=float, default=0.0,
                    help="日成交额下限（元），低于此不买；用于模拟容量约束")
    ap.add_argument("--benchmark", default="D:/finhack/finhack-data/cache/hs300.csv")
    ap.add_argument("--hold-buffer", type=float, default=1.0,
                    help="持仓缓冲倍数：1.0=无缓冲，1.3=跌出 top1.3N 才卖")
    ap.add_argument("--exclude-st", action="store_true", help="剔除 ST 代理股")
    ap.add_argument("--no-limit-filter", action="store_true", help="关闭涨跌停过滤")
    ap.add_argument("--fast", action="store_true",
                    help="矩阵化快路径：因子一次性算成面板 + Rust 内核算 IC")
    ap.add_argument("--liq", action="store_true", help="启用 PR 流动性模型")
    ap.add_argument("--max-pr", type=float, default=0.10, help="单票单日参与率上限")
    ap.add_argument("--hard-pr", type=float, default=0.25, help="单票单日熔断线")
    ap.add_argument("--portfolio-max-pr", type=float, default=0.15, help="组合单日参与率上限")
    ap.add_argument("--impact-coef", type=float, default=0.6, help="平方根冲击系数 η")
    ap.add_argument("--spread-bp", type=float, default=5.0, help="买卖价差 bp（单边）")
    ap.add_argument("--schedule-days", type=int, default=3, help="拆单最大天数")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    panel = load_panel(args.start, args.end, args.limit)
    print(f"面板: {len(panel)} 只", file=sys.stderr)
    if len(panel) < 50:
        print("错误：缓存不足 50 只，先跑 scripts/download_all.py", file=sys.stderr)
        return 2

    reg = build_registry()
    ev = FactorEvaluator(
        reg,
        FactorEvalConfig(
            horizon=20, step=20, min_symbols=30, min_periods=20,
            # 默认 800 会按 dict 顺序截断，等于只留前 800 个代码（全深市），
            # 严重扭曲横截面。全量回测必须放开这个上限。
            max_symbols=args.max_symbols,
        ),
    )
    spec = CompositeSpec(DEFAULT_SPEC, name="defensive_combo")

    # 1) 先确认 IC/IR 仍然过关（不通过就不该跑回测浪费算力）
    panels = None
    shared = None
    if args.fast:
        from mine_ashare import SERIES_FNS

        from finhack_pro.screening.composite import build_panels, evaluate_panels

        t_fast = time.time()
        shared = ev._prepare(panel)
        panels = build_panels(ev, panel, spec, SERIES_FNS, frames=shared)
        ic = evaluate_panels(panels, spec, horizon=20, step=20, min_count=30)
        print(
            f"[fast] 面板 {len(panels.dates)}×{len(panels.symbols)} "
            f"| engine={panels.engine} | 耗时 {time.time() - t_fast:.1f}s",
            file=sys.stderr,
        )
    else:
        ic = evaluate_composite(ev, panel, spec, horizon=20, step=20, min_symbols=30)
    print(
        f"合成因子 IC={ic.ic_mean:+.4f} ICIR={ic.icir:+.3f} t={ic.t_stat:+.2f} "
        f"期数={ic.periods} passed={ic.passed}",
        file=sys.stderr,
    )

    # 2) 组合回测
    liq_cfg = None
    if args.liq:
        from finhack_pro.backtest.liquidity import LiquidityConfig

        liq_cfg = LiquidityConfig(
            max_pr=args.max_pr,
            hard_pr=args.hard_pr,
            portfolio_max_pr=args.portfolio_max_pr,
            impact_coef=args.impact_coef,
            spread_bp=args.spread_bp,
            schedule_days=args.schedule_days,
        )
    cfg = PortfolioBacktestConfig(
        top_n=args.top,
        rebalance_days=args.rebalance,
        initial_capital=args.capital,
        slippage=args.slippage,
        commission_rate=args.commission,
        hold_buffer=args.hold_buffer,
        exclude_st=args.exclude_st,
        enable_limit_filter=not args.no_limit_filter,
        liquidity=liq_cfg,
    )
    bt = CompositePortfolioBacktest(cfg)
    result = bt.run(
        ev, panel, spec,
        start=args.bt_start or f"{args.start[:4]}-{args.start[4:6]}-{args.start[6:]}",
        end=args.bt_end or f"{args.end[:4]}-{args.end[4:6]}-{args.end[6:]}",
        panels=panels,
        frames=shared if args.fast else None,
    )
    bench = _load_benchmark(args.benchmark)
    if bench is not None:
        add_benchmark_metrics(result, bench, risk_free_annual=0.0)

    payload = {
        "spec": {"components": [f"{n}{'+' if s > 0 else '-'}" for n, s in DEFAULT_SPEC]},
        "panel_symbols": len(panel),
        "top_n": args.top,
        "initial_capital": args.capital,
        "slippage": args.slippage,
        "hold_buffer": args.hold_buffer,
        "exclude_st": args.exclude_st,
        "liquidity": args.liq,
        "fast_path": args.fast,
        "rebalance_days": args.rebalance,
        "ic": ic.to_dict(),
        "backtest": result.metrics,
        "backtest_detail": result.to_dict(),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"报告已写入 {args.out}", file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
