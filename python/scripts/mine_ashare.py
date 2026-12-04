"""A 股因子挖掘（akshare 源，月频横截面，带本地面板缓存）。

为什么要另起一个脚本
--------------------
``research_factors.py`` 走 stockdb 在线 MCP，额度约 28-48 只就 403，做不了
"足够宽的横截面 + 足够长的历史"。而因子有效性的第一杀手就是样本太窄：
48 只蓝筹的 IC 置信区间宽得没有意义。

本脚本：
1. **股票池**：从 akshare 全 A 快照里**按成交额分层等距抽样**，不是取前 N 名
   —— 取前 N 名会得到一池蓝筹，重复之前"大盘股没有短期 alpha"的偏差。
2. **面板缓存**：按 ``symbol_start_end`` 存 parquet，重跑不再联网。
   缓存目录与 warehouse 同盘（D），避免撑爆系统盘。
3. **月频检验**：默认 ``horizon=20, step=20``。A 股因子在月度截面上的有效性
   远好于 5 日，5 日窗口大部分是噪声 + 微观结构。
4. **四关判定**：复用 ``screening.gates``，不在这里另写一套门槛。

用法::

    python scripts/mine_ashare.py --limit 120 --start 20200101 --end 20241231 \
        --horizon 20 --step 20 --benchmark <hs300.csv> --out report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finhack_pro.config import get_config  # noqa: E402
from finhack_pro.screening import (  # noqa: E402
    AttributionConfig,
    FactorEvalConfig,
    FactorEvaluator,
    FactorRegistry,
    GateConfig,
    build_default_factor_registry,
    factor_correlation,
    run_gates_batch,
)
from finhack_pro.utils.dates import coerce_datetime  # noqa: E402

CACHE_ROOT = Path("cache") / "panels"


# ----------------------------------------------------------------------
# 数据层
# ----------------------------------------------------------------------
def _cache_dir() -> Path:
    root = (get_config().data.data_root or "").strip()
    base = Path(root) if root else Path("data")
    out = base / CACHE_ROOT
    out.mkdir(parents=True, exist_ok=True)
    return out


def _read_cache(path: Path) -> Optional[pd.DataFrame]:
    try:
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_pickle(path)
    except Exception:
        return None


def _write_cache(df: pd.DataFrame, path: Path) -> None:
    try:
        df.to_parquet(path, index=False)
    except Exception:
        df.to_pickle(path.with_suffix(".pkl"))


def pick_universe(limit: int, seed: int = 42) -> List[str]:
    """取股票池：优先用**本地 symbol_meta**，取不到再退回在线快照。

    为什么优先本地：东财快照接口（``push2.eastmoney.com``）常被网络策略拦截，
    而仓库的 ``_symbol_meta.json`` 已经有全 A 清单（含退市股标记），零网络、零额度。

    抽样方式：按代码排序后**等距抽样**。不用随机数是为了可复现——同一个 limit
    永远得到同一份名单，报告才可对比。剔除 688（科创板）/ 8xx·4xx（北交所），
    这两类的涨跌幅与流动性规则不同，混进横截面会污染 IC。
    """
    codes: List[str] = []
    try:
        from finhack_pro.config import get_config
        from finhack_pro.data.warehouse import MarketWarehouse

        wh = MarketWarehouse(get_config().data.warehouse_dir)
        codes = list(wh.symbol_meta().universe("2024-12-31"))
    except Exception as e:  # 本地清单缺失时才联网
        print(f"本地 universe 不可用（{type(e).__name__}），尝试在线快照", file=sys.stderr)

    if not codes:
        import akshare as ak

        spot = ak.stock_zh_a_spot_em()
        col = "代码" if "代码" in spot.columns else spot.columns[1]
        codes = spot[col].astype(str).str.zfill(6).tolist()

    codes = sorted({c.zfill(6) for c in codes if str(c).zfill(6)[:2] in ("60", "00", "30")})
    if len(codes) <= limit:
        return codes

    idx = np.unique(np.linspace(0, len(codes) - 1, limit).astype(int))
    return [codes[i] for i in idx]


def fetch_panel(symbols: List[str], start: str, end: str) -> Dict[str, pd.DataFrame]:
    from finhack_pro.data.fetcher import DataFetcher

    cache = _cache_dir()
    fetcher = DataFetcher()
    panel: Dict[str, pd.DataFrame] = {}
    t0 = time.time()
    failed: List[str] = []

    for i, sym in enumerate(symbols, 1):
        path = cache / f"{sym}_{start}_{end}.parquet"
        df = _read_cache(path)
        if df is None:
            try:
                df = fetcher.get_daily(
                    sym,
                    f"{start[:4]}-{start[4:6]}-{start[6:]}",
                    f"{end[:4]}-{end[4:6]}-{end[6:]}",
                )
            except Exception as e:
                failed.append(f"{sym}:{type(e).__name__}")
                continue
            if df is None or df.empty:
                continue
            df = df.copy()
            df["date"] = coerce_datetime(df["date"])
            for col in ("open", "high", "low", "close", "volume", "amount"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = (
                df.dropna(subset=["date", "close"])
                .sort_values("date")
                .reset_index(drop=True)
            )
            _write_cache(df, path)

        if df is not None and len(df) >= 300:
            panel[sym] = df
        if i % 20 == 0:
            print(
                f"  [{i}/{len(symbols)}] 已取 {len(panel)} 只，"
                f"用时 {time.time() - t0:.0f}s",
                file=sys.stderr,
            )

    if failed:
        print(f"  取数失败 {len(failed)} 只: {failed[:5]}", file=sys.stderr)
    return panel


# ----------------------------------------------------------------------
# 因子层（全部只用 OHLCV，保证任何行情源都能算）
# ----------------------------------------------------------------------
def _c(df: pd.DataFrame) -> np.ndarray:
    return df["close"].to_numpy(dtype=float)


def _ret(c: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(c), np.nan)
    if len(c) > n:
        out[n:] = c[n:] / c[:-n] - 1.0
    return out


def _last(x: np.ndarray) -> float:
    return float(x[-1]) if len(x) and np.isfinite(x[-1]) else float("nan")


def f_rev_20(df: pd.DataFrame) -> float:
    """1 个月反转：A 股最强的经典因子之一，方向为负。"""
    c = _c(df)
    if len(c) < 21:
        return float("nan")
    return -_last(_ret(c, 20))


def f_rev_5(df: pd.DataFrame) -> float:
    c = _c(df)
    if len(c) < 6:
        return float("nan")
    return -_last(_ret(c, 5))


def f_low_vol(df: pd.DataFrame) -> float:
    """低波动异象：波动越低越好。"""
    c = _c(df)
    if len(c) < 21:
        return float("nan")
    r = np.diff(c[-21:]) / c[-21:-1]
    sd = float(np.std(r, ddof=1))
    return -sd * math.sqrt(252) * 100 if np.isfinite(sd) and sd > 0 else float("nan")


def f_close_to_high(df: pd.DataFrame) -> float:
    """52 周新高接近度：越接近新高越强（趋势延续）。"""
    h = df["high"].to_numpy(dtype=float)
    c = _c(df)
    n = min(250, len(c))
    if n < 120:
        return float("nan")
    peak = float(np.nanmax(h[-n:]))
    return float(c[-1] / peak) if peak > 0 else float("nan")


def f_range_pos(df: pd.DataFrame) -> float:
    """120 日区间位置：0=贴近区间下沿，1=贴近上沿。"""
    c = _c(df)
    n = min(120, len(c))
    if n < 60:
        return float("nan")
    lo, hi = float(np.nanmin(c[-n:])), float(np.nanmax(c[-n:]))
    return float((c[-1] - lo) / (hi - lo)) if hi > lo else float("nan")


def f_illiquidity(df: pd.DataFrame) -> float:
    """Amihud 非流动性：单位成交额推动的价格变动。"""
    c = _c(df)
    if "amount" not in df.columns or len(c) < 21:
        return float("nan")
    amt = df["amount"].to_numpy(dtype=float)[-20:]
    r = np.abs(np.diff(c[-21:]) / c[-21:-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = r / amt
    ratio = ratio[np.isfinite(ratio)]
    return float(np.mean(ratio) * 1e8) if len(ratio) else float("nan")


def f_overnight(df: pd.DataFrame) -> float:
    """隔夜收益均值：A 股隔夜与日内收益的定价含义不同。"""
    if "open" not in df.columns or len(df) < 22:
        return float("nan")
    o = df["open"].to_numpy(dtype=float)[-21:]
    c = df["close"].to_numpy(dtype=float)[-21:]
    prev = c[:-1]
    gap = o[1:] / prev - 1.0
    gap = gap[np.isfinite(gap)]
    return float(np.mean(gap) * 100) if len(gap) else float("nan")


def f_intraday(df: pd.DataFrame) -> float:
    """日内收益均值：(收-开)/开。"""
    if "open" not in df.columns or len(df) < 21:
        return float("nan")
    o = df["open"].to_numpy(dtype=float)[-20:]
    c = df["close"].to_numpy(dtype=float)[-20:]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (c - o) / o
    r = r[np.isfinite(r)]
    return float(np.mean(r) * 100) if len(r) else float("nan")


def f_vol_ratio(df: pd.DataFrame) -> float:
    """量能扩张：5 日均量 / 60 日均量。"""
    if "volume" not in df.columns or len(df) < 61:
        return float("nan")
    v = df["volume"].to_numpy(dtype=float)
    base = np.mean(v[-60:])
    return float(np.mean(v[-5:]) / base) if base > 0 else float("nan")


def f_accel_smooth(df: pd.DataFrame) -> float:
    """平滑后的动量加速度：近 5 日收益 减 近 20 日日均收益×5。

    原始 ret_accel 的因子秩自相关是 -0.42（换手极高）；这里做 20 日均值平滑，
    压低换手，看信号是否还在。
    """
    c = _c(df)
    if len(c) < 26:
        return float("nan")
    r = np.diff(c[-26:]) / c[-26:-1]
    short = float(np.sum(r[-5:]))
    long = float(np.mean(r[-20:]) * 5)
    return (short - long) * 100


def f_max_ret(df: pd.DataFrame) -> float:
    """彩票效应：近 20 日最大单日涨幅。散户偏好彩票股，该因子通常为负。"""
    c = _c(df)
    if len(c) < 21:
        return float("nan")
    r = np.diff(c[-21:]) / c[-21:-1]
    return float(np.max(r) * 100)


def f_drawdown(df: pd.DataFrame) -> float:
    """距 60 日高点的回撤（负值越小＝跌得越多）。"""
    c = _c(df)
    n = min(60, len(c))
    if n < 30:
        return float("nan")
    peak = float(np.nanmax(c[-n:]))
    return float(c[-1] / peak - 1.0) * 100


CANDIDATES = [
    ("rev_20", "1个月反转（取负）", f_rev_20, "%", "负值越大＝前期跌得越多", 21),
    ("rev_5", "5日反转（取负）", f_rev_5, "%", "同上，更短周期", 6),
    ("low_vol_20", "低波动（取负的年化波动）", f_low_vol, "%", "越大＝越平稳", 21),
    ("close_to_high", "52周新高接近度", f_close_to_high, "倍", "越接近1越强", 120),
    ("range_pos_120", "120日区间位置", f_range_pos, "", "0在下沿，1在上沿", 60),
    ("illiquidity", "Amihud 非流动性", f_illiquidity, "", "越大越不流动", 21),
    ("overnight_20", "隔夜收益均值", f_overnight, "%", "越大隔夜越强", 22),
    ("intraday_20", "日内收益均值", f_intraday, "%", "越大日内越强", 21),
    ("vol_expansion", "量能扩张 5/60", f_vol_ratio, "倍", "大于1放量", 61),
    ("accel_smooth", "平滑动量加速度", f_accel_smooth, "%", "正＝动量在加速", 26),
    ("max_ret_20", "彩票效应（最大单日涨幅）", f_max_ret, "%", "越大越像彩票", 21),
    ("drawdown_60", "距60日高点回撤", f_drawdown, "%", "负值越大跌得越多", 30),
]


def _series_amount(df: pd.DataFrame) -> np.ndarray:
    return pd.to_numeric(df["amount"], errors="coerce").to_numpy(dtype=float)


def _series_max_ret_20(df: pd.DataFrame) -> np.ndarray:
    c = df["close"].to_numpy(dtype=float)
    if len(c) < 2:
        return np.full(len(c), np.nan)
    r = pd.Series(np.concatenate([[np.nan], c[1:] / c[:-1] - 1.0]))
    return r.rolling(20, min_periods=20).max().to_numpy() * 100.0


def _series_rev_20(df: pd.DataFrame) -> np.ndarray:
    c = df["close"].to_numpy(dtype=float)
    out = np.full(len(c), np.nan)
    if len(c) > 20:
        # 注意：标量版 f_rev_20 返回小数，不乘 100（与 f_max_ret 不同）
        out[20:] = -(c[20:] / c[:-20] - 1.0)
    return out


#: 与 ``f_*`` 标量实现**逐点等值**的序列版本，供矩阵化快路径使用。
#: 一致性由 ``build_panels`` 的因果性/等值校验兜底，写错会被当场拒绝。
SERIES_FNS = {
    "amount": _series_amount,
    "max_ret_20": _series_max_ret_20,
    "rev_20": _series_rev_20,
}


def build_registry() -> FactorRegistry:
    reg = FactorRegistry()
    base = build_default_factor_registry()
    for name in base.names():
        spec = base.spec(name)
        if spec is not None:
            reg.register(
                name,
                spec.description,
                spec.compute,
                unit=spec.unit,
                higher_means=spec.higher_means,
                min_bars=spec.min_bars,
            )
    for name, desc, fn, unit, hint, min_bars in CANDIDATES:
        reg.register(
            name, desc, fn, unit=unit, higher_means=hint,
            min_bars=min_bars, origin="research",
        )
    return reg


def _load_benchmark(path: str) -> Optional[pd.Series]:
    df = pd.read_csv(path)
    if "date" not in df.columns or "close" not in df.columns:
        return None
    dates = coerce_datetime(df["date"])
    return pd.Series(pd.to_numeric(df["close"], errors="coerce").to_numpy(), index=dates.to_numpy())


def main() -> int:
    ap = argparse.ArgumentParser(description="A 股因子挖掘（akshare + 月频 + 四关）")
    ap.add_argument("--limit", type=int, default=120, help="标的数量（分层抽样）")
    ap.add_argument("--symbols", default="", help="逗号分隔，覆盖自动抽样")
    ap.add_argument("--start", default="20200101")
    ap.add_argument("--end", default="20241231")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--benchmark", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="", help="只评估这些因子（逗号分隔）")
    args = ap.parse_args()

    symbols = (
        [s.strip() for s in args.symbols.split(",") if s.strip()]
        if args.symbols
        else pick_universe(args.limit)
    )
    print(f"股票池 {len(symbols)} 只（分层抽样）", file=sys.stderr)
    panel = fetch_panel(symbols, args.start, args.end)
    print(f"面板就绪：{len(panel)} 只", file=sys.stderr)
    if len(panel) < 30:
        print("错误：有效标的不足 30 只，无法做横截面检验", file=sys.stderr)
        return 2

    reg = build_registry()
    ev = FactorEvaluator(
        reg,
        FactorEvalConfig(
            horizon=args.horizon, step=args.step, min_symbols=30, min_periods=20
        ),
    )
    names = (
        [s.strip() for s in args.only.split(",") if s.strip()] if args.only else reg.names()
    )
    prepared = ev._prepare(panel)
    corr = factor_correlation(ev, panel, names, prepared=prepared)
    bench = _load_benchmark(args.benchmark) if args.benchmark else None

    reports = run_gates_batch(
        ev, panel, names,
        benchmark=bench,
        benchmark_name=Path(args.benchmark).stem if bench is not None else "",
        correlation=corr,
        config=GateConfig(min_periods=20),
        attribution_config=AttributionConfig(
            horizon=args.horizon, step=args.step, min_periods=20
        ),
        prepared=prepared,
    )

    payload = {
        "schema_version": reports[0].schema_version if reports else "",
        "source": "akshare",
        "panel_symbols": len(panel),
        "start": args.start,
        "end": args.end,
        "horizon": args.horizon,
        "step": args.step,
        "passed": sum(1 for r in reports if r.verdict == "pass"),
        "total": len(reports),
        "correlation": None if corr.empty else {
            k: {k2: round(float(v), 3) for k2, v in row.items()}
            for k, row in corr.round(3).to_dict().items()
        },
        "reports": [r.to_dict() for r in reports],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"报告已写入 {args.out}", file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
