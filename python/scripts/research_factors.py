"""用 stockdb 在线 MCP 面板研究新因子（IC / ICIR / 分层单调性）。

背景
----
内置因子（ret_5/20/60、量比、波动率等）此前从未做过有效性检验。本脚本：
1. 只从**在线 MCP 单只取数**构造 qfq 面板（批量接口对 list 传参返回空，见注释）
2. 注册一组有经济逻辑的候选因子
3. 用 FactorEvaluator 做 PIT 的 Rank IC / ICIR / 分层检验
4. 输出 JSON 报告 —— 通过与否完全由数据说话，不预设结论

用法：
    python scripts/research_factors.py --pool large --start 20230101 --end 20241231
    python scripts/research_factors.py --symbols 600519,000858,... --out report.json

注意：不写行情到磁盘（磁盘空间紧张），面板只存内存。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finhack_pro.data.stockdb_online import StockDBMCPClient  # noqa: E402
from finhack_pro.screening import FactorEvalConfig, FactorEvaluator  # noqa: E402
from finhack_pro.screening.factors import (  # noqa: E402
    FactorRegistry,
    _col,
    _nan,
)
from finhack_pro.utils.dates import coerce_datetime  # noqa: E402

# 固定蓝筹池：覆盖主要行业，避免单一板块导致横截面区分度失真。
# 不用 get_all_securities（该工具仍需验证，属服务方访问控制，不绕过）。
LARGE_CAP_POOL = [
    "600519", "000858", "601318", "600036", "000001", "601899", "600900",
    "002594", "300750", "601012", "600030", "000333", "000651", "600887",
    "601888", "600276", "002415", "000725", "601166", "600000", "600028",
    "601857", "601668", "601390", "600585", "600690", "000538", "002027",
    "600309", "603259", "002475", "300059", "002230", "601138", "601816",
    "600009", "600104", "000625", "601633", "600660", "600438", "002049",
    "603501", "688981", "300124", "300015", "600745", "601111", "600030",
]


def _safe_div(a: float, b: float) -> float:
    if not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return _nan()
    return float(a / b)


# ---------------------------------------------------------------------------
# 候选因子（每个都有经济逻辑，不是数据挖掘出来的随机公式）
# ---------------------------------------------------------------------------

def f_ret_accel(df: pd.DataFrame) -> float:
    """动量加速度：近5日收益率 - 前5日收益率。捕捉趋势拐点。"""
    c = _col(df, "close")
    if c is None or len(c) < 11:
        return _nan()
    recent = c[-1] / c[-6] - 1.0  # 最近5日
    prior = c[-6] / c[-11] - 1.0   # 前5日
    if not np.isfinite(recent) or not np.isfinite(prior):
        return _nan()
    return float(recent - prior)


def f_vol_price_corr(df: pd.DataFrame) -> float:
    """量价背离：近20日收益率与成交量变化的秩相关。
    经济逻辑：价涨量缩往往不可持续（负相关预示回调），价跌量增可能是底部。"""
    c, v = _col(df, "close"), _col(df, "volume")
    if c is None or v is None or len(c) < 21:
        return _nan()
    cw, vw = c[-21:], v[-21:]  # 21 个窗口值 -> 20 个变化率
    ret = cw[1:] / cw[:-1] - 1.0
    vol_chg = vw[1:] / vw[:-1] - 1.0
    if len(ret) != 20 or len(vol_chg) != 20:
        return _nan()
    if np.std(ret) == 0 or np.std(vol_chg) == 0:
        return _nan()
    return float(np.corrcoef(ret, vol_chg)[0, 1])


def f_volatility_contraction(df: pd.DataFrame) -> float:
    """波动率收缩：近10日波动率 / 近60日波动率。
    经济逻辑：波动率压缩后往往跟随方向性突破（如布林带收缩）。"""
    c = _col(df, "close")
    if c is None or len(c) < 61:
        return _nan()
    r = np.diff(np.log(c[-61:]))
    if len(r) < 60:
        return _nan()
    short = float(np.std(r[-10:], ddof=1))
    long = float(np.std(r, ddof=1))
    return _safe_div(short, long)


def f_updown_volume_ratio(df: pd.DataFrame) -> float:
    """涨跌量比：近20日上涨日均量 / 下跌日均量。
    经济逻辑：上涨放量下跌缩量说明买方主导。"""
    c, v = _col(df, "close"), _col(df, "volume")
    if c is None or v is None or len(c) < 21:
        return _nan()
    ret = c[-20:] - c[-21:-1]
    up = v[-20:][ret > 0]
    down = v[-20:][ret < 0]
    if len(up) == 0 or len(down) == 0 or np.mean(down) == 0:
        return _nan()
    return _safe_div(float(np.mean(up)), float(np.mean(down)))


def f_turnover_stability(df: pd.DataFrame) -> float:
    """成交稳定性：近20日成交量的 1/(变异系数)。
    经济逻辑：成交量忽大忽小说明分歧大，稳定放量更可信。"""
    v = _col(df, "volume")
    if v is None or len(v) < 20:
        return _nan()
    mean = float(np.mean(v[-20:]))
    std = float(np.std(v[-20:], ddof=1))
    return _safe_div(mean, std)


def f_drawdown_recovery(df: pd.DataFrame) -> float:
    """回撤修复：当前价 / 近60日最高价。
    经济逻辑：接近前高说明抛压消化充分（动量延续）。"""
    c = _col(df, "close")
    if c is None or len(c) < 60:
        return _nan()
    peak = float(np.max(c[-60:]))
    return _safe_div(float(c[-1]), peak)


def f_skewness(df: pd.DataFrame) -> float:
    """收益偏度：近60日日收益的偏度。
    经济逻辑：正偏（偶尔大涨）比负偏（偶尔大跌）更受趋势资金青睐。"""
    c = _col(df, "close")
    if c is None or len(c) < 61:
        return _nan()
    r = np.diff(np.log(c[-61:]))
    if len(r) < 20 or np.std(r) == 0:
        return _nan()
    m = float(np.mean(r))
    s = float(np.std(r, ddof=1))
    return float(np.mean(((r - m) / s) ** 3))


def f_price_efficiency(df: pd.DataFrame) -> float:
    """价格效率：近20日净位移 / 同期绝对波动之和（Kaufman 效率系数）。
    经济逻辑：同样涨幅，走得越"直"说明趋势越干净。"""
    c = _col(df, "close")
    if c is None or len(c) < 21:
        return _nan()
    net = abs(float(c[-1] - c[-21]))
    path = float(np.sum(np.abs(np.diff(c[-21:]))))
    return _safe_div(net, path)


def f_short_reversal(df: pd.DataFrame) -> float:
    """短期反转：近5日收益率取负（A股经典因子）。
    经济逻辑：短期追涨的个人投资者导致价格超调，随后均值回复。"""
    c = _col(df, "close")
    if c is None or len(c) < 6:
        return _nan()
    ret5 = c[-1] / c[-6] - 1.0
    return float(-ret5) if np.isfinite(ret5) else _nan()


def f_illiquidity(df: pd.DataFrame) -> float:
    """非流动性：近20日 Amihud 指标均值（|收益|/成交额，放大1e8）。
    经济逻辑：流动性差的股票有溢价；但极端非流动性是风险。"""
    c, a = _col(df, "close"), _col(df, "amount")
    if c is None or a is None or len(c) < 21:
        return _nan()
    cw, aw = c[-21:], a[-20:]
    if np.any(aw <= 0):
        return _nan()
    ret = np.abs(cw[1:] / cw[:-1] - 1.0)
    return float(np.mean(ret / aw) * 1e8)


def f_intraday_reversal(df: pd.DataFrame) -> float:
    """日内反转：近5日 (收盘-开盘)/开盘 均值取负。
    经济逻辑：高开低走说明抛压，次日倾向继续弱势；反之亦然。"""
    c, o = _col(df, "close"), _col(df, "open")
    if c is None or o is None or len(c) < 5:
        return _nan()
    intraday = (c[-5:] - o[-5:]) / np.where(o[-5:] > 0, o[-5:], np.nan)
    if not np.all(np.isfinite(intraday)):
        return _nan()
    return float(-np.mean(intraday))


def f_vol_adjusted_momentum(df: pd.DataFrame) -> float:
    """波动率调整动量：近20日收益 / 近20日波动率（类似 Sharpe）。
    经济逻辑：同样涨幅，波动小的更可能是"高质量趋势"。"""
    c = _col(df, "close")
    if c is None or len(c) < 21:
        return _nan()
    cw = c[-21:]
    r = cw[1:] / cw[:-1] - 1.0
    ret = c[-1] / c[-21] - 1.0
    vol = float(np.std(r, ddof=1))
    return _safe_div(float(ret), vol)


CANDIDATES = [
    ("short_reversal", "短期反转：近5日收益取负（A股经典因子）", f_short_reversal, "", "越大表示近期跌得越多（预期反弹）", 6),
    ("illiquidity", "非流动性：近20日Amihud指标（绝对收益除以成交额）", f_illiquidity, "", "越大流动性越差（有流动性溢价）", 21),
    ("intraday_reversal", "日内反转：近5日日内收益均值取负", f_intraday_reversal, "", "越大表示近期高开低走越明显", 5),
    ("vol_adj_momentum", "波动率调整动量：近20日收益除以同期波动率", f_vol_adjusted_momentum, "", "越大表示高质量趋势", 21),
    ("ret_accel", "动量加速度：近5日收益减前5日收益", f_ret_accel, "", "正值表示动量在加速", 11),
    ("vol_price_corr", "量价相关性：近20日收益与成交量变化的相关系数", f_vol_price_corr, "", "负值表示价涨量缩的背离", 21),
    ("vol_contraction", "波动率收缩：近10日波动率除以近60日波动率", f_volatility_contraction, "倍", "越小说明波动压缩越明显", 61),
    ("updown_vol_ratio", "涨跌量比：近20日上涨日均量除以下跌日均量", f_updown_volume_ratio, "倍", "大于1说明买方主导", 21),
    ("turnover_stability", "成交稳定性：近20日成交量均值除以标准差", f_turnover_stability, "", "越大成交越稳定", 20),
    ("drawdown_recovery", "回撤修复：当前价除以近60日最高价", f_drawdown_recovery, "倍", "越接近1越接近前高", 60),
    ("return_skew", "收益偏度：近60日日收益的偏度", f_skewness, "", "正值表示大涨尾更厚", 61),
    ("price_efficiency", "价格效率：近20日净位移除以路径长度", f_price_efficiency, "", "越接近1趋势越干净", 21),
]


class RateLimitHit(RuntimeError):
    """触发在线接口速率限制 —— 应立即停止，不重试、不绕过。

    携带已取到的 panel，让调用方能用现有样本继续分析，不浪费额度。
    """

    def __init__(self, message: str, panel: Dict[str, pd.DataFrame]):
        super().__init__(message)
        self.panel = panel


def build_panel(client: StockDBMCPClient, symbols: List[str], start: str, end: str) -> Dict[str, pd.DataFrame]:
    panel: Dict[str, pd.DataFrame] = {}
    failed = []
    t0 = time.time()
    for i, sym in enumerate(symbols, 1):
        try:
            rows = client.call(
                "stockdb_get_data",
                {
                    "code": sym,
                    "start": start,
                    "end": end,
                    "frequency": "1d",
                    "fq": "qfq",
                },
            )
            if not rows:
                failed.append(f"{sym}:空数据")
                continue
            df = pd.DataFrame(rows)
            if "date" not in df or "close" not in df:
                failed.append(f"{sym}:缺列")
                continue
            df["date"] = coerce_datetime(df["date"])
            for col in ("open", "high", "low", "close", "volume", "amount"):
                if col in df:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
            if len(df) >= 80:
                panel[sym] = df
            else:
                failed.append(f"{sym}:仅{len(df)}根")
        except Exception as e:
            msg = str(e)
            # 403 = 速率限制，验证错误 = 门禁。两者都不重试、不绕过，立即停止。
            if "403" in msg or "Forbidden" in msg or "验证" in msg:
                raise RateLimitHit(
                    f"在线接口在第 {i}/{len(symbols)} 只触发访问控制（{msg[:80]}）。"
                    "已取到的面板可用，请稍后再试或缩小标的池；不要绕过服务方限制。",
                    panel=panel,
                ) from e
            failed.append(f"{sym}:{type(e).__name__}:{e}")
        if i % 10 == 0:
            print(f"  [{i}/{len(symbols)}] 取数中... 已用 {time.time()-t0:.1f}s", file=sys.stderr)
    if failed:
        print(f"  取数失败 {len(failed)} 只: {failed[:10]}", file=sys.stderr)
    return panel


def self_test() -> int:
    """离线自检：验证每个候选因子在正常/数据不足两种输入下的行为。不依赖网络。"""
    rng = np.random.default_rng(42)
    n = 120
    close = 10.0 * np.cumprod(1 + rng.normal(0.0005, 0.02, n))
    df = pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=n),
        "open": close * 0.999,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        "amount": rng.uniform(1e8, 5e8, n),
    })
    ok = 0
    for name, _desc, fn, _unit, _hint, min_bars in CANDIDATES:
        try:
            value = fn(df)
            finite = value is not None and np.isfinite(value)
            # 短序列 = 该因子 min_bars - 1 根，应当返回 NaN（不能硬算）
            short_value = fn(df.iloc[: max(1, min_bars - 1)])
            short_ok = short_value is None or (
                np.isscalar(short_value) and not np.isfinite(short_value)
            )
            if finite and short_ok:
                print(f"  PASS {name:20} 正常值={value:+.4f} 短序列={short_value}")
                ok += 1
            else:
                print(
                    f"  FAIL {name:20} 正常值={value} 短序列={short_value} "
                    f"(min_bars={min_bars})"
                )
        except Exception as e:
            print(f"  FAIL {name:20} 抛异常: {type(e).__name__}: {e}")

    print(f"自检: {ok}/{len(CANDIDATES)} 个因子通过")
    return 0 if ok == len(CANDIDATES) else 1


def _load_benchmark(path: str):
    """读取基准收盘价 CSV（需含 date / close 两列）。解析不了就返回 None。"""
    try:
        df = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return None
    if "date" not in df.columns or "close" not in df.columns:
        return None
    df["date"] = coerce_datetime(df["date"])
    df = df.dropna(subset=["date", "close"])
    if df.empty:
        return None
    return pd.Series(
        pd.to_numeric(df["close"], errors="coerce").to_numpy(),
        index=df["date"].to_numpy(),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="在线 MCP 面板因子研究")
    parser.add_argument("--self-test", action="store_true", help="离线自检因子公式（不联网）")
    parser.add_argument("--symbols", default="", help="逗号分隔；默认用蓝筹池")
    parser.add_argument("--start", default="20230101")
    parser.add_argument("--end", default="20241231")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--out", default="", help="JSON 报告路径；不填则打印到 stdout")
    parser.add_argument(
        "--gates",
        action="store_true",
        help="改为输出关卡报告（G0 自洽 / G1 统计 / G2 结构 / G3 归因），"
             "含 schema_version；不给 --benchmark 时 G3 记 skipped",
    )
    parser.add_argument("--benchmark", default="", help="基准收盘价 CSV（date,close）；用于 G3 归因")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    symbols = (
        [s.strip() for s in args.symbols.split(",") if s.strip()]
        if args.symbols
        else LARGE_CAP_POOL
    )
    # 去重（池里有 600030 重复）
    symbols = list(dict.fromkeys(symbols))

    print(f"面板: {len(symbols)} 只候选标的, {args.start} ~ {args.end}", file=sys.stderr)
    client = StockDBMCPClient()
    try:
        panel = build_panel(client, symbols, args.start, args.end)
    except RateLimitHit as e:
        # 速率限制时保留已取到的面板，不丢弃已完成的取数
        print(f"警告: {e}", file=sys.stderr)
        panel = e.panel
    finally:
        client.close()

    print(f"面板构造完成: {len(panel)} 只有效标的", file=sys.stderr)
    if len(panel) < 30:
        print("错误: 有效标的不足 30 只，无法做横截面 IC 检验", file=sys.stderr)
        return 2

    # 注册候选因子
    reg = FactorRegistry()
    # 也把内置因子一起评估，作为基准对照
    from finhack_pro.screening.factors import build_default_factor_registry
    base = build_default_factor_registry()
    for name in base.names():
        spec = base.spec(name)
        if spec is not None:
            reg.register(
                name, spec.description, spec.compute, unit=spec.unit,
                higher_means=spec.higher_means, min_bars=spec.min_bars,
            )
    for name, desc, fn, unit, hint, min_bars in CANDIDATES:
        try:
            reg.register(
                name, desc, fn, unit=unit, higher_means=hint, min_bars=min_bars,
                origin="research",
            )
        except ValueError as e:
            print(f"跳过重复因子 {name}: {e}", file=sys.stderr)

    ev = FactorEvaluator(reg, FactorEvalConfig(
        horizon=args.horizon, step=args.step, min_symbols=30, min_periods=20,
    ))

    if args.gates:
        from finhack_pro.screening.gates import (
            SCHEMA_VERSION,
            GateConfig,
            run_gates_batch,
        )

        benchmark = _load_benchmark(args.benchmark) if args.benchmark else None
        if args.benchmark and benchmark is None:
            print(f"警告: 基准文件 {args.benchmark} 无法解析，G3 将记 skipped", file=sys.stderr)
        reports = run_gates_batch(
            ev, panel,
            benchmark=benchmark,
            benchmark_name=Path(args.benchmark).stem if benchmark is not None else "",
            config=GateConfig(min_periods=20),
        )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "panel_symbols": len(panel),
            "start": args.start,
            "end": args.end,
            "horizon": args.horizon,
            "step": args.step,
            "passed": sum(1 for r in reports if r.verdict == "pass"),
            "total": len(reports),
            "reports": [r.to_dict() for r in reports],
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"关卡报告已写入 {args.out}", file=sys.stderr)
        print(text)
        return 0

    results = ev.evaluate_all(panel)
    report = {
        "panel_symbols": len(panel),
        "start": args.start,
        "end": args.end,
        "horizon": args.horizon,
        "step": args.step,
        "results": [r.to_dict() for r in results],
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"报告已写入 {args.out}", file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
