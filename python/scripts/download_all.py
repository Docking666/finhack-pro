"""全量 A 股日线下载（多进程 + 断点续传 + 落 parquet）。

为什么是多进程而不是多线程
--------------------------
新浪端点经 akshare 的 ``py_mini_racer`` 解 JS，MiniRacer **不是线程安全的**，
多线程会直接崩在 C 层（实测 segfault）。腾讯端点虽可并发，但按年份分段请求
（5 年 = 7 次），单只 5-12 秒，5125 只要 2.4 小时。

改用**多进程 + 新浪单请求**：每只 1 次 HTTP，实测约 0.3 秒/只，
全量 5125 只 ≈ 25 分钟。

断点续传：每个标的落一个 parquet，存在即跳过。中断重跑只补缺的。
数据落 ``<data_root>/cache/panels/{symbol}_{start}_{end}.parquet``，
与 ``mine_ashare.py`` 共用同一份缓存。
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finhack_pro.config import get_config  # noqa: E402
from finhack_pro.utils.dates import coerce_datetime  # noqa: E402

#: 每个子进程复用的数据源实例（避免每只都重建）
_SRC = None


def cache_dir() -> Path:
    root = (get_config().data.data_root or "").strip()
    base = Path(root) if root else Path("data")
    out = base / "cache" / "panels"
    out.mkdir(parents=True, exist_ok=True)
    return out


def universe(limit: int = 0) -> List[str]:
    from finhack_pro.data.warehouse import MarketWarehouse

    wh = MarketWarehouse(get_config().data.warehouse_dir)
    codes = sorted({c.zfill(6) for c in wh.symbol_meta().universe("2024-12-31")})
    codes = [c for c in codes if c[:2] in ("60", "00", "30")]
    return codes[:limit] if limit else codes


def _normalize(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None
    d = df.copy()
    d["date"] = coerce_datetime(d["date"])
    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["date", "close"]).sort_values("date")
    d = d.drop_duplicates("date").reset_index(drop=True)
    return d if len(d) >= 120 else None


def _source():
    global _SRC
    if _SRC is None:
        from finhack_pro.data.sources import AkshareSinaDataSource

        _SRC = AkshareSinaDataSource(adjust="qfq")
    return _SRC


def fetch_one(task: Tuple[str, str, str, str]) -> Tuple[str, str]:
    """子进程任务：取一只、写缓存。失败返回原因，不换源绕过。"""
    sym, start, end, path_s = task
    path = Path(path_s)
    if path.exists():
        return sym, "skip"
    try:
        df = _source().get_daily(
            sym,
            f"{start[:4]}-{start[4:6]}-{start[6:]}",
            f"{end[:4]}-{end[4:6]}-{end[6:]}",
        )
        d = _normalize(df)
        if d is None:
            return sym, "empty"
        d.to_parquet(path, index=False)
        return sym, "ok"
    except Exception as e:
        return sym, f"fail:{type(e).__name__}:{str(e)[:60]}"


def main() -> int:
    ap = argparse.ArgumentParser(description="全量 A 股日线下载（多进程）")
    ap.add_argument("--limit", type=int, default=0, help="0 = 全量")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start", default="20200101")
    ap.add_argument("--end", default="20241231")
    args = ap.parse_args()

    syms = universe(args.limit)
    cdir = cache_dir()
    tasks = [
        (s, args.start, args.end, str(cdir / f"{s}_{args.start}_{args.end}.parquet"))
        for s in syms
    ]
    todo = [t for t in tasks if not Path(t[3]).exists()]
    print(
        f"总标的 {len(syms)}，已有缓存 {len(tasks) - len(todo)}，"
        f"待下载 {len(todo)}（{args.workers} 进程）",
        file=sys.stderr,
        flush=True,
    )
    if not todo:
        return 0

    t0 = time.time()
    stats = {"ok": 0, "skip": 0, "empty": 0, "fail": 0}
    failures: List[str] = []

    with Pool(args.workers) as pool:
        for i, (sym, status) in enumerate(
            pool.imap_unordered(fetch_one, todo, chunksize=4), 1
        ):
            key = "fail" if status.startswith("fail") else status
            stats[key] = stats.get(key, 0) + 1
            if key == "fail":
                failures.append(f"{sym}:{status}")
            if i % 200 == 0:
                elapsed = time.time() - t0
                rate = i / elapsed
                print(
                    f"  {i}/{len(todo)} | ok={stats['ok']} empty={stats['empty']} "
                    f"fail={stats['fail']} | {rate:.2f} 只/秒 | "
                    f"剩余 {(len(todo) - i) / rate / 60:.0f} 分钟",
                    file=sys.stderr,
                    flush=True,
                )

    print(
        f"下载结束：ok={stats['ok']} skip={stats['skip']} empty={stats['empty']} "
        f"fail={stats['fail']} 用时 {(time.time() - t0) / 60:.1f} 分钟",
        file=sys.stderr,
    )
    if failures:
        print(f"失败样本（前 10）: {failures[:10]}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
