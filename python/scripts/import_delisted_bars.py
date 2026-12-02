"""导入已退市标的的历史行情（补齐幸存者偏差的另一半）。

为什么需要这个
--------------
`_symbol_meta.json` 只解决了"名单"：知道某只票在 as_of 当天在市还是已退市。
但如果仓库里没有它的**行情**，选股漏斗在第①层就会因"无数据"把它剔掉 ——
等于退市股依然不参与历史回测，那个"退市前跌到底"的负收益也就永远不会出现，
幸存者偏差只是从"池子错"退化成"池子对但没数据"。

东财历史行情接口对退市股仍可取（实测 600001 邯郸钢铁返回 2753 根，
止于暂停上市前），因此这条路可行。

复权处理
--------
仓库约定存"不复权价 + adj_factor"。退市股拿不到上游的因子表，但可以
同时取 `adjust=""`（原始）与 `adjust="qfq"`（前复权）两版，用
``adj_factor_i = qfq_i / raw_i`` 反推**相对因子**。它只差一个常数倍，
而 warehouse 的 qfq 读取本来就会除以区间末日因子，因此结果与真实前复权一致。

用法：
    python scripts/import_delisted_bars.py --limit 5      # 试跑
    python scripts/import_delisted_bars.py               # 全量（约 370 只）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from finhack_pro.config import get_config, require_data_root  # noqa: E402
from finhack_pro.data.symbol_meta import SymbolMetaStore  # noqa: E402
from finhack_pro.data.warehouse import MarketWarehouse  # noqa: E402
from finhack_pro.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

_COLMAP = {
    "日期": "date", "开盘": "open", "收盘": "close",
    "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount",
}


def _fetch(code: str, adjust: str) -> pd.DataFrame:
    import akshare as ak

    df = ak.stock_zh_a_hist(
        symbol=code, period="daily",
        start_date="19900101", end_date="20991231", adjust=adjust,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    return df.rename(columns=_COLMAP)


def build_frame(raw: pd.DataFrame, qfq: pd.DataFrame) -> Optional[pd.DataFrame]:
    """原始价 + 反推的相对复权因子。"""
    if raw.empty:
        return None
    base = raw.copy()
    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in base.columns:
            base[col] = pd.to_numeric(base[col], errors="coerce")
    base["date"] = pd.to_datetime(base["date"], errors="coerce")
    base = base.dropna(subset=["date"]).sort_values("date")

    if not qfq.empty and "close" in qfq.columns:
        q = qfq.copy()
        q["date"] = pd.to_datetime(q["date"], errors="coerce")
        q["_qfq_close"] = pd.to_numeric(q["close"], errors="coerce")
        merged = base.merge(q[["date", "_qfq_close"]], on="date", how="left")
        ratio = merged["_qfq_close"] / merged["close"]
        # 因子必须为正；个别停牌日可能缺失，前向填充后再兜底为 1
        ratio = ratio.replace([float("inf"), float("-inf")], pd.NA).ffill().bfill().fillna(1.0)
        base["adj_factor"] = ratio.to_numpy()
    return base.reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="导入退市标的历史行情")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 只（试跑）")
    parser.add_argument("--sleep", type=float, default=0.3, help="每次请求间隔秒数")
    parser.add_argument("--symbols", default="", help="逗号分隔，覆盖默认的退市清单")
    parser.add_argument("--force", action="store_true", help="已存在的标的也重导")
    args = parser.parse_args()

    require_data_root()
    root = Path(get_config().data.warehouse_dir)
    wh = MarketWarehouse(root)
    meta = SymbolMetaStore(root).load()

    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = sorted(s for s, m in meta._items.items() if m.is_delisted)  # noqa: SLF001
    if args.limit:
        symbols = symbols[: args.limit]

    logger.info(f"待导入 {len(symbols)} 只退市标的")
    ok = skipped = failed = 0
    failures = []

    for i, code in enumerate(symbols, 1):
        if not args.force and wh.exists(code):
            skipped += 1
            continue
        try:
            raw = _fetch(code, adjust="")
            time.sleep(args.sleep)
            qfq = _fetch(code, adjust="qfq")
            time.sleep(args.sleep)
            frame = build_frame(raw, qfq)
            if frame is None or frame.empty:
                failures.append((code, "无行情数据"))
                failed += 1
                continue
            res = wh.put(code, frame)
            if res.rejected:
                failures.append((code, "；".join(res.reject_reasons)))
                failed += 1
            else:
                ok += 1
        except Exception as e:  # 单只失败不影响整体
            failures.append((code, f"{type(e).__name__}: {e}"))
            failed += 1
        if i % 20 == 0:
            logger.info(f"进度 {i}/{len(symbols)} | 成功 {ok} 失败 {failed} 跳过 {skipped}")

    logger.info(f"完成：成功 {ok} / 失败 {failed} / 跳过 {skipped}")
    for code, reason in failures[:15]:
        logger.error(f"  {code}: {reason}")
    return 0 if failed == 0 or ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
