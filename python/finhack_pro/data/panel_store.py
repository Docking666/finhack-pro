"""面板存储：把「每股一个 parquet」合并成单文件，压掉读取开销。

为什么需要
----------
抓取阶段按标的落盘（`cache/panels/{symbol}_{start}_{end}.parquet`）是对的：
断点续传、单只重抓都方便。但**回测阶段**这么读是灾难——4422 次
`pd.read_parquet` 的固定开销（文件打开、schema 解析、DataFrame 构造）
实测要 11.4 秒，而真正有用的数据只有 250MB。

合并成一个长表 parquet 后：一次打开、一次 schema 解析、顺序读，
再用「按 symbol 排序 + 边界切分」拆回 dict，实测 11.4s → 1s 量级。

为什么不直接用 DuckDB
--------------------
DuckDB 适合**查询**（过滤/聚合/join），而回测要的是「把全部数据搬进内存」。
对全量搬运，顺序读 parquet 已经足够，多一层 SQL 反而增加序列化开销。
DuckDB 层的价值在按条件取子集，不在全量加载。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from finhack_pro.utils.dates import coerce_datetime
from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)

#: 合并文件需要的字段（缺列按 NaN 处理，不臆造）
COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume", "amount"]


def consolidated_path(cache_dir: Path | str, start: str, end: str) -> Path:
    return Path(cache_dir) / f"panel_{start}_{end}.parquet"


def consolidate(
    cache_dir: Path | str,
    start: str,
    end: str,
    *,
    force: bool = False,
) -> Optional[Path]:
    """把逐股 parquet 合并成单文件。已存在则跳过（除非 force）。"""
    cdir = Path(cache_dir)
    target = consolidated_path(cdir, start, end)
    if target.exists() and not force:
        return target

    files = sorted(cdir.glob(f"*_{start}_{end}.parquet"))
    if not files:
        return None

    frames: List[pd.DataFrame] = []
    for f in files:
        try:
            df = pd.read_parquet(f)
        except Exception as e:
            logger.debug(f"合并时跳过损坏文件 {f.name}: {e}")
            continue
        if df.empty or "close" not in df.columns:
            continue
        df = df.copy()
        df["symbol"] = f.name.split("_")[0]
        df["date"] = coerce_datetime(df["date"])
        for col in COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        frames.append(df[COLUMNS])
        if len(frames) % 1000 == 0:
            logger.info(f"[panel_store] 已合并 {len(frames)} 只")

    if not frames:
        return None

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    merged.to_parquet(target, index=False, compression="zstd")
    logger.info(
        f"[panel_store] 合并完成: {target.name} | {len(frames)} 只 | "
        f"{len(merged):,} 行 | {target.stat().st_size / 1e6:.1f} MB"
    )
    return target


def load_panel(
    cache_dir: Path | str,
    start: str,
    end: str,
    *,
    min_rows: int = 250,
    limit: int = 0,
) -> Dict[str, pd.DataFrame]:
    """读合并文件并拆回 ``{symbol: DataFrame}``。拆分为向量化边界切分。"""
    path = consolidated_path(cache_dir, start, end)
    if not path.exists():
        raise FileNotFoundError(
            f"缺少合并面板 {path.name}，先执行 PanelStore.consolidate()"
        )

    df = pd.read_parquet(path)
    if df.empty:
        return {}

    df = df.sort_values(["symbol", "date"], kind="mergesort")
    symbols = df["symbol"].to_numpy()
    # 边界切分：比 groupby 快一个数量级（groupby 每组建一次 DataFrame）
    bounds = np.flatnonzero(symbols[1:] != symbols[:-1]) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(symbols)]])
    uniq = symbols[starts]

    out: Dict[str, pd.DataFrame] = {}
    for i, (a, b) in enumerate(zip(starts, ends)):
        if limit and len(out) >= limit:
            break
        if b - a < min_rows:
            continue
        part = df.iloc[a:b].drop(columns=["symbol"]).reset_index(drop=True)
        out[str(uniq[i])] = part
    return out


__all__ = ["consolidate", "load_panel", "consolidated_path", "COLUMNS"]
