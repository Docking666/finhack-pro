"""
DuckDB 查询层（DuckDBStore）

定位（架构边界，勿越界）
------------------------
    事实源   = MarketWarehouse（PIT first-write-wins、原子写、入库前校验拒收、
              覆盖度索引 / 空洞检测 / 失败清单）—— 这些纪律只实现一次。
    查询层   = 本模块。把仓库数据同步进 DuckDB，供全市场扫描、选股漏斗、
              回测按 SQL 批量读取。**不是事实源，不产生新数据**。

    二者不一致时以仓库为准：本库可随时 ``sync(force=True)`` 从仓库重建。
    任何写入都应经 ``MarketWarehouse.put`` → ``DuckDBStore.sync``，
    禁止直接往 bars 表 INSERT 事实数据（会绕过校验与 PIT 纪律）。

为什么需要这一层
----------------
    仓库是 per-symbol parquet/csv 文件（5400+ 个），全市场横截面扫描要
    逐文件打开；DuckDB 用列存 + 向量化把「某日全市场」「区间内多标的」
    变成一次 SQL，选股漏斗第①层与回测取数都受益。

Usage
-----
    >>> from finhack_pro.data.warehouse import MarketWarehouse
    >>> from finhack_pro.data.duckdb_store import DuckDBStore
    >>> store = DuckDBStore("data/market.duckdb", MarketWarehouse("data/warehouse"))
    >>> report = store.sync(freq="daily")
    >>> df = store.query("SELECT symbol, close FROM bars WHERE date = DATE '2024-06-28'")
    >>> frames = store.load(symbols=["600519"], start="2020-01-01", end="2024-12-31")

注意：DuckDB 文件同一时刻只允许多进程中的**一个写连接**。后台同步期间
WebUI 若需读，走只读连接或等 sync 结束，不要并发写。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)

# bars 表列顺序固定：前 3 列为维度，其余为事实/可选扩展列。
# 仓库 _standardize 保证 CORE_COLUMNS (date/open/high/low/close/volume) 一定存在；
# 可选列缺失时填 NULL，绝不填 0（0 是假真值，会把"没有成交额"画成"零成交"）。
BARS_COLUMNS = (
    "symbol", "freq", "date",
    "open", "high", "low", "close", "volume",
    "amount", "pre_close", "pct_chg", "turnover",
)
CORE_NUMERIC = ("open", "high", "low", "close", "volume")
OPTIONAL_NUMERIC = ("amount", "pre_close", "pct_chg", "turnover")

_DDL = """
CREATE TABLE IF NOT EXISTS bars (
    symbol     VARCHAR NOT NULL,
    freq       VARCHAR NOT NULL,
    date       DATE    NOT NULL,
    open       DOUBLE,
    high       DOUBLE,
    low        DOUBLE,
    close      DOUBLE,
    volume     DOUBLE,
    amount     DOUBLE,
    pre_close  DOUBLE,
    pct_chg    DOUBLE,
    turnover   DOUBLE,
    PRIMARY KEY (symbol, freq, date)
);
CREATE TABLE IF NOT EXISTS sync_state (
    symbol    VARCHAR   NOT NULL,
    freq      VARCHAR   NOT NULL,
    rows      INTEGER   NOT NULL,
    last_date VARCHAR   NOT NULL,
    synced_at TIMESTAMP NOT NULL,
    PRIMARY KEY (symbol, freq)
);
"""


@dataclass
class SyncReport:
    """同步结果。跳过项是显式的，不静默吞掉。"""

    freq: str
    requested: int = 0
    upserted: int = 0
    rows_written: int = 0
    skipped_unchanged: int = 0
    missing_in_warehouse: List[str] = field(default_factory=list)
    empty_frames: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    @property
    def ok(self) -> bool:
        return not (self.missing_in_warehouse or self.empty_frames or self.errors)

    def summary(self) -> str:
        return (
            f"DuckDB 同步: freq={self.freq}, 请求={self.requested}, "
            f"写入={self.upserted}, 行数={self.rows_written}, "
            f"跳过(未变)={self.skipped_unchanged}, "
            f"仓库缺失={len(self.missing_in_warehouse)}, "
            f"空数据={len(self.empty_frames)}, 异常={len(self.errors)}, "
            f"耗时={self.elapsed_sec:.1f}s"
        )


class DuckDBStore:
    """仓库 → DuckDB 的查询加速层（非事实源）

    Args:
        db_path: .duckdb 文件路径。父目录不存在会自动创建。
        warehouse: MarketWarehouse 实例（只读取，不修改）
        read_only: True 时以只读方式打开（要求文件已存在）
    """

    def __init__(
        self,
        db_path: str | Path,
        warehouse: Any,
        read_only: bool = False,
    ) -> None:
        try:
            import duckdb
        except ImportError as e:  # 可选依赖缺失：显式报错，不静默降级
            raise RuntimeError(
                "DuckDB 未安装。请执行 `pip install duckdb`，"
                "或安装可选依赖 `pip install finhack-pro[data]`。"
            ) from e

        self.db_path = Path(db_path)
        self.warehouse = warehouse
        self.read_only = read_only
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.db_path), read_only=read_only)
        if not read_only:
            self.con.execute(_DDL)
        logger.info(
            "DuckDB 查询层初始化: path={}, read_only={}", self.db_path, read_only
        )

    # ------------------------------------------------------------------
    # 同步（唯一写入口）
    # ------------------------------------------------------------------

    def sync(
        self,
        symbols: Optional[Sequence[str]] = None,
        freq: str = "daily",
        force: bool = False,
    ) -> SyncReport:
        """把仓库数据同步进 bars 表

        增量判据：仓库覆盖度索引的 ``rows`` 与 ``end`` 与上次同步状态一致即跳过。
        这是保守判据 —— 仓库一旦被 ``overwrite=True`` 改写但行数与末日不变，
        不会被检测到；此时须显式 ``force=True`` 重建。

        Args:
            symbols: 只同步指定标的；None 时同步仓库中该 freq 的全部标的
            freq: 频率分区
            force: 忽略同步状态，全量重写指定标的

        Returns:
            SyncReport。调用方应检查 ``report.ok``。
        """
        import time

        started = time.time()
        if self.read_only:
            raise RuntimeError("只读连接不能执行 sync()")

        want = list(symbols) if symbols is not None else self.warehouse.symbols(freq)
        coverage = self.warehouse.coverage(freq)
        state = self._load_sync_state(freq)

        report = SyncReport(freq=freq, requested=len(want))
        for sym in want:
            info = coverage.get(sym)
            if not info:
                # 请求了仓库里没有的标的：显式记录，不静默忽略
                report.missing_in_warehouse.append(sym)
                continue

            rows = int(info["rows"])
            last_date = str(info["end"])
            prev = state.get(sym)
            if (
                not force
                and prev
                and int(prev["rows"]) == rows
                and str(prev["last_date"]) == last_date
            ):
                report.skipped_unchanged += 1
                continue

            try:
                df = self.warehouse.get(sym, freq=freq)
                if df.empty:
                    report.empty_frames.append(sym)
                    continue
                framed = self._frame(sym, freq, df)
                self._replace_symbol(sym, freq, framed, last_date)
            except Exception as e:  # 单标的失败不中断整批，但必须留痕
                report.errors[sym] = f"{type(e).__name__}: {e}"
                continue

            report.upserted += 1
            report.rows_written += len(framed)

        report.elapsed_sec = round(time.time() - started, 2)
        logger.info(report.summary())
        if not report.ok:
            for sym, reason in list(report.errors.items())[:10]:
                logger.error("  同步失败 {}: {}", sym, reason)
            if report.missing_in_warehouse:
                logger.error("  仓库缺失标的: {}", report.missing_in_warehouse[:10])
        return report

    @staticmethod
    def _frame(symbol: str, freq: str, df: pd.DataFrame) -> pd.DataFrame:
        """仓库 DataFrame → bars 表固定 schema。缺核心列即真实错误，不补零。"""
        missing = [c for c in ("date", *CORE_NUMERIC) if c not in df.columns]
        if missing:
            raise ValueError(f"标的数据缺核心列 {missing}，拒绝同步")

        out = pd.DataFrame(index=df.index)
        out["symbol"] = symbol
        out["freq"] = freq
        out["date"] = pd.to_datetime(df["date"]).dt.date
        for col in CORE_NUMERIC:
            out[col] = pd.to_numeric(df[col], errors="coerce")
        for col in OPTIONAL_NUMERIC:
            # 缺失列填 NA（→ SQL NULL），不是 0
            out[col] = (
                pd.to_numeric(df[col], errors="coerce")
                if col in df.columns
                else pd.NA
            )
        return out[list(BARS_COLUMNS)]

    def _replace_symbol(
        self, symbol: str, freq: str, framed: pd.DataFrame, last_date: str
    ) -> None:
        """单标的原子替换（DELETE + INSERT + 状态更新在同一事务内）"""
        con = self.con
        con.execute("BEGIN TRANSACTION")
        try:
            con.execute("DELETE FROM bars WHERE symbol = ? AND freq = ?", [symbol, freq])
            con.register("_stage", framed)
            try:
                cols = ", ".join(BARS_COLUMNS)
                con.execute(f"INSERT INTO bars ({cols}) SELECT {cols} FROM _stage")
            finally:
                con.unregister("_stage")
            con.execute(
                "DELETE FROM sync_state WHERE symbol = ? AND freq = ?", [symbol, freq]
            )
            con.execute(
                "INSERT INTO sync_state VALUES (?, ?, ?, ?, ?)",
                [symbol, freq, len(framed), last_date, datetime.now()],
            )
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

    def _load_sync_state(self, freq: str) -> Dict[str, Dict[str, Any]]:
        try:
            rows = self.con.execute(
                "SELECT symbol, rows, last_date FROM sync_state WHERE freq = ?", [freq]
            ).fetchall()
        except Exception as e:
            # 表不存在（只读连接到旧库）：按"无状态"处理，退化为全量同步
            logger.warning("同步状态读取失败（将全量同步）: {}", e)
            return {}
        return {r[0]: {"rows": r[1], "last_date": r[2]} for r in rows}

    # ------------------------------------------------------------------
    # 查询 API
    # ------------------------------------------------------------------

    def query(self, sql: str, params: Optional[Sequence[Any]] = None) -> pd.DataFrame:
        """执行只读 SQL，返回 DataFrame。写入请走 sync()。"""
        upper = sql.lstrip().upper()
        if upper.startswith(("INSERT", "UPDATE", "DELETE", "DROP", "CREATE", "ALTER")):
            raise ValueError("query() 仅接受只读 SQL；写入请用 sync()")
        return self.con.execute(sql, list(params or [])).fetchdf()

    def load(
        self,
        symbols: Optional[Sequence[str]] = None,
        start: str = "",
        end: str = "",
        freq: str = "daily",
    ) -> Dict[str, pd.DataFrame]:
        """按标的批量取数，返回 {symbol: DataFrame}（与 warehouse.get 口径一致）

        区间为闭区间 [start, end]（与 ``MarketWarehouse.get`` 的半开实现等价：
        end 当天日线 bar 会保留，分钟 bar 的当天时段也完整保留）。
        返回 DataFrame 的 ``date`` 统一为 pandas datetime，便于直接喂给
        screening / backtest。
        """
        sql = "SELECT * FROM bars WHERE freq = ?"
        args: List[Any] = [freq]
        if start:
            sql += " AND date >= CAST(? AS DATE)"
            args.append(start)
        if end:
            sql += " AND date < CAST(? AS DATE) + INTERVAL 1 DAY"
            args.append(end)
        if symbols is not None:
            wanted = list(symbols)
            if not wanted:
                return {}
            sql += f" AND symbol IN ({', '.join('?' for _ in wanted)})"
            args.extend(wanted)

        all_df = self.con.execute(sql, args).fetchdf()
        if all_df.empty:
            return {}
        all_df["date"] = pd.to_datetime(all_df["date"])
        out: Dict[str, pd.DataFrame] = {}
        for sym, group in all_df.groupby("symbol", sort=False):
            frame = group.drop(columns=["symbol", "freq"]).sort_values("date")
            # 可选列全为 NULL 时剔掉，避免下游误以为该字段有效
            frame = frame.dropna(axis=1, how="all")
            out[str(sym)] = frame.reset_index(drop=True)
        return out

    def symbols(self, freq: str = "daily") -> List[str]:
        rows = self.con.execute(
            "SELECT DISTINCT symbol FROM bars WHERE freq = ? ORDER BY symbol", [freq]
        ).fetchall()
        return [r[0] for r in rows]

    def date_range(self, freq: str = "daily") -> Dict[str, Optional[str]]:
        row = self.con.execute(
            "SELECT MIN(date), MAX(date), COUNT(*) FROM bars WHERE freq = ?", [freq]
        ).fetchone()
        return {
            "start": str(row[0]) if row and row[0] is not None else None,
            "end": str(row[1]) if row and row[1] is not None else None,
            "rows": int(row[2]) if row else 0,
        }

    def stats(self, freq: str = "daily") -> Dict[str, Any]:
        rng = self.date_range(freq)
        return {
            "freq": freq,
            "db_path": str(self.db_path),
            "symbol_count": len(self.symbols(freq)),
            **rng,
            "file_size_mb": (
                round(self.db_path.stat().st_size / 1024 / 1024, 2)
                if self.db_path.exists()
                else 0.0
            ),
        }

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> DuckDBStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = ["DuckDBStore", "SyncReport", "BARS_COLUMNS"]
