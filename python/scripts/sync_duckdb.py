#!/usr/bin/env python3
"""把 MarketWarehouse 事实库同步进 DuckDB 查询层

链路：free-stockdb 引擎 → (import_free_stockdb.py) → MarketWarehouse
      → (本脚本) → DuckDB → 选股 / 回测按 SQL 读取

**落盘约束**：仓库与 DuckDB 路径一律由 ``FINHACK_DATA__DATA_ROOT`` 派生，
未配置时 ``require_data_root()`` 直接报错，不回退 cwd 相对路径写进系统盘。

Usage:
    cd python
    python scripts/sync_duckdb.py --stats                 # 只看当前库状态
    python scripts/sync_duckdb.py --freq daily            # 增量同步全部标的
    python scripts/sync_duckdb.py --symbols 600519,000001
    python scripts/sync_duckdb.py --force                 # 从仓库全量重建
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from finhack_pro.config import get_config, require_data_root, reset_config  # noqa: E402
from finhack_pro.utils.logger import setup_logger  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MarketWarehouse -> DuckDB 查询层同步工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default="", help="配置文件路径")
    parser.add_argument("--warehouse-dir", default="", help="覆盖仓库目录")
    parser.add_argument("--db", default="", help="覆盖 DuckDB 文件路径")
    parser.add_argument("--symbols", default="", help="只同步指定标的（逗号分隔）")
    parser.add_argument("--freq", default="daily", help="频率分区（默认 daily）")
    parser.add_argument("--force", action="store_true", help="忽略同步状态，全量重写")
    parser.add_argument("--stats", action="store_true", help="只打印库状态，不同步")
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logger(log_level=args.log_level)

    from finhack_pro.data.duckdb_store import DuckDBStore
    from finhack_pro.data.warehouse import MarketWarehouse

    reset_config()
    config = get_config(args.config or None)
    require_data_root()  # 落盘前强制校验：绝不让数据写进系统盘

    warehouse_dir = args.warehouse_dir or config.data.warehouse_dir
    db_path = args.db or config.data.duckdb_path
    if not db_path:
        raise RuntimeError("DuckDB 路径未配置（data.duckdb_path / FINHACK_DATA__DATA_ROOT）")

    warehouse = MarketWarehouse(warehouse_dir, backend=config.data.warehouse_backend)
    with DuckDBStore(db_path, warehouse) as store:
        if args.stats:
            print(json.dumps(store.stats(args.freq), ensure_ascii=False, indent=2))
            return 0

        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] or None
        report = store.sync(symbols=symbols, freq=args.freq, force=args.force)
        print(report.summary())
        print(json.dumps(store.stats(args.freq), ensure_ascii=False, indent=2))
        if not report.ok:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
