"""DuckDB 查询层回归测试

覆盖四条不变量：
  1. 事实源边界：只从 MarketWarehouse 读，缺失字段填 NULL 而非 0
  2. 同步幂等：仓库未变时跳过；force=True 可重建
  3. 增量可捕获：仓库新增 bar 后同步状态失效，必须重写
  4. 失败显式化：仓库缺标的 / 空数据 / 写 SQL 都不得静默通过

测试用确定性合成 OHLCV（口径同 test_data_warehouse._make_ohlcv），
仅用于验证数据管道，不参与任何生产取数。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finhack_pro.data.duckdb_store import DuckDBStore
from finhack_pro.data.warehouse import MarketWarehouse

pytest.importorskip("duckdb", reason="需要可选依赖 duckdb（finhack-pro[data]）")


def _make_ohlcv(start: str = "2024-01-02", n: int = 20, seed: int = 7, price: float = 10.0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n)
    close = np.maximum(price + np.cumsum(rng.normal(0, 0.1, n)), 0.5)
    high = close + np.abs(rng.normal(0, 0.05, n))
    low = close - np.abs(rng.normal(0, 0.05, n))
    return pd.DataFrame(
        {
            "date": dates,
            "open": (high + low) / 2,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        }
    )


@pytest.fixture
def warehouse(tmp_path):
    # 固定 csv 后端，脱离 pyarrow 独立验证；不影响被测逻辑
    return MarketWarehouse(tmp_path / "wh", backend="csv")


@pytest.fixture
def seeded(warehouse):
    warehouse.put("600519", _make_ohlcv(n=20, seed=7))
    warehouse.put("000001", _make_ohlcv(n=20, seed=11, price=8.0))
    return warehouse


@pytest.fixture
def store(tmp_path, warehouse):
    s = DuckDBStore(tmp_path / "market.duckdb", warehouse)
    yield s
    s.close()


# ============================================================================
# 建表 / 首次同步
# ============================================================================


def test_sync_writes_all_symbols_and_rows(store, seeded):
    report = store.sync(freq="daily")

    assert report.ok, report.summary()
    assert report.requested == 2
    assert report.upserted == 2
    assert report.rows_written == 40
    assert sorted(store.symbols()) == ["000001", "600519"]
    assert store.date_range()["rows"] == 40
    assert store.stats()["symbol_count"] == 2


def test_optional_columns_are_null_not_zero(store, warehouse):
    """仓库没有 amount 列时，DuckDB 里必须是 NULL —— 0 会把"无数据"画成"零成交"。"""
    warehouse.put("600519", _make_ohlcv(n=10))
    store.sync()

    rows = store.query(
        "SELECT COUNT(*) AS n, COUNT(amount) AS has_amount FROM bars"
    )
    assert rows.iloc[0]["n"] == 10
    assert rows.iloc[0]["has_amount"] == 0


def test_core_column_missing_rejects_sync(store, warehouse, monkeypatch):
    """核心列缺失属真实数据损坏：必须进 errors，不得补零后入库。"""
    warehouse.put("600519", _make_ohlcv(n=5))
    broken = _make_ohlcv(n=5).drop(columns=["close"])
    monkeypatch.setattr(warehouse, "get", lambda *a, **kw: broken)

    report = store.sync(symbols=["600519"])
    assert not report.ok
    assert "600519" in report.errors
    assert "close" in report.errors["600519"]
    assert report.upserted == 0


# ============================================================================
# 幂等 / 增量
# ============================================================================


def test_second_sync_skips_unchanged(store, seeded):
    first = store.sync()
    second = store.sync()

    assert first.upserted == 2
    assert second.upserted == 0
    assert second.skipped_unchanged == 2
    assert second.ok
    assert store.date_range()["rows"] == 40


def test_force_rewrites_everything(store, seeded):
    store.sync()
    report = store.sync(force=True)

    assert report.upserted == 2
    assert report.skipped_unchanged == 0
    assert store.date_range()["rows"] == 40


def test_new_bars_in_warehouse_trigger_resync(store, warehouse):
    """仓库追加 bar 后 rows/end 变化，增量判据必须失效并重写。"""
    warehouse.put("600519", _make_ohlcv(n=10))
    store.sync()
    assert store.date_range()["rows"] == 10

    extended = pd.concat([_make_ohlcv(n=10), _make_ohlcv("2024-02-01", n=5)], ignore_index=True)
    warehouse.put("600519", extended)
    report = store.sync()

    assert report.upserted == 1
    assert store.date_range()["rows"] == 15


# ============================================================================
# 失败显式化
# ============================================================================


def test_missing_symbol_in_warehouse_is_reported(store, seeded):
    report = store.sync(symbols=["600519", "999999"])

    assert not report.ok
    assert report.missing_in_warehouse == ["999999"]
    assert report.upserted == 1


def test_query_rejects_write_sql(store, seeded):
    store.sync()
    with pytest.raises(ValueError, match="只读 SQL"):
        store.query("DELETE FROM bars")


def test_read_only_connection_cannot_sync(tmp_path, seeded):
    rw = DuckDBStore(tmp_path / "market.duckdb", seeded)
    rw.sync()
    rw.close()

    ro = DuckDBStore(tmp_path / "market.duckdb", seeded, read_only=True)
    try:
        with pytest.raises(RuntimeError, match="只读连接"):
            ro.sync()
    finally:
        ro.close()


# ============================================================================
# 查询口径
# ============================================================================


def test_load_returns_datetime_and_inclusive_end(store, warehouse):
    df = _make_ohlcv(n=10)
    warehouse.put("600519", df)
    store.sync()

    loaded = store.load(symbols=["600519"], start="2024-01-02", end="2024-01-05")
    assert list(loaded) == ["600519"]
    out = loaded["600519"]
    assert pd.api.types.is_datetime64_any_dtype(out["date"])
    assert out["date"].min() == pd.Timestamp("2024-01-02")
    # end 当天要保留（半开区间语义）
    assert out["date"].max() == pd.Timestamp("2024-01-05")
    assert "symbol" not in out.columns and "freq" not in out.columns
    assert out["date"].is_monotonic_increasing


def test_load_empty_symbols_returns_empty_dict(store, seeded):
    store.sync()
    assert store.load(symbols=[]) == {}


def test_query_cross_section(store, seeded):
    """横截面查询：这是引入 DuckDB 的核心收益。"""
    store.sync()
    df = store.query(
        "SELECT symbol, close FROM bars WHERE date = DATE '2024-01-02' ORDER BY symbol"
    )
    assert len(df) == 2
    assert set(df["symbol"]) == {"000001", "600519"}
