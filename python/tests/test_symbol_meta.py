"""标的元数据（上市 / 退市）测试。

这是幸存者偏差闭环的关键一层：只有拿到真实 delist_date，才能把
"2019 年退市、当年在市"的票放回 2018 年的候选池，同时把"2023 年才上市"的
票挡在 2020 年之外。
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from finhack_pro.data.symbol_meta import SymbolMetaStore
from finhack_pro.data.warehouse import MarketWarehouse


def _bars(start: str, end: str, price: float = 10.0) -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    n = len(dates)
    return pd.DataFrame({
        "date": dates,
        "open": [price] * n, "high": [price] * n,
        "low": [price] * n, "close": [price] * n,
        "volume": [1e6] * n,
    })


@pytest.fixture()
def store(tmp_path) -> SymbolMetaStore:
    s = SymbolMetaStore(tmp_path)
    s.upsert_many([
        {"symbol": "000001", "name": "平安银行", "list_date": "19910403"},
        {"symbol": "600519", "name": "贵州茅台", "list_date": "20010827"},
        {"symbol": "300999", "name": "金龙鱼", "list_date": "20201015"},
        # 已退市：2015 上市，2019 退市 —— 2018 年应当在市
        {"symbol": "000033", "name": "新都退", "list_date": "19940101", "delist_date": "20190709"},
    ])
    s.save()
    return s


class TestPersistence:
    def test_roundtrip(self, store, tmp_path):
        again = SymbolMetaStore(tmp_path).load()
        assert len(again) == 4
        assert again.get("600519").list_date == "2001-08-27"
        assert again.get("000033").delist_date == "2019-07-09"

    def test_normalizes_date_formats(self, tmp_path):
        s = SymbolMetaStore(tmp_path)
        s.upsert_many([
            {"symbol": "A", "list_date": 20200102},
            {"symbol": "B", "list_date": "2020/03/04"},
            {"symbol": "C", "list_date": pd.Timestamp("2020-05-06")},
            {"symbol": "D", "list_date": None},
        ])
        assert s.get("A").list_date == "2020-01-02"
        assert s.get("B").list_date == "2020-03-04"
        assert s.get("C").list_date == "2020-05-06"
        assert s.get("D").list_date == ""

    def test_missing_file_is_not_an_error(self, tmp_path):
        s = SymbolMetaStore(tmp_path / "nope")
        assert s.available() is False
        assert len(s) == 0

    def test_corrupt_file_degrades(self, tmp_path):
        (tmp_path / "_symbol_meta.json").write_text("{not json", encoding="utf-8")
        s = SymbolMetaStore(tmp_path)
        assert s.available() is False


class TestUniverse:
    def test_excludes_not_yet_listed(self, store):
        # 2020-06 时 300999（2020-10 上市）还不存在
        pool = store.universe("2020-06-01")
        assert "300999" not in pool
        assert "000001" in pool

    def test_includes_delisted_at_the_time(self, store):
        """关键：2018 年时 000033 仍在市，必须进池 —— 覆盖区间法做不到这点。"""
        assert "000033" in store.universe("2018-06-01")

    def test_excludes_after_delist(self, store):
        assert "000033" not in store.universe("2020-06-01")

    def test_delist_day_itself_is_excluded(self, store):
        """退市日当天视为已不在市（保守）。"""
        assert "000033" not in store.universe("2019-07-09")

    def test_unknown_list_date_is_kept(self, tmp_path):
        """上市日未知时保留：宁可多算，也不能因为缺一条元数据就漏掉整只票。"""
        s = SymbolMetaStore(tmp_path)
        s.upsert_many([{"symbol": "X"}])
        assert s.universe("2020-01-01") == ["X"]

    def test_empty_as_of_returns_all(self, store):
        assert len(store.universe("")) == 4


class TestWarehouseIntegration:
    def test_warehouse_uses_meta_when_present(self, tmp_path):
        wh = MarketWarehouse(tmp_path / "wh")
        wh.put("000001", _bars("2018-01-02", "2024-12-31"))
        wh.put("300999", _bars("2020-10-15", "2024-12-31"))

        meta = wh.symbol_meta()
        meta.upsert_many([
            {"symbol": "000001", "list_date": "1991-04-03"},
            {"symbol": "300999", "list_date": "2020-10-15"},
            {"symbol": "000033", "list_date": "1994-01-01", "delist_date": "2019-07-09"},
        ])
        meta.save()

        pool = wh.universe("2018-06-01")
        assert "000001" in pool
        assert "300999" not in pool
        # 退市股从未入库，但元数据让它重新出现在历史池里 —— 这才是闭环
        assert "000033" in pool

        stats = wh.universe_stats("2018-06-01")
        assert stats["source"] == "symbol_meta"
        assert stats["delisted_never_ingested_risk"] is False

    def test_warehouse_falls_back_without_meta(self, tmp_path):
        wh = MarketWarehouse(tmp_path / "wh2")
        wh.put("000001", _bars("2018-01-02", "2024-12-31"))

        stats = wh.universe_stats("2020-01-02")
        assert stats["source"] != "symbol_meta"
        assert stats["delisted_never_ingested_risk"] is True


class TestSyncPayloadShape:
    def test_rows_from_mcp_shape(self, tmp_path):
        """把 get_all_securities 的返回（index=代码, columns 含 start_date/end_date）
        转成 upsert_many 可吃的结构。"""
        frame = pd.DataFrame(
            {
                "display_name": ["平安银行", "新都退"],
                "name": ["PAYH", "XD"],
                "start_date": ["1991-04-03", "1994-01-01"],
                "end_date": ["2200-01-01", "2019-07-09"],
                "type": ["stock", "stock"],
            },
            index=["000001", "000033"],
        )
        rows = []
        for code, row in frame.iterrows():
            end = str(row["end_date"])
            rows.append({
                "symbol": str(code),
                "name": row["display_name"],
                "list_date": row["start_date"],
                # 2200-01-01 是 JoinQuant 约定的"未退市"
                "delist_date": "" if end.startswith("2200") else end,
                "type": row["type"],
            })

        s = SymbolMetaStore(tmp_path)
        assert s.upsert_many(rows) == 2
        assert s.get("000001").delist_date == ""
        assert s.get("000033").delist_date == "2019-07-09"


class TestReplaceAll:
    def test_replace_drops_stale_entries(self, tmp_path):
        """全量刷新必须清掉上一轮的陈旧记录。

        实测踩过：第一版用无上市日期的清单写入 5582 条，第二版换成带日期的
        交易所接口后，那批"上市日为空"的旧记录仍留在文件里；而 universe 对
        空上市日是一律保留的，导致 2018 年的池子凭空多出 357 只。
        """
        s = SymbolMetaStore(tmp_path)
        s.replace_all([
            {"symbol": "000001", "list_date": ""},          # 旧数据：无日期
            {"symbol": "STALE", "list_date": ""},
        ])
        s.save()

        again = SymbolMetaStore(tmp_path).load()
        n = again.replace_all([{"symbol": "000001", "list_date": "19910403"}])

        assert n == 1
        assert len(again) == 1
        assert again.get("STALE") is None
        assert again.get("000001").list_date == "1991-04-03"
