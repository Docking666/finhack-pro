"""stockdb 在线数据源（MCP）测试。

用 httpx.MockTransport 模拟 MCP 响应，覆盖三件必须成立的事：
    1. 正常返回能规整成仓库列布局（date/open/high/low/close/volume）
    2. 未验证时抛 StockDBNotVerified（而不是空表或超时重试）
    3. 缺关键列时显式失败，不伪造行情
"""

from __future__ import annotations

import json

import httpx
import pandas as pd
import pytest

from finhack_pro.data.stockdb_online import (
    StockDBMCPClient,
    StockDBNotVerified,
    StockDBOnlineDataSource,
    StockDBOnlineError,
    _normalize_daily,
)


def _mcp_envelope(text: str, status: int = 200) -> httpx.Response:
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": text}], "isError": False},
    }
    return httpx.Response(status, json=body)


def _source_with(handler) -> StockDBOnlineDataSource:
    return StockDBOnlineDataSource(
        adjust="", transport=httpx.MockTransport(handler)
    )


class TestHappyPath:
    def test_daily_records_are_normalized(self):
        records = [
            {"date": "20240102", "code": "000001", "open": 10.0, "high": 10.5,
             "low": 9.8, "close": 10.2, "volume": 1e6, "amount": 1e7},
            {"date": "20240103", "code": "000001", "open": 10.2, "high": 10.8,
             "low": 10.1, "close": 10.6, "volume": 1.2e6, "amount": 1.2e7},
        ]
        src = _source_with(lambda req: _mcp_envelope(str(records)))

        df = src.get_daily("000001", "2024-01-02", "2024-01-03")

        assert list(df.columns)[:6] == ["date", "open", "high", "low", "close", "volume"]
        assert len(df) == 2
        assert df["date"].is_monotonic_increasing
        assert df["close"].iloc[-1] == pytest.approx(10.6)

    def test_chinese_columns_are_mapped(self):
        records = [{"日期": "2024-01-02", "开盘": 1, "最高": 2, "最低": 0.5, "收盘": 1.5, "成交量": 100}]
        src = _source_with(lambda req: _mcp_envelope(str(records)))

        df = src.get_daily("000001", "", "")
        assert df["close"].iloc[0] == pytest.approx(1.5)

    def test_sorted_and_deduped(self):
        records = [
            {"date": "20240103", "open": 1, "high": 1, "low": 1, "close": 3, "volume": 1},
            {"date": "20240102", "open": 1, "high": 1, "low": 1, "close": 2, "volume": 1},
            {"date": "20240103", "open": 1, "high": 1, "low": 1, "close": 4, "volume": 1},
        ]
        src = _source_with(lambda req: _mcp_envelope(str(records)))

        df = src.get_daily("000001", "", "")
        assert df["close"].tolist() == [2, 4]   # 重复日期保留最后一条

    def test_request_carries_raw_adjust_by_default(self):
        """仓库存不复权价，所以默认 fq=None；只有显式要 qfq 才折算。"""
        seen = {}

        def handler(req: httpx.Request) -> httpx.Response:
            seen.update(json.loads(req.content))
            return _mcp_envelope("[]")

        _source_with(handler).get_daily("000001", "2024-01-01", "2024-02-01")
        args = seen["params"]["arguments"]
        assert args["fq"] is None
        assert args["frequency"] == "1d"
        assert args["start"] == "20240101"

    def test_qfq_adjust_is_forwarded(self):
        seen = {}

        def handler(req: httpx.Request) -> httpx.Response:
            seen.update(json.loads(req.content))
            return _mcp_envelope("[]")

        src = StockDBOnlineDataSource(adjust="qfq", transport=httpx.MockTransport(handler))
        src.get_daily("000001", "", "")
        assert seen["params"]["arguments"]["fq"] == "qfq"


class TestVerification:
    def test_not_verified_raises_dedicated_error(self):
        src = _source_with(
            lambda req: _mcp_envelope("{'error': '请打开主程序stockdb 完成验证并继续使用'}")
        )
        with pytest.raises(StockDBNotVerified, match="验证"):
            src.get_daily("000001", "", "")

    def test_other_business_error_is_generic(self):
        src = _source_with(lambda req: _mcp_envelope("{'error': '代码不存在'}"))
        with pytest.raises(StockDBOnlineError) as ei:
            src.get_daily("999999", "", "")
        assert not isinstance(ei.value, StockDBNotVerified)


class TestFailLoud:
    def test_missing_ohlc_columns_raises(self):
        src = _source_with(
            lambda req: _mcp_envelope(str([{"date": "20240102", "close": 1.0}]))
        )
        with pytest.raises(StockDBOnlineError, match="缺少"):
            src.get_daily("000001", "", "")

    def test_empty_result_is_empty_frame(self):
        src = _source_with(lambda req: _mcp_envelope("[]"))
        assert src.get_daily("000001", "", "").empty

    def test_http_error_wrapped(self):
        src = _source_with(lambda req: httpx.Response(502))
        with pytest.raises(StockDBOnlineError, match="不可达"):
            src.get_daily("000001", "", "")

    def test_garbage_payload_raises(self):
        src = _source_with(lambda req: _mcp_envelope("not-a-payload"))
        with pytest.raises(StockDBOnlineError):
            src.get_daily("000001", "", "")


class TestNormalizeHelper:
    def test_volume_defaults_to_zero_when_missing(self):
        """缺成交量会让停牌判定/流动性上限失效，宁可补 0 也不留 NaN。"""
        df = pd.DataFrame({"date": ["2024-01-02"], "open": [1], "high": [1],
                           "low": [1], "close": [1]})
        out = _normalize_daily(df, "000001")
        assert out["volume"].iloc[0] == 0.0


class TestClient:
    def test_uses_dotted_ip_default(self):
        """上游的 1783355894 是整数形式 IPv4，Python 解析不了，默认必须是点分。"""
        client = StockDBMCPClient()
        assert "106.75.217.246" in client.url
        client.close()

    def test_symbols_from_index(self):
        payload = {
            "columns": ["display_name", "start_date"],
            "index": ["000001", "600519"],
            "data": [["平安银行", "1991-04-03"], ["贵州茅台", "2001-08-27"]],
        }
        src = _source_with(lambda req: _mcp_envelope(str(payload)))
        assert src.get_symbols() == ["000001", "600519"]
