"""stockdb 在线数据源（MCP 通道）—— 可选数据源。

定位
----
`finhack_pro.data.free_stockdb` 走的是**本机** stockdb.exe（127.0.0.1:7899），
需要先同步全量数据。本模块走**在线 MCP**（默认 ``106.75.217.246:7898/mcp``），
不需要本地引擎，代价是：需要账号验证、有速率限制、且不承担批量历史 K 线。

因此它是 ``data.mode`` 的第三个选项（``online``），**不是默认**。

三个必须知道的约束（都来自上游文档与实测）
------------------------------------------
1. **地址是整数形式 IPv4**：上游给的 ``http://1783355894:7898/mcp``，
   ``1783355894 == 106.75.217.246``。curl 能解析，Python 的 ``getaddrinfo`` 不能，
   所以默认值写成点分地址。
2. **必须先验证**：未在 https://a.123128.xyz/verify 完成「机器ID + 微信昵称首字」
   验证时，``tools/call`` 会返回 ``{'error': '请打开主程序stockdb 完成验证并继续使用'}``。
   这里抛 :class:`StockDBNotVerified`，让上层能给出准确指引而不是重试到超时。
3. **不要走本机代理**：本机 HTTP 代理会把请求转成 502（上游公告也写着"开代理无法下载数据"），
   故 ``trust_env=False`` 直连。
"""

from __future__ import annotations

import ast
import json
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd

from finhack_pro.data.sources import BaseDataSource
from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)

#: 默认端点（点分地址，见模块文档第 1 条）
DEFAULT_MCP_URL = "http://106.75.217.246:7898/mcp"

#: 列名别名 -> 标准列
_ALIASES: Dict[str, tuple] = {
    "date": ("date", "datetime", "time", "trade_date", "day", "日期"),
    "open": ("open", "open_price", "开盘", "开盘价"),
    "high": ("high", "最高", "最高价"),
    "low": ("low", "最低", "最低价"),
    "close": ("close", "收盘", "收盘价"),
    "volume": ("volume", "vol", "成交量"),
    "amount": ("amount", "turnover", "成交额"),
    "pre_close": ("pre_close", "preclose", "prev_close", "昨收"),
}

CORE_COLUMNS = ("date", "open", "high", "low", "close", "volume")


class StockDBOnlineError(RuntimeError):
    """在线接口调用失败"""


class StockDBNotVerified(StockDBOnlineError):
    """尚未完成账号验证 —— 重试无意义，必须提示用户去验证。"""


def _parse_payload(text: str) -> Any:
    """MCP 返回的是 Python repr（单引号），不是严格 JSON。"""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return ast.literal_eval(text)


def _unwrap(value: Any) -> Any:
    """剥掉常见的包装层，拿到记录列表或二维表。

    注意：``{columns, index, data}`` 是 pandas 的 orient="split"，它的 ``data``
    是**二维矩阵**而不是记录列表，必须先整体识别，否则会被当成 records 展开。
    """
    if isinstance(value, dict):
        if {"columns", "index", "data"} <= set(value):
            return value
        for key in ("data", "rows", "list", "records", "result"):
            if key in value:
                inner = value.get(key)
                if isinstance(inner, (list, dict)):
                    return inner
    return value


def _to_frame(value: Any) -> pd.DataFrame:
    """把各种返回形态统一成 DataFrame。"""
    value = _unwrap(value)
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, dict):
        if {"columns", "index", "data"} <= set(value):
            return pd.DataFrame(value["data"], index=value["index"], columns=value["columns"])
        if all(isinstance(v, dict) for v in value.values()) and value:
            return pd.DataFrame.from_dict(value, orient="index")
    if isinstance(value, list):
        return pd.DataFrame(value)
    raise StockDBOnlineError(f"无法解析行情返回: {type(value).__name__}")


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower = {str(c).strip().lower(): c for c in df.columns}
    mapping: Dict[Any, str] = {}
    for std, aliases in _ALIASES.items():
        for alias in aliases:
            src = lower.get(alias.lower())
            if src is not None and std not in mapping.values():
                mapping[src] = std
                break
    return df.rename(columns=mapping)


def _normalize_daily(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """统一成仓库列布局；缺关键的 OHLC 列则视为失败（不伪造）。"""
    if df.empty:
        return df
    out = _rename_columns(df.copy())

    if "date" not in out.columns:
        raise StockDBOnlineError(f"{symbol} 返回缺少 date 列，实际列: {list(df.columns)[:8]}")
    missing = [c for c in ("open", "high", "low", "close") if c not in out.columns]
    if missing:
        raise StockDBOnlineError(
            f"{symbol} 返回缺少 {missing}，实际列: {list(df.columns)[:8]}"
        )

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"])
    for col in ("open", "high", "low", "close", "volume", "amount", "pre_close"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "volume" not in out.columns:
        # 成交量缺失会让"停牌判定/流动性上限"失效，宁可显式补 0 也不留 NaN
        out["volume"] = 0.0

    keep = [c for c in CORE_COLUMNS if c in out.columns]
    keep += [c for c in ("amount", "pre_close") if c in out.columns]
    keep += [c for c in out.columns if c not in keep]
    out = out[keep].drop_duplicates(subset="date", keep="last")
    return out.sort_values("date").reset_index(drop=True)


class StockDBMCPClient:
    """极简 MCP JSON-RPC 客户端（只用到 tools/call）。"""

    def __init__(
        self,
        url: str = DEFAULT_MCP_URL,
        timeout: float = 30.0,
        transport: Optional[Any] = None,
    ) -> None:
        self.url = url
        self._client = httpx.Client(
            timeout=timeout,
            # 见模块文档第 3 条：走本机代理会被 502
            trust_env=False,
            transport=transport,
        )

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    def call(self, tool: str, arguments: Dict[str, Any]) -> Any:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }
        try:
            resp = self._client.post(
                self.url,
                json=payload,
                headers={"Accept": "application/json, text/event-stream"},
            )
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise StockDBOnlineError(f"在线接口不可达: {e}") from e

        body = resp.text
        if body.lstrip().startswith(("event:", "data:")):
            for line in body.splitlines():
                if line.startswith("data:"):
                    body = line[5:].strip()
                    break
        try:
            envelope = json.loads(body)
        except json.JSONDecodeError as e:
            raise StockDBOnlineError(f"响应不是 JSON: {body[:200]}") from e

        content = (envelope.get("result") or {}).get("content") or []
        if not content:
            raise StockDBOnlineError(f"响应无 content: {str(envelope)[:200]}")
        text = content[0].get("text", "")
        try:
            value = _parse_payload(text)
        except (ValueError, SyntaxError) as e:
            raise StockDBOnlineError(f"无法解析 content: {text[:200]}") from e

        if isinstance(value, dict) and value.get("error"):
            msg = str(value["error"])
            if "验证" in msg or "verify" in msg.lower():
                raise StockDBNotVerified(
                    "stockdb 在线接口未授权：请先在 "
                    "https://a.123128.xyz/verify 完成「机器ID + 微信昵称首字」验证"
                )
            raise StockDBOnlineError(msg)
        return value


class StockDBOnlineDataSource(BaseDataSource):
    """stockdb 在线 MCP 数据源（可选，需账号验证）"""

    name = "stockdb_online"

    #: 未验证/参数错误都是确定性失败，重试只是浪费
    retryable = False

    def __init__(self, adjust: str = "", **params: Any) -> None:
        super().__init__(adjust=adjust, **params)
        self._url = (
            params.get("stockdb_online_url")
            or params.get("url")
            or DEFAULT_MCP_URL
        )
        self._timeout = float(params.get("stockdb_online_timeout", 30.0))
        self._transport = params.get("transport")  # 测试注入
        self._client: Optional[StockDBMCPClient] = None

    # ------------------------------------------------------------------
    def _mcp(self) -> StockDBMCPClient:
        if self._client is None:
            self._client = StockDBMCPClient(
                url=self._url, timeout=self._timeout, transport=self._transport
            )
        return self._client

    def _fq(self) -> Any:
        """仓库口径是不复权原始价；只有调用方显式要 qfq/hfq 时才折算。"""
        adj = (self.adjust or "").strip().lower()
        return adj if adj in ("qfq", "hfq") else None

    # ------------------------------------------------------------------
    def get_daily(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        args = {
            "code": symbol,
            "frequency": "1d",
            "desc": False,
            "as_df": False,
            "fq": self._fq(),
        }
        if start_date:
            args["start"] = str(start_date).replace("-", "")[:8]
        if end_date:
            args["end"] = str(end_date).replace("-", "")[:8]

        raw = self._mcp().call("stockdb_get_data", args)
        return _normalize_daily(_to_frame(raw), symbol)

    def get_symbols(self) -> List[str]:
        """全部标的代码（未验证时抛异常，不返回空列表冒充成功）。"""
        raw = self._mcp().call("stockdb_get_all_securities", {"types": ["stock"]})
        df = _to_frame(raw)
        if df.empty:
            return []
        if df.index.name or not df.index.equals(pd.RangeIndex(len(df))):
            return sorted(str(i).zfill(6) for i in df.index)
        col = next((c for c in df.columns if str(c).lower() in ("code", "symbol")), None)
        if col is None:
            return []
        return sorted(str(v).zfill(6) for v in df[col])

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


__all__ = [
    "StockDBOnlineDataSource",
    "StockDBMCPClient",
    "StockDBOnlineError",
    "StockDBNotVerified",
    "DEFAULT_MCP_URL",
]
