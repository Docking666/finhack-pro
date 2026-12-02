"""同步标的元数据（上市日 / 退市日）。

两个数据来源，默认走交易所公开数据（不依赖任何需要账号验证的接口）：

1. ``--source exchange``（默认）：沪深交易所退市名单
   - 沪：``stock_info_sh_delist`` → 公司代码/上市日期/暂停上市日期
   - 深：``stock_info_sz_delist("终止上市公司")`` → 证券代码/上市日期/终止上市日期
   - 在市清单：``stock_info_a_code_name``（无上市日，留空即可 —— universe 对
     "上市日未知"的标的一律保留，宁可多算不漏算）
2. ``--source mcp``：stockdb 在线 MCP ``get_all_securities``（含完整 start/end
   日期，但需账号验证；验证入口目前因滥用被上游暂停，故不是默认）

用法：
    python scripts/sync_symbol_meta.py                  # 交易所公开数据
    python scripts/sync_symbol_meta.py --show 2020-01-02
    python scripts/sync_symbol_meta.py --source mcp     # 需先完成账号验证
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402
import pandas as pd  # noqa: E402

from finhack_pro.config import get_config, require_data_root  # noqa: E402
from finhack_pro.data.symbol_meta import SymbolMetaStore  # noqa: E402
from finhack_pro.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

# 上游给的 MCP 地址是整数形式 IPv4（1783355894 == 106.75.217.246），
# Python 的 getaddrinfo 解析不了，故用点分地址。
MCP_URL = "http://106.75.217.246:7898/mcp"
OPEN_END = ("2200", "2100", "None", "NaT", "nan")


# ---------------------------------------------------------------------------
# 来源一：交易所公开数据
# ---------------------------------------------------------------------------
def _pick(df: pd.DataFrame, *names: str) -> str:
    for n in names:
        if n in df.columns:
            return n
    raise KeyError(f"缺少列 {names}，实际列: {list(df.columns)}")


def rows_from_exchange() -> List[Dict[str, Any]]:
    import akshare as ak

    rows: List[Dict[str, Any]] = []

    # 沪市退市
    try:
        sh = ak.stock_info_sh_delist()
        code_c, name_c = _pick(sh, "公司代码", "证券代码"), _pick(sh, "公司简称", "证券简称")
        list_c = _pick(sh, "上市日期")
        delist_c = _pick(sh, "暂停上市日期", "终止上市日期")
        for _, r in sh.iterrows():
            rows.append({
                "symbol": str(r[code_c]).zfill(6),
                "name": str(r[name_c]),
                "list_date": r[list_c],
                "delist_date": r[delist_c],
                "type": "stock",
            })
        logger.info(f"沪市退市 {len(sh)} 条")
    except Exception as e:
        logger.warning(f"沪市退市名单获取失败: {e}")

    # 深市退市
    try:
        sz = ak.stock_info_sz_delist(symbol="终止上市公司")
        code_c, name_c = _pick(sz, "证券代码", "公司代码"), _pick(sz, "证券简称", "公司简称")
        list_c = _pick(sz, "上市日期")
        delist_c = _pick(sz, "终止上市日期", "暂停上市日期")
        for _, r in sz.iterrows():
            rows.append({
                "symbol": str(r[code_c]).zfill(6),
                "name": str(r[name_c]),
                "list_date": r[list_c],
                "delist_date": r[delist_c],
                "type": "stock",
            })
        logger.info(f"深市退市 {len(sz)} 条")
    except Exception as e:
        logger.warning(f"深市退市名单获取失败: {e}")

    # 在市清单：必须带**上市日期**，否则 as_of 过滤失效 ——
    # 上市日未知会被 universe 一律保留，等于把 2023 年上市的票放进 2018 年的池子
    # （这正是要消除的未来信息）。交易所分市场接口都返回上市日期。
    live_sources = [
        ("沪市主板", lambda: ak.stock_info_sh_name_code(symbol="主板A股"),
         "证券代码", "证券简称", "上市日期"),
        ("沪市科创板", lambda: ak.stock_info_sh_name_code(symbol="科创板"),
         "证券代码", "证券简称", "上市日期"),
        ("深市A股", lambda: ak.stock_info_sz_name_code(symbol="A股列表"),
         "A股代码", "A股简称", "A股上市日期"),
        ("北交所", lambda: ak.stock_info_bj_name_code(),
         "证券代码", "证券简称", "上市日期"),
    ]
    live_total = 0
    for label, fetch, code_c, name_c, list_c in live_sources:
        try:
            live = fetch()
            for _, r in live.iterrows():
                rows.append({
                    "symbol": str(r[code_c]).zfill(6),
                    "name": str(r[name_c]),
                    "list_date": r[list_c],
                    "delist_date": "",
                    "type": "stock",
                })
            live_total += len(live)
            logger.info(f"{label} 在市 {len(live)} 条")
        except Exception as e:
            logger.warning(f"{label} 清单获取失败: {e}")

    logger.info(f"在市合计 {live_total} 条")
    return rows


# ---------------------------------------------------------------------------
# 来源二：stockdb 在线 MCP（需账号验证）
# ---------------------------------------------------------------------------
def _parse_payload(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def _call_tool(name: str, arguments: Dict[str, Any], url: str) -> Any:
    payload = {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    # trust_env=False：本机 HTTP 代理转发该端点会 502，直连正常
    with httpx.Client(timeout=60.0, trust_env=False) as client:
        resp = client.post(
            url, json=payload,
            headers={"Accept": "application/json, text/event-stream"},
        )
        resp.raise_for_status()
        body = resp.text
    if body.lstrip().startswith(("event:", "data:")):
        for line in body.splitlines():
            if line.startswith("data:"):
                body = line[5:].strip()
                break
    data = json.loads(body)
    content = (data.get("result") or {}).get("content") or []
    if not content:
        raise RuntimeError(f"MCP 返回无内容: {str(data)[:300]}")
    return _parse_payload(content[0].get("text", ""))


def rows_from_mcp(url: str, types: str) -> List[Dict[str, Any]]:
    value = _call_tool("stockdb_get_all_securities", {"types": [types]}, url)
    if isinstance(value, dict) and value.get("error"):
        raise RuntimeError(str(value["error"]))
    if isinstance(value, dict) and {"columns", "index", "data"} <= set(value):
        frame = pd.DataFrame(value["data"], index=value["index"], columns=value["columns"])
    elif isinstance(value, list):
        frame = pd.DataFrame(value)
        if "code" in frame.columns:
            frame = frame.set_index("code")
    else:
        raise RuntimeError(f"无法解析返回: {type(value).__name__}")

    rows: List[Dict[str, Any]] = []
    for code, r in frame.iterrows():
        end = str(r.get("end_date", "") or "").strip()
        if not end or end.startswith(OPEN_END):
            end = ""
        rows.append({
            "symbol": str(code).zfill(6),
            "name": str(r.get("display_name") or r.get("name") or ""),
            "list_date": r.get("start_date"),
            "delist_date": end,
            "type": str(r.get("type") or types),
        })
    return rows


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="同步标的元数据（上市/退市）")
    parser.add_argument("--source", default="exchange", choices=["exchange", "mcp"])
    parser.add_argument("--url", default=MCP_URL)
    parser.add_argument("--types", default="stock")
    parser.add_argument("--show", default="", help="同步后打印该日股票池大小")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--merge", action="store_true",
                        help="增量合并（默认全量替换，避免上一轮的陈旧记录残留）")
    args = parser.parse_args()

    require_data_root()
    root = Path(get_config().data.warehouse_dir)

    try:
        if args.source == "exchange":
            rows = rows_from_exchange()
        else:
            rows = rows_from_mcp(args.url, args.types)
    except Exception as e:
        logger.error(f"拉取失败: {e}")
        if "验证" in str(e):
            logger.error(
                "→ 在线 MCP 需先完成账号验证，而验证入口已被上游暂停；"
                "请改用默认的 --source exchange（走交易所公开数据）。"
            )
        return 1

    if not rows:
        logger.error("没有取到任何数据（两路都失败），未写入")
        return 1

    delisted = sum(
        1 for r in rows if str(r.get("delist_date") or "").startswith(("19", "20"))
    )
    logger.info(f"共 {len(rows)} 条；含退市日期 {delisted} 条")

    if args.dry_run:
        for r in rows[:5]:
            logger.info(f"  {r}")
        return 0

    store = SymbolMetaStore(root)
    store.load()
    n = store.upsert_many(rows) if args.merge else store.replace_all(rows)
    path = store.save()
    logger.info(f"已写入 {n} 条 -> {path}")

    if args.show:
        logger.info(f"{args.show} 股票池: {len(store.universe(args.show))} 只")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
