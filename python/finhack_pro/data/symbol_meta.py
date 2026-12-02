"""标的元数据（上市日 / 退市日）—— 历史股票池的权威来源。

为什么需要独立一层
------------------
`warehouse.universe()` 目前只能用**覆盖区间**近似判断"某日是否在市"：
`coverage.start` 是"仓库里第一根 bar"，不是真实上市日；而**从未被采集过的退市股**
根本不在仓库里，任何过滤都救不回来（`delisted_never_ingested_risk` 恒为 True）。

stockdb 在线接口的 ``get_all_securities`` 恰好返回每只标的的
``start_date`` / ``end_date``（上市/退市），这是唯一能真正闭环的数据源。
本模块只负责"存 + 查"，取数由 ``scripts/sync_symbol_meta.py`` 完成，
两者解耦：没有元数据时系统自动回退到覆盖区间近似，不会因为缺文件而报错。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)

META_FILENAME = "_symbol_meta.json"


def _norm_date(value: Any) -> str:
    """把 20200102 / Timestamp / '2020-01-02' 统一成 YYYY-MM-DD；无法解析返回 ''。"""
    if value is None:
        return ""
    s = str(value).strip()
    if not s or s.lower() in ("none", "nan", "nat"):
        return ""
    digits = s.replace("-", "").replace("/", "")[:8]
    if len(digits) == 8 and digits.isdigit():
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"
    return ""


@dataclass
class SymbolMeta:
    """单只标的的元数据"""

    symbol: str
    name: str = ""
    list_date: str = ""     # 上市日 YYYY-MM-DD；空=未知
    delist_date: str = ""   # 退市日；空=在市
    type: str = "stock"

    @property
    def is_delisted(self) -> bool:
        return bool(self.delist_date)


class SymbolMetaStore:
    """标的元数据仓库（JSON 落盘，几千行量级，无需数据库）"""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.path = self.root / META_FILENAME
        self._items: Dict[str, SymbolMeta] = {}
        self._loaded = False
        self.updated_at: str = ""

    # ------------------------------------------------------------------
    # 读写
    # ------------------------------------------------------------------
    def load(self, force: bool = False) -> "SymbolMetaStore":
        if self._loaded and not force:
            return self
        self._items = {}
        self._loaded = True
        if not self.path.exists():
            return self
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"标的元数据读取失败，按缺失处理: {e}")
            return self
        for sym, item in (raw.get("symbols") or {}).items():
            self._items[sym] = SymbolMeta(
                symbol=sym,
                name=item.get("name", ""),
                list_date=_norm_date(item.get("list_date")),
                delist_date=_norm_date(item.get("delist_date")),
                type=item.get("type", "stock"),
            )
        self.updated_at = raw.get("updated_at", "")
        return self

    def save(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "count": len(self._items),
            "symbols": {s: asdict(m) for s, m in sorted(self._items.items())},
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        self.updated_at = payload["updated_at"]
        self._loaded = True
        return self.path

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def upsert_many(self, rows: Iterable[Dict[str, Any]]) -> int:
        """批量写入。rows 每项需含 symbol，可选 name/list_date/delist_date/type。"""
        # 必须先 load：否则首次写入后任何 get/universe 都会触发一次磁盘加载，
        # 把刚写进内存的条目清空（表现为"写完就查不到"）。
        self.load()
        n = 0
        for row in rows:
            sym = str(row.get("symbol") or "").strip()
            if not sym:
                continue
            self._items[sym] = SymbolMeta(
                symbol=sym,
                name=str(row.get("name") or ""),
                list_date=_norm_date(row.get("list_date")),
                delist_date=_norm_date(row.get("delist_date")),
                type=str(row.get("type") or "stock"),
            )
            n += 1
        return n

    def replace_all(self, rows: Iterable[Dict[str, Any]]) -> int:
        """全量替换（用于整表刷新）。

        为什么需要：增量 upsert 会把上一轮写入、这一轮没再出现的标的留在文件里。
        实测踩过 —— 第一版用 ``stock_info_a_code_name``（无上市日期）写入 5582 条，
        第二版换成带上市日期的交易所接口后，那批"上市日为空"的旧记录仍在，
        而 universe 对空上市日是**一律保留**的，于是 2018 年的池子凭空多出 357 只。
        """
        self.load()
        self._items = {}
        return self.upsert_many(rows)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def available(self) -> bool:
        """是否有可用的元数据（至少一条带上市日）。"""
        self.load()
        return any(m.list_date for m in self._items.values())

    def get(self, symbol: str) -> Optional[SymbolMeta]:
        self.load()
        return self._items.get(symbol)

    def __len__(self) -> int:
        self.load()
        return len(self._items)

    def universe(self, as_of: str) -> List[str]:
        """按 as_of 过滤：上市日 <= as_of < 退市日。

        上市日未知的标的**保留**（宁可多算，不能因为元数据缺一条就把票整个漏掉，
        那会变成另一种偏差）。退市日未知视为仍在市。
        """
        self.load()
        target = _norm_date(as_of)
        if not target:
            return sorted(self._items)
        out: List[str] = []
        for sym, m in self._items.items():
            if m.list_date and m.list_date > target:
                continue
            if m.delist_date and m.delist_date <= target:
                continue
            out.append(sym)
        return sorted(out)

    def stats(self, as_of: str) -> Dict[str, Any]:
        self.load()
        target = _norm_date(as_of)
        universe = self.universe(as_of)
        delisted = sum(1 for m in self._items.values() if m.is_delisted)
        return {
            "source": "symbol_meta",
            "updated_at": self.updated_at,
            "total": len(self._items),
            "delisted_total": delisted,
            "universe_size": len(universe),
            "as_of": target,
        }


__all__ = ["SymbolMeta", "SymbolMetaStore", "META_FILENAME"]
