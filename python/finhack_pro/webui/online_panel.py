"""WebUI 在线面板提供者（因子生成时同步算 IC/IR 用）。

设计要点
--------
- 从 stockdb 在线 MCP 单只取数（批量 list 传参返回空，实测 bug）
- **内存缓存**：同一时间区间只取一次，避免每次生成因子都消耗 MCP 额度
  （实测连续取 ~40 只触发 403）
- 缓存 key 含时间区间；面板只存内存不落盘（磁盘空间紧张）
- 取数失败/限流时返回**部分面板**，并标注 warnings —— 不伪造数据
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import pandas as pd

from finhack_pro.data.stockdb_online import StockDBMCPClient
from finhack_pro.utils.dates import coerce_datetime
from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)

# 蓝筹池（与研究脚本一致，保证因子检验口径可比）
DEFAULT_SYMBOLS = [
    "600519", "000858", "601318", "600036", "000001", "601899", "600900",
    "002594", "300750", "601012", "600030", "000333", "000651", "600887",
    "601888", "600276", "002415", "000725", "601166", "600000", "600028",
    "601857", "601668", "601390", "600585", "600690", "000538", "002027",
    "600309", "603259", "002475", "300059", "002230", "601138", "601816",
    "600009", "600104", "000625", "601633", "600660", "600438", "002049",
    "603501", "688981", "300124", "300015", "600745", "601111",
]


class _CacheEntry:
    def __init__(self, panel: Dict[str, pd.DataFrame], symbols: int):
        self.panel = panel
        self.symbols = symbols
        self.created = time.time()


class OnlinePanelProvider:
    """带内存缓存的在线行情面板提供者"""

    def __init__(self, ttl_seconds: int = 3600, max_symbols: int = 48):
        self.ttl = ttl_seconds
        self.max_symbols = max_symbols
        self._cache: Dict[str, _CacheEntry] = {}

    def _key(self, start: str, end: str) -> str:
        return f"{start}_{end}_{self.max_symbols}"

    def get_panel(
        self, start: str = "20230101", end: str = "20241231",
        symbols: Optional[List[str]] = None,
    ) -> tuple[Dict[str, pd.DataFrame], List[str]]:
        """返回 (panel, warnings)。优先缓存；缓存未命中才取数。"""
        syms = list(dict.fromkeys(symbols or DEFAULT_SYMBOLS))[: self.max_symbols]
        key = self._key(start, end)
        cached = self._cache.get(key)
        if cached and time.time() - cached.created < self.ttl:
            # 缓存面板若比当前请求的标的少，标注实际样本量
            return cached.panel, [f"使用缓存面板（{len(cached.panel)} 只，生成于 {int(time.time()-cached.created)}s 前）"]

        warnings: List[str] = []
        panel: Dict[str, pd.DataFrame] = {}
        client = StockDBMCPClient()
        try:
            for sym in syms:
                try:
                    rows = client.call(
                        "stockdb_get_data",
                        {"code": sym, "start": start, "end": end, "frequency": "1d", "fq": "qfq"},
                    )
                    if not rows:
                        continue
                    df = pd.DataFrame(rows)
                    if "date" not in df or "close" not in df:
                        continue
                    df["date"] = coerce_datetime(df["date"])
                    for col in ("open", "high", "low", "close", "volume", "amount"):
                        if col in df:
                            df[col] = pd.to_numeric(df[col], errors="coerce")
                    df = df.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
                    if len(df) >= 80:
                        panel[sym] = df
                except Exception as e:
                    msg = str(e)
                    if "403" in msg or "Forbidden" in msg or "验证" in msg:
                        warnings.append(
                            f"在线数据源在第 {len(panel)+1} 只触发访问控制，已停止取数：{msg[:80]}"
                        )
                        break  # 不重试、不绕过
                    logger.debug("取数失败 {}: {}", sym, e)
        finally:
            client.close()

        if len(panel) >= 10:
            self._cache[key] = _CacheEntry(panel, len(syms))
        if len(panel) < 30:
            warnings.append(f"有效标的仅 {len(panel)} 只，IC 检验样本不足（需 ≥30）")
        return panel, warnings


# 全局单例（WebUI 进程内共享缓存）
panel_provider = OnlinePanelProvider()
