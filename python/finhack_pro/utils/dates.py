"""日期口径统一。

为什么需要这个模块
------------------
行情源的日期字段格式并不统一：本地 stockdb 返回 ``20240102``（int），
在线 MCP 返回的也是 int，akshare 返回 ``"2024-01-02"`` 字符串，仓库是
``datetime64``。而 ``pd.to_datetime(20240102)`` 会把整数当成 **epoch 纳秒**，
得到 ``1970-01-01 00:00:00.020240102`` —— 不报错、不告警，只是全部错到 1970 年。

后果不是"显示难看"：
- IC 检验本身还能跑（相对顺序没错），但日期全错，报告里的区间是假的
- 基准对齐全部失配 → 因子归因的覆盖率变 0 → 永远拿不到 α/β
- 与仓库按日期 merge 时静默丢行

所以日期解析必须只有一个实现。任何从外部数据源进来的 ``date`` 列都走这里。
"""

from __future__ import annotations

from typing import Any, List

import pandas as pd

#: 整数日期的合法区间（1900-01-01 ~ 2999-12-31）
_MIN_YMD = 19_000_101
_MAX_YMD = 29_991_231
#: 14 位 ``YYYYMMDDHHMMSS`` 的合法区间
_MIN_YMDHMS = 19_000_101_000_000
_MAX_YMDHMS = 29_991_231_235_959

#: epoch 数量级分界：秒 ~1e9、毫秒 ~1e12、微秒 ~1e15、纳秒 ~1e18
_UNIT_THRESHOLDS = ((1e11, "s"), (1e14, "ms"), (1e17, "us"))


def coerce_datetime(values: Any, *, errors: str = "coerce") -> pd.Series:
    """把任意常见日期表示统一成 ``datetime64[ns]`` Series。

    支持：``datetime64`` / ``date`` / ``"2024-01-02"`` / ``20240102``（int）/
    ``20240102093000``（14 位）/ 秒、毫秒、微秒 epoch。
    无法解析的值按 ``errors`` 处理（默认转 NaT，不臆造日期）。

    >>> coerce_datetime(pd.Series([20240102])).iloc[0].year
    2024
    """
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    if series.empty:
        return series.astype("datetime64[ns]")
    if pd.api.types.is_datetime64_any_dtype(series):
        return series

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return _from_numeric(numeric, errors)

    # 混合类型（如 [20240102, "2024-01-03"]）逐元素解析：
    # 整列交给 to_datetime 会把其中整数当 ns，静默错到 1970 年
    parsed: List[Any] = [_parse_scalar(v, errors) for v in series]
    return pd.Series(pd.to_datetime(parsed, errors=errors))


def _from_numeric(numeric: pd.Series, errors: str) -> pd.Series:
    """纯数字列：先按 YYYYMMDD / YYYYMMDDHHMMSS 判，再按 epoch 数量级。"""
    as_int = numeric.astype("int64")
    if as_int.between(_MIN_YMD, _MAX_YMD).all():
        return pd.to_datetime(
            as_int.astype(str), format="%Y%m%d", errors=errors
        )
    if as_int.between(_MIN_YMDHMS, _MAX_YMDHMS).all():
        return pd.to_datetime(
            as_int.astype(str), format="%Y%m%d%H%M%S", errors=errors
        )

    magnitude = float(as_int.abs().max())
    unit = "ns"
    for threshold, candidate in _UNIT_THRESHOLDS:
        if magnitude < threshold:
            unit = candidate
            break
    return pd.to_datetime(as_int, unit=unit, errors=errors)


def _parse_scalar(value: Any, errors: str) -> Any:
    """单值解析：数字走数字规则，其余交给 pandas 的通用解析。"""
    if value is None:
        return pd.NaT
    try:
        if pd.isna(value):
            return pd.NaT
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _from_numeric(pd.Series([value]), errors).iloc[0]
    return pd.to_datetime(str(value), errors=errors)


__all__ = ["coerce_datetime"]
