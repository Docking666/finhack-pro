"""Rust 加速桥（带 Python 回退）。

设计原则
--------
1. **可选加速，不是硬依赖**：没编译 ``finhack_pyo3`` 时自动走 Python 实现，
   结果一致（实测最大误差 1e-16）。不能因为扩展没构建就让研究脚本跑不了。
2. **显式可见**：``describe()`` 返回当前实际走的路径，报告里能写清楚
   "这次是 Rust 还是 Python"，不让降级隐身。
3. **口径唯一**：Rust 与 Python 的平均秩、Spearman 定义必须一致，
   否则同一份数据两条路径给出不同 IC，比慢更糟。

构建方式（Windows 无需 maturin）::

    cargo build --release -p finhack_pyo3
    cp target/release/finhack_pyo3.dll python/finhack_pyo3.pyd
"""

from __future__ import annotations

import os
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)

_NATIVE: Any = None
_CHECKED = False


def _load() -> Any:
    """惰性加载 Rust 扩展。FINHACK_DISABLE_PYO3=1 可强制走 Python。"""
    global _NATIVE, _CHECKED
    if _CHECKED:
        return _NATIVE
    _CHECKED = True
    if os.environ.get("FINHACK_DISABLE_PYO3", "0") == "1":
        return None
    try:
        import finhack_pyo3  # type: ignore

        _NATIVE = finhack_pyo3
        logger.debug(
            f"[native] finhack_pyo3 {finhack_pyo3.get_version()} 可用 | "
            f"rayon={finhack_pyo3.get_rayon_threads()} 线程"
        )
    except ImportError:
        _NATIVE = None
        logger.warning(
            "[native] finhack_pyo3 未构建，IC 计算走 Python 回退（约慢 19 倍）。"
            "需要加速请执行 cargo build --release -p finhack_pyo3"
        )
    return _NATIVE


def has_rust() -> bool:
    return _load() is not None


def describe() -> dict:
    """当前加速状态（写进报告，避免"以为在用 Rust"）。"""
    mod = _load()
    if mod is None:
        return {"engine": "python", "rust": False}
    return {
        "engine": "rust",
        "rust": True,
        "version": str(mod.get_version()),
        "rayon_threads": int(mod.get_rayon_threads()),
    }


# ----------------------------------------------------------------------
# Rank IC
# ----------------------------------------------------------------------
def rank_ic_series(
    factor: Any,
    forward_return: Any,
    *,
    step: int = 1,
    min_count: int = 30,
) -> np.ndarray:
    """逐期横截面 Rank IC。``factor`` / ``forward_return`` 为 (dates, symbols) 矩阵。

    传 DataFrame 时按 ``factor.index`` 对齐（不做前向填充 —— 对齐失败就是数据问题，
    静默填充会把"停牌"变成"没变"，污染 IC）。
    """
    f = _to_matrix(factor)
    r = _to_matrix(forward_return)
    if f.shape != r.shape:
        raise ValueError(f"形状不一致: factor={f.shape} forward_return={r.shape}")

    mod = _load()
    if mod is not None:
        return np.asarray(
            mod.rank_ic_series(f, r, max(1, int(step)), max(3, int(min_count))),
            dtype=float,
        )
    return _rank_ic_python(f, r, max(1, int(step)), max(3, int(min_count)))


def _to_matrix(x: Any) -> np.ndarray:
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=float)
    return np.asarray(x, dtype=float)


def _avg_rank(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), dtype=float)
    sv = v[order]
    n = len(v)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(sv[j + 1] - sv[i]) < 1e-12:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _rank_ic_python(
    factor: np.ndarray, fwd: np.ndarray, step: int, min_count: int
) -> np.ndarray:
    """纯 numpy 回退。与 Rust 同口径：平均秩 + 秩的 Pearson。"""
    out = []
    t = factor.shape[0]
    for i in range(0, t, step):
        f = factor[i]
        r = fwd[i]
        ok = np.isfinite(f) & np.isfinite(r)
        if int(ok.sum()) < min_count:
            continue
        rx = _avg_rank(f[ok])
        ry = _avg_rank(r[ok])
        if rx.std() == 0 or ry.std() == 0:
            continue
        out.append(float(np.corrcoef(rx, ry)[0, 1]))
    return np.asarray(out, dtype=float)


def ic_stats(ics: Sequence[float]) -> dict:
    """IC 序列的标准统计量（与 FactorEvaluator 同口径，便于交叉核对）。"""
    arr = np.asarray(list(ics), dtype=float)
    if arr.size == 0:
        return {"periods": 0, "ic_mean": 0.0, "ic_std": 0.0, "icir": 0.0, "t_stat": 0.0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "periods": int(arr.size),
        "ic_mean": mean,
        "ic_std": std,
        "icir": mean / std if std > 0 else 0.0,
        "t_stat": mean / (std / np.sqrt(arr.size)) if std > 0 else 0.0,
        "positive_ratio": float((arr > 0).mean()),
    }


__all__ = ["has_rust", "describe", "rank_ic_series", "ic_stats"]
