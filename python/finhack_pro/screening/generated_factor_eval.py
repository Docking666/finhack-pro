"""LLM 生成因子的安全执行 + IC/IR 有效性检验。

为什么需要这一层
----------------
`webui/strategy_routes.py::generate_factor` 此前只做**语法**验证：代码能编译就算"验证通过"，
但一个因子到底有没有预测能力完全不知道。本模块把生成的代码桥接到 FactorEvaluator：
生成即检验，结果随生成响应一起返回，避免"生成了一堆看似合理的因子，实际全是噪声"。

安全边界（重要）
----------------
执行 LLM 生成的代码 = 执行不可信代码。这里复用工坊已验证的沙箱：
- `PackageScanner.scan_code()`：AST 静态扫描，拒绝危险模块/内建/沙箱逃逸写法
- `SAFE_BUILTINS`：显式内建白名单（不给 __builtins__ 键时 CPython 会注入完整命名空间，
  AST 黑名单再严也只是劝退）
- `_safe_import`：只放行白名单模块

⚠️ **这是减轻风险，不是绝对隔离**。 exec 仍在主进程内运行，理论上 Python 沙箱可被绕过。
高安全场景（多租户/公网服务）应放到子进程或容器。本项目的定位是本地/单机工具。

数据契约
--------
LLM 生成代码遵循工坊约定：``def f(bars): ...``，bars 是列表，每个 bar 有点号属性
（open/high/low/close/volume/amount），返回 float。
桥接层把它包装成 FactorRegistry 期望的 ``compute(df) -> float``：
- 用截至当日（PIT）的 df 构造 bars，调用生成函数
- 返回 None / NaN → 视为不可用（NaN），不参与 IC
- 返回 0 → **保留为有效值 0**（某些因子如"均线偏离"确实可能为 0）。
  若生成代码用 0 表示"数据不足"，IC 会被污染 —— 系统提示已明确禁止这种写法。
"""

from __future__ import annotations

import builtins as _builtins
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from finhack_pro.utils.dates import coerce_datetime
from finhack_pro.utils.logger import get_logger
from finhack_pro.workshop.security import PackageScanner, SecurityIssue

logger = get_logger(__name__)


class FactorCompileError(RuntimeError):
    """生成因子代码编译/安全扫描失败"""


class _Bar:
    """轻量 bar 桩：把 DataFrame 一行暴露成点号属性（工坊代码约定）"""

    __slots__ = ("symbol", "datetime", "open", "high", "low", "close", "volume", "amount")

    def __init__(self, row: pd.Series, symbol: str = "") -> None:
        self.symbol = symbol
        self.datetime = row.get("date")
        self.open = float(row.get("open", 0.0))
        self.high = float(row.get("high", 0.0))
        self.low = float(row.get("low", 0.0))
        self.close = float(row.get("close", 0.0))
        self.volume = float(row.get("volume", 0.0))
        self.amount = float(row.get("amount", 0.0))

    def __repr__(self) -> str:
        return f"Bar(close={self.close}, volume={self.volume})"


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    """受限导入：只放行策略计算常用模块（与 strategy_adapter 一致）"""
    allowed = {
        "math", "statistics", "decimal", "fractions", "random", "bisect",
        "heapq", "datetime", "collections", "itertools", "functools",
        "typing", "dataclasses", "enum", "re", "json", "string",
        "numpy", "pandas",
    }
    root = str(name).split(".")[0]
    if level != 0 or root not in allowed:
        raise ImportError(f"因子沙箱不允许导入模块: {name}")
    return _builtins.__import__(name, globals, locals, fromlist, level)


def _build_safe_builtins() -> Dict[str, Any]:
    safe: Dict[str, Any] = {"__import__": _safe_import, "open": None}
    names = (
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
        "float", "format", "frozenset", "int", "isinstance", "issubclass",
        "iter", "len", "list", "map", "max", "min", "next", "pow", "print",
        "range", "reversed", "round", "set", "slice", "sorted", "str", "sum",
        "tuple", "zip", "Exception", "ValueError", "TypeError", "KeyError",
        "IndexError", "ZeroDivisionError", "ArithmeticError", "StopIteration",
        "RuntimeError", "AttributeError", "NotImplementedError",
        "object", "super", "property", "staticmethod", "classmethod",
        "__build_class__",
    )
    for name in names:
        if hasattr(_builtins, name):
            safe[name] = getattr(_builtins, name)
    return safe


_SAFE_BUILTINS = _build_safe_builtins()


def compile_factor_function(code: str) -> Callable[[List[_Bar]], Any]:
    """安全编译生成代码，返回可调用的因子函数。

    Raises:
        FactorCompileError: 安全扫描不通过 / 语法错误 / 找不到函数定义
    """
    issues: List[SecurityIssue] = PackageScanner().scan_code(code)
    high = [i for i in issues if i.severity == "high"]
    if high:
        detail = "; ".join(f"L{i.line}: {i.message}" for i in high[:3])
        raise FactorCompileError(f"因子代码未通过安全扫描: {detail}")

    # __name__ 必须显式设置：exec 的 globals 没有它时，定义的函数 __module__
    # 会落到 'builtins'，导致后面按 __module__ 筛不到用户函数。
    ns: Dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "__name__": "<generated_factor>"}
    try:
        exec(compile(code, "<generated_factor>", "exec"), ns)
    except Exception as e:
        raise FactorCompileError(f"因子代码执行失败: {type(e).__name__}: {e}") from e

    # 找出用户定义的函数（排除导入进来的函数）
    funcs = [
        (name, value) for name, value in ns.items()
        if callable(value) and getattr(value, "__module__", None) == "<generated_factor>"
    ]
    if not funcs:
        raise FactorCompileError("因子代码中未找到可调用的函数定义")
    # 优先取最后一个定义（通常是主因子函数）
    return funcs[-1][1]


def to_factor_compute(fn: Callable[[List[_Bar]], Any]) -> Callable[[pd.DataFrame], float]:
    """把 bars 接口的函数包装成 FactorRegistry 的 compute(df)->float 契约。

    PIT 由调用方保证：evaluator 传入的 df 已截断到决策日。
    """
    def compute(df: pd.DataFrame) -> float:
        if df is None or df.empty or "close" not in df.columns:
            return float("nan")
        try:
            bars = [_Bar(row) for _, row in df.iterrows()]
            value = fn(bars)
        except Exception as e:
            logger.debug("生成因子执行失败: {}", e)
            return float("nan")
        if value is None:
            return float("nan")
        try:
            value = float(value)
        except (TypeError, ValueError):
            return float("nan")
        return value if np.isfinite(value) else float("nan")

    return compute


def evaluate_factor_code(
    code: str,
    panel: Dict[str, pd.DataFrame],
    *,
    horizon: int = 5,
    step: int = 5,
    min_symbols: int = 30,
) -> Dict[str, Any]:
    """编译生成代码并在给定面板上做 IC/ICIR/分层检验。

    Returns:
        dict: {
            "compiled": bool,
            "error": str|None,
            "sample": {"symbols": int, "start": str, "end": str},
            "metrics": {ic_mean, icir, t_stat, ...}|None,
            "verdict": "passed"|"failed"|"inconclusive",
            "reason": str,
        }
    """
    from finhack_pro.screening.factor_eval import FactorEvalConfig, FactorEvaluator
    from finhack_pro.screening.factors import FactorRegistry

    result: Dict[str, Any] = {
        "compiled": False,
        "error": None,
        "sample": {},
        "metrics": None,
        "verdict": "inconclusive",
        "reason": "",
    }

    # 1. 编译
    try:
        fn = compile_factor_function(code)
        compute = to_factor_compute(fn)
    except FactorCompileError as e:
        result["error"] = str(e)
        result["reason"] = "代码未通过安全扫描或无法编译，未执行检验"
        return result
    result["compiled"] = True

    # 2. 样本信息
    dates = [
        d["date"] for d in panel.values()
        if d is not None and not d.empty and "date" in d.columns
    ]
    if not dates:
        result["reason"] = "面板为空，无法检验"
        return result
    all_dates = coerce_datetime(pd.concat(dates, ignore_index=True))
    result["sample"] = {
        "symbols": len(panel),
        "start": str(all_dates.min().date()),
        "end": str(all_dates.max().date()),
        "horizon": horizon,
        "step": step,
    }

    # 3. 注册 + 检验
    reg = FactorRegistry()
    reg.register("generated", "LLM 生成的因子", compute, min_bars=0, origin="generated")
    ev = FactorEvaluator(
        reg,
        FactorEvalConfig(horizon=horizon, step=step, min_symbols=min_symbols, min_periods=20),
    )
    try:
        metrics = ev.evaluate(panel, "generated")
    except Exception as e:
        result["error"] = f"检验执行失败: {type(e).__name__}: {e}"
        result["reason"] = "检验过程出错，结果不可用"
        return result

    result["metrics"] = metrics.to_dict()
    result["verdict"] = "passed" if metrics.passed else "failed"
    result["reason"] = metrics.reason
    return result


__all__ = [
    "compile_factor_function",
    "to_factor_compute",
    "evaluate_factor_code",
    "FactorCompileError",
]
