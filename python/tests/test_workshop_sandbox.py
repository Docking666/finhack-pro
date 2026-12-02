"""策略工坊 exec 沙箱的防逃逸测试。

背景：工坊会把 LLM 生成的策略代码在**同进程** exec 执行。旧实现只做了 AST 名字黑名单
（禁 eval/open/getattr...），并且 exec 的 globals 里没有 `__builtins__` 键——
CPython 于是自动注入了完整内置命名空间，等于黑名单只防老实人。

这里钉两层：
  第一层 AST：逃逸类 dunder 属性（__globals__ / __subclasses__ / __class__ ...）直接拒绝
  第二层 builtins 白名单：即使绕过 AST，`__import__('os')` / `open` 也不可得
"""

from __future__ import annotations

import pytest

from finhack_pro.workshop.security import PackageScanner
from finhack_pro.workshop.strategy_adapter import (
    SAFE_BUILTINS,
    StrategySecurityError,
    WorkshopStrategyAdapter,
    _safe_import,
)


def _scanner_high(code: str) -> bool:
    return any(i.severity == "high" for i in PackageScanner().scan_code(code))


class TestAstEscapeDetection:
    @pytest.mark.parametrize(
        "snippet",
        [
            "x = ().__class__.__base__",
            "x = ().__class__.__base__.__subclasses__()",
            "x = (lambda: 0).__globals__",
            "x = (1).__class__.__mro__",
            "x = obj.__dict__",
            "x = f.__code__",
        ],
    )
    def test_dunder_escape_is_high_severity(self, snippet):
        code = f"class S(BaseStrategy):\n    def on_bar(self, bar):\n        {snippet}\n"
        assert _scanner_high(code), f"未识别逃逸写法: {snippet}"

    def test_dunder_escape_blocks_adapter_construction(self):
        code = """
class S(BaseStrategy):
    def on_bar(self, bar):
        return ().__class__.__base__.__subclasses__()
"""
        adapter = WorkshopStrategyAdapter(code)
        # 安全扫描在首次使用时执行（__init__ 不 exec），这里直接触发加载
        with pytest.raises(StrategySecurityError):
            adapter._load()

    @pytest.mark.parametrize(
        "snippet",
        [
            'import os',
            'from os import system',
            '__import__("os")',
            'open("/etc/passwd")',
            'eval("1+1")',
        ],
    )
    def test_classic_dangerous_calls(self, snippet):
        code = f"class S(BaseStrategy):\n    def on_bar(self, bar):\n        {snippet}\n"
        assert _scanner_high(code)

    def test_super_init_is_not_flagged(self):
        """super().__init__() 是正常写法，不能被 dunder 规则误伤。"""
        code = """
class S(BaseStrategy):
    def __init__(self):
        super().__init__()
    def on_bar(self, bar):
        return []
"""
        assert not _scanner_high(code)
        WorkshopStrategyAdapter(code)._load()  # 不应抛


class TestBuiltinsWhitelist:
    def test_dangerous_builtins_absent(self):
        for name in ("eval", "exec", "getattr", "setattr", "compile", "input", "globals", "locals"):
            assert name not in SAFE_BUILTINS, f"{name} 不应出现在沙箱内置白名单里"

    def test_open_is_disabled(self):
        assert SAFE_BUILTINS["open"] is None

    def test_class_statement_supported(self):
        """class 语句依赖 __build_class__，必须保留，否则所有策略都定义不了类。"""
        assert "__build_class__" in SAFE_BUILTINS

    @pytest.mark.parametrize("mod", ["os", "subprocess", "socket", "shutil", "sys", "ctypes"])
    def test_safe_import_blocks_dangerous_modules(self, mod):
        with pytest.raises(ImportError):
            _safe_import(mod)

    @pytest.mark.parametrize("mod", ["numpy", "pandas", "math", "datetime"])
    def test_safe_import_allows_compute_modules(self, mod):
        assert _safe_import(mod) is not None


class TestLegitimateStrategiesStillWork:
    def test_strategy_importing_numpy_loads_and_runs(self):
        code = """
import numpy as np
class S(BaseStrategy):
    def __init__(self):
        super().__init__()
        self.prices = []
    def on_bar(self, bar):
        self.prices.append(bar.close)
        if len(self.prices) >= 3 and not self.position:
            if np.mean(self.prices[-3:]) > 0:
                self.buy(bar.close, size=100)
"""
        adapter = WorkshopStrategyAdapter(code)
        adapter._load()
        assert adapter._strategy is not None  # 已成功实例化

    def test_exception_handler_still_available(self):
        code = """
class S(BaseStrategy):
    def on_bar(self, bar):
        try:
            x = 1 / 0
        except ZeroDivisionError:
            x = 0
        return []
"""
        WorkshopStrategyAdapter(code)._load()
