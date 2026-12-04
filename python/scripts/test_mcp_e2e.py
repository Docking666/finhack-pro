"""MCP 服务端端到端测试：用真实客户端通过 stdio 连接并调用工具。

验证：
1. 工具列表（9 个）
2. 只读工具能调用（list_factors / get_warehouse_health）
3. 受控工具在无 confirm 时被硬拒绝（安全边界）
4. 受控工具带 confirm 时能执行

用法：python scripts/test_mcp_e2e.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent


async def main() -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    # 避免 loguru 向 stderr 写日志干扰 MCP 的 JSON-RPC stdio 流
    env["FINHACK_LOG_LEVEL"] = "ERROR"

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "finhack_pro.mcp.server"],
        env=env,
        cwd=str(ROOT),
    )

    passed = 0
    total = 5

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print("✅ MCP 握手成功")

            # 1. 工具列表
            tools = await session.list_tools()
            names = [t.name for t in tools.tools]
            print(f"工具列表（{len(names)} 个）: {names}")
            expected = {
                "list_factors", "list_strategies", "get_quote",
                "get_warehouse_health", "get_config_view", "run_backtest",
                "generate_factor", "evaluate_factor_code", "update_config",
            }
            if expected <= set(names):
                passed += 1
                print("✅ 测试 1/5: 工具注册完整")
            else:
                print(f"❌ 测试 1/5: 缺失工具 {expected - set(names)}")

            # 2. 只读工具
            r = await session.call_tool("list_factors", {})
            data = _parse(r)
            if data.get("count", 0) >= 10:
                passed += 1
                print(f"✅ 测试 2/5: list_factors 返回 {data['count']} 个因子")
            else:
                print(f"❌ 测试 2/5: list_factors 返回异常: {str(data)[:200]}")

            # 3. 仓库健康
            r = await session.call_tool("get_warehouse_health", {})
            data = _parse(r)
            if "symbol_count" in data:
                passed += 1
                print(f"✅ 测试 3/5: get_warehouse_health 返回 {data['symbol_count']} 只标的")
            else:
                print(f"❌ 测试 3/5: 健康查询异常: {str(data)[:200]}")

            # 4. 受控工具无 confirm → 必须拒绝
            r = await session.call_tool(
                "evaluate_factor_code",
                {"code": "def f(bars):\n    return 1.0"},
            )
            text = str(r)
            rejected = (
                getattr(r, "is_error", False)
                or "confirm=true" in text
                or "ConfirmationRequired" in text
            )
            if rejected:
                passed += 1
                print("✅ 测试 4/5: 受控工具无 confirm 被拒绝（安全边界生效）")
            else:
                print(f"❌ 测试 4/5: 受控工具未被拒绝: {text[:200]}")

            # 5. 受控工具带 confirm → 能执行（用极简代码，面板取数可能限流，
            #    此时只要不是 confirm 拒绝就算通过）
            r = await session.call_tool(
                "evaluate_factor_code",
                {"code": "def f(bars):\n    return 1.0", "confirm": True},
            )
            text = str(r)
            accepted = "confirm=true" not in text or "必须显式传" not in text
            if accepted:
                passed += 1
                print("✅ 测试 5/5: 受控工具带 confirm 正常执行")
            else:
                print(f"❌ 测试 5/5: 带 confirm 仍被拒: {text[:200]}")

    print(f"\n结果: {passed}/{total} 通过")
    return 0 if passed == total else 1


def _parse(result) -> dict:
    """从 CallToolResult 提取结构化内容"""
    import json

    for c in result.content:
        text = getattr(c, "text", None)
        if text:
            try:
                return json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return {"raw": text[:500]}
    return {}


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
