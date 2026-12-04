"""FinHack Pro MCP Server（stdio 传输，读写全功能 + 分级确认）。

用途
----
让智能体（WorkBuddy / Claude Desktop 等）通过 MCP 协议直接操控 FinHack Pro：
查询因子/策略/回测结果、触发回测、生成因子、执行自定义代码、改配置。

安全边界（重要）
----------------
- **stdio 传输**：无网络监听，只有能启动本进程的本机智能体可连 —— 零网络暴露面
- **分级确认**：read 工具直接执行；write 工具（回测/生成因子）直接执行；
  controlled 工具（执行代码/改配置）必须显式 confirm=true，否则硬拒绝
- **审计日志**：所有调用写 data/mcp_audit.jsonl
- **密钥不可改**：update_config 拒绝任何 api_key/token/password 路径

接入方式（WorkBuddy ~/.workbuddy/mcp.json）：
    {
      "mcpServers": {
        "finhack-pro": {
          "command": "C:/Python313/python.exe",
          "args": ["-m", "finhack_pro.mcp.server"],
          "env": {"PYTHONPATH": "C:/Users/Quark/WorkBuddy/finhack-src/python"}
        }
      }
    }

启动后需在连接器管理页点"信任"才会生效。
"""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer

from finhack_pro.mcp import tools

mcp = MCPServer(
    name="finhack-pro",
    title="FinHack Pro 量化研究工作台",
    description=(
        "查询因子/策略/行情/数据仓库，触发回测与因子生成。"
        "执行代码与修改配置需显式 confirm=true。"
    ),
    version="0.1.0",
)


# ---------------------------------------------------------------------------
# 查询类（read，无副作用）
# ---------------------------------------------------------------------------

@mcp.tool(description="列出所有已注册的选股因子（名称、含义、单位、方向、来源）")
def list_factors() -> dict:
    return tools.list_factors()


@mcp.tool(description="列出内置策略模板（不含代码）")
def list_strategies() -> dict:
    return tools.list_strategies()


@mcp.tool(description="从在线数据源取单只标的日线（qfq）。symbol 为6位代码如 600519")
def get_quote(symbol: str, start: str = "", end: str = "") -> dict:
    return tools.get_quote(symbol=symbol, start=start, end=end)


@mcp.tool(description="查看本地数据仓库健康度（标的数/覆盖/缺口），不触发导入")
def get_warehouse_health() -> dict:
    return tools.get_warehouse_health()


@mcp.tool(description="查看当前配置（密钥字段脱敏，只显示是否设置）")
def get_config_view() -> dict:
    return tools.get_config_view()


# ---------------------------------------------------------------------------
# 操作类（write，直接执行）
# ---------------------------------------------------------------------------

@mcp.tool(description="触发单标的回测并返回核心指标。不落盘报告")
def run_backtest(
    symbol: str,
    strategy: str = "dual_thrust",
    start: str = "2024-01-01",
    end: str = "2024-12-31",
    params: dict | None = None,
) -> dict:
    return tools.run_backtest(
        symbol=symbol, strategy=strategy, start=start, end=end, params=params
    )


@mcp.tool(description="用 LLM 生成因子代码并同步计算 IC/IR（需先配置 API Key）")
def generate_factor(description: str, category: str = "technical", evaluate: bool = True) -> dict:
    return tools.generate_factor(description=description, category=category, evaluate=evaluate)


# ---------------------------------------------------------------------------
# 受控类（controlled，需 confirm=true）
# ---------------------------------------------------------------------------

@mcp.tool(
    description=(
        "在沙箱中执行的自定义因子代码并做 IC 检验。"
        "⚠️ 需显式传 confirm=true，否则硬拒绝。"
    )
)
def evaluate_factor_code(code: str, confirm: bool = False) -> dict:
    return tools.evaluate_factor_code(code=code, confirm=confirm)


@mcp.tool(
    description=(
        "修改配置项并保存到 config/local.yaml（禁止改密钥字段）。"
        "⚠️ 需显式传 confirm=true，否则硬拒绝。"
    )
)
def update_config(path: str, value: object, confirm: bool = False) -> dict:
    return tools.update_config(path=path, value=value, confirm=confirm)


def main() -> None:
    """stdio 模式启动（WorkBuddy / Claude Desktop 标准接入方式）"""
    # stdio 协议占用 stdout/stderr 做 JSON-RPC 传输；loguru 默认写 stderr，
    # 这里移除所有控制台 handler、只保留文件 handler，避免日志混入协议流。
    from pathlib import Path

    from loguru import logger

    logger.remove()
    log_dir = Path("data")
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        str(log_dir / "mcp_server.log"),
        level=os.environ.get("FINHACK_LOG_LEVEL", "WARNING"),
        rotation="10 MB",
        retention="7 days",
    )
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
