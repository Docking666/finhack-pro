# FinHack Pro MCP 服务端

让 AI 智能体（WorkBuddy / Claude Desktop 等）通过 MCP 协议**直接操控** FinHack Pro：
查询因子与策略、取行情、触发回测、生成因子并同步检验 IC/IR、执行自定义代码、改配置。

## 设计原则

| 维度 | 选择 | 原因 |
|---|---|---|
| 传输 | **stdio** | 无网络监听，只有能启动本进程的本机智能体可连，零网络暴露面 |
| 工具分级 | read / write / controlled | 查询直接做；回测/生成因子直接做；代码执行/改配置需确认 |
| 确认机制 | `confirm=true` 参数 | 受控操作不带此参数**硬拒绝**，不提示后自动放行 |
| 密钥保护 | 禁止 MCP 改密钥 | `update_config` 拒绝 api_key/token/password 路径 |
| 审计 | `data/mcp_audit.jsonl` | 所有调用（含被拒绝的）留痕 |
| 日志 | `data/mcp_server.log` | loguru 不写 stderr，避免污染 stdio 协议流 |

## 安装与接入

```bash
# 1. 安装 MCP SDK（仅智能体接入需要）
pip install "mcp>=2.0"
```

在 WorkBuddy 的 `~/.workbuddy/mcp.json` 加一项：

```json
{
  "mcpServers": {
    "finhack-pro": {
      "command": "C:/Python313/python.exe",
      "args": ["-m", "finhack_pro.mcp.server"],
      "env": {
        "PYTHONPATH": "C:/Users/Quark/WorkBuddy/finhack-src/python"
      }
    }
  }
}
```

Claude Desktop 的 `claude_desktop_config.json` 格式相同。
配置后需在客户端的连接器管理页**点"信任"**才会生效。

## 工具清单（9 个）

### 只读（无副作用）

| 工具 | 说明 |
|---|---|
| `list_factors` | 所有已注册因子（名称/含义/单位/方向/来源） |
| `list_strategies` | 内置策略模板（不含代码） |
| `get_quote(symbol, start, end)` | 在线 MCP 取单只日线（qfq），最多 500 根 |
| `get_warehouse_health` | 本地仓库标的数/覆盖/缺口，不触发导入 |
| `get_config_view` | 当前配置，密钥字段脱敏 |

### 操作（直接执行）

| 工具 | 说明 |
|---|---|
| `run_backtest(symbol, strategy, start, end, params)` | 单标的回测，返回核心指标，不落盘报告 |
| `generate_factor(description, category, evaluate)` | LLM 生成因子 + 同步 IC/IR 检验（需 API Key） |

### 受控（需 `confirm=true`）

| 工具 | 说明 | 风险 |
|---|---|---|
| `evaluate_factor_code(code, confirm)` | 沙箱执行自定义因子代码 + IC 检验 | 执行不可信代码（已做 AST 扫描 + 受限 builtins，但 Python 沙箱非绝对隔离） |
| `update_config(path, value, confirm)` | 改配置并保存 | 改变系统行为；密钥字段被硬性禁止 |

调用示例（受控工具）：

```text
智能体：调用 update_config(path="data.mode", value="local", confirm=true)
```

若省略 `confirm`，返回错误："操作会改变系统状态，必须显式传 confirm=true"。

## 安全边界（必须知道）

1. **Python 沙箱不是绝对隔离**。`evaluate_factor_code` 用了 AST 静态扫描 +
   受限 builtins 白名单（拒绝 os/subprocess/eval/open/沙箱逃逸写法），
   但理论上 Python 代码仍可能绕过。**多租户/公网场景应把执行放到独立子进程或容器**。
   本项目定位是本地单机工具。
2. **stdio 不等于鉴权**。任何能启动这个进程的本机程序都能连上并调用工具。
   受控操作的 `confirm=true` 是"意图确认"，不是身份验证 —— 它防误操作，不防恶意调用方。
3. **在线取数受服务方配额限制**。stockdb MCP 连续取约 40 只触发 403，
   工具层遇限流会保留已取数据并标注，不重试、不绕过。
4. **审计日志只记录本机调用**，不是防篡改的。

## 验证

```bash
# 端到端测试（真实 stdio 连接，验证工具调用与安全边界）
python scripts/test_mcp_e2e.py

# 工具层单元测试
pytest tests/test_mcp_tools.py -q
```

端到端测试覆盖：握手、9 工具注册、只读调用、受控工具无 confirm 被拒、
带 confirm 放行。实测 5/5 通过。

## 故障排查

- **客户端连不上**：确认 `PYTHONPATH` 指向 `.../finhack-src/python`，
  且已 `pip install "mcp>=2.0"`；在客户端连接器页面点"信任"。
- **工具报 "Error executing tool"**：看 `data/mcp_server.log`（stderr 被重定向到这里）。
- **stdout 被日志污染**：不要手动改 server.py 的 logger 配置；
  `main()` 里 `logger.remove()` 是刻意保留的。
- **get_quote 返回空**：在线 MCP 可能未验证或触发限流，检查错误字段。
