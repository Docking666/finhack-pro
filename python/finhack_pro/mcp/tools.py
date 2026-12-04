"""FinHack Pro MCP 工具实现（读写全功能 + 分级确认）。

安全模型
--------
- 工具分三级：read（只读）/ write（常规操作）/ controlled（需 confirm=true）
- controlled 工具不做"提示后自动确认"：必须调用方显式传 confirm=true，否则拒绝
- 代码执行走 generated_factor_eval 的沙箱（AST 扫描 + 受限 builtins）
- 所有工具调用写审计日志（JSONL，落 data/mcp_audit.jsonl）

注意：这些函数会被 MCP 装饰器包装，返回值是 dict（自动序列化为 JSON）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from finhack_pro.utils.logger import get_logger

logger = get_logger(__name__)


class ConfirmationRequired(RuntimeError):
    """受控操作未带 confirm=true"""


def _audit(action: str, params: Dict[str, Any], result: str) -> None:
    """写审计日志（best-effort，审计失败不影响主流程）"""
    try:
        path = Path("data/mcp_audit.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "action": action,
            "params": {k: str(v)[:200] for k, v in params.items()},
            "result": result[:500],
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.debug("审计日志写入失败: {}", e)


def _require_confirm(params: Dict[str, Any], action: str) -> None:
    if params.get("confirm") is not True:
        _audit(action, params, "REJECTED: 缺少 confirm=true")
        raise ConfirmationRequired(
            f"操作 {action!r} 会改变系统状态，必须显式传 confirm=true 才能执行。"
            "这不是警告，是硬性拒绝。"
        )


# ============================================================
# 查询类（read）
# ============================================================

def list_factors() -> Dict[str, Any]:
    """列出所有已注册的选股因子（名称、含义、单位、方向、来源）。"""
    from finhack_pro.screening.factors import build_default_factor_registry

    reg = build_default_factor_registry()
    factors = []
    for name in reg.names():
        spec = reg.spec(name)
        if spec:
            factors.append({
                "name": spec.name,
                "description": spec.description,
                "unit": spec.unit,
                "higher_means": spec.higher_means,
                "min_bars": spec.min_bars,
                "origin": spec.origin,
            })
    return {"factors": factors, "count": len(factors)}


#: ``BacktestRunner.load_strategy`` 真正认识的名字。模板 id 与它**不是一一对应**：
#: 页面上 6 个模板里有 5 个没有对应的 runner 实现，直接拿模板 id 调 run_backtest
#: 会得到"未知策略"。工具输出必须如实标注，不能让智能体照着列表点然后踩空。
RUNNABLE_STRATEGIES = ("dual_thrust", "momentum", "mean_reversion", "ml_strategy")


def list_strategies() -> Dict[str, Any]:
    """列出内置策略模板，并标注哪些能直接被 ``run_backtest`` 执行。"""
    from finhack_pro.webui.strategy_routes import STRATEGY_TEMPLATES

    items = []
    for t in STRATEGY_TEMPLATES:
        item = {k: v for k, v in t.items() if k != "code"}
        item["runnable"] = str(item.get("id", "")).lower() in RUNNABLE_STRATEGIES
        if not item["runnable"]:
            item["note"] = "页面模板，runner 无实现；可改用 runnable_strategies 中的策略"
        items.append(item)
    return {
        "strategies": items,
        "count": len(items),
        "runnable_strategies": list(RUNNABLE_STRATEGIES),
        "runnable_count": len(RUNNABLE_STRATEGIES),
    }


def get_quote(symbol: str, start: str = "", end: str = "") -> Dict[str, Any]:
    """从在线 MCP 取单只标的日线（不复权 qfq）。symbol 为6位代码，如 600519。"""
    from finhack_pro.data.stockdb_online import StockDBMCPClient

    args: Dict[str, Any] = {
        "code": symbol.strip(),
        "frequency": "1d",
        "fq": "qfq",
    }
    if start:
        args["start"] = start.replace("-", "")[:8]
    if end:
        args["end"] = end.replace("-", "")[:8]
    client = StockDBMCPClient()
    try:
        rows = client.call("stockdb_get_data", args)
    finally:
        client.close()
    if isinstance(rows, dict):
        rows = rows.get(symbol, rows.get(symbol.strip(), []))
    return {
        "symbol": symbol,
        "count": len(rows) if isinstance(rows, list) else 0,
        "bars": rows[:500] if isinstance(rows, list) else rows,
        "truncated": isinstance(rows, list) and len(rows) > 500,
    }


def get_warehouse_health() -> Dict[str, Any]:
    """查询本地数据仓库健康度（标的数、覆盖区间、缺口）。不触发任何导入。"""
    from finhack_pro.config import get_config
    from finhack_pro.data.warehouse import MarketWarehouse

    cfg = get_config()
    wh = MarketWarehouse(cfg.data.warehouse_dir)
    symbols = wh.symbols()
    stats = {}
    if hasattr(wh, "universe_stats"):
        try:
            stats = wh.universe_stats(as_of=time.strftime("%Y-%m-%d"))
        except Exception as e:
            stats = {"error": f"{type(e).__name__}: {e}"}
    return {
        "warehouse_dir": cfg.data.warehouse_dir,
        "symbol_count": len(symbols),
        "stats": stats,
        "sample_symbols": symbols[:10],
        "data_mode": cfg.data.mode,
    }


def get_config_view() -> Dict[str, Any]:
    """查看当前配置（敏感字段脱敏：api_key / token 只显示是否已设置）。"""
    from finhack_pro.config import get_config

    cfg = get_config()
    raw = cfg.to_dict() if hasattr(cfg, "to_dict") else cfg.model_dump()
    return _mask_secrets(raw)


def _mask_secrets(obj: Any) -> Any:
    """递归脱敏密钥字段（只暴露是否设置，不暴露值）"""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if any(secret in k.lower() for secret in ("api_key", "token", "password", "secret")):
                out[k] = "<set>" if v else "<empty>"
            else:
                out[k] = _mask_secrets(v)
        return out
    if isinstance(obj, list):
        return [_mask_secrets(v) for v in obj]
    return obj


# ============================================================
# 操作类（write，直接执行）
# ============================================================

def run_backtest(
    symbol: str,
    strategy: str = "dual_thrust",
    start: str = "2024-01-01",
    end: str = "2024-12-31",
    params: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """触发单标的回测并返回核心指标。不落盘报告（避免磁盘占用）。"""
    from finhack_pro.backtest.runner import BacktestRunner
    from finhack_pro.config import get_config
    from finhack_pro.data.fetcher import DataFetcher

    cfg = get_config()
    try:
        fetcher = DataFetcher(cfg.data)
        data = fetcher.get_daily(symbol=symbol, start_date=start, end_date=end)
        if data is None or data.empty:
            return {"ok": False, "error": f"无法获取 {symbol} 在 {start}~{end} 的数据"}
        strat = BacktestRunner.load_strategy(strategy)
        runner = BacktestRunner()
        result = runner.run(
            strategy=strat,
            symbol=symbol,
            data=data,
            params=params or {},
        )
    except Exception as e:
        _audit("run_backtest", {"symbol": symbol, "strategy": strategy}, f"ERROR: {e}")
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    metrics = getattr(result, "metrics", result)
    if hasattr(metrics, "to_dict"):
        metrics = metrics.to_dict()
    elif not isinstance(metrics, dict):
        metrics = {"summary": str(metrics)[:1000]}
    _audit("run_backtest", {"symbol": symbol, "strategy": strategy}, "OK")
    return {"ok": True, "symbol": symbol, "strategy": strategy, "metrics": metrics}


def generate_factor(
    description: str,
    category: str = "technical",
    evaluate: bool = True,
) -> Dict[str, Any]:
    """用 LLM 生成因子代码，并同步做 IC/IR 检验（需先配置 LLM API Key）。"""
    import asyncio

    from finhack_pro.webui.online_panel import panel_provider
    from finhack_pro.webui.strategy_routes import FactorGenerateRequest
    from finhack_pro.webui.strategy_routes import generate_factor as webui_generate

    req = FactorGenerateRequest(
        description=description,
        category=category,
        evaluate=evaluate,
    )

    async def _run():
        resp = await webui_generate(req)
        return resp.model_dump() if hasattr(resp, "model_dump") else resp

    result = asyncio.run(_run())
    _audit("generate_factor", {"description": description[:100]}, "OK")
    return result


# ============================================================
# 受控类（write，需 confirm=true）
# ============================================================

def evaluate_factor_code(code: str, confirm: bool = False) -> Dict[str, Any]:
    """在沙箱中执行自定义因子代码并做 IC 检验。需 confirm=true。"""
    _require_confirm({"confirm": confirm}, "evaluate_factor_code")
    from finhack_pro.screening.generated_factor_eval import evaluate_factor_code as ev
    from finhack_pro.webui.online_panel import panel_provider

    panel, warnings = panel_provider.get_panel()
    report = ev(code, panel, horizon=5, step=5, min_symbols=30)
    report["warnings"] = warnings
    _audit("evaluate_factor_code", {"code_len": len(code)}, f"compiled={report.get('compiled')}")
    return report


def update_config(path: str, value: Any, confirm: bool = False) -> Dict[str, Any]:
    """修改配置项并保存到 YAML。需 confirm=true。不支持修改密钥字段。"""
    _require_confirm({"confirm": confirm}, "update_config")
    if any(secret in path.lower() for secret in ("api_key", "token", "password", "secret")):
        _audit("update_config", {"path": path}, "REJECTED: 禁止通过MCP修改密钥字段")
        return {"ok": False, "error": "禁止通过 MCP 修改密钥字段，请在本地配置文件中设置"}

    from finhack_pro.config import get_config

    cfg = get_config()
    parts = path.split(".")
    obj = cfg
    for part in parts[:-1]:
        obj = getattr(obj, part, None)
        if obj is None:
            return {"ok": False, "error": f"配置项不存在: {path}"}
    if not hasattr(obj, parts[-1]):
        return {"ok": False, "error": f"配置项不存在: {path}"}
    old = getattr(obj, parts[-1])
    setattr(obj, parts[-1], value)
    cfg.save_to_yaml("config/local.yaml")
    _audit("update_config", {"path": path, "old": str(old)[:100], "new": str(value)[:100]}, "OK")
    return {"ok": True, "path": path, "old": old, "new": value, "note": "已保存到 config/local.yaml"}
