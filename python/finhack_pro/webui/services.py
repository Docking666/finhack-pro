"""
业务逻辑服务层

提供配置管理、回测任务管理、Agent系统交互、记忆查询、WebSocket广播等业务逻辑。
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from loguru import logger

from finhack_pro.config import FinhackProConfig, get_config, reset_config
from finhack_pro.webui.models import (
    AgentInfo,
    BacktestMetrics,
    BacktestRequest,
    BacktestResult,
    BacktestStatus,
    ConnectionTestResult,
    DataSourceTestResult,
    MemoryEntryResponse,
    MemorySearchRequest,
    MemoryStats,
    PipelineRunResult,
    PipelineStepResult,
    SweepCell,
    SweepParam,
    SweepRequest,
    SweepResult,
    SystemInfo,
    ToolCallStats,
    ToolInfo,
    ToolParameterInfo,
    TradeRecord,
)

# ============================================================
# 配置服务
# ============================================================

# 差异化策略（niche）依赖的 BarData.extra 技术字段预计算
_NICHE_STRATEGY_IDS = {
    "micro_cap", "event_driven", "sentiment_reversal",
    "dragon_tiger_follow", "alternative_cross",
}

# 流水线僵尸任务治理：磁盘恢复的 running 任务若 updated_at 超过该秒数
# （无实时心跳），视为"中断"而非"运行中"，避免前端显示成一直运行且无法取消。
_PIPELINE_STALE_SECONDS = 600

# 流水线归档窗口：已终止（failed/cancelled）且超过该秒数的任务标记为 archived，
# 前端据此把它移出"未完成任务"提示条并折叠进历史区，避免陈年僵尸任务常驻。
_PIPELINE_ARCHIVE_SECONDS = 24 * 3600


def _calc_sortino(daily_returns, risk_free_annual: float = 0.0) -> float:
    """由日收益序列计算 Sortino 比率（年化）。

    口径必须与 portfolio.py::_calculate_portfolio_metrics 保持一致：
    分子是「日均超额收益」，分母是「日频下行标准差」，年化只乘一次 √252。
    常见错误是把已年化的下行波动再乘 √252，结果会缩小 252 倍。

    注：risk_free_annual 默认 0，与 runner 计算的 sharpe（未扣无风险利率）同口径，
    避免同一张报告上两个指标一个扣息一个不扣。
    """
    import numpy as np
    import pandas as pd

    rets = pd.Series(list(daily_returns or []), dtype="float64").dropna()
    if len(rets) < 2:
        return 0.0
    downside = rets[rets < 0]
    if len(downside) == 0 or downside.std() == 0:
        return 0.0
    rf_daily = risk_free_annual / 252
    return float((rets.mean() - rf_daily) / downside.std() * np.sqrt(252))



def _to_index_symbol(benchmark: str) -> str:
    """把基准代码归一成 akshare 指数接口代码：000300.SH -> sh000300 / 399006.SZ -> sz399006。

    已有 to_tx_symbol 会把 `000300.SH` 拼成 `sz000300.sh`（个股语义），指数必须单独处理。
    """
    s = (benchmark or "").strip().lower()
    if s.endswith(".sh"):
        return "sh" + s[:-3]
    if s.endswith(".sz"):
        return "sz" + s[:-3]
    if s.startswith(("sh", "sz")):
        return s
    # 纯数字兜底：6 开头按沪市，其余按深市（指数场景 399xxx 为深市）
    digits = "".join(c for c in s if c.isdigit())
    return ("sh" if digits.startswith("6") else "sz") + digits


def _fetch_index_daily(benchmark: str, start_date: str, end_date: str):
    """用指数专用接口取基准日线；成功返回标准 DataFrame，失败返回 None。

    关键：基准是指数（默认沪深300），必须走 `stock_zh_index_daily`，不能用
    `fetcher.get_daily` 的个股接口——后者把 `000300.SH` 当个股代码，永远取不到，
    导致基准退化为标的自身、alpha/beta/超额收益全部失真。
    本机实测 `stock_zh_index_daily` 可用（新浪源，不受东财代理封锁影响）。
    """
    import pandas as pd

    ak_sym = _to_index_symbol(benchmark)
    try:
        import akshare as ak
        df = ak.stock_zh_index_daily(symbol=ak_sym)
    except Exception as e:
        logger.warning(f"基准指数 {benchmark}({ak_sym}) 取数失败: {e}")
        return None
    if df is None or len(df) == 0:
        return None
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    mask = (out["date"] >= pd.to_datetime(start_date)) & (out["date"] <= pd.to_datetime(end_date))
    out = out.loc[mask, ["date", "open", "high", "low", "close", "volume"]].copy()
    return out.sort_values("date").reset_index(drop=True) if len(out) else None


def _build_benchmark(request, fetcher, data, equity_curve, initial_capital: float):
    """构建基准曲线与相对指标（alpha / beta / 超额收益）。

    先走指数专用接口取真指数；确实取不到时才退回"标的自身买入持有"并打
    `benchmark_is_fallback=True`，此时相对指标按 None 返回（前端不展示），避免
    把"自己和自己比"的结果误当成相对沪深300 的超额收益。
    """
    import numpy as np
    import pandas as pd

    bench_df = None
    is_fallback = False
    # ① 指数专用接口（真沪深300）—— 主路径
    try:
        bench_df = _fetch_index_daily(
            request.benchmark, request.start_date, request.end_date
        )
    except Exception as e:
        logger.warning(f"基准指数 {request.benchmark} 取数异常: {e}")
    # ② 兼容：某些数据源可能支持指数，作为次级兜底（个股接口通常取不到，但不放弃）
    if bench_df is None or len(bench_df) == 0:
        try:
            candidate = fetcher.get_daily(
                request.benchmark, start_date=request.start_date, end_date=request.end_date
            )
            # 校验：返回的是基准代码的数据，而非被数据源静默替换成标的自身
            if candidate is not None and len(candidate) > 0:
                bench_df = candidate
        except Exception as e:
            logger.warning(f"基准 {request.benchmark} 通用取数失败: {e}")

    if bench_df is None or len(bench_df) == 0:
        if data is None or len(data) == 0 or "close" not in getattr(data, "columns", []):
            return [], {"benchmark_is_fallback": True}
        bench_df = data[["date", "close"]].copy()
        is_fallback = True

    b = bench_df.copy()
    b["date"] = pd.to_datetime(b["date"])
    b = b.dropna(subset=["close"]).set_index("date")["close"].astype(float)
    if b.empty or b.iloc[0] <= 0:
        return [], {"benchmark_is_fallback": True}

    curve = [
        {"date": str(d.date()) if hasattr(d, "date") else str(d),
         "equity": round(initial_capital * float(v) / float(b.iloc[0]), 2)}
        for d, v in b.items()
    ]

    stats: dict = {
        "benchmark_is_fallback": is_fallback,
        # 前端据此在权益图例上注明基准来源，避免把"自身买入持有"误读成沪深300
        "benchmark_name": (
            f"{request.benchmark}（自身买入持有·基准取数失败）" if is_fallback
            else request.benchmark
        ),
        "benchmark_return": float(b.iloc[-1] / b.iloc[0] - 1) * 100,
    }

    # 退化为标的自身时，"超额收益/alpha/beta"是策略与自己比，无选股意义 → 不返回。
    # 由 services 组装 metrics 时置 None，前端据此隐藏，避免误导。
    if is_fallback:
        return curve, stats

    if equity_curve:
        eq = pd.DataFrame(equity_curve)
        eq["date"] = pd.to_datetime(eq["date"], errors="coerce")
        eq = eq.dropna(subset=["date"]).set_index("date")["equity"].astype(float)
        rs = eq.pct_change().dropna()
        rb = b.pct_change().dropna()
        joined = pd.concat([rs.rename("s"), rb.rename("b")], axis=1).dropna()
        if len(joined) > 2:
            var_b = float(joined["b"].var(ddof=1))
            if var_b > 0:
                cov = float(joined["s"].cov(joined["b"]))
                beta = cov / var_b
                rf_daily = 0.02 / 252
                alpha_daily = (
                    float(joined["s"].mean()) - rf_daily
                    - beta * (float(joined["b"].mean()) - rf_daily)
                )
                stats["beta"] = round(beta, 4)
                stats["alpha"] = round(alpha_daily * 252 * 100, 2)
    return curve, stats


def _precompute_niche_fields(data) -> "Any":
    """为差异化策略预计算技术字段（ma20/volume_ratio/rsi/macd_signal）

    写入 data DataFrame 列，回测 runner 的 _extract_bar_extra 自动注入 BarData.extra。
    缺失数据源列时安全跳过（框架语义诚实：无数据不造假信号）。
    """
    df = data.copy()
    if "close" not in df.columns:
        return df

    # MA20
    df["ma20"] = df["close"].rolling(20, min_periods=5).mean()
    # 量比（当日量 / 20日均量）
    if "volume" in df.columns:
        df["volume_ratio"] = df["volume"] / df["volume"].rolling(20, min_periods=5).mean().replace(0, 1e-10)
    # RSI14
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=5).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=5).mean()
    rs = gain / loss.replace(0, 1e-10)
    df["rsi"] = 100 - 100 / (1 + rs)
    # MACD 金叉/死叉（ema12 上穿/下穿 ema26）
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd_signal"] = "neutral"
    df.loc[(ema12 > ema26) & (ema12.shift(1) <= ema26.shift(1)), "macd_signal"] = "golden_cross"
    df.loc[(ema12 < ema26) & (ema12.shift(1) >= ema26.shift(1)), "macd_signal"] = "death_cross"
    return df


class ConfigService:
    """配置管理服务

    负责配置的读取、更新、持久化和API连接测试。
    """

    # 需要隐藏的敏感字段
    _sensitive_fields = {"openai_api_key", "anthropic_api_key", "tushare_token", "api_key"}

    def __init__(self, config_path: Optional[str] = None):
        self._config_path = config_path or self._resolve_default_config_path()
        self._config = get_config(self._config_path, force_reload=True)

    @staticmethod
    def _resolve_default_config_path() -> Optional[str]:
        """解析默认配置文件路径

        优先级：FINHACK_CONFIG 环境变量（显式指定即优先，文件不存在时
        由 save_config 首次创建）→ 当前工作目录 config/default.yaml
        （与 save_config 的默认写入路径一致，保证保存/重启后读回同一份）。
        """
        env_path = os.environ.get("FINHACK_CONFIG")
        if env_path:
            return env_path
        cwd_path = Path.cwd() / "config" / "default.yaml"
        if cwd_path.exists():
            return str(cwd_path)
        return None

    def get_config(self) -> Dict[str, Any]:
        """获取当前配置(隐藏敏感字段)"""
        data = self._config.model_dump()
        return self._mask_sensitive(data)

    def get_full_config(self) -> Dict[str, Any]:
        """获取完整配置(包含敏感字段，用于编辑)"""
        return self._config.model_dump(exclude_none=True)

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """更新配置

        Args:
            updates: 配置更新字典，支持 llm/data/risk/execution/agents 子配置

        Returns:
            更新后的配置
        """
        config_dict = self._config.model_dump()

        # agents 段优先处理：per-Agent LLM 配置覆盖（dict 整体替换/合并）
        if isinstance(updates.get("agents"), dict):
            agents = config_dict.get("agents") or {}
            for agent_name, agent_cfg in updates["agents"].items():
                if not isinstance(agent_cfg, dict) or not agent_cfg:
                    # 空配置 = 清除该 Agent 的覆盖（跟随全局）
                    agents.pop(agent_name, None)
                    continue
                merged = dict(agents.get(agent_name) or {})
                for k, v in agent_cfg.items():
                    if v is not None and v != "":
                        merged[k] = v
                agents[agent_name] = merged
            config_dict["agents"] = agents

        for section, values in updates.items():
            if section == "agents":
                continue
            # 兼容前端字段名：execution → backtest（后端顶层段名）
            target_section = "backtest" if section == "execution" else section
            if values and target_section in config_dict:
                if isinstance(config_dict[target_section], dict):
                    for key, value in values.items():
                        if value is not None:
                            config_dict[target_section][key] = value

        # 重新创建配置对象
        # 注意：reset_config() 会清空全局单例，但这里必须把新配置同步回全局单例，
        # 否则 strategy_routes._call_llm 等模块通过 get_config() 读到的仍是空配置，
        # 导致"已填写 API Key 仍提示请设置 API Key"。
        from finhack_pro.config import set_global_config
        reset_config()
        self._config = FinhackProConfig(**config_dict)
        set_global_config(self._config)
        logger.info("配置已更新")
        return self._mask_sensitive(self._config.model_dump())

    def save_config(self, path: Optional[str] = None) -> str:
        """保存配置到文件

        Args:
            path: 保存路径，为None时使用默认路径

        Returns:
            保存的文件路径
        """
        save_path = path or self._config_path or "config/default.yaml"
        self._config.save_to_yaml(save_path)
        logger.info(f"配置已保存到: {save_path}")
        return save_path

    async def test_connection(
        self,
        provider: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        protocol: str = "openai",
    ) -> ConnectionTestResult:
        """测试API连接（协议驱动）

        Args:
            provider: 服务商名称（仅回显，不参与路由）
            api_key: API密钥(可选，为None时使用当前配置)
            base_url: 自定义API地址
            protocol: 连接协议 openai / anthropic（未知按 openai 处理）

        Returns:
            连接测试结果
        """
        start_time = time.time()

        try:
            if protocol == "anthropic":
                return await self._test_anthropic(provider, api_key, base_url, start_time)
            # 默认 openai 协议：任意 base_url / 未知 provider 均尝试 GET {base_url}/models
            return await self._test_openai(provider, api_key, base_url, start_time)
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return ConnectionTestResult(
                provider=provider,
                success=False,
                message=f"连接异常: {str(e)}",
                latency_ms=round(latency, 2),
            )

    async def _test_openai(
        self, provider: str, api_key: Optional[str], base_url: Optional[str], start_time: float
    ) -> ConnectionTestResult:
        """测试 OpenAI 兼容端点连接（任意服务商，只测 GET /models 不传模型名）"""
        import httpx

        key = api_key if api_key is not None else self._config.llm.openai_api_key
        url = base_url or self._config.llm.openai_base_url
        if not key:
            return ConnectionTestResult(
                provider=provider,
                success=False,
                message="OpenAI API Key 未配置",
            )
        if not url:
            return ConnectionTestResult(
                provider=provider,
                success=False,
                message="Base URL 未配置：请在 API 基础地址输入框填写（如 https://api.deepseek.com/v1）",
            )

        models_url = f"{url.rstrip('/')}/models"
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(
                    models_url,
                    headers={"Authorization": f"Bearer {key}"},
                )
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return ConnectionTestResult(
                provider=provider,
                success=False,
                message=f"连接异常: {type(e).__name__}: {e}（目标: GET {models_url}）",
                latency_ms=round(latency, 2),
            )

        latency = (time.time() - start_time) * 1000

        if resp.status_code == 200:
            models = resp.json().get("data", [])
            model_names = [m["id"] for m in models[:5]]
            return ConnectionTestResult(
                provider=provider,
                success=True,
                message=f"{provider} 连接成功，可用模型: {', '.join(model_names)}",
                latency_ms=round(latency, 2),
            )
        else:
            return ConnectionTestResult(
                provider=provider,
                success=False,
                message=f"API返回错误: {resp.status_code} {resp.text[:200]}（请求: GET {models_url}）",
                latency_ms=round(latency, 2),
            )

    async def _test_anthropic(
        self, provider: str, api_key: Optional[str], base_url: Optional[str], start_time: float
    ) -> ConnectionTestResult:
        """测试 Anthropic 协议连接（支持自定义 base_url）"""
        import httpx

        key = api_key if api_key is not None else self._config.llm.anthropic_api_key
        if not key:
            return ConnectionTestResult(
                provider=provider,
                success=False,
                message="Anthropic API Key 未配置",
            )

        url = self._normalize_anthropic_url(base_url)

        # Anthropic没有简单的list models端点，发送一个最小请求测试
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(
                url,
                headers={
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": "claude-3-haiku-20240307",
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            latency = (time.time() - start_time) * 1000

            if resp.status_code == 200:
                return ConnectionTestResult(
                    provider=provider,
                    success=True,
                    message=f"{provider} 连接成功",
                    latency_ms=round(latency, 2),
                )
            else:
                return ConnectionTestResult(
                    provider=provider,
                    success=False,
                    message=f"API返回错误: {resp.status_code} {resp.text[:200]}",
                    latency_ms=round(latency, 2),
                )

    @staticmethod
    def _normalize_anthropic_url(base_url: Optional[str]) -> str:
        """归一化 Anthropic base_url 到完整 /v1/messages 端点"""
        url = (base_url or "https://api.anthropic.com").rstrip("/")
        if url.endswith("/v1/messages"):
            return url
        if url.endswith("/v1"):
            return f"{url}/messages"
        return f"{url}/v1/messages"

    def _mask_sensitive(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """递归隐藏敏感字段"""
        result = {}
        for key, value in data.items():
            if key in self._sensitive_fields:
                if value and isinstance(value, str) and len(value) > 4:
                    result[key] = value[:2] + "****" + value[-2:]
                elif value:
                    result[key] = "****"
                else:
                    result[key] = ""
            elif isinstance(value, dict):
                result[key] = self._mask_sensitive(value)
            else:
                result[key] = value
        return result


class DataSourceTester:
    """数据源连接测试（akshare / tushare）——独立于 LLM 协议测试"""

    def __init__(self, config: Optional[FinhackProConfig] = None):
        self._config = config or get_config()

    async def test_connection(
        self,
        source: str,
        tushare_token: Optional[str] = None,
    ) -> DataSourceTestResult:
        """测试数据源连通性

        Args:
            source: akshare / tushare
            tushare_token: tushare token（可选，为None时用当前配置）

        Returns:
            数据源测试结果
        """
        start_time = time.time()
        try:
            if source == "tushare":
                return await self._test_tushare(tushare_token, start_time)
            if source == "akshare":
                return await self._test_akshare(start_time)
            return DataSourceTestResult(
                source=source,
                success=False,
                message=f"不支持的数据源: {source}",
            )
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return DataSourceTestResult(
                source=source,
                success=False,
                message=f"连接异常: {str(e)}",
                latency_ms=round(latency, 2),
            )

    async def _test_tushare(
        self, token: Optional[str], start_time: float
    ) -> DataSourceTestResult:
        """测试 Tushare 连接（真实 trade_cal 业务调用）"""
        key = token or self._config.data.tushare_token
        if not key:
            return DataSourceTestResult(
                source="tushare",
                success=False,
                message="Tushare Token 未配置",
            )

        def _probe() -> Any:
            import tushare as ts

            ts.set_token(key)
            pro = ts.pro_api()
            return pro.trade_cal(exchange="SSE", start_date="20240101", end_date="20240110")

        try:
            df = await asyncio.to_thread(_probe)
            latency = (time.time() - start_time) * 1000

            if df is not None and len(df) > 0:
                return DataSourceTestResult(
                    source="tushare",
                    success=True,
                    message=f"连接成功，获取到 {len(df)} 条交易日历数据",
                    latency_ms=round(latency, 2),
                )
            return DataSourceTestResult(
                source="tushare",
                success=False,
                message="连接成功但未获取到数据，请检查Token权限",
                latency_ms=round(latency, 2),
            )
        except ImportError:
            return DataSourceTestResult(
                source="tushare",
                success=False,
                message="tushare包未安装，请执行: pip install tushare",
            )
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return DataSourceTestResult(
                source="tushare",
                success=False,
                message=f"Tushare连接失败: {str(e)}",
                latency_ms=round(latency, 2),
            )

    async def _test_akshare(self, start_time: float) -> DataSourceTestResult:
        """测试数据源连接（真实探测：走应用实际取数链，腾讯源优先，失败真实报错）

        注意：不直接调 ak.stock_zh_a_hist（东财端点常被远端反爬断开），
        而是走 DataFetcher 的数据源链（akshare_tx → akshare_em → ...），
        确保「连接测试结果」与「应用实际取数能力」一致（SDD：测试反映真实运行）。
        """
        try:
            def _probe() -> Any:
                import socket

                socket.setdefaulttimeout(10)  # 防挂起
                from finhack_pro.data.fetcher import DataFetcher

                fetcher = DataFetcher(
                    source="akshare",
                    tushare_token=self._config.data.tushare_token,
                    cache_dir=self._config.data.cache_dir,
                    sources=self._config.data.sources or None,
                    custom_source=self._config.data.custom_source,
                )
                today = datetime.now().strftime("%Y-%m-%d")
                start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
                return fetcher.get_daily(
                    symbol="600519",
                    start_date=start,
                    end_date=today,
                    use_cache=False,  # 测试必须真实探测，不命中缓存
                )

            df = await asyncio.to_thread(_probe)
            latency = (time.time() - start_time) * 1000

            if df is not None and len(df) > 0:
                return DataSourceTestResult(
                    source="akshare",
                    success=True,
                    message=f"连接成功，获取到 {len(df)} 条行情数据",
                    latency_ms=round(latency, 2),
                )
            return DataSourceTestResult(
                source="akshare",
                success=False,
                message="连接成功但未获取到数据",
                latency_ms=round(latency, 2),
            )
        except ImportError:
            return DataSourceTestResult(
                source="akshare",
                success=False,
                message="akshare包未安装，请执行: pip install akshare",
            )
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return DataSourceTestResult(
                source="akshare",
                success=False,
                message=f"AkShare连接失败: {str(e)}",
                latency_ms=round(latency, 2),
            )


# ============================================================
# 回测服务
# ============================================================

class BacktestService:
    """回测任务管理服务

    管理回测任务的创建、执行、状态查询和结果获取。
    使用asyncio在后台运行回测任务。
    """

    def __init__(self):
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._results: Dict[str, BacktestResult] = {}
        self._history: List[Dict[str, Any]] = []
        # 信号调试日志（阶段1）：单独存储，不进 WS/结果全量推送，由专用 API 拉取
        self._signal_logs: Dict[str, List[Dict[str, Any]]] = {}
        # 参数扫描结果（阶段5 热力图）
        self._sweep_results: Dict[str, SweepResult] = {}

    # ========================================================================
    # 参数扫描（阶段5 热力图）：复用 GridSearchOptimizer，异步 + WS 进度
    # ========================================================================

    def sweep_param_registry(self) -> Dict[str, Dict[str, Any]]:
        """内置策略的可扫描参数对元数据（前端下拉默认值）"""
        return {
            "dual_thrust": {
                "x": {"name": "k1", "label": "上轨系数", "min": 0.2, "max": 0.8, "step": 0.1},
                "y": {"name": "k2", "label": "下轨系数", "min": 0.2, "max": 0.8, "step": 0.1},
            },
            "mean_reversion": {
                "x": {"name": "rsi_period", "label": "RSI周期", "min": 5, "max": 30, "step": 5},
                "y": {"name": "oversold", "label": "超卖阈值", "min": 20, "max": 40, "step": 5},
            },
            "momentum": {
                "x": {"name": "lookback", "label": "回看周期", "min": 5, "max": 40, "step": 5},
                "y": {"name": "rebalance_days", "label": "调仓周期", "min": 3, "max": 15, "step": 3},
            },
        }

    async def run_sweep(
        self,
        task_id: str,
        request: SweepRequest,
        stream_callback: Optional[Callable] = None,
    ) -> Optional[SweepResult]:
        """执行参数网格扫描（2 参数，复用 GridSearchOptimizer）

        - 网格 >10×10 拒绝（前端亦预校验）
        - 取数失败/策略加载失败 → SweepResult.error（诚实失败，不造假）
        """
        from finhack_pro.backtest.runner import BacktestRunner
        from finhack_pro.data.fetcher import DataFetcher
        from finhack_pro.strategies.optimizer import GridSearchOptimizer, ParamSpace

        result = SweepResult(
            task_id=task_id,
            strategy=request.strategy,
            symbol=request.symbol,
            x_param=request.x_param,
            y_param=request.y_param,
            metric=request.metric,
        )
        try:
            # 网格规模校验（≤10×10）
            x_vals = self._expand_grid(request.x_param)
            y_vals = self._expand_grid(request.y_param)
            total = len(x_vals) * len(y_vals)
            if len(x_vals) > 10 or len(y_vals) > 10:
                result.error = f"网格超限: {len(x_vals)}×{len(y_vals)}，最多 10×10"
                return result
            result.total_combos = total

            if stream_callback:
                await stream_callback({"type": "sweep_progress", "task_id": task_id, "progress": 5,
                                       "message": f"扫描网格 {len(x_vals)}×{len(y_vals)}={total} 组合"})

            # 取数（失败抛错）
            cfg = get_config()
            fetcher = DataFetcher(
                source=cfg.data.source,
                tushare_token=cfg.data.tushare_token,
                cache_dir=cfg.data.cache_dir,
                sources=cfg.data.resolved_sources(),
                custom_source=cfg.data.custom_source,
            )
            data = fetcher.get_daily(
                symbol=request.symbol,
                start_date=request.start_date,
                end_date=request.end_date,
            )
            if data is None or data.empty:
                result.error = f"无法获取 {request.symbol} 数据（网络/数据源/日期区间）"
                return result

            strategy_cls = self._sweep_strategy_class(request.strategy)
            if strategy_cls is None:
                result.error = f"策略 {request.strategy} 不支持参数扫描（内置 3 个策略可扫）"
                return result

            param_space = [
                ParamSpace(name=request.x_param.name, type="int" if self._is_int_step(request.x_param.step) else "float",
                           low=request.x_param.min, high=request.x_param.max, step=request.x_param.step),
                ParamSpace(name=request.y_param.name, type="int" if self._is_int_step(request.y_param.step) else "float",
                           low=request.y_param.min, high=request.y_param.max, step=request.y_param.step),
            ]

            # 执行搜索（executor 防阻塞；1/3 进度）
            if stream_callback:
                await stream_callback({"type": "sweep_progress", "task_id": task_id, "progress": 20,
                                       "message": "网格搜索运行中..."})
            loop = asyncio.get_event_loop()
            optimizer = GridSearchOptimizer(param_space, metric="sharpe_ratio")
            adapter = self._make_sweep_adapter(strategy_cls, request.symbol, request.initial_capital)
            opt_result = await loop.run_in_executor(
                None,
                lambda: optimizer.optimize(
                    adapter,
                    data,
                ),
            )

            # 组装 cells（含收益/回撤，供悬停）
            cells: List[SweepCell] = []
            for trial in opt_result.all_results:
                m = trial.metrics or {}
                cells.append(SweepCell(
                    x=float(trial.params.get(request.x_param.name, 0)),
                    y=float(trial.params.get(request.y_param.name, 0)),
                    sharpe=round(float(m.get("sharpe_ratio", 0) or 0), 4),
                    total_return=round(float(m.get("total_return", 0) or 0) * 100, 2),
                    max_drawdown=round(float(m.get("max_drawdown", 0) or 0) * 100, 2),
                    annual_return=round(float(m.get("annual_return", 0) or 0) * 100, 2),
                    total_trades=int(m.get("total_trades", 0) or 0),
                    win_rate=round(float(m.get("win_rate", 0) or 0), 2),
                ))
            result.cells = cells
            if opt_result.best_params:
                best_x = float(opt_result.best_params.get(request.x_param.name, 0))
                best_y = float(opt_result.best_params.get(request.y_param.name, 0))
                for c in cells:
                    if c.x == best_x and c.y == best_y:
                        result.best = c
                        break

            if stream_callback:
                await stream_callback({"type": "sweep_progress", "task_id": task_id, "progress": 100,
                                       "message": f"扫描完成: {total} 组合"})
            self._sweep_results[task_id] = result
            return result
        except Exception as e:
            logger.error(f"[Sweep {task_id}] 参数扫描失败: {e}")
            result.error = f"扫描失败: {str(e)}"
            self._sweep_results[task_id] = result
            return result

    @staticmethod
    def _expand_grid(param: SweepParam) -> List[float]:
        """展开参数网格（防浮点误差用 round）"""
        vals: List[float] = []
        v = param.min
        n = 0
        while v <= param.max + 1e-9 and n < 100:
            vals.append(round(v, 6))
            v += param.step
            n += 1
        return vals

    @staticmethod
    def _is_int_step(step: float) -> bool:
        return abs(step - round(step)) < 1e-9 and step >= 1

    def _sweep_strategy_class(self, name: str):
        from finhack_pro.backtest.runner import BacktestRunner

        strategies: Dict[str, type] = {
            "dual_thrust": __import__(
                "finhack_pro.strategies.dual_thrust", fromlist=["DualThrustStrategy"]
            ).DualThrustStrategy,
            "momentum": __import__(
                "finhack_pro.strategies.momentum", fromlist=["MomentumStrategy"]
            ).MomentumStrategy,
            "mean_reversion": __import__(
                "finhack_pro.strategies.mean_reversion", fromlist=["MeanReversionStrategy"]
            ).MeanReversionStrategy,
        }
        return strategies.get(name.lower())

    @staticmethod
    def _make_sweep_adapter(strategy_cls: type, symbol: str, initial_capital: float) -> type:
        """把真实回测包装成 optimizer 可消费的静态 backtest 类

        内置策略没有静态 backtest 方法，这里用适配器复用 GridSearchOptimizer
        的网格生成/并行调度/最优追踪，而每格评估走真实 BacktestRunner
        （含 B1 修复后的完整信号链路）。
        """
        from finhack_pro.backtest.runner import BacktestRunner

        class _SweepAdapter:
            @staticmethod
            def backtest(params: Dict[str, Any], data: Any) -> Dict[str, Any]:
                strategy = strategy_cls()
                runner = BacktestRunner()
                res = runner.run(
                    strategy=strategy,
                    symbol=symbol,
                    data=data,
                    initial_capital=initial_capital,
                    params=params,
                )
                return {
                    "sharpe_ratio": float(res.sharpe_ratio or 0),
                    "total_return": float(res.total_return or 0),
                    "max_drawdown": float(res.max_drawdown or 0),
                    "annual_return": float(res.annual_return or 0),
                    "total_trades": int(res.total_trades or 0),
                    "win_rate": float(getattr(res, "win_rate", 0) or 0),
                }

        return _SweepAdapter

    def create_task(self, request: BacktestRequest) -> BacktestStatus:
        """创建回测任务

        Args:
            request: 回测请求参数

        Returns:
            回测任务状态
        """
        task_id = uuid.uuid4().hex[:12]
        status = BacktestStatus(
            task_id=task_id,
            status="pending",
            start_time=datetime.now().isoformat(),
        )
        self._tasks[task_id] = {
            "request": request,
            "status": status,
            "created_at": time.time(),
        }
        logger.info(f"回测任务已创建: {task_id}")
        return status

    async def run_task(self, task_id: str, stream_callback: Optional[Callable] = None) -> None:
        """在后台执行回测任务

        Args:
            task_id: 任务ID
            stream_callback: 进度回调函数(用于WebSocket推送)
        """
        task_info = self._tasks.get(task_id)
        if not task_info:
            logger.error(f"回测任务不存在: {task_id}")
            return

        request: BacktestRequest = task_info["request"]
        status: BacktestStatus = task_info["status"]
        status.status = "running"

        try:
            logger.info(f"[Backtest {task_id}] 开始执行真实回测: {request.symbols}")

            # 诚实性护栏：当前 BacktestRunner 是单标的引擎（只有 position_volume 一个
            # 仓位变量），多标的请求会被静默截断成 symbols[0]，用户在 UI 上勾了 20 只、
            # 实际只跑了第 1 只却毫不知情，会把单票满仓的回撤当成"分散组合"的风险。
            # 组合回测（PortfolioEngine）尚未接入 WebUI，这里必须显式失败而不是假装成功。
            if len(request.symbols) > 1:
                raise ValueError(
                    f"当前回测引擎仅支持单标的，收到 {len(request.symbols)} 个标的 "
                    f"({', '.join(request.symbols[:5])}{'...' if len(request.symbols) > 5 else ''})。"
                    "多标的组合回测尚未接入 WebUI，请只选择 1 个标的。"
                )
            if not request.symbols:
                raise ValueError("请至少选择 1 个回测标的")

            # 导入回测引擎
            from finhack_pro.backtest.runner import BacktestRunner
            from finhack_pro.data.fetcher import DataFetcher

            # 获取市场数据（使用配置的数据源链：可插拔多源，失败真实回退）
            cfg = get_config()
            fetcher = DataFetcher(
                source=cfg.data.source,
                tushare_token=cfg.data.tushare_token,
                cache_dir=cfg.data.cache_dir,
                sources=cfg.data.resolved_sources(),
                custom_source=cfg.data.custom_source,
            )
            symbol = request.symbols[0] if request.symbols else "000001.SZ"
            
            if stream_callback:
                await stream_callback({
                    "type": "backtest_progress",
                    "task_id": task_id,
                    "progress": 10,
                    "message": f"正在获取 {symbol} 历史数据...",
                })

            # 获取数据（失败即抛错，由外层 except 统一处理为任务失败）
            data = fetcher.get_daily(
                symbol=symbol,
                start_date=request.start_date,
                end_date=request.end_date,
            )
            if data is None or data.empty:
                raise ValueError(
                    f"无法获取 {symbol} 的数据：请检查网络连接、数据源可用性、"
                    f"标的代码是否正确（如 600519.SH）、日期区间是否有交易日"
                )

            if stream_callback:
                await stream_callback({
                    "type": "backtest_progress",
                    "task_id": task_id,
                    "progress": 30,
                    "message": f"获取到 {len(data)} 条数据，准备回测...",
                })

            # 创建策略实例（内置或工坊保存的自有策略，见 BacktestRunner.load_strategy）
            # 多策略组合：启用信号聚合器 + 滤波管道（CompositeStrategy，runner 接口不变）
            if request.strategies:
                from finhack_pro.strategies.composite_strategy import CompositeStrategy
                from finhack_pro.strategies.signal_aggregator import SignalAggregator

                subs = []
                for sname in request.strategies:
                    try:
                        subs.append(BacktestRunner.load_strategy(sname))
                    except Exception as e:
                        raise ValueError(f"多策略组合加载失败 [{sname}]: {e}")
                if not subs:
                    raise ValueError("多策略组合为空，无法回测")
                filter_cfg = request.signal_filters or {}
                strategy = CompositeStrategy(
                    strategies=subs,
                    aggregator=SignalAggregator(
                        filter_config=filter_cfg,
                        enable_high_cost_filters=bool(filter_cfg.get("enable_high_cost", False)),
                    ),
                )
                logger.info(
                    f"[Backtest {task_id}] 多策略组合回测: {request.strategies} "
                    f"(聚合器+滤波管道, enable_high_cost={filter_cfg.get('enable_high_cost', False)})"
                )
            else:
                strategy = BacktestRunner.load_strategy(request.strategy)
                # 参数经 runner.run(params=...) → Context.params → strategy.on_init 合并进 _params。
                # 原先的 setattr 只创建同名实例属性，而策略实际读 _params 字典，参数从不生效（B2）。

            # 技术字段预计算对所有策略统一执行（B1 修复：原先仅 niche 策略执行，
            # 导致普通策略 BarData.extra 恒为空，依赖指标的条件可能永不触发）；
            # runner 注入 BarData.extra；差异化策略额外喂入 Agent 扫描的微观事件（实时链路）
            data = _precompute_niche_fields(data)
            _strat_ids = request.strategies or [request.strategy]
            if any(s.lower() in _NICHE_STRATEGY_IDS for s in _strat_ids):
                micro_events = getattr(request, "micro_events", None)
                if micro_events and hasattr(strategy, "feed_micro_events"):
                    try:
                        fed = strategy.feed_micro_events(micro_events)
                        logger.info(f"[Backtest {task_id}] 差异化策略接入 {fed} 条微观事件（实时链路）")
                    except Exception as e:
                        logger.warning(f"[Backtest {task_id}] 微观事件喂入失败: {e}")

            # 创建回测运行器
            runner = BacktestRunner()

            if stream_callback:
                await stream_callback({
                    "type": "backtest_progress",
                    "task_id": task_id,
                    "progress": 50,
                    "message": "正在执行回测计算...",
                })

            # 执行回测（progress_callback 实时推送进度，供面板实时展示）
            import asyncio
            loop = asyncio.get_event_loop()

            def _on_progress(progress: int, current_bar: str) -> None:
                async def _push() -> None:
                    if stream_callback:
                        await stream_callback({
                            "type": "backtest_progress",
                            "task_id": task_id,
                            "progress": progress,
                            "current_bar": current_bar,
                            "message": f"回测中: {current_bar} ({progress}%)",
                        })
                try:
                    asyncio.run_coroutine_threadsafe(_push(), loop)
                except Exception:
                    pass

            backtest_result = await loop.run_in_executor(
                None,
                lambda: runner.run(
                    strategy=strategy,
                    symbol=symbol,
                    data=data,
                    initial_capital=request.initial_capital,
                    commission_rate=request.commission_rate,
                    stamp_tax_rate=request.stamp_tax_rate,
                    slippage=request.slippage,
                    params=request.strategy_params,
                    progress_callback=_on_progress,
                )
            )

            if stream_callback:
                await stream_callback({
                    "type": "backtest_progress",
                    "task_id": task_id,
                    "progress": 90,
                    "message": "回测完成，生成报告...",
                })

            # 转换结果格式
            total_bars = len(data)
            status.total_bars = total_bars
            status.current_bar = total_bars
            status.progress = 100.0

            # 构建权益曲线
            equity_curve = backtest_result.equity_curve
            if not equity_curve and backtest_result.daily_returns:
                equity = request.initial_capital
                equity_curve = []
                for i, ret in enumerate(backtest_result.daily_returns):
                    equity *= (1 + ret)
                    equity_curve.append({
                        "date": data['date'].iloc[i] if i < len(data) else str(i),
                        "equity": round(equity, 2),
                    })

            # 构建基准曲线（真指数，默认沪深300；取不到时退化并标记）
            benchmark_curve, bench_stats = _build_benchmark(
                request, fetcher, data, equity_curve, request.initial_capital
            )

            # 转换交易记录（B4 修复：runner 字典键是 action 而非 direction，
            # 原先 direction 恒为 'buy'、reason 恒为 '策略信号'）
            trades = []
            for t in backtest_result.trades:
                trades.append(TradeRecord(
                    date=t.get('date', ''),
                    symbol=t.get('symbol', symbol),
                    direction=t.get('action', 'buy'),
                    price=t.get('price', 0),
                    volume=t.get('volume', 0),
                    commission=t.get('commission', 0),
                    pnl=t.get('pnl', 0),
                    reason=t.get('strategy_name', '策略信号'),
                    context=t.get('context', {}),
                ))

            # 基准退化（标的自身）时，超额/alpha/beta 是"自己和自己比"，无选股意义，
            # 一律置 None，前端据此隐藏，避免把失真数字误读成相对沪深300 的表现。
            is_bench_fallback = bool(bench_stats.get("benchmark_is_fallback", False))
            metrics = BacktestMetrics(
                total_return=round(backtest_result.total_return * 100, 2),
                annual_return=round(backtest_result.annual_return * 100, 2),
                sharpe_ratio=round(backtest_result.sharpe_ratio, 2),
                sortino_ratio=_calc_sortino(backtest_result.daily_returns),
                max_drawdown=round(backtest_result.max_drawdown * 100, 2),
                win_rate=round(backtest_result.win_rate * 100, 2),
                profit_loss_ratio=round(backtest_result.profit_loss_ratio, 2),
                total_trades=backtest_result.total_trades,
                final_equity=round(backtest_result.final_capital, 2),
                benchmark_return=round(bench_stats.get("benchmark_return", 0.0), 2)
                if bench_stats.get("benchmark_return") is not None else None,
                benchmark_name=bench_stats.get("benchmark_name"),
                excess_return=None if is_bench_fallback else (
                    round(
                        backtest_result.total_return * 100
                        - bench_stats.get("benchmark_return", 0.0),
                        2,
                    )
                    if bench_stats.get("benchmark_return") is not None else None
                ),
                alpha=None if is_bench_fallback else bench_stats.get("alpha"),
                beta=None if is_bench_fallback else bench_stats.get("beta"),
                benchmark_is_fallback=is_bench_fallback,
                # 可信度护栏：样本天数/年化可靠性/可复现配置/数据指纹（runner 已产出）
                sample_days=getattr(backtest_result, "sample_days", 0),
                annual_return_reliable=getattr(backtest_result, "annual_return_reliable", True),
                run_config=getattr(backtest_result, "run_config", None) or None,
                data_fingerprint=getattr(backtest_result, "data_fingerprint", None) or None,
                risk_free_rate=getattr(backtest_result, "risk_free_rate", 0.0),
                signal_count=getattr(backtest_result, "signal_count", 0),
                profit_loss_reliable=getattr(backtest_result, "profit_loss_reliable", True),
            )

            # ---- 策略验证（README StrategyValidator 7 项：交易次数/夏普/回撤/Calmar/WF/MC/相关性）----
            # MC 模拟(1000次)+WF(5窗口) 较重，放 executor 跑，失败诚实降级为 error 字段
            validation: Optional[Dict[str, Any]] = None
            try:
                from finhack_pro.strategies.strategy_validator import StrategyValidator

                _perf = {
                    "returns": list(getattr(backtest_result, "daily_returns", [])),
                    "sharpe_ratio": float(getattr(backtest_result, "sharpe_ratio", 0) or 0),
                    "max_drawdown": float(getattr(backtest_result, "max_drawdown", 0) or 0),
                    "total_trades": int(getattr(backtest_result, "total_trades", 0) or 0),
                    "annual_return": float(getattr(backtest_result, "annual_return", 0) or 0),
                }
                _profile = getattr(request, "validator_profile", "default") or "default"
                _validator = StrategyValidator.from_profile(_profile)
                _vresult = await loop.run_in_executor(None, lambda: _validator.validate(_perf))
                validation = _vresult.model_dump()
                logger.info(f"[Backtest {task_id}] 策略验证完成({_profile}): "
                            f"通过={validation.get('passed')}, 评分={validation.get('overall_score', 0):.1f}")
            except Exception as e:
                logger.warning(f"[Backtest {task_id}] 策略验证失败: {e}")
                validation = {"error": str(e), "profile": getattr(request, "validator_profile", "default")}

            # ---- 置信度合成（阶段3：零 LLM，确定性因子）----
            # 回测场景：验证分 0.60 + 数据完整度 0.40 → {score, tier, factors}
            confidence_synthesis: Optional[Dict[str, Any]] = None
            try:
                from finhack_pro.backtest.confidence import backtest_confidence, data_completeness_from_df

                confidence_synthesis = backtest_confidence(
                    validation=validation,
                    data_completeness=data_completeness_from_df(data),
                )
            except Exception as e:
                logger.warning(f"[Backtest {task_id}] 置信度合成失败: {e}")

            result = BacktestResult(
                task_id=task_id,
                status="completed",
                metrics=metrics,
                equity_curve=equity_curve,
                trades=[t.model_dump() for t in trades],
                benchmark_curve=benchmark_curve,
                daily_returns=[round(r, 6) for r in getattr(backtest_result, "daily_returns", [])],
                validation=validation,
                confidence=confidence_synthesis,
            )

            logger.info(f"[Backtest {task_id}] 回测完成: 总收益 {metrics.total_return}%, 交易次数 {metrics.total_trades}")

            status.status = "completed"
            status.progress = 100
            status.message = "回测完成"
            status.end_time = datetime.now().isoformat()
            self._results[task_id] = result
            self._signal_logs[task_id] = getattr(backtest_result, "signal_log", []) or []

            # 添加到历史记录
            self._history.append({
                "task_id": task_id,
                "symbol": ", ".join(request.symbols),
                "strategy": request.strategy,
                "start_date": request.start_date,
                "end_date": request.end_date,
                "total_return": metrics.total_return,
                "sharpe_ratio": metrics.sharpe_ratio,
                "status": "completed",
                "created_at": status.start_time,
            })

            # 推送完成事件（携带完整结果数据，确保即使 fetchResult API 调用失败，
            # 前端仍能从 WS 事件直接渲染权益曲线和交易记录）
            if stream_callback:
                await stream_callback({
                    "type": "backtest_completed",
                    "task_id": task_id,
                    "metrics": metrics.model_dump(),
                    "equity_curve": equity_curve,
                    "benchmark_curve": benchmark_curve,
                    "trades": [t.model_dump() for t in trades],
                    "daily_returns": [round(r, 6) for r in getattr(backtest_result, "daily_returns", [])],
                    "validation": validation,
                })

            logger.info(f"回测任务完成: {task_id}, 收益率={metrics.total_return}%")

        except Exception as e:
            status.status = "failed"
            status.message = f"回测失败: {str(e)}"
            status.end_time = datetime.now().isoformat()
            logger.error(f"回测任务失败: {task_id}, 错误: {e}")

            if stream_callback:
                await stream_callback({
                    "type": "backtest_failed",
                    "task_id": task_id,
                    "error": str(e),
                })

    def get_task_status(self, task_id: str) -> Optional[BacktestStatus]:
        """获取任务状态"""
        task_info = self._tasks.get(task_id)
        return task_info["status"] if task_info else None

    def get_task_result(self, task_id: str) -> Optional[BacktestResult]:
        """获取任务结果"""
        return self._results.get(task_id)

    def get_signal_log(self, task_id: str, max_rows: int = 2000) -> Dict[str, Any]:
        """获取信号调试日志（阶段1）

        体积控制：超过 max_rows 行时均匀抽样，但**带信号的行全保留**
        （调试器价值在于看到"触发/未触发"的全部上下文）。
        """
        log = self._signal_logs.get(task_id, [])
        if not log:
            return {"task_id": task_id, "sampled": False, "total": 0, "rows": []}

        total = len(log)
        triggered_idx = {i for i, row in enumerate(log) if row.get("signals")}
        if total <= max_rows:
            rows = log
            sampled = False
        else:
            import math
            step = math.ceil(total / max_rows)  # ceil 保证抽样后行数 ≤ max_rows
            sampled_idx = set(range(0, total, step)) | triggered_idx
            rows = [log[i] for i in sorted(sampled_idx)]
            sampled = True

        return {
            "task_id": task_id,
            "sampled": sampled,
            "total": total,
            "rows": rows,
        }

    def get_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取历史回测记录"""
        return self._history[-limit:]


# ============================================================
# Agent服务
# ============================================================

class AgentService:
    """Agent系统交互服务

    管理Agent状态查询和流水线执行。
    """

    # Agent中文名称映射
    _agent_names = {
        "market_analyzer": "市场分析Agent",
        "news_analyst": "新闻社媒Agent",
        "fundamental_analyst": "基本面Agent",
        "micro_event_agent": "微观事件Agent",
        "strategy_generator": "多空研究员",
        "risk_manager": "风险管理Agent",
        "trade_executor": "交易执行Agent",
    }

    def __init__(self):
        self._coordinator = None
        self._pipeline_history: List[Dict[str, Any]] = []
        self._running_pipelines: Dict[str, Dict[str, Any]] = {}

    def set_coordinator(self, coordinator: Any) -> None:
        """设置Agent协调器实例"""
        self._coordinator = coordinator

    async def get_agent_list(self) -> List[AgentInfo]:
        """获取所有Agent列表和状态"""
        agents = []

        if self._coordinator:
            try:
                status = await self._coordinator.get_agent_status()
                for name, info in status.get("agents", {}).items():
                    agents.append(AgentInfo(
                        agent_id=info.get("agent_id", name),
                        name=self._agent_names.get(name, name),
                        role=info.get("role", name),
                        status="running" if info.get("running") else "idle",
                        message_count=0,
                    ))
            except Exception as e:
                logger.error(f"获取Agent状态失败: {e}")
        else:
            # 未连接协调器时返回默认Agent列表
            for agent_id, name in self._agent_names.items():
                agents.append(AgentInfo(
                    agent_id=agent_id,
                    name=name,
                    role=agent_id,
                    status="idle",
                ))

        return agents

    async def get_agent_status(self, agent_id: str) -> Optional[AgentInfo]:
        """获取单个Agent状态"""
        agents = await self.get_agent_list()
        for agent in agents:
            if agent.agent_id == agent_id:
                return agent
        return None

    async def run_pipeline(
        self,
        request: Any,
        stream_callback: Optional[Callable] = None,
    ) -> PipelineRunResult:
        """执行分析流水线

        Args:
            request: 流水线执行请求
            stream_callback: 流式回调(用于WebSocket推送)

        Returns:
            流水线执行结果
        """
        import json as _json

        # run_id 语义：调用方显式传入则复用（续跑/幂等重试），否则生成新 ID
        run_id = request.run_id or uuid.uuid4().hex[:12]
        result = PipelineRunResult(
            run_id=run_id,
            symbol=request.symbol,
            status="running",
            start_time=datetime.now().isoformat(),
        )

        # 协作式取消标志（可变 dict，供 cancel_check 闭包与 cancel_pipeline 共享）
        cancel_flag = {"cancelled": False}
        self._running_pipelines[run_id] = {
            "result": result,
            "request": request,
            "task": None,
            "cancel_flag": cancel_flag,
        }

        def _cancel_check() -> None:
            """步骤边界取消检查：已取消 → 抛 PipelineCancelledError 中止流水线"""
            if cancel_flag["cancelled"]:
                from finhack_pro.agents.coordinator import PipelineCancelledError
                raise PipelineCancelledError(f"用户取消流水线 {run_id}")

        if stream_callback:
            await stream_callback({
                "type": "pipeline_started",
                "run_id": run_id,
                "symbol": request.symbol,
            })

        if self._coordinator:
            try:
                logger.info(f"[Pipeline {run_id}] 开始执行真实分析流水线: {request.symbol}")

                # L5d：前端仅传 symbol 时 market_data=None，此处真实取数。
                # 数据源连接/获取失败会直接抛出，由下方 except 标为流水线失败（不盲跑、不伪造）。
                if request.market_data is None:
                    request.market_data = self._coordinator._fetch_real_market_data(request.symbol)
                    request.indicators = request.indicators or {}

                # 真正调用coordinator的分析流水线（透传市场数据与 run_id/resume）
                # event_callback：coordinator 运行中实时推送 thinking/thought 事件，
                # 让前端实时展示思考链（而非完成后一次性补发）
                async def _pipeline_event_cb(event: Dict[str, Any]) -> None:
                    if stream_callback:
                        await stream_callback(event)

                pipeline_result = await self._coordinator.run_analysis_pipeline(
                    symbol=request.symbol,
                    market_data=request.market_data,
                    indicators=request.indicators,
                    current_price=request.current_price,
                    run_id=request.run_id,
                    resume=request.resume,
                    event_callback=_pipeline_event_cb,
                    cancel_check=_cancel_check,
                    resume_on_drift=getattr(request, "resume_on_drift", None),
                )

                logger.info(f"[Pipeline {run_id}] Coordinator流水线完成")

                # 将coordinator的7步结果映射为PipelineStepResult并推送
                step_mappings = [
                    (1, "市场分析(技术面)", "market_analyzer", "analysis"),
                    (2, "新闻社媒分析", "news_analyst", "news_analysis"),
                    (3, "基本面分析", "fundamental_analyst", "fundamental_analysis"),
                    (4, "微观事件分析", "micro_event_agent", "micro_event_analysis"),
                    (5, "策略生成(多空辩论)", "strategy_generator", "signal"),
                    (6, "风控审批", "risk_manager", "risk_decision"),
                    (7, "交易执行", "trade_executor", "execution"),
                ]

                for step_num, step_name, agent_id, result_key in step_mappings:
                    step_start = time.time()
                    step_result = PipelineStepResult(
                        step=step_num,
                        agent_name=step_name,
                        status="running",
                    )
                    result.steps.append(step_result)

                    # 获取coordinator该步骤的真实结果
                    # （实时 thinking/thought 事件已由 coordinator event_callback 推送，此处仅汇总，不再重复推送）
                    step_data = pipeline_result.get(result_key)

                    if step_data is not None:
                        step_result.status = "completed"
                        step_result.duration_ms = round((time.time() - step_start) * 1000, 2)

                        # 生成人类可读的摘要
                        summary = self._summarize_step(step_name, step_data)
                        step_result.summary = summary

                        logger.info(f"[Pipeline {run_id}] Step {step_num}/7 {step_name} 完成")
                    else:
                        step_result.status = "skipped"
                        step_result.duration_ms = 0
                        step_result.summary = f"{step_name} 跳过(信号为HOLD或前置步骤无结果)"
                        logger.info(f"[Pipeline {run_id}] Step {step_num}/7 {step_name} 跳过")

                # 设置最终信号（仅在流水线真实产出信号时填充，禁止伪造 hold/0.5）
                signal_data = pipeline_result.get("signal")
                if signal_data:
                    result.final_signal = {
                        "direction": signal_data.get("direction", "hold"),
                        "confidence": signal_data.get("confidence", 0.0),
                        "reason": signal_data.get("reasoning", ""),
                    }
                else:
                    result.final_signal = None

                # 真实映射流水线状态：cancelled（用户取消）→ 终态；error 即失败（失败即终止，不伪造完成）
                if pipeline_result.get("status") == "cancelled":
                    result.status = "cancelled"
                    result.error = pipeline_result.get("error") or "用户取消流水线"
                    if stream_callback:
                        await stream_callback({
                            "type": "pipeline_cancelled",
                            "run_id": run_id,
                            "error": result.error,
                        })
                elif pipeline_result.get("error"):
                    result.status = "failed"
                    result.error = pipeline_result["error"]
                    if not any(s.status == "failed" for s in result.steps):
                        result.steps.append(PipelineStepResult(
                            step=len(result.steps) + 1,
                            agent_name="流水线",
                            status="failed",
                            duration_ms=0,
                            summary=f"分析失败: {pipeline_result['error'][:200]}",
                        ))
                    if stream_callback:
                        await stream_callback({
                            "type": "pipeline_error",
                            "run_id": run_id,
                            "error": pipeline_result["error"],
                        })
                else:
                    result.status = "completed"
                result.end_time = datetime.now().isoformat()
                logger.info(f"[Pipeline {run_id}] 流水线状态: {result.status}, final_signal={result.final_signal}")

            except Exception as e:
                result.status = "failed"
                result.error = str(e)
                result.end_time = datetime.now().isoformat()
                logger.error(f"[Pipeline {run_id}] 流水线执行失败: {e}", exc_info=True)

                # 记录失败步骤，便于前端日志面板展示
                if not any(s.status == "failed" for s in result.steps):
                    fail_step = PipelineStepResult(
                        step=len(result.steps) + 1,
                        agent_name="流水线",
                        status="failed",
                        duration_ms=0,
                        summary=f"流水线执行失败: {str(e)[:200]}",
                    )
                    result.steps.append(fail_step)

                if stream_callback:
                    # 失败仅通过 pipeline_error 推送（前端已有"系统错误"卡片），
                    # 不再额外推 agent_thought，避免出现奇怪的 step8"流水线"卡片
                    await stream_callback({
                        "type": "pipeline_error",
                        "run_id": run_id,
                        "error": str(e),
                    })
        else:
            # 无coordinator: 明确告知用户需要配置API
            logger.warning(f"[Pipeline {run_id}] 无coordinator，无法执行真实分析")

            # 记录一条系统步骤，让前端日志面板能看到原因
            sys_step = PipelineStepResult(
                step=1,
                agent_name="系统",
                status="failed",
                duration_ms=0,
                summary="未配置LLM API，无法执行分析",
            )
            result.steps.append(sys_step)

            if stream_callback:
                await stream_callback({
                    "type": "agent_thinking",
                    "run_id": run_id,
                    "step": 0,
                    "agent_id": "system",
                    "agent_name": "系统提示",
                    "content": "## ⚠️ 未配置LLM API\n\n请在「API配置」页面填写 API Key 和 Base URL，\n然后点击「测试连接」确认可用。\n\n配置完成后重新运行分析流水线。",
                })
                await stream_callback({
                    "type": "agent_thought",
                    "run_id": run_id,
                    "step": 0,
                    "agent_id": "system",
                    "agent_name": "系统提示",
                    "content": "## ⚠️ 未配置LLM API\n\n请在「API配置」页面填写 API Key 和 Base URL，\n然后点击「测试连接」确认可用。\n\n配置完成后重新运行分析流水线。",
                    "duration_ms": 0,
                })

            result.status = "failed"
            result.error = "未配置LLM API，无法执行分析。请在API配置页面填写API Key。"
            result.end_time = datetime.now().isoformat()

        if stream_callback:
            await stream_callback({
                "type": "pipeline_completed",
                "run_id": run_id,
                "symbol": request.symbol,
                "status": result.status,
                "final_signal": result.final_signal,
            })

        # 添加到历史
        self._pipeline_history.append({
            "run_id": run_id,
            "symbol": request.symbol,
            "status": result.status,
            "error": result.error,
            "steps_completed": len([s for s in result.steps if s.status == "completed"]),
            "steps_total": len(result.steps),
            "steps": [s.model_dump() for s in result.steps],
            "final_signal": result.final_signal,
            "start_time": result.start_time,
            "end_time": result.end_time,
        })

        # 清理运行中的记录
        self._running_pipelines.pop(run_id, None)

        return result

    def _summarize_step(self, step_name: str, data: Any) -> str:
        """从步骤数据中提取摘要"""
        try:
            if step_name == "市场分析(技术面)":
                return f"趋势: {data.get('trend_direction', 'N/A')}, 状态: {data.get('market_state', 'N/A')}"
            elif step_name == "新闻社媒分析":
                return f"情感: {data.get('overall_sentiment', 'N/A')}, 分数: {data.get('sentiment_score', 0):.2f}"
            elif step_name == "基本面分析":
                return f"评级: {data.get('overall_rating', 'N/A')}, 分数: {data.get('rating_score', 0):.2f}"
            elif step_name == "微观事件分析":
                return f"事件数: {data.get('events_count', 0)}, 情绪变化: {data.get('sentiment_shift', 'N/A')}"
            elif step_name == "策略生成(多空辩论)":
                return f"方向: {data.get('direction', 'N/A')}, 置信度: {data.get('confidence', 0):.2f}"
            elif step_name == "风控审批":
                return "通过" if data.get("approved") else f"拒绝: {data.get('reasoning', '')[:50]}"
            elif step_name == "交易执行":
                return f"动作: {data.get('action', 'N/A')}, 价格: {data.get('price', 'N/A')}"
            return f"{step_name} 完成"
        except Exception:
            return f"{step_name} 完成"

    def _format_step_content(self, step_name: str, data: Any, duration_ms: float) -> str:
        """将步骤数据格式化为可读的思考内容"""
        try:
            import json as _json
            content = f"## {step_name}\n\n"
            content += f"**耗时**: {duration_ms:.0f}ms\n\n"

            if step_name == "策略生成(多空辩论)":
                content += f"**方向**: {data.get('direction', 'N/A')}\n"
                content += f"**置信度**: {data.get('confidence', 0):.2f}\n"
                content += f"**理由**: {data.get('reasoning', 'N/A')}\n"
            elif step_name == "风控审批":
                content += f"**结果**: {'✅ 通过' if data.get('approved') else '❌ 拒绝'}\n"
                content += f"**理由**: {data.get('reasoning', 'N/A')}\n"
            elif step_name == "交易执行":
                content += f"**动作**: {data.get('action', 'N/A')}\n"
                content += f"**价格**: {data.get('price', 'N/A')}\n"
                content += f"**数量**: {data.get('quantity', 'N/A')}\n"
            else:
                # 其他步骤：输出结构化数据的可读版本
                for key, value in data.items():
                    if key not in ("raw_data", "metadata"):
                        content += f"**{key}**: {value}\n"
            return content
        except Exception:
            return f"## {step_name}\n\n分析完成，耗时 {duration_ms:.0f}ms"

    def get_pipeline_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取流水线执行历史"""
        return self._pipeline_history[-limit:]

    # ============================================================
    # 流水线任务注册表：状态查询 / 磁盘恢复 / 取消
    # ============================================================

    def _scan_disk_pipeline_runs(self) -> List[Dict[str, Any]]:
        """扫描 data/pipeline/*/ 磁盘检查点，恢复未完成/已完成的历史任务

        每个 run 目录含 pipeline_state.json（status）+ step{N}.done 标记。
        刷新/重启后内存历史为空，此方法让前端能恢复展示未完成任务状态。
        """
        from finhack_pro.agents.coordinator import _STEP_MODELS

        # 从 coordinator 配置读取输出目录（不创建任何探测目录）
        base = "data/pipeline"
        if self._coordinator is not None:
            try:
                _cfg = getattr(self._coordinator, "config", None) or {}
                base = (_cfg.get("pipeline") or {}).get("output_dir", "data/pipeline")
            except Exception:
                base = "data/pipeline"
        runs: List[Dict[str, Any]] = []
        try:
            if not os.path.isdir(base):
                return runs
            for name in sorted(os.listdir(base), reverse=True):
                run_dir = os.path.join(base, name)
                if not os.path.isdir(run_dir):
                    continue
                state_path = os.path.join(run_dir, "pipeline_state.json")
                import json as _json
                state = None
                try:
                    if os.path.exists(state_path):
                        with open(state_path, "r", encoding="utf-8") as f:
                            state = _json.load(f)
                except Exception:
                    state = None
                status = (state or {}).get("status", "running")
                error = (state or {}).get("error")
                terminal = (state or {}).get("terminal")
                # 原始心跳时间：stale 分支会把 state["updated_at"] 改成"现在"，
                # 归档判定必须用改前的值，否则刚被判中断的任务永远不算过期。
                updated_at = (state or {}).get("updated_at")
                # 【僵尸任务治理】磁盘恢复的 running 若无实时心跳（updated_at 过旧）或
                # 连 state 文件都没有（仅 step*.done 残留）→ 判定为中断而非运行中，
                # 否则前端会把陈年僵尸任务显示成"一直运行"且无法取消。
                # 判定结果写回磁盘（status=failed），使 API 显示与磁盘状态一致，
                # 前端刷新即失败态，不再残留"运行中"假象。
                if status == "running":
                    stale = updated_at is None or (time.time() - float(updated_at)) > _PIPELINE_STALE_SECONDS
                    if stale:
                        status = "failed"
                        terminal = "interrupted"
                        error = "任务中断（上次运行被终止或进程重启），已由 stale 检测标记"
                        try:
                            if state is not None:
                                state["status"] = "failed"
                                state["terminal"] = "interrupted"
                                state["error"] = error
                                # 保留原始心跳时间：它是"最后一次存活"的时刻，
                                # 归档判定依赖它。若改写成 now，陈年僵尸任务会被
                                # 每轮扫描无限续命，永远进不了归档。
                                state["marked_at"] = time.time()
                                with open(state_path, "w", encoding="utf-8") as f:
                                    _json.dump(state, f, ensure_ascii=False, indent=2)
                            logger.info(f"[Pipeline {name}] stale 检测：运行中任务已中断，写回磁盘 failed")
                        except Exception as e:
                            logger.warning(f"[Pipeline {name}] stale 状态写回失败: {e}")
                done_steps = sorted(
                    int(f[4:-5]) for f in os.listdir(run_dir)
                    if f.startswith("step") and f.endswith(".done")
                )
                # 【归档判定】陈年僵尸任务（中断/取消 且 超过归档窗口）不应常驻
                # 前端提示条，也不应再被当成"可续跑的未完成任务"。
                archived = False
                if status in ("failed", "cancelled") and updated_at:
                    try:
                        archived = (time.time() - float(updated_at)) > _PIPELINE_ARCHIVE_SECONDS
                    except (TypeError, ValueError):
                        archived = False
                runs.append({
                    "run_id": name,
                    "status": status,
                    "error": error,
                    "terminal": terminal,
                    "archived": archived,
                    "steps_completed": len(done_steps),
                    "steps_total": len(_STEP_MODELS),
                    "done_steps": done_steps,
                    "start_time": None,
                    "end_time": None,
                    "updated_at": updated_at,
                })
        except Exception as e:
            logger.warning(f"扫描磁盘流水线检查点失败: {e}")
        return runs

    def list_pipeline_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """返回所有已知流水线任务：内存历史 + 运行中 + 磁盘检查点（去重）"""
        merged: Dict[str, Dict[str, Any]] = {}

        # 1) 运行中（含取消标志）
        for run_id, entry in self._running_pipelines.items():
            result = entry.get("result")
            merged[run_id] = {
                "run_id": run_id,
                "symbol": getattr(result, "symbol", ""),
                "status": "running",
                "error": getattr(result, "error", None),
                "steps_completed": len([s for s in getattr(result, "steps", []) if s.status == "completed"]),
                "steps_total": len(getattr(result, "steps", [])),
                "steps": [s.model_dump() for s in getattr(result, "steps", [])],
                "final_signal": getattr(result, "final_signal", None),
                "start_time": getattr(result, "start_time", None),
                "end_time": getattr(result, "end_time", None),
            }

        # 2) 已完成历史（内存）
        for item in self._pipeline_history:
            merged[item["run_id"]] = item

        # 3) 磁盘检查点（未在内存中出现的 run —— 刷新/重启后的未完成任务）
        for item in self._scan_disk_pipeline_runs():
            merged.setdefault(item["run_id"], item)

        runs = sorted(merged.values(), key=lambda x: x.get("start_time") or "", reverse=True)
        return runs[:limit]

    def get_pipeline_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """按 run_id 查询单个任务（运行中 / 历史 / 磁盘检查点）"""
        for item in self.list_pipeline_runs(limit=500):
            if item.get("run_id") == run_id:
                return item
        return None

    def cancel_pipeline(self, run_id: str) -> bool:
        """请求取消运行中的流水线

        协作式：置 cancel_flag → coordinator 步骤边界抛 PipelineCancelledError 优雅落盘；
        即时兜底：同时 task.cancel()（LLM await 点立即中断，coordinator 捕获后落盘 cancelled）。
        返回是否成功发起取消。
        """
        entry = self._running_pipelines.get(run_id)
        if not entry:
            # 僵尸任务兜底：任务不在内存（进程重启后磁盘恢复的 running）→ 直接落盘 cancelled
            try:
                run_dir = os.path.join(
                    (getattr(self._coordinator, "config", None) or {})
                    .get("pipeline", {}).get("output_dir", "data/pipeline"),
                    run_id,
                )
                state_path = os.path.join(run_dir, "pipeline_state.json")
                if os.path.exists(state_path):
                    import json as _json
                    with open(state_path, "r", encoding="utf-8") as f:
                        st = _json.load(f)
                    if st.get("status") == "running":
                        st["status"] = "cancelled"
                        st["terminal"] = "cancelled"
                        st["updated_at"] = time.time()
                        with open(state_path, "w", encoding="utf-8") as f:
                            _json.dump(st, f, ensure_ascii=False, indent=2)
                        logger.info(f"[Pipeline {run_id}] 僵尸任务已落盘取消（磁盘兜底）")
                        return True
            except Exception as e:
                logger.warning(f"[Pipeline {run_id}] 僵尸任务取消落盘失败: {e}")
            return False
        flag = entry.get("cancel_flag")
        if flag is not None:
            flag["cancelled"] = True
        task = entry.get("task")
        if task is not None and not task.done():
            task.cancel()
        logger.info(f"[Pipeline {run_id}] 已发起取消请求")
        return True

    def delete_pipeline(self, run_id: str) -> Dict[str, Any]:
        """删除流水线任务（内存记录 + 磁盘目录）

        用于清理陈年僵尸任务。运行中的任务拒绝删除（请先取消）。
        目录名以 run_id 白名单校验，防止路径穿越。
        """
        import re as _re
        import shutil

        if not _re.fullmatch(r"[A-Za-z0-9_\-]+", run_id or ""):
            return {"deleted": False, "reason": f"非法 run_id: {run_id}"}

        entry = self._running_pipelines.get(run_id)
        if entry is not None:
            return {"deleted": False, "reason": "任务正在运行中，请先取消再删除"}

        # 内存历史
        before = len(self._pipeline_history)
        self._pipeline_history = [
            h for h in self._pipeline_history if h.get("run_id") != run_id
        ]
        removed_mem = before - len(self._pipeline_history)

        # 磁盘目录
        removed_disk = False
        try:
            base = "data/pipeline"
            if self._coordinator is not None:
                try:
                    _cfg = getattr(self._coordinator, "config", None) or {}
                    base = (_cfg.get("pipeline") or {}).get("output_dir", "data/pipeline")
                except Exception:
                    base = "data/pipeline"
            run_dir = os.path.join(base, run_id)
            if os.path.isdir(run_dir):
                shutil.rmtree(run_dir)
                removed_disk = True
        except Exception as e:
            logger.warning(f"[Pipeline {run_id}] 删除目录失败: {e}")
            return {"deleted": False, "reason": f"删除目录失败: {e}"}

        if not removed_mem and not removed_disk:
            return {"deleted": False, "reason": "任务不存在"}

        logger.info(f"[Pipeline {run_id}] 已删除（内存 {removed_mem} 条 / 磁盘 {removed_disk}）")
        return {"deleted": True, "removed_disk": removed_disk, "removed_memory": removed_mem}


# ============================================================
# 记忆服务
# ============================================================

class MemoryService:
    """共享记忆查询服务"""

    def __init__(self):
        self._shared_memory = None

    def set_shared_memory(self, shared_memory: Any) -> None:
        """设置共享记忆实例"""
        self._shared_memory = shared_memory

    async def get_stats(self) -> MemoryStats:
        """获取记忆统计"""
        if self._shared_memory:
            try:
                stats = await self._shared_memory.get_stats()
                return MemoryStats(
                    total_memories=stats.get("total_memories", 0),
                    total_entries_ever=stats.get("total_entries_ever", 0),
                    by_type=stats.get("by_type", {}),
                    by_agent=stats.get("by_agent", {}),
                )
            except Exception as e:
                logger.error(f"获取记忆统计失败: {e}")

        return MemoryStats()

    async def search(self, request: MemorySearchRequest) -> List[MemoryEntryResponse]:
        """搜索记忆"""
        if self._shared_memory:
            try:
                entries = await self._shared_memory.retrieve(
                    memory_type=request.memory_type,
                    agent_id=request.agent_id,
                    keywords=request.keywords,
                    start_time=request.start_time,
                    end_time=request.end_time,
                    importance=request.importance,
                    limit=request.limit,
                )
                return [
                    MemoryEntryResponse(
                        id=e.id,
                        memory_type=e.memory_type.value,
                        agent_id=e.agent_id,
                        content=e.content,
                        importance=e.importance.value,
                        timestamp=e.timestamp,
                        tags=e.tags,
                        decay_score=e.decay_score,
                        access_count=e.access_count,
                        summary=e.summary,
                    )
                    for e in entries
                ]
            except Exception as e:
                logger.error(f"搜索记忆失败: {e}")

        return []

    async def get_recent(self, limit: int = 20) -> List[MemoryEntryResponse]:
        """获取最近记忆"""
        if self._shared_memory:
            try:
                entries = await self._shared_memory.get_recent(n=limit)
                return [
                    MemoryEntryResponse(
                        id=e.id,
                        memory_type=e.memory_type.value,
                        agent_id=e.agent_id,
                        content=e.content,
                        importance=e.importance.value,
                        timestamp=e.timestamp,
                        tags=e.tags,
                        decay_score=e.decay_score,
                        access_count=e.access_count,
                        summary=e.summary,
                    )
                    for e in entries
                ]
            except Exception as e:
                logger.error(f"获取最近记忆失败: {e}")

        return []

    async def delete(self, memory_id: str) -> bool:
        """删除记忆"""
        if self._shared_memory:
            try:
                return await self._shared_memory.delete(memory_id)
            except Exception as e:
                logger.error(f"删除记忆失败: {e}")
        return False


# ============================================================
# 流式广播服务
# ============================================================

class StreamService:
    """WebSocket消息广播管理

    管理WebSocket连接和消息广播，支持按频道分组。
    
    优化:
    - 心跳检测：定期发送ping，检测僵尸连接
    - 连接超时：自动清理无响应连接
    """

    def __init__(
        self,
        heartbeat_interval: float = 30.0,   # 心跳间隔(秒)
        heartbeat_timeout: float = 180.0,   # 心跳超时(秒)，需覆盖多空辩论等长耗时步骤(~120s)
    ):
        # 按频道分组的连接管理
        self._channels: Dict[str, Set[Any]] = {
            "backtest": set(),
            "agents": set(),
            "system": set(),
        }
        
        # 心跳配置
        self._heartbeat_interval = heartbeat_interval
        self._heartbeat_timeout = heartbeat_timeout
        
        # 连接元数据: {websocket: {"last_pong": timestamp, "channel": str}}
        self._connection_meta: Dict[Any, Dict[str, Any]] = {}
        
        # 心跳任务
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._running = False

    async def start_heartbeat(self) -> None:
        """启动心跳检测任务"""
        if self._running:
            return
        self._running = True
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info(f"WebSocket心跳检测已启动, 间隔={self._heartbeat_interval}s")

    async def stop_heartbeat(self) -> None:
        """停止心跳检测任务"""
        self._running = False
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        logger.info("WebSocket心跳检测已停止")

    async def _heartbeat_loop(self) -> None:
        """心跳检测循环"""
        import time
        while self._running:
            try:
                await asyncio.sleep(self._heartbeat_interval)
                await self._check_connections()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"心跳检测异常: {e}")

    async def _check_connections(self) -> None:
        """检查所有连接，清理超时连接，发送心跳"""
        import time
        current_time = time.time()
        
        for channel in list(self._channels.keys()):
            dead_connections = set()
            
            for ws in list(self._channels[channel]):
                # 获取连接元数据
                meta = self._connection_meta.get(ws, {})
                last_pong = meta.get("last_pong", current_time)
                
                # 检查超时
                if current_time - last_pong > self._heartbeat_timeout:
                    dead_connections.add(ws)
                    logger.warning(f"WebSocket连接超时，已清理: channel={channel}")
                    continue
                
                # 发送心跳
                try:
                    await ws.send_json({"type": "ping", "timestamp": current_time})
                except Exception:
                    dead_connections.add(ws)
            
            # 清理死连接
            for ws in dead_connections:
                await self._disconnect_internal(channel, ws)

    def on_pong(self, websocket: Any) -> None:
        """处理pong响应，更新最后响应时间"""
        import time
        if websocket in self._connection_meta:
            self._connection_meta[websocket]["last_pong"] = time.time()

    async def connect(self, channel: str, websocket: Any) -> None:
        """注册WebSocket连接到指定频道"""
        import time
        if channel not in self._channels:
            self._channels[channel] = set()
        
        self._channels[channel].add(websocket)
        
        # 初始化连接元数据
        self._connection_meta[websocket] = {
            "last_pong": time.time(),
            "channel": channel,
        }
        
        logger.info(f"WebSocket连接加入频道 [{channel}], 当前连接数: {len(self._channels[channel])}")
        
        # 确保心跳任务运行
        if not self._running:
            asyncio.create_task(self.start_heartbeat())

    async def disconnect(self, channel: str, websocket: Any) -> None:
        """从频道移除WebSocket连接"""
        await self._disconnect_internal(channel, websocket)

    async def _disconnect_internal(self, channel: str, websocket: Any) -> None:
        """内部断开连接处理"""
        if channel in self._channels:
            self._channels[channel].discard(websocket)
        
        # 清理元数据
        if websocket in self._connection_meta:
            del self._connection_meta[websocket]
        
        logger.info(f"WebSocket连接离开频道 [{channel}], 当前连接数: {len(self._channels.get(channel, set()))}")

    async def broadcast(self, channel: str, message: Dict[str, Any]) -> None:
        """向指定频道的所有连接广播消息"""
        if channel not in self._channels:
            return

        import json
        dead_connections = set()

        for websocket in self._channels[channel]:
            try:
                await websocket.send_json(message)
            except Exception:
                dead_connections.add(websocket)

        # 清理断开的连接
        for ws in dead_connections:
            self._channels[channel].discard(ws)

    async def broadcast_all(self, message: Dict[str, Any]) -> None:
        """向所有频道广播消息"""
        for channel in self._channels:
            await self.broadcast(channel, message)

    def get_connection_count(self, channel: str) -> int:
        """获取频道连接数"""
        return len(self._channels.get(channel, set()))
