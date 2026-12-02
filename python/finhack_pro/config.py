"""
FinHack Pro 配置加载模块

支持从YAML文件和环境变量加载配置，支持多环境切换(backtest/paper/live)。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from loguru import logger
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseModel):
    """LLM配置"""
    provider: str = "openai"  # openai / anthropic
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str = ""
    model: str = "gpt-4o"
    temperature: float = 0.3
    max_tokens: int = 4096
    timeout: int = 60
    max_retries: int = 3


class AgentLLMConfig(BaseModel):
    """单 Agent 的 LLM 配置覆盖项

    所有字段可选；留空(None/空串)表示跟随全局 LLM 配置。
    使用 model_dump(exclude_none=True) 序列化后仅保留用户覆盖字段，
    避免默认值冲掉全局配置。
    """
    model_config = {"extra": "ignore"}

    provider: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    timeout: Optional[int] = None
    max_retries: Optional[int] = None

    @field_validator(
        "provider", "openai_api_key", "openai_base_url",
        "anthropic_api_key", "model",
        mode="before",
    )
    @classmethod
    def _normalize_empty_str(cls, v: Any) -> Any:
        """空串归一为 None（字段级别，序列化/校验均生效）"""
        if isinstance(v, str) and v.strip() == "":
            return None
        return v


# 服务商预置表：选中后自动填充 base_url 与推荐模型
# key 为 provider 标识（OpenAI 兼容服务商在 LLM 调用层统一按 openai 处理，
# 预置表仅负责 base_url 与 model 建议）
PROVIDER_PRESETS: Dict[str, Dict[str, str]] = {
    "orca": {
        "label": "OrcaRouter",
        "base_url": "https://api.orcarouter.ai/v1",
        "default_model": "orcarouter/auto",
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o",
    },
    "zhipu": {
        "label": "智谱AI",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4-plus",
    },
}


class DataConfig(BaseModel):
    """数据源配置（可插拔多源架构，v2.3.6）

    source / tushare_token / cache_dir 为兼容旧配置；
    sources 提供显式源优先级列表（如 [akshare_tx, baostock, tushare]），
    custom_source 提供用户自定义源（如 "my_module.MyDataSource"）。
    """
    source: str = "akshare"  # akshare / tushare（legacy，未提供 sources 时映射为多源链）
    tushare_token: str = ""
    cache_dir: str = "data/cache"
    # 本地量化仓库（永久事实库）。与 cache_dir 的 TTL 缓存职责不同：
    # 全市场扫描与回测可复现都依赖它，勿指向 cache_dir。
    warehouse_dir: str = "data/warehouse"
    warehouse_backend: str = "auto"  # auto / parquet / csv（parquet 需可选依赖 pyarrow）
    # free-stockdb 本地引擎（数据源名 free_stockdb）。默认只连本机；
    # 勿指向公共服务器——批量拉取触发风控后会返回随机 mock 数据。
    free_stockdb_host: str = "127.0.0.1"
    free_stockdb_port: int = 7899
    default_start: str = "2020-01-01"
    default_end: str = "2024-12-31"
    # 数据根目录（单一落盘入口）。非空时 warehouse_dir / cache_dir / duckdb_path
    # 一律从它派生，禁止各脚本各自拼 cwd 相对路径（会随运行目录漂移并写进系统盘）。
    # 由 .env 的 FINHACK_DATA__DATA_ROOT 提供本机值；仓库内不写死绝对路径。
    data_root: str = ""
    duckdb_path: str = ""        # 空时派生为 <data_root>/market.duckdb
    akshare_hist_api: str = "tx"  # akshare 日线端点：tx=腾讯证券(默认，绕开东财封锁) / em=东方财富
    sources: List[str] = []       # 显式数据源优先级列表（非空时 mode 不生效）
    custom_source: str = ""       # 用户自定义数据源类（须继承 BaseDataSource）

    #: 数据源模式（二选一，决定默认源链）：
    #:   "api"   轻量模式（默认）：走在线行情 API，不依赖本地引擎，
    #:           Web 端/笔记本开箱可用。
    #:   "local" 本地化模式：走 stockdb 全量本地数据（需先同步数据并启动引擎），
    #:           离线可用、全市场扫描快；API 仅作兜底。
    #:   "online" 在线模式（可选）：走 stockdb 在线 MCP（免本地引擎，但需账号验证、
    #:           有速率限制、不承担批量历史 K 线）；API 作兜底。
    #: 显式配置 data.sources 时以 sources 为准。
    mode: str = "api"
    #: local 模式下的本地引擎源名（注册中心里的名字）
    local_source: str = "free_stockdb"
    #: stockdb 在线 MCP 地址（mode="online" 时使用）。
    #: 上游给的是整数形式 IPv4 http://1783355894:7898/mcp（=106.75.217.246），
    #: Python 的 getaddrinfo 不认整数形式，故默认写点分地址。
    stockdb_online_url: str = "http://106.75.217.246:7898/mcp"

    def resolved_sources(self) -> List[str]:
        """默认源链。

        - 显式 sources 优先（专家配置，不再猜测）
        - local：本地引擎 → 仓库 → API 兜底（引擎没起/缺票时不至于断链）
        - api：只用在线源，**不碰本地引擎**（轻量场景不该因引擎未启动而变慢或报错）
        - online：优先 stockdb 在线 MCP（需账号验证），失败后回退 API 源

        api 首选新浪而非东财：东财端点在国内网络常被反爬直接断开
        （RemoteDisconnected），腾讯端点在新版 akshare 上解析不稳，新浪实测可用。
        """
        if self.sources:
            return list(self.sources)
        if self.mode == "local":
            return [self.local_source, "warehouse", "akshare_sina"]
        if self.mode == "online":
            # 在线 MCP 需账号验证且有速率限制，故保留 API 兜底
            return ["stockdb_online", "akshare_sina"]
        return ["akshare_sina", "akshare_em", "akshare_tx"]

    @field_validator("mode")
    @classmethod
    def _check_mode(cls, v: str) -> str:
        """mode 拼错会静默退回 api 链 —— 用户以为在用本地全量数据，其实在打 API。"""
        v = (v or "api").strip().lower()
        if v not in ("api", "local", "online"):
            raise ValueError(f"data.mode 只能是 'api' / 'local' / 'online'，收到 {v!r}")
        return v


class BacktestConfig(BaseModel):
    """回测配置"""
    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.0003  # 佣金费率 万三
    #: None = 按成交日查表（2023-08-28 起卖出单边 0.05%），显式值则固定
    stamp_tax_rate: Optional[float] = None
    slippage: float = 0.001  # 滑点
    benchmark: str = "000300.SH"  # 沪深300作为基准


class RiskConfig(BaseModel):
    """风控配置

    注意两类"置信度"语义不同，勿混用：
      - signal_confidence_threshold: 策略信号置信度门槛（信号质量阈值，决策层）。
        LLM 生成的信号 confidence 低于该值即拒绝，默认 0.6。
      - var_confidence: VaR 计算的统计置信水平（风险度量参数，回测/风控层）。
        用于在险价值估算，默认 0.95。
    """
    max_position_pct: float = 0.3  # 单只股票最大仓位
    max_total_position_pct: float = 0.8  # 总仓位上限
    max_drawdown_pct: float = 0.15  # 最大回撤限制
    max_daily_loss_pct: float = 0.05  # 单日最大亏损
    var_confidence: float = 0.95  # VaR 统计置信水平（风险度量，非信号门槛）
    signal_confidence_threshold: float = 0.6  # 信号置信度门槛（信号质量，决策阈值）
    stop_loss_pct: float = 0.05  # 默认止损
    take_profit_pct: float = 0.10  # 默认止盈
    initial_capital: float = 1_000_000  # 组合初始资金（风控评估的初始组合起点：该资金+空仓，真实初始状态）


class RustCoreConfig(BaseModel):
    """Rust核心API配置"""
    api_url: str = "http://localhost:8080"
    ws_url: str = "ws://localhost:8081"
    api_key: str = ""
    timeout: int = 30


class WorkshopConfig(BaseModel):
    """创意工坊云端配置

    默认留空：未配置云端地址时 WorkshopCloud 构造会抛出明确错误。
    可通过环境变量 FINHACK_WORKSHOP__BASE_URL 或 YAML workshop.base_url 配置。
    """
    base_url: str = ""
    timeout: int = 30
    workshop_dir: str = "data/workshop"


class AgentConfig(BaseModel):
    """Agent系统配置"""
    market_analyzer_model: str = "gpt-4o"
    strategy_generator_model: str = "gpt-4o"
    risk_manager_model: str = "gpt-4o"
    trade_executor_model: str = "gpt-4o"
    analysis_interval: int = 300  # 分析间隔(秒)
    max_concurrent_symbols: int = 10


class FinhackProConfig(BaseSettings):
    """FinHack Pro 总配置

    支持从YAML文件和环境变量加载。
    环境变量前缀: FINHACK_
    """
    model_config = SettingsConfigDict(
        env_prefix="FINHACK_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",  # 忽略未知字段，避免YAML解析错误
        # 本机数据根目录写在仓库根 .env（已被 .gitignore 忽略）。
        # 用绝对路径定位，避免脚本从不同 cwd 启动时读不到。
        env_file=str(Path(__file__).resolve().parents[2] / ".env"),
        env_file_encoding="utf-8",
    )

    @model_validator(mode="after")
    def _apply_data_root(self) -> "FinhackProConfig":
        """配置了 data_root 时，所有数据落盘路径统一从它派生。

        这是**唯一**的路径解析点：WebUI、采集脚本、DuckDB 同步都走同一份配置，
        不再各自拼 ``data/warehouse`` 之类的相对路径。显式配置 data_root 时
        会覆盖 YAML 里的 warehouse_dir/cache_dir —— 刻意为之，避免两套口径。
        """
        root = (self.data.data_root or "").strip()
        if not root:
            return self
        base = Path(root).expanduser().resolve()
        self.data.warehouse_dir = str(base / "warehouse")
        self.data.cache_dir = str(base / "cache")
        duck = (self.data.duckdb_path or "").strip()
        if not duck:
            self.data.duckdb_path = str(base / "market.duckdb")
        elif not Path(duck).is_absolute():
            self.data.duckdb_path = str(base / duck)
        return self

    # 运行环境: backtest / paper / live
    environment: str = "backtest"

    # 日志级别
    log_level: str = "INFO"
    log_file: str = "logs/finhack_pro.log"

    # 各子模块配置
    llm: LLMConfig = Field(default_factory=LLMConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    rust_core: RustCoreConfig = Field(default_factory=RustCoreConfig)
    workshop: WorkshopConfig = Field(default_factory=WorkshopConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    # per-Agent LLM 配置覆盖（coordinator 读取 config["agents"]，键名必须一致）
    # 示例:
    #   agents:
    #     market_analyzer:
    #       model: "deepseek-chat"
    #       openai_api_key: "sk-xxx"
    #       openai_base_url: "https://api.deepseek.com/v1"
    agents: Dict[str, AgentLLMConfig] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FinhackProConfig":
        """从YAML文件加载配置"""
        path = Path(path)
        if not path.exists():
            logger.warning(f"配置文件不存在: {path}, 使用默认配置")
            return cls()

        with open(path, "r", encoding="utf-8") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}

        # 支持多环境配置
        env = os.getenv("FINHACK_ENVIRONMENT", raw.get("environment", "backtest"))
        env_config = raw.pop(env, {})
        raw.update(env_config)

        return cls(**raw)

    def save_to_yaml(self, path: str | Path) -> None:
        """保存配置到YAML文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(
                self.model_dump(exclude_none=True),
                f,
                default_flow_style=False,
                allow_unicode=True,
            )


# 全局配置单例
_global_config: Optional[FinhackProConfig] = None


def get_config(config_path: Optional[str] = None, force_reload: bool = False) -> FinhackProConfig:
    """获取全局配置实例

    Args:
        config_path: 配置文件路径；为None时依次尝试 FINHACK_CONFIG 环境变量、
                     默认配置文件（cwd/config/default.yaml），
                     仍无则使用纯默认配置（不读任何 YAML）
        force_reload: 是否强制重新加载配置

    Returns:
        FinhackProConfig实例
    """
    global _global_config
    if _global_config is None or force_reload:
        path = config_path or os.environ.get("FINHACK_CONFIG")
        if not path:
            # 默认配置文件：与 ConfigService._resolve_default_config_path 保持一致，
            # 避免 WorkshopCloud 等模块在无 FINHACK_CONFIG 时读不到 workshop.base_url 等配置
            cwd_path = Path.cwd() / "config" / "default.yaml"
            if cwd_path.exists():
                path = str(cwd_path)
        if path:
            # from_yaml 内部处理文件不存在（warning + 纯默认）
            _global_config = FinhackProConfig.from_yaml(path)
        else:
            _global_config = FinhackProConfig()
    return _global_config


def require_data_root() -> Path:
    """返回已配置的数据根目录。

    未配置时**直接报错**，不回退到 cwd 相对路径 —— 静默回退会让行情仓库、
    DuckDB、缓存悄悄写进系统盘，且随脚本启动目录漂移。
    """
    root = (get_config().data.data_root or "").strip()
    if not root:
        raise RuntimeError(
            "未配置数据根目录：请在仓库根 .env 写入 "
            "FINHACK_DATA__DATA_ROOT=<非系统盘的绝对路径>，再运行数据任务。"
        )
    path = Path(root).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_global_config(config: FinhackProConfig) -> None:
    """设置全局配置单例（供 update_config 等场景同步使用）"""
    global _global_config
    _global_config = config


def reset_config() -> None:
    """重置全局配置(主要用于测试)"""
    global _global_config
    _global_config = None
