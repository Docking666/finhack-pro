"""数据源模式切换（api / local）测试。

需求背景：同一套代码要同时服务两种部署——
    - 轻量 Web 端 / 笔记本：默认走在线 API，不依赖本地引擎，开箱可用
    - 本地化部署：走 stockdb 全量本地数据，离线、全市场扫描快

切换必须显式、可预期：拼错 mode 不能静默退回 API（用户会以为在用本地全量数据）。
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from finhack_pro.config import DataConfig


class TestModeResolution:
    def test_default_is_api_mode(self):
        cfg = DataConfig()
        assert cfg.mode == "api"

    def test_api_mode_does_not_touch_local_engine(self):
        """轻量场景不该因为本地引擎没起而变慢或报错。"""
        chain = DataConfig().resolved_sources()
        assert "free_stockdb" not in chain
        assert "warehouse" not in chain
        assert all(name.startswith(("akshare", "baostock", "tushare")) for name in chain)

    def test_local_mode_prefers_local_engine(self):
        chain = DataConfig(mode="local").resolved_sources()
        assert chain[0] == "free_stockdb"
        # 引擎未启动/缺票时仍要能兜底，否则本地化部署一断链就全盘无数据
        assert "akshare_sina" in chain

    def test_local_mode_custom_local_source(self):
        chain = DataConfig(mode="local", local_source="warehouse").resolved_sources()
        assert chain[0] == "warehouse"

    def test_explicit_sources_override_mode(self):
        cfg = DataConfig(mode="local", sources=["akshare_tx"])
        assert cfg.resolved_sources() == ["akshare_tx"]

    def test_mode_is_case_insensitive_and_trimmed(self):
        assert DataConfig(mode="  LOCAL ").mode == "local"

    @pytest.mark.parametrize("bad", ["lcoal", "cloud", "1", "Api2"])
    def test_invalid_mode_raises(self, bad):
        """拼错不能静默降级成 api —— 用户会以为在跑本地全量数据。"""
        with pytest.raises(ValidationError):
            DataConfig(mode=bad)


class TestChainBuild:
    def test_api_chain_builds_expected_sources(self):
        from finhack_pro.data.sources import build_source_chain

        chain = build_source_chain(sources=DataConfig().resolved_sources())
        names = [s.name for s in chain]
        assert names and "free_stockdb" not in names

    def test_local_chain_puts_engine_first(self):
        from finhack_pro.data.sources import build_source_chain

        chain = build_source_chain(sources=DataConfig(mode="local").resolved_sources())
        assert chain[0].name == "free_stockdb"

    def test_empty_chain_raises_explicitly(self):
        """没有可用源时必须报错，不能返回空链让上层静默拿到空行情。"""
        from finhack_pro.data.sources import build_source_chain

        with pytest.raises(ValueError):
            build_source_chain(sources=["no_such_source"])
