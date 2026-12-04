"""MCP 工具层测试：分级确认、审计日志、脱敏、查询工具。

端到端 stdio 测试在 scripts/test_mcp_e2e.py（需真实进程），
这里测工具函数本身的逻辑，不依赖网络。
"""

from __future__ import annotations

import json

import pytest

from finhack_pro.mcp.tools import (
    ConfirmationRequired,
    _mask_secrets,
    _require_confirm,
    get_config_view,
    list_factors,
    list_strategies,
    update_config,
)


class TestConfirmation:
    def test_require_confirm_rejects_missing(self):
        with pytest.raises(ConfirmationRequired) as ei:
            _require_confirm({}, "dangerous_action")
        assert "confirm=true" in str(ei.value)

    def test_require_confirm_rejects_false(self):
        with pytest.raises(ConfirmationRequired):
            _require_confirm({"confirm": False}, "dangerous_action")

    def test_require_confirm_accepts_true(self):
        _require_confirm({"confirm": True}, "dangerous_action")  # 不抛异常


class TestMaskSecrets:
    def test_masks_key_fields(self):
        raw = {
            "llm": {"openai_api_key": "sk-secret123", "model": "gpt-4"},
            "data": {"tushare_token": "token123", "mode": "api"},
        }
        masked = _mask_secrets(raw)
        assert masked["llm"]["openai_api_key"] == "<set>"
        assert masked["llm"]["model"] == "gpt-4"
        assert masked["data"]["tushare_token"] == "<set>"
        assert masked["data"]["mode"] == "api"

    def test_empty_secret_shows_empty(self):
        masked = _mask_secrets({"openai_api_key": ""})
        assert masked["openai_api_key"] == "<empty>"

    def test_nested_list(self):
        masked = _mask_secrets({"servers": [{"token": "abc"}, {"token": ""}]})
        assert masked["servers"][0]["token"] == "<set>"
        assert masked["servers"][1]["token"] == "<empty>"


class TestReadOnlyTools:
    def test_list_factors(self):
        r = list_factors()
        assert r["count"] >= 10
        names = {f["name"] for f in r["factors"]}
        assert {"close", "ret_5", "volatility_20"} <= names

    def test_list_strategies(self):
        r = list_strategies()
        assert r["count"] > 0
        assert "code" not in r["strategies"][0]  # 不含代码

    def test_get_config_view_masks_secrets(self):
        r = get_config_view()
        text = json.dumps(r, ensure_ascii=False)
        assert "sk-" not in text


class TestControlledTools:
    def test_update_config_requires_confirm(self):
        with pytest.raises(ConfirmationRequired):
            update_config("data.mode", "api", confirm=False)

    def test_update_config_rejects_secret_path(self):
        with pytest.raises(ConfirmationRequired):
            update_config("llm.openai_api_key", "hacked", confirm=False)
