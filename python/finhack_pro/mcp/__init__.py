"""FinHack Pro MCP Server —— 让智能体通过 MCP 协议操控量化工作台。

传输：stdio（零网络暴露面）
安全：工具分级（read / write / controlled），controlled 需 confirm=true
审计：所有调用写 data/mcp_audit.jsonl

接入见 server.py 模块文档。
"""
