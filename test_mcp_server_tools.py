#!/usr/bin/env python3
"""Short smoke test for MCP server tool registration and execution."""

import asyncio
from types import SimpleNamespace

import mcp_server


class _FakeResearcher:
    def __init__(self) -> None:
        self.last_input = None
        self.last_config = None

    async def ainvoke(self, input_payload, config):
        self.last_input = input_payload
        self.last_config = config
        return {"messages": [SimpleNamespace(content="fake report")]} 


def test_mcp_server_tools_smoke(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "openai:test-model")
    tools = asyncio.run(mcp_server.list_tools())
    assert any(tool.name == "conduct_deep_research" for tool in tools)

    fake_researcher = _FakeResearcher()
    original_researcher = mcp_server._deep_researcher
    mcp_server._deep_researcher = fake_researcher

    try:
        result = asyncio.run(
            mcp_server.call_tool(
                "conduct_deep_research",
                {"query": "test query", "num_sections": 2, "max_iterations": 3},
            )
        )
    finally:
        mcp_server._deep_researcher = original_researcher

    assert len(result.content) == 1
    assert result.content[0].type == "text"
    assert result.content[0].text == "fake report"
    assert result.structuredContent["report"] == "fake report"
    assert result.structuredContent["usage"]["llm_calls"] == 0
    assert fake_researcher.last_input is not None
    assert "test query" in fake_researcher.last_input["messages"][0]["content"]
    assert "2 main body sections" in fake_researcher.last_input["messages"][0]["content"]
