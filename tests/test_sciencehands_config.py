import asyncio
import importlib.util
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from open_deep_research.sciencehands_config import (
    sciencehands_connection,
    sciencehands_models,
)


@pytest.fixture
def llm_env(monkeypatch):
    monkeypatch.delenv("SCIENCEHANDS_HOME", raising=False)
    monkeypatch.setenv("LLM_MODEL", "litellm_proxy/research/alias:v1")
    monkeypatch.setenv("LLM_CONDENSER_MODEL", "litellm_proxy/summary-alias")
    monkeypatch.setenv("LLM_API_KEY", "sciencehands-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://proxy.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.invalid")
    monkeypatch.delenv("CORPORATE_SSL_PATH", raising=False)


def test_models_follow_sciencehands(llm_env):
    assert sciencehands_models() == {
        "research_model": "openai:research/alias:v1",
        "final_report_model": "openai:research/alias:v1",
        "summarization_model": "openai:summary-alias",
        "compression_model": "openai:summary-alias",
    }
    assert sciencehands_connection() == {
        "api_key": "sciencehands-key",
        "base_url": "https://proxy.invalid/v1",
    }


def test_condenser_defaults_to_agent_model(llm_env, monkeypatch):
    monkeypatch.delenv("LLM_CONDENSER_MODEL")
    assert len(set(sciencehands_models().values())) == 1


def test_sciencehands_models_override_legacy_stage_settings(llm_env, monkeypatch):
    from open_deep_research.configuration import Configuration

    for field in sciencehands_models():
        monkeypatch.setenv(field.upper(), "openai:stale-environment-model")
    config = Configuration.from_runnable_config({
        "configurable": {
            "research_model": "openai:stale-config-model",
            "research_model_max_tokens": 1234,
        },
    })
    for field, model in sciencehands_models().items():
        assert getattr(config, field) == model
    assert config.research_model_max_tokens == 1234


def test_standalone_langgraph_model_config_is_preserved(monkeypatch):
    from open_deep_research.configuration import Configuration

    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("RESEARCH_MODEL", raising=False)
    config = Configuration.from_runnable_config({
        "configurable": {"research_model": "anthropic:standalone-model"},
    })
    assert config.research_model == "anthropic:standalone-model"


@pytest.mark.parametrize("key", ["LLM_MODEL", "LLM_API_KEY", "LLM_BASE_URL"])
def test_openai_environment_is_not_a_fallback(llm_env, monkeypatch, key):
    monkeypatch.delenv(key)
    with pytest.raises(ValueError, match=key):
        sciencehands_models()
        sciencehands_connection()


@pytest.fixture(params=[False, True])
def deployment_home(request):
    return request.param


@pytest.fixture
def server(tmp_path, monkeypatch, llm_env, deployment_home):
    root = tmp_path / "sciencehands"
    odr = root / "thes_mcp" / "third_party" / "odr"
    odr.mkdir(parents=True)
    source = Path(__file__).parents[1] / "mcp_server.py"
    target = odr / "mcp_server.py"
    target.write_text(source.read_text())
    secrets_root = root
    if deployment_home:
        secrets_root = tmp_path / "deployment"
        secrets_root.mkdir()
        monkeypatch.setenv("SCIENCEHANDS_HOME", str(secrets_root))
    (secrets_root / "secrets.env").write_text(
        'export TAVILY_API_KEY="shared-search-key"\n'
        'export LLM_MODEL="stale-model"\n'
        'export LLM_API_KEY="stale-key"\n'
    )
    (odr / ".env").write_text('TAVILY_API_KEY="wrong-search-key"\n')
    (root / ".env").write_text('TAVILY_API_KEY="also-wrong"\n')
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    spec = importlib.util.spec_from_file_location("odr_test_server", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_server_uses_shared_secrets_without_overwriting_launch_config(server):
    import os

    assert os.environ["TAVILY_API_KEY"] == "shared-search-key"
    assert os.environ["LLM_MODEL"] == "litellm_proxy/research/alias:v1"
    assert sciencehands_connection()["api_key"] == "sciencehands-key"


def test_tool_passes_all_resolved_models_to_graph(server):
    graph = AsyncMock()
    graph.ainvoke.return_value = {"final_report": "Research report"}
    server._deep_researcher = graph
    result = asyncio.run(server.call_tool("conduct_deep_research", {"query": "test"}))
    assert result.content[0].text == "Research report"
    config = graph.ainvoke.call_args.kwargs["config"]["configurable"]
    for key, value in sciencehands_models().items():
        assert config[key] == value


def test_mcp_starts_without_openai_environment(server):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def handshake():
        params = StdioServerParameters(
            command=sys.executable,
            args=[server.__file__],
            env={
                "PYTHONPATH": str(Path(__file__).parents[1] / "src"),
                "LLM_MODEL": "litellm_proxy/research-alias",
                "LLM_API_KEY": "test-key",
                "LLM_BASE_URL": "https://proxy.invalid",
                "TAVILY_API_KEY": "test-search-key",
            },
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                assert "conduct_deep_research" in {tool.name for tool in tools.tools}

    asyncio.run(asyncio.wait_for(handshake(), timeout=20))


@pytest.mark.parametrize("openai_env", [False, True])
def test_langchain_client_uses_explicit_proxy_connection(llm_env, monkeypatch, openai_env):
    if not openai_env:
        monkeypatch.delenv("OPENAI_API_KEY")
        monkeypatch.delenv("OPENAI_BASE_URL")
    from langchain.chat_models import init_chat_model
    from open_deep_research.utils import get_model_connection

    model = sciencehands_models()["research_model"]
    connection = get_model_connection(model, {})
    client = init_chat_model(model=model, **connection)
    assert client.openai_api_key.get_secret_value() == "sciencehands-key"
    assert client.openai_api_base == "https://proxy.invalid/v1"


def test_graph_configurable_client_uses_proxy_connection(llm_env, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from open_deep_research.deep_researcher import configurable_model
    from open_deep_research.utils import get_model_connection

    model = sciencehands_models()["research_model"]
    configured = configurable_model.with_config({
        "model": model,
        "max_tokens": 1000,
        **get_model_connection(model, {}),
    })
    client = configured._model()
    assert client.openai_api_key.get_secret_value() == "sciencehands-key"
    assert client.openai_api_base == "https://proxy.invalid/v1"
