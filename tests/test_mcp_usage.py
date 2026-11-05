import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from mcp.shared.memory import create_connected_server_and_client_session

import mcp_server
from open_deep_research.usage import ResearchUsageCallback


def model_result(model="research-model", prompt=100, completion=20):
    return LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="report",
                        response_metadata={"model_name": model},
                        usage_metadata={
                            "input_tokens": prompt,
                            "output_tokens": completion,
                            "total_tokens": prompt + completion,
                            "input_token_details": {
                                "cache_read": 40,
                                "cache_creation": 10,
                            },
                            "output_token_details": {"reasoning": 5},
                        },
                    )
                )
            ]
        ]
    )


def test_aggregates_models_and_token_details():
    callback = ResearchUsageCallback()
    callback.on_llm_end(model_result(), run_id=uuid4())
    callback.on_llm_end(model_result(), run_id=uuid4())
    callback.on_llm_end(model_result("condenser-model"), run_id=uuid4())
    usage = callback.snapshot()
    assert usage["totals"] == {
        "prompt_tokens": 300,
        "completion_tokens": 60,
        "cache_read_tokens": 120,
        "cache_write_tokens": 30,
        "reasoning_tokens": 15,
        "total_tokens": 360,
    }
    assert usage["by_model"]["research-model"]["prompt_tokens"] == 200
    assert usage["by_model"]["condenser-model"]["prompt_tokens"] == 100
    assert usage["llm_calls"] == 3
    assert usage["llm_calls_without_usage"] == 0


def test_requested_proxy_alias_is_preserved():
    callback = ResearchUsageCallback()
    run_id = uuid4()
    callback.on_chat_model_start(
        {}, [], run_id=run_id, invocation_params={"model": "research/alias:v1"}
    )
    callback.on_llm_end(model_result("provider-model-version"), run_id=run_id)
    assert list(callback.snapshot()["by_model"]) == ["research/alias:v1"]


def test_openai_proxy_usage_normalization():
    import httpx
    from langchain_openai import ChatOpenAI

    async def run():
        response = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "provider-model-version",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "report"},
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens_details": {"reasoning_tokens": 5},
            },
        }
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, json=response)
        )
        callback = ResearchUsageCallback()
        async with httpx.AsyncClient(transport=transport) as client:
            model = ChatOpenAI(
                model="research/alias:v1",
                api_key="test-key",
                base_url="https://proxy.invalid/v1",
                http_async_client=client,
            )
            await model.ainvoke("test", config={"callbacks": [callback]})
        return callback.snapshot()

    usage = asyncio.run(run())
    assert usage["by_model"]["research/alias:v1"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "cache_read_tokens": 40,
        "cache_write_tokens": 0,
        "reasoning_tokens": 5,
        "total_tokens": 120,
    }
    assert usage["llm_calls"] == 1
    assert usage["llm_calls_without_usage"] == 0


def test_raw_openai_usage_and_optional_details():
    callback = ResearchUsageCallback()
    callback.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="raw"))]],
            llm_output={
                "model_name": "raw-model",
                "token_usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 40},
                    "completion_tokens_details": {"reasoning_tokens": 5},
                },
            },
        ),
        run_id=uuid4(),
    )
    assert callback.snapshot()["totals"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "cache_read_tokens": 40,
        "cache_write_tokens": 0,
        "reasoning_tokens": 5,
        "total_tokens": 120,
    }


def test_partial_usage_on_provider_error_is_retained():
    callback = ResearchUsageCallback()
    callback.on_llm_error(
        RuntimeError("interrupted"), run_id=uuid4(), response=model_result()
    )
    assert callback.snapshot()["totals"]["total_tokens"] == 120
    assert callback.snapshot()["llm_calls_without_usage"] == 0


@pytest.mark.parametrize("raw", [{}, {"prompt_tokens": 10}])
def test_incomplete_raw_usage_is_flagged(raw):
    callback = ResearchUsageCallback()
    callback.on_llm_end(
        LLMResult(
            generations=[],
            llm_output={"token_usage": raw},
        ),
        run_id=uuid4(),
    )
    assert callback.snapshot()["llm_calls_without_usage"] == 1


def test_absent_details_are_zero_but_missing_usage_is_explicit(caplog):
    callback = ResearchUsageCallback()
    message = AIMessage(
        content="plain",
        usage_metadata={
            "input_tokens": 3,
            "output_tokens": 2,
            "total_tokens": 5,
        },
    )
    callback.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=message)]],
        ),
        run_id=uuid4(),
    )
    callback.on_llm_end(LLMResult(generations=[]), run_id=uuid4())
    callback.on_llm_error(RuntimeError("provider failed"), run_id=uuid4())
    usage = callback.snapshot()
    assert usage["llm_calls"] == 3
    assert usage["llm_calls_without_usage"] == 2
    assert usage["totals"]["total_tokens"] == 5
    assert usage["totals"]["cache_read_tokens"] == 0
    assert usage["by_model"]["unknown"]["prompt_tokens"] == 3
    assert "without a model identifier" in caplog.text
    assert "returned no token usage" in caplog.text
    assert "token usage is unavailable" in caplog.text


def test_thread_safe_aggregation_and_snapshot_isolation():
    callback = ResearchUsageCallback()

    def record(_):
        callback.on_llm_end(model_result(), run_id=uuid4())

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(record, range(100)))
    snapshot = callback.snapshot()
    assert snapshot["llm_calls"] == 100
    assert snapshot["totals"]["prompt_tokens"] == 10000
    snapshot["by_model"]["research-model"]["prompt_tokens"] = 0
    assert callback.snapshot()["by_model"]["research-model"]["prompt_tokens"] == 10000


class ResearchState(TypedDict):
    final_report: str


def fake_research_graph(*, fail=False):
    @tool
    async def summarize(config: RunnableConfig) -> str:
        """Summarize a search result using a separate model."""
        message = model_result("condenser-model").generations[0][0].message
        model = FakeMessagesListChatModel(responses=[message])
        await model.ainvoke("summarize", config=config)
        return "summarized"

    async def research(state, config: RunnableConfig):
        await asyncio.gather(
            summarize.ainvoke({}, config=config),
            summarize.ainvoke({}, config=config),
        )
        message = model_result().generations[0][0].message
        model = FakeMessagesListChatModel(responses=[message])
        await model.ainvoke("write report", config=config)
        if fail:
            raise RuntimeError("research failed after model calls")
        return {"final_report": "Research report"}

    builder = StateGraph(ResearchState)
    builder.add_node("research", research)
    builder.add_edge(START, "research")
    builder.add_edge("research", END)
    return builder.compile()


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "openai:research-model")
    monkeypatch.setenv("LLM_CONDENSER_MODEL", "openai:condenser-model")
    monkeypatch.setattr(mcp_server, "_deep_researcher", fake_research_graph())
    return mcp_server


def assert_research_usage(result):
    assert not result.isError
    assert len(result.content) == 1
    assert result.content[0].text == "Research report"
    assert result.structuredContent["report"] == "Research report"
    usage = result.structuredContent["usage"]
    assert usage["llm_calls"] == 3
    assert usage["llm_calls_without_usage"] == 0
    assert usage["totals"]["prompt_tokens"] == 300
    assert usage["totals"]["reasoning_tokens"] == 15
    assert usage["by_model"]["condenser-model"]["total_tokens"] == 240
    assert usage["by_model"]["research-model"]["total_tokens"] == 120


def test_nested_parallel_graph_calls_are_collected(server):
    result = asyncio.run(server.call_tool("conduct_deep_research", {"query": "test"}))
    assert_research_usage(result)


def test_concurrent_requests_have_independent_usage(server):
    async def run():
        return await asyncio.gather(
            *(
                server.call_tool("conduct_deep_research", {"query": f"test {i}"})
                for i in range(3)
            )
        )

    for result in asyncio.run(run()):
        assert_research_usage(result)


def test_failure_returns_partial_usage_and_error_flag(server, monkeypatch):
    monkeypatch.setattr(server, "_deep_researcher", fake_research_graph(fail=True))
    result = asyncio.run(server.call_tool("conduct_deep_research", {"query": "test"}))
    assert result.isError
    assert "research failed after model calls" in result.content[0].text
    assert result.structuredContent["error"] == result.content[0].text
    assert result.structuredContent["usage"]["totals"]["total_tokens"] == 360


@pytest.mark.parametrize("fail", [False, True])
def test_usage_survives_mcp_transport(server, monkeypatch, fail):
    monkeypatch.setattr(server, "_deep_researcher", fake_research_graph(fail=fail))

    async def run():
        async with create_connected_server_and_client_session(server.app) as session:
            return await session.call_tool("conduct_deep_research", {"query": "test"})

    result = asyncio.run(run())
    assert result.isError is fail
    assert result.structuredContent["usage"]["totals"]["total_tokens"] == 360
    if not fail:
        assert_research_usage(result)


@pytest.mark.parametrize(
    "graph_result,expected",
    [
        (
            {
                "final_report": "canonical report",
                "messages": [AIMessage(content="wrapper")],
            },
            "canonical report",
        ),
        (
            {
                "messages": [
                    AIMessage(content=[{"type": "text", "text": "fallback report"}])
                ]
            },
            "fallback report",
        ),
        ({"final_report": ""}, "[odr] Research completed but no report content"),
    ],
)
def test_report_extraction_is_preserved(server, monkeypatch, graph_result, expected):
    from unittest.mock import AsyncMock

    graph = AsyncMock()
    graph.ainvoke.return_value = graph_result
    monkeypatch.setattr(server, "_deep_researcher", graph)
    result = asyncio.run(server.call_tool("conduct_deep_research", {"query": "test"}))
    assert result.content[0].text.startswith(expected)
    assert result.structuredContent["report"] == result.content[0].text
    assert result.structuredContent["usage"]["llm_calls"] == 0
