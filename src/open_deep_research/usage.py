"""Collect request-scoped model usage for MCP callers."""

import logging
from threading import Lock
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

logger = logging.getLogger(__name__)

TOKEN_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "total_tokens",
)


class ResearchUsageCallback(BaseCallbackHandler):
    """Aggregate all nested model calls without sharing state across requests."""

    def __init__(self) -> None:
        """Initialize an empty, thread-safe usage collector."""
        self._lock = Lock()
        self._models: dict[UUID, str] = {}
        self._by_model: dict[str, dict[str, int]] = {}
        self._llm_calls = 0
        self._missing_usage = 0

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Remember the requested model alias, including proxy aliases."""
        params = kwargs.get("invocation_params") or {}
        metadata = kwargs.get("metadata") or {}
        model = (
            params.get("model")
            or params.get("model_name")
            or metadata.get("ls_model_name")
        )
        if model:
            with self._lock:
                self._models[run_id] = str(model)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        """Count provider usage once per completed model invocation."""
        generation = (
            response.generations[0][0]
            if response.generations and response.generations[0]
            else None
        )
        message = generation.message if isinstance(generation, ChatGeneration) else None
        usage = message.usage_metadata if isinstance(message, AIMessage) else None
        response_metadata = message.response_metadata if message is not None else {}
        llm_output = response.llm_output or {}
        with self._lock:
            model = (
                self._models.pop(run_id, None)
                or response_metadata.get("model_name")
                or response_metadata.get("model")
                or llm_output.get("model_name")
                or "unknown"
            )
            self._llm_calls += 1
            if usage is not None:
                input_details = usage.get("input_token_details") or {}
                output_details = usage.get("output_token_details") or {}
                tokens = {
                    "prompt_tokens": usage["input_tokens"],
                    "completion_tokens": usage["output_tokens"],
                    "cache_read_tokens": input_details.get("cache_read", 0),
                    "cache_write_tokens": input_details.get("cache_creation", 0),
                    "reasoning_tokens": output_details.get("reasoning", 0),
                    "total_tokens": usage["total_tokens"],
                }
            else:
                # Some OpenAI-compatible endpoints only populate raw token_usage.
                raw = llm_output.get("token_usage") or response_metadata.get(
                    "token_usage"
                )
                if not isinstance(raw, dict) or not {
                    "prompt_tokens",
                    "completion_tokens",
                }.issubset(raw):
                    self._missing_usage += 1
                    logger.warning("Model %s returned no token usage", model)
                    return
                tokens = {
                    "prompt_tokens": raw.get("prompt_tokens", 0),
                    "completion_tokens": raw.get("completion_tokens", 0),
                    "cache_read_tokens": (
                        (raw.get("prompt_tokens_details") or {}).get("cached_tokens")
                        or 0
                    ),
                    "cache_write_tokens": (
                        (raw.get("prompt_tokens_details") or {}).get(
                            "cache_creation_tokens"
                        )
                        or 0
                    ),
                    "reasoning_tokens": (
                        (raw.get("completion_tokens_details") or {}).get(
                            "reasoning_tokens"
                        )
                        or 0
                    ),
                    "total_tokens": raw.get(
                        "total_tokens",
                        raw.get("prompt_tokens", 0) + raw.get("completion_tokens", 0),
                    ),
                }
            bucket = self._by_model.setdefault(model, dict.fromkeys(TOKEN_FIELDS, 0))
            for field in TOKEN_FIELDS:
                bucket[field] += tokens[field]
            if model == "unknown":
                logger.warning("Token usage received without a model identifier")

    def on_llm_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        """Flag failed invocations whose usage cannot be determined."""
        response = kwargs.get("response")
        if isinstance(response, LLMResult):
            self.on_llm_end(response, run_id=run_id)
            return
        with self._lock:
            model = self._models.pop(run_id, "unknown")
            self._llm_calls += 1
            self._missing_usage += 1
        logger.warning("Model %s failed; token usage is unavailable", model)

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-compatible totals and per-model usage."""
        with self._lock:
            by_model = {
                model: tokens.copy() for model, tokens in self._by_model.items()
            }
            return {
                "totals": {
                    field: sum(tokens[field] for tokens in by_model.values())
                    for field in TOKEN_FIELDS
                },
                "by_model": by_model,
                "llm_calls": self._llm_calls,
                "llm_calls_without_usage": self._missing_usage,
            }
