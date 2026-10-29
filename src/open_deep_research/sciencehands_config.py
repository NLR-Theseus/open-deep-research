"""ScienceHands model routing through its OpenAI-compatible LLM proxy."""

import os


def sciencehands_models() -> dict[str, str]:
    """Use the resolved agent and condenser models supplied by ScienceHands."""
    model = os.environ.get("LLM_MODEL", "").strip()
    if not model:
        raise ValueError("ODR requires LLM_MODEL from ScienceHands config or secrets.env")
    condenser = os.environ.get("LLM_CONDENSER_MODEL", "").strip() or model

    def proxy_model(value: str) -> str:
        # Only strip the SDK transport prefix, not slashes/colons in proxy aliases.
        return "openai:" + value.removeprefix("litellm_proxy/").removeprefix("openai:")

    return {
        "research_model": proxy_model(model),
        "final_report_model": proxy_model(model),
        "summarization_model": proxy_model(condenser),
        "compression_model": proxy_model(condenser),
    }


def sciencehands_connection() -> dict[str, str]:
    """Explicit connection kwargs prevent fallback to OPENAI_* variables."""
    values = {
        "api_key": os.environ.get("LLM_API_KEY", "").strip(),
        "base_url": os.environ.get("LLM_BASE_URL", "").strip(),
    }
    missing = [f"LLM_{key.upper()}" for key, value in values.items() if not value]
    if missing:
        raise ValueError(f"ODR requires {', '.join(missing)} in ScienceHands secrets.env")
    return values
