#!/usr/bin/env python3
"""Quick smoke test for the ODR MCP server's conduct_deep_research tool."""
import asyncio
import sys
from pathlib import Path

# Mimic what mcp_server.py does at startup
from dotenv import load_dotenv
_root = Path(__file__).parent
for _env in [Path("/run/secrets/secrets.env"), _root / ".env"]:
    if _env.exists():
        load_dotenv(_env)
        print(f"Loaded env from {_env}")
        break

sys.path.insert(0, str(_root / "src"))


async def main():
    print("Importing deep_researcher...")
    from open_deep_research.deep_researcher import deep_researcher
    print("Import OK")

    query = "What is the Schrödinger equation?"
    print(f"Running research: {query!r} (1 section, 2 iterations)...")

    result = await deep_researcher.ainvoke(
        {"messages": [{"role": "user", "content": f"{query}. Keep the report to 1 main body section."}]},
        config={"configurable": {
            "allow_clarification": False,
            "max_concurrent_research_units": 1,
            "max_researcher_iterations": 1,
            "max_react_tool_calls": 3,
            "search_api": "tavily",
            "max_content_length": 10000,
            "max_academic_search_results": 3,
            "max_results_per_source": 1,
            "summarization_model": "openai:o4-mini-project",
            "summarization_model_max_tokens": 4096,
            "research_model": "openai:o4-mini-project",
            "research_model_max_tokens": 4096,
            "compression_model": "openai:o4-mini-project",
            "compression_model_max_tokens": 4096,
            "final_report_model": "openai:o4-mini-project",
            "final_report_model_max_tokens": 4096,
        }}
    )

    messages = result.get("messages", [])
    if messages:
        final = messages[-1]
        report = final.content if hasattr(final, "content") else str(final)
        print("\n--- REPORT (first 500 chars) ---")
        print(report[:500])
        print("--- END ---")
        print("\nSUCCESS")
    else:
        print("No messages in result — check config/API keys")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
