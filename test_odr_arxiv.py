#!/usr/bin/env python3
"""Quick smoke test for the ODR MCP server's conduct_deep_research tool."""
import asyncio
import sys
from pathlib import Path
import os 
import certifi

# Mimic what mcp_server.py does at startup
from dotenv import load_dotenv
_root = Path(__file__).parent
for _env in [Path("/run/secrets/secrets.env"), _root / ".env"]:
    if _env.exists():
        load_dotenv(_env)
        print(f"Loaded env from {_env}")
        break

sys.path.insert(0, str(_root / "src"))


corporate_ssl_path = os.getenv("CORPORATE_SSL_PATH")
if corporate_ssl_path:
    corporate_ssl_file = Path(os.path.expanduser(corporate_ssl_path)).resolve()
    if corporate_ssl_file.exists():
        default_ca_bundle = Path(certifi.where()).resolve()
        merged_ca_bundle = _root / ".merged-ca-bundle.pem"

        # Keep public roots and append the corporate root/intermediate certs.
        default_pem = default_ca_bundle.read_text(encoding="utf-8")
        corporate_pem = corporate_ssl_file.read_text(encoding="utf-8")
        merged_ca_bundle.write_text(
            f"{default_pem.rstrip()}\n\n{corporate_pem.strip()}\n",
            encoding="utf-8",
        )

        print("setting merged SSL CA bundle from", corporate_ssl_file)
        os.environ["REQUESTS_CA_BUNDLE"] = str(merged_ca_bundle)
        os.environ["SSL_CERT_FILE"] = str(merged_ca_bundle)
    else:
        print("CORPORATE_SSL_PATH not found:", corporate_ssl_file)

async def main():
    print("Importing deep_researcher...")
    from open_deep_research.deep_researcher import deep_researcher
    print("Import OK")

    query = "Write a literature review based on the paper SlackAgents: Scalable Collaboration of AI Agents in Workspaces, identifying key related papers."
    print(f"Running research: {query!r} (1 section)...")

    result = await deep_researcher.ainvoke(
        {"messages": [{"role": "user", "content": f"{query}. Keep the report to 1 main body section."}]},
        config={"configurable": {
            "allow_clarification": False,
            "max_concurrent_research_units": 5,
            "max_researcher_iterations": 20,
            "max_react_tool_calls": 100,
            "search_api": "tavily",
            "max_content_length": 10000,
            "max_academic_search_results": 10,
            "max_results_per_source": 10,
            "summarization_model": "openai:gpt-5-mini",
            "summarization_model_max_tokens": 4096,
            "research_model": "openai:gpt-5-mini",
            "research_model_max_tokens": 4096,
            "compression_model": "openai:gpt-5-mini",
            "compression_model_max_tokens": 4096,
            "final_report_model": "openai:gpt-5-mini",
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
