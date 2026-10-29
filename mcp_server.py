#!/usr/bin/env python3
"""MCP Server wrapper for Open Deep Research.

This server exposes the Open Deep Research functionality as MCP tools
that can be used by openhands agents.
"""

import asyncio
import json
import logging
import os
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any
import certifi
import yaml
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
# Load secrets (.env) — API keys, base URLs, etc.
# config.yaml is intentionally NOT loaded here; it is read separately below.
from dotenv import load_dotenv

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("open_deep_research_mcp")


_repo_root = Path(__file__).parent
# SH repo root
_sh_repo_root = Path(__file__).parent.parent.parent.parent

# 1. Secrets — try container-mounted secrets.env first, then local .env
_secrets_candidates = [
    Path("/run/secrets/secrets.env"),  # mounted by base_runner.py inside Docker
    _repo_root / ".env",
    _sh_repo_root / "secrets.env",
]
for _env_file in _secrets_candidates:
    if _env_file.exists():
        if ".env" in str(_env_file):
            load_dotenv(_env_file, override=True)
            logging.info(f"Loaded secrets from {_env_file}")
            break
        elif "secrets.env" in str(_env_file):
            # source this file in the current process
            with open(_env_file) as f:
                for line in f:
                    if line.strip() and not line.strip().startswith("#"):
                        key, value = line.strip().split("=", 1)
                        os.environ[key] = value
            logging.info(f"Sourced secrets from {_env_file}")
            break
else:
    logging.warning(f"Searched for secrets.env and .env in the following locations but found none: {_secrets_candidates}")


# 2. Configuration from config.yaml
_config_file = _repo_root / "config.yaml"
_yaml_config: dict = {}
if _config_file.exists():
    with open(_config_file) as _f:
        _yaml_config = yaml.safe_load(_f) or {}
    logging.info(f"Loaded configuration from {_config_file}")
else:
    logging.warning(f"config.yaml not found at {_config_file}; using built-in defaults")


# Add the src directory to the Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

corporate_ssl_path = os.getenv("CORPORATE_SSL_PATH")
if corporate_ssl_path:
    corporate_ssl_file = Path(os.path.expanduser(corporate_ssl_path)).resolve()
    if corporate_ssl_file.exists():
        default_ca_bundle = Path(certifi.where()).resolve()
        # Keep the bundle alive for this process without writing into installed code.
        _ca_bundle_dir = TemporaryDirectory(prefix="odr-ca-")
        merged_ca_bundle = Path(_ca_bundle_dir.name) / "ca-bundle.pem"

        # Keep public roots and append the corporate root/intermediate certs.
        default_pem = default_ca_bundle.read_text(encoding="utf-8")
        corporate_pem = corporate_ssl_file.read_text(encoding="utf-8")
        merged_ca_bundle.write_text(
            f"{default_pem.rstrip()}\n\n{corporate_pem.strip()}\n",
            encoding="utf-8",
        )

        logger.info(f"setting merged SSL CA bundle from {corporate_ssl_file}")
        os.environ["REQUESTS_CA_BUNDLE"] = str(merged_ca_bundle)
        os.environ["SSL_CERT_FILE"] = str(merged_ca_bundle)
        # httpx (used by several downstream clients) ignores SSL_CERT_FILE/REQUESTS_CA_BUNDLE
        # and always calls certifi.where() directly, so patch it to return the merged bundle.
        certifi.where = lambda: str(merged_ca_bundle)
    else:
        logger.warning(f"CORPORATE_SSL_PATH not found: {corporate_ssl_file}")


# Deferred imports — loaded on first tool call to avoid MCP handshake timeout
_deep_researcher = None


def _get_deep_researcher():
    global _deep_researcher
    if _deep_researcher is None:
        logger.info("Loading deep_researcher (first call)...")
        from open_deep_research.deep_researcher import deep_researcher
        _deep_researcher = deep_researcher
        logger.info("deep_researcher loaded")
    return _deep_researcher

# Create MCP server instance
app = Server("open-deep-research")

TOOL_DESCRIPTION = """
Conducts comprehensive deep research on a given topic. 

Required input: 
  - query (string)
Optional inputs:
  - num_sections (integer)
  - max_researcher_iterations (integer)
  - max_react_tool_calls (integer)
  - max_concurrent_research_units (integer)
  - max_academic_search_results (integer)
  - max_results_per_source (integer)
Provide only these fields. Any additional argument is unsupported and will cause the tool call to fail.

This tool uses the Tavily Search API, performs systematic research,
analysis of complex topics, literature reviews, or market research.
The report includes citations and is well-structured with sections.
"""

@app.list_tools()
async def list_tools() -> list[Tool]:
    """List available research tools."""
    return [
        Tool(
            name="conduct_deep_research",
            description=(TOOL_DESCRIPTION),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The research question or topic to investigate"
                    },
                    "num_sections": {
                        "type": "integer",
                        "description": "Number of main sections in the report (default: 1)",
                        "default": 1
                    },
                    "max_researcher_iterations": {
                        "type": "integer",
                        "description": "Maximum research iterations the supervisor runs (default: 1)",
                        "default": 1
                    },
                    "max_react_tool_calls": {
                        "type": "integer",
                        "description": "Maximum tool-calling iterations a single researcher sub-agent can perform before being forced to compress its findings (default: 10)",
                        "default": 10
                    },
                    "max_concurrent_research_units": {
                        "type": "integer",
                        "description": "Maximum number of concurrent research units (default: 5)",
                        "default": 5
                    },
                    "max_academic_search_results": {
                        "type": "integer",
                        "description": "Maximum academic search results to retrieve (default: 10)",
                        "default": 10
                    },
                    "max_results_per_source": {
                        "type": "integer",
                        "description": "Maximum results per search source (default: 1)",
                        "default": 1
                    }
                },
                "required": ["query"]
            }
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: Any) -> list[TextContent]:
    """Execute a research tool."""
    if name != "conduct_deep_research":
        raise ValueError(f"Unknown tool: {name}")
    
    query = arguments.get("query")
    if not query:
        raise ValueError("Query parameter is required")
    
    num_sections = arguments.get("num_sections", 1)
    max_researcher_iterations = arguments.get("max_researcher_iterations")
    max_react_tool_calls = arguments.get("max_react_tool_calls")
    max_concurrent_research_units = arguments.get("max_concurrent_research_units")
    max_academic_search_results = arguments.get("max_academic_search_results")
    max_results_per_source = arguments.get("max_results_per_source")

    logger.info(f"Starting deep research on: {query}")
    logger.info(f"Parameters - sections: {num_sections}, max_researcher_iterations: {max_researcher_iterations}, "
                f"max_react_tool_calls: {max_react_tool_calls}")
    logger.info(f"Additional params - max_concurrent_research_units: {max_concurrent_research_units}, "
                f"max_academic_search_results: {max_academic_search_results}, "
                f"max_results_per_source: {max_results_per_source}")
    
    try:
        # Prepare the input message
        input_messages = [
            {
                "role": "user",
                "content": f"{query}. Keep the report to {num_sections} main body sections."
            }
        ]
        
        # Build configurable dict from config.yaml.
        # Configuration priority (highest wins):
        #   tool call args  >  config.yaml  >  built-in defaults
        # Secrets (API keys) come from .env and are available as env vars;
        # they are NOT placed in configurable — the LangChain model init
        # picks them up from the environment automatically.
        config = {
            "configurable": {
                # --- General ---
                "allow_clarification": _yaml_config.get("allow_clarification", False),
                "max_structured_output_retries": _yaml_config.get("max_structured_output_retries", 3),
                "max_concurrent_research_units": max_concurrent_research_units if max_concurrent_research_units is not None else _yaml_config.get("max_concurrent_research_units", 5),
                # --- Research limits (tool-call args take precedence) ---
                "max_researcher_iterations": max_researcher_iterations if max_researcher_iterations is not None else _yaml_config.get("max_researcher_iterations", 1),
                "max_react_tool_calls": max_react_tool_calls if max_react_tool_calls is not None else _yaml_config.get("max_react_tool_calls", 10),
                # --- Search ---
                "search_api": _yaml_config.get("search_api", "tavily"),
                # --- Content ---
                "max_content_length": _yaml_config.get("max_content_length", 50000),
                "max_academic_search_results": max_academic_search_results if max_academic_search_results is not None else _yaml_config.get("max_academic_search_results", 10),
                "max_results_per_source": max_results_per_source if max_results_per_source is not None else _yaml_config.get("max_results_per_source", 1),
                # --- Models ---
                "summarization_model": _yaml_config.get("summarization_model", "openai:o4-mini-project"),
                "summarization_model_max_tokens": _yaml_config.get("summarization_model_max_tokens", 8192),
                "research_model": _yaml_config.get("research_model", "openai:o4-mini-project"),
                "research_model_max_tokens": _yaml_config.get("research_model_max_tokens", 10000),
                "compression_model": _yaml_config.get("compression_model", "openai:o4-mini-project"),
                "compression_model_max_tokens": _yaml_config.get("compression_model_max_tokens", 8192),
                "final_report_model": _yaml_config.get("final_report_model", "openai:o4-mini-project"),
                "final_report_model_max_tokens": _yaml_config.get("final_report_model_max_tokens", 10000),
            }
        }
        logger.info(f"Using configuration: {config['configurable']}")
        
        # Run the research agent
        result = await _get_deep_researcher().ainvoke(
            {"messages": input_messages},
            config=config
        )

        # Extract the final report. The graph writes the canonical report to
        # state["final_report"] (see state.AgentState). messages[-1] is only a
        # wrapper AIMessage whose .content can be an empty string or an empty
        # list of content blocks (Anthropic/Bedrock structured-content format)
        # when the model refuses, is throttled, or emits only tool_use blocks.
        def _coerce_content_to_text(content) -> str:
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict):
                        parts.append(block.get("text", ""))
                    else:
                        parts.append(getattr(block, "text", ""))
                return "".join(parts)
            return str(content) if content is not None else ""

        report = ""
        final_report = result.get("final_report") if isinstance(result, dict) else None
        if isinstance(final_report, str) and final_report.strip():
            report = final_report
        elif isinstance(result, dict) and result.get("messages"):
            final_message = result["messages"][-1]
            content = getattr(final_message, "content", final_message)
            report = _coerce_content_to_text(content)

        if not report.strip():
            notes_len = len(result.get("notes", [])) if isinstance(result, dict) else 0
            raw_notes_len = len(result.get("raw_notes", [])) if isinstance(result, dict) else 0
            brief = (result.get("research_brief") or "") if isinstance(result, dict) else ""
            report = (
                "[odr] Research completed but no report content was produced "
                f"(final_report empty; notes={notes_len}, raw_notes={raw_notes_len}, "
                f"research_brief_len={len(brief)}). This usually means the final-report "
                "model returned empty content or research iterations were too low to "
                "produce findings; try raising max_researcher_iterations or "
                "max_concurrent_research_units."
            )
            logger.warning(report)
        else:
            logger.info("Research completed successfully")
        
        return [
            TextContent(
                type="text",
                text=report
            )
        ]
        
    except Exception as e:
        logger.error(f"Error during research: {str(e)}", exc_info=True)
        error_msg = f"Error conducting research: {str(e)}"
        return [
            TextContent(
                type="text",
                text=error_msg
            )
        ]


async def main():
    """Run the MCP server."""
    logger.info("Starting Open Deep Research MCP Server")
    
    # Check for required environment variables
    required_vars = ["OPENAI_API_KEY", "TAVILY_API_KEY"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.warning(f"Missing environment variables: {', '.join(missing_vars)}")
        logger.warning("Some functionality may not work properly")
    
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())
