# Setting up `odr` for ScienceHands

`thes_mcp/shared/odr/` is the [Open Deep Research](https://github.com/NLR-Theseus/open-deep-research) MCP server, included in the [`SH`](https://github.com/NLR-Theseus/sciencehands) repository as a **git submodule**. It exposes the `conduct_deep_research` tool (named `odr_conduct_deep_research` once registered) to the `coadvisor` and `cosolver` agents via `mcp_config.py`.

This guide covers what you need to do to make `odr` runnable from a fresh `sh2` clone.

## 1. Clone with submodules

If you haven't cloned `sh2` yet:

```bash
git clone --recurse-submodules https://github.com/NLR-Theseus/sciencehands.git
cd sciencehands
```

If you already cloned `sh2` without `--recurse-submodules`, initialize and fetch the submodule:

```bash
cd /path/to/sciencehands
git submodule update --init --recursive
```

After this you should see populated files (not an empty directory):

```bash
ls thes_mcp/third_party/odr/
# config.yaml  LICENSE  mcp_server.py  pyproject.toml  README.md  src/  tests/  utils.py  ...
```

### Pulling submodule updates later

When the upstream `open-deep-research` repo gets new commits, update the pinned revision in `sh2`:

```bash
# fetch the latest commit on the submodule's tracked branch (main)
git submodule update --remote thes_mcp/third_party/odr

# stage and commit the new submodule pointer in sh2
git add thes_mcp/third_party/odr
git commit -m "bump odr submodule"
```

To pull `sh2` changes that already include a submodule bump, run:

```bash
git pull
git submodule update --init --recursive
```

## 2. Install Python dependencies

The `odr` package brings its own dependency tree (langgraph, langchain-*, tavily, etc.) and must be installed into its own virtualenv at `thes_mcp/third_party/odr/.venv`. The `mcp_config.py` launcher invokes Python at exactly that path:

```python
f"{odr_path}/.venv/bin/python -u -c ..."
```

Set up the venv and install:

```bash
cd thes_mcp/third_party/odr
uv .venv
source .venv/bin/activate
uv pip install -e .
deactivate
cd -
```

If you don't use `uv`, plain `python -m venv .venv && pip install -e .` works the same way.

> **Docker note.** The container image installs `odr` via the equivalent line in `docker/Dockerfile` (`pip install -e /tmp/sciencehands/thes_mcp/shared/odr`). Rebuild the image after changes that affect the dependency set; routine source edits to `mcp_server.py` or `config.yaml` are bind-mounted and don't need a rebuild.

## 3. Configure secrets

`mcp_server.py` loads secrets from one of:

1. `/run/secrets/secrets.env` (mounted by `base_runner.py` inside Docker), or
2. `SCIENCEHANDS_HOME/secrets.env` (defaults to the ScienceHands checkout), or
3. this repository's `secrets.env` (standalone development).

Use ScienceHands' shared secrets template and fill in keys:

```bash
cp template.secrets.env_ secrets.env
```

Required keys:

| Variable             | Used for                                                         |
| -------------------- | ---------------------------------------------------------------- |
| `LLM_API_KEY`        | ScienceHands' shared LLM proxy key |
| `LLM_BASE_URL`       | ScienceHands' OpenAI-compatible LLM proxy endpoint |
| `LLM_MODEL`          | Model fallback for standalone launches |
| `TAVILY_API_KEY`     | Web search (default `search_api: tavily` in `config.yaml`)       |

For Docker, `secrets.env` at the workspace root is mounted in as `/run/secrets/secrets.env`. Make sure `LLM_BASE_URL` there uses `http://host.docker.internal:4000` (not `0.0.0.0`) so the container can reach the host's litellm proxy.

ScienceHands passes its resolved agent and condenser models and connection settings
to ODR. Research and final reporting use the agent model; summarization and
compression use the condenser model. Identity and subagent model overrides are
included. A standalone launch can set `LLM_CONDENSER_MODEL`, otherwise it uses
`LLM_MODEL` for all stages. The `litellm_proxy/` transport prefix is removed before
passing the model alias to the proxy; provider names within aliases are preserved.

ODR does not load `.env` and does not fall back to `OPENAI_*` credentials. Values
already supplied by the launcher take precedence over `secrets.env`.

Behind corporate TLS inspection, set `CORPORATE_SSL_PATH` in that file to an
absolute CA-bundle path and mount it read-only at the same path in the container.
ScienceHands' runner prepares this mount automatically. ODR merges it with
certifi's public roots in a per-process temporary directory, so its installed
source directory can remain read-only. The temporary directory is cleaned up
when the process exits normally. Rebuild the agent-server image after updating
this server code.

> **Note.** Older configs may still reference `thes_mcp/third_party/open_deep_research`. Update them to `thes_mcp/third_party/odr` — that is the path the submodule lives at.

## 5. Tune `config.yaml` (optional)

`thes_mcp/third_party/odr/config.yaml` controls search backend and depth/concurrency
limits. Its standalone LangGraph model defaults are not used by the MCP server:
the MCP server always uses ScienceHands models. Common tweaks:

```yaml
search_api: tavily               # or "duckduckgo", "exa", "linkup", ...
max_concurrent_research_units: 5
max_researcher_iterations: 1
```

Tool-call args (`num_sections`, `max_iterations`, etc.) override `config.yaml`, which overrides built-in defaults.

## 6. Smoke test

Run the MCP server directly to confirm it starts cleanly:

```bash
cd thes_mcp/third_party/odr
.venv/bin/python mcp_server.py
# you should see "Starting Open Deep Research (ODR) MCP Server" on stderr;
# stdin/stdout is the MCP JSONRPC channel — Ctrl-C to exit
```

For an end-to-end check, the included `test_odr_quick.py` runs `conduct_deep_research` once against the configured providers:

```bash
.venv/bin/python test_odr_quick.py
```

## Troubleshooting

- **"Empty directory at `thes_mcp/third_party/odr/`"** — submodule wasn't initialized. Run `git submodule update --init --recursive`.
- **Agent can't reach the MCP server** — check that `thes_mcp/third_party/odr/.venv/bin/python` exists. The launcher in `mcp_config.py` hard-codes that path.
- **`LLM_BASE_URL` connection refused inside Docker** — set it to `http://host.docker.internal:4000`, not `0.0.0.0` or `localhost`.
- **Tool name mismatch** — agent prompts and skills should reference `odr_conduct_deep_research` (the namespaced MCP tool name), not `open_deep_research` or `conduct_deep_research`.

###

Write a lit review for Multi-Agent Reinforcement Learning using the deep research tool.