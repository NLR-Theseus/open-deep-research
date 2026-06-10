# Setting up `odr` for ScienceHands

`thes_mcp/shared/odr/` is the [Open Deep Research](https://github.com/NLR-Theseus/open-deep-research) MCP server, included in the [`sh2`](https://github.com/NLR-Theseus/sciencehands) repository as a **git submodule**. It exposes the `conduct_deep_research` tool (named `odr_conduct_deep_research` once registered) to the `coadvisor` and `cosolver` agents via `mcp_config.py`.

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
ls thes_mcp/shared/odr/
# config.yaml  LICENSE  mcp_server.py  pyproject.toml  README.md  src/  tests/  utils.py  ...
```

### Pulling submodule updates later

When the upstream `open-deep-research` repo gets new commits, update the pinned revision in `sh2`:

```bash
# fetch the latest commit on the submodule's tracked branch (main)
git submodule update --remote thes_mcp/shared/odr

# stage and commit the new submodule pointer in sh2
git add thes_mcp/shared/odr
git commit -m "bump odr submodule"
```

To pull `sh2` changes that already include a submodule bump, run:

```bash
git pull
git submodule update --init --recursive
```

## 2. Install Python dependencies

The `odr` package brings its own dependency tree (langgraph, langchain-*, tavily, etc.) and must be installed into its own virtualenv at `thes_mcp/shared/odr/.venv`. The `mcp_config.py` launcher invokes Python at exactly that path:

```python
f"{odr_path}/.venv/bin/python -u -c ..."
```

Set up the venv and install:

```bash
cd thes_mcp/shared/odr
uv venv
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
2. `thes_mcp/shared/odr/.env` (local development).

Copy the template and fill in keys:

```bash
cp thes_mcp/shared/odr/.env.example thes_mcp/shared/odr/.env
```

Required keys:

| Variable             | Used for                                                         |
| -------------------- | ---------------------------------------------------------------- |
| `OPENAI_API_KEY`     | All summarization / research / compression / final-report models |
| `OPENAI_BASE_URL`    | Point at the project's litellm proxy if you use it               |
| `OPENAI_API_VERSION` | Required for Azure-style endpoints                               |
| `TAVILY_API_KEY`     | Web search (default `search_api: tavily` in `config.yaml`)       |

For Docker, `secrets.env` at the workspace root is mounted in as `/run/secrets/secrets.env`. Make sure `OPENAI_BASE_URL` there uses `http://host.docker.internal:4000` (not `0.0.0.0`) so the container can reach the host's litellm proxy.

## 4. Configure `odr_path` in `sh2`

The launcher in `mcp_config.py` takes an `odr_path` argument. Point it at the submodule:

```yaml
# sh2/config.yaml
paths:
  workspace_root: /absolute/path/to/sh2
  odr_path: thes_mcp/shared/odr
  # ... other paths
```

> **Note.** Older configs may still reference `thes_mcp/shared/open_deep_research`. Update them to `thes_mcp/shared/odr` — that is the path the submodule lives at.

## 5. Tune `config.yaml` (optional)

`thes_mcp/shared/odr/config.yaml` controls models, search backend, and depth/concurrency limits. Defaults are sensible; common tweaks:

```yaml
search_api: tavily               # or "duckduckgo", "exa", "linkup", ...
research_model: openai:gpt-5     # whatever your litellm proxy serves
max_concurrent_research_units: 5
max_researcher_iterations: 1
```

Tool-call args (`num_sections`, `max_iterations`, etc.) override `config.yaml`, which overrides built-in defaults.

## 6. Smoke test

Run the MCP server directly to confirm it starts cleanly:

```bash
cd thes_mcp/shared/odr
.venv/bin/python mcp_server.py
# you should see "Starting Open Deep Research MCP Server" on stderr;
# stdin/stdout is the MCP JSONRPC channel — Ctrl-C to exit
```

For an end-to-end check, the included `test_odr_quick.py` runs `conduct_deep_research` once against the configured providers:

```bash
.venv/bin/python test_odr_quick.py
```

## Troubleshooting

- **"Empty directory at `thes_mcp/shared/odr/`"** — submodule wasn't initialized. Run `git submodule update --init --recursive`.
- **Agent can't reach the MCP server** — check that `odr_path/.venv/bin/python` exists. The launcher in `mcp_config.py` hard-codes that path.
- **`OPENAI_BASE_URL` connection refused inside Docker** — set it to `http://host.docker.internal:4000`, not `0.0.0.0` or `localhost`.
- **Tool name mismatch** — agent prompts and skills should reference `odr_conduct_deep_research` (the namespaced MCP tool name), not `open_deep_research` or `conduct_deep_research`.
