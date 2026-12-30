# forge-agent

English | [中文](./README.zh-CN.md)

A lightweight local coding agent workspace built with Python, `aiosqlite`, `FastAPI`, and `Rich`.

## Overview

`forge-agent` runs an asynchronous tool-calling loop over a local directory with session persistence, parameter validation, and human approval for mutating actions.

Core components:
- **Runtime** (`runtime.py`): streaming OpenAI-compatible ReAct loop with `plan` (read-only) and `agent` dual modes, fragmented `tool_calls` assembly, concurrent read-only tool execution, repeated-call loop detection, and step-limit fallback.
- **Multi-Agent & Path Locking** (`multi_agent.py`): thread-isolated `explorer` (read-only parallel) and `worker` (path-scoped) sub-agents with an in-memory mailbox, coordinated by path-level concurrent write locks and exclusive command execution locks.
- **Command Sandbox** (`sandbox.py`): secret-stripped environment with Windows native Job Object isolation (process-tree kill, memory/process limits), POSIX process-group isolation, and optional hardened Docker execution (`--network=none`, `--read-only`, `--pids-limit`).
- **Context Manager** (`context.py`): calibrated token budget estimation, large tool output offloading to `.forge_data/scratch/`, stale tool output pruning, and turn-safe rolling compaction that preserves `tool_calls`/`tool` pairing.
- **Tool Registry** (`tools/registry.py`): generates JSON Schemas from Python type annotations via Pydantic v2, validates arguments strictly (`extra="forbid"`), and formats validation errors back to the model.
- **Workspace Tools** (`tools/workspace.py`): `read_file`, `grep_search`, `edit_file` (unique search/replace with unified diff preview), and `run_command` (subprocess with timeout), all confined to the workspace root.
- **MCP Client** (`tools/mcp_client.py`): dual-protocol JSON-RPC 2.0 client over `stdio` and `streamable_http` supporting both stateless MCP `2026-07-28` (`server/discover`, `_meta`, `Mcp-Method`/`Mcp-Name` gateway headers) and automatic fallback to stateful `2025-03-26`.
- **Workspace Instructions & Skills** (`skills.py`): layered `AGENTS.md` (with `CLAUDE.md` fallback) discovery, `agentskills.io` `SKILL.md` 3-stage progressive disclosure (`load_skill`, `propose_skill`), and trajectory-based skill distillation (`/evolve`).
- **Storage & Snapshots** (`storage.py`, `snapshots.py`): single-file SQLite (WAL mode) storing sessions, branched message trees (`parent_id` + `head_message_id`), tool execution logs, and pre-edit disk snapshots supporting `/fork` and `/rewind`.
- **Project Memory** (`memory.py`): SQLite FTS5 + BM25 memory store with recency, confidence, and evidence reranking, exposed via `save_memory` / `search_memory` tools and automatic prompt recall.
- **Evaluation Harness** (`evals.py`, `eval/tasks.jsonl`): isolated per-task workspace runner supporting offline `mock` regression and `live` LLM benchmarking with Pass@1, step/token/latency metrics, tool error recovery rate, and JSON/Markdown A/B comparison reports.
- **Interfaces** (`cli.py`, `server.py`, `web/index.html`): interactive terminal REPL, FastAPI SSE server (`/api/v1/sessions/{id}/chat/stream` + `/api/v1/approvals/{id}`), and a zero-build browser console served at `GET /`.

## Setup

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

Set `FORGE_API_KEY`, `FORGE_BASE_URL`, and `FORGE_MODEL` in `.env` (compatible with OpenAI, DeepSeek, DashScope, or any OpenAI-compatible endpoint).

## Usage

### Interactive CLI

```bash
uv run forge --workspace /path/to/repo
```

REPL commands: `/mode [plan|agent]`, `/subagents`, `/new`, `/sessions`, `/tools`, `/mcp`, `/skills`, `/evolve`, `/memory`, `/checkpoints`, `/rewind <id>`, `/fork <id>`, `/exit`.

### MCP Servers (Optional)

Create `.forge/mcp.json` in your workspace to attach external MCP servers over `stdio` or `streamable_http`:

```json
{
  "servers": {
    "local_docs": {
      "transport": "stdio",
      "command": "python",
      "args": ["path/to/mcp_server.py"],
      "permission": "auto"
    },
    "remote_rag": {
      "transport": "streamable_http",
      "url": "http://127.0.0.1:9000/mcp",
      "headers": {
        "Authorization": "Bearer ${MCP_API_TOKEN}"
      },
      "permission": "read_only"
    }
  }
}
```

### HTTP / SSE Server & Web Console

```bash
uv run forge-server
```

Open `http://127.0.0.1:8000/` in your browser for the built-in web console (live SSE streaming, unified diff approval drawer, `agent`/`plan` toggle, checkpoint fork/rewind, and sub-agent/skill/MCP inspectors).

Endpoints:
- `GET /` (Web Console)
- `GET /api/v1/health`
- `GET /api/v1/mcp/servers`
- `GET /api/v1/skills`
- `POST /api/v1/sessions/{session_id}/evolve-skill`
- `POST /api/v1/sessions`
- `GET /api/v1/sessions`
- `GET /api/v1/sessions/{session_id}/messages`
- `GET /api/v1/sessions/{session_id}/tools`
- `GET /api/v1/sessions/{session_id}/subagents`
- `GET /api/v1/sessions/{session_id}/checkpoints`
- `POST /api/v1/sessions/{session_id}/rewind`
- `POST /api/v1/sessions/{session_id}/fork`
- `GET /api/v1/memories` / `POST /api/v1/memories`
- `POST /api/v1/sessions/{session_id}/chat/stream`
- `POST /api/v1/approvals/{approval_id}`

## Benchmarks

### Local Benchmark Suites (`eval/tasks.jsonl` & `eval/hard_tasks.jsonl`)

Run the smoke suite (`eval/tasks.jsonl`) or the hidden-test hard suite (`eval/hard_tasks.jsonl`) offline or against your configured live LLM:

```bash
# Verify unmodified workspaces fail and oracle patches pass on hidden grading tests
uv run python -m forge_agent.evals --tasks eval/hard_tasks.jsonl --verify-env

# Offline regression benchmark (no API key required)
uv run python -m forge_agent.evals --mode mock

# Live LLM benchmark with multi-round stability (--repeat 3)
uv run python -m forge_agent.evals --tasks eval/hard_tasks.jsonl --mode live --repeat 3

# Compare against a previous baseline report
uv run python -m forge_agent.evals --tasks eval/hard_tasks.jsonl --mode live --repeat 3 --compare eval/reports/<baseline>.json
```

### Official Terminal-Bench 2.0 via Harbor (Docker Desktop Required)

`forge_agent.harbor_agent:ForgeHarborAgent` adapts `AgentRuntime` to Harbor's external `BaseAgent` contract (container-bridged tools, isolated per-trial state, token reporting, and `forge-trace.jsonl` export):

```powershell
# Install Harbor CLI in an isolated uv tool environment with editable forge-agent
uv tool install harbor --python 3.12 --with-editable .

# Run an official Terminal-Bench 2.0 task in Docker
harbor run -d terminal-bench@2.0 -t <task-name> -a forge_agent.harbor_agent:ForgeHarborAgent -m openai/<your-model> --ak env_file="$PWD\.env"
```

## Tests

```bash
uv run pytest -v
```

All tests run locally without external API calls.

## Project Layout

```text
src/forge_agent/
├── config.py           # Environment configuration
├── context.py          # Token budget, output offloading, and safe compaction
├── events.py           # Typed event union shared by CLI and SSE
├── memory.py           # SQLite FTS5 + BM25 project memory store
├── multi_agent.py      # Path-level RW locks and thread-isolated sub-agents
├── sandbox.py          # Windows Job Object / POSIX / Docker command sandbox
├── skills.py           # Layered AGENTS.md, SKILL.md progressive loader & evolver
├── snapshots.py        # Pre-edit file snapshots and disk rollback
├── storage.py          # Async SQLite persistence with fork/rewind tree
├── runtime.py          # Streaming ReAct loop
├── cli.py              # Rich terminal client
├── evals.py            # Benchmark runner, hidden grading, repeats & A/B reports
├── harbor_agent.py     # Harbor external BaseAgent adapter for Terminal-Bench 2.0
├── server.py           # FastAPI SSE server and web console host
├── web/
│   └── index.html      # Zero-build browser console (SSE + Diff approval UI)
└── tools/
    ├── mcp_client.py   # MCP JSON-RPC 2.0 client (stdio & Streamable HTTP)
    ├── registry.py     # Schema export, validation, execution wrapper
    └── workspace.py    # Sandboxed workspace tools
eval/
├── tasks.jsonl         # Built-in 6-task regression suite
└── hard_tasks.jsonl    # Hard suite with hidden grading tests & oracle patches
```
