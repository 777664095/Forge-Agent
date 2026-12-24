# forge-agent

English | [中文](./README.zh-CN.md)

A lightweight local coding agent workspace built with Python, `aiosqlite`, `FastAPI`, and `Rich`.

## Overview

`forge-agent` runs an asynchronous tool-calling loop over a local directory with session persistence, parameter validation, and human approval for mutating actions.

Core components:
- **Runtime** (`runtime.py`): streaming OpenAI-compatible ReAct loop with fragmented `tool_calls` assembly, concurrent read-only tool execution, repeated-call loop detection, and step-limit fallback.
- **Context Manager** (`context.py`): calibrated token budget estimation, large tool output offloading to `.forge_data/scratch/`, stale tool output pruning, and turn-safe rolling compaction that preserves `tool_calls`/`tool` pairing.
- **Tool Registry** (`tools/registry.py`): generates JSON Schemas from Python type annotations via Pydantic v2, validates arguments strictly (`extra="forbid"`), and formats validation errors back to the model.
- **Workspace Tools** (`tools/workspace.py`): `read_file`, `grep_search`, `edit_file` (unique search/replace with unified diff preview), and `run_command` (subprocess with timeout), all confined to the workspace root.
- **Storage** (`storage.py`): single-file SQLite (WAL mode) storing sessions, message chains (`parent_id`), and tool execution logs.
- **Interfaces** (`cli.py`, `server.py`): interactive terminal REPL and FastAPI SSE server (`/api/v1/sessions/{id}/chat/stream` + `/api/v1/approvals/{id}`).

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

REPL commands: `/new`, `/sessions`, `/tools`, `/exit`.

### HTTP / SSE Server

```bash
uv run forge-server
```

Endpoints:
- `GET /api/v1/health`
- `POST /api/v1/sessions`
- `GET /api/v1/sessions`
- `GET /api/v1/sessions/{session_id}/messages`
- `GET /api/v1/sessions/{session_id}/tools`
- `POST /api/v1/sessions/{session_id}/chat/stream`
- `POST /api/v1/approvals/{approval_id}`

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
├── storage.py          # Async SQLite persistence
├── runtime.py          # Streaming ReAct loop
├── cli.py              # Rich terminal client
├── server.py           # FastAPI SSE server
└── tools/
    ├── registry.py     # Schema export, validation, execution wrapper
    └── workspace.py    # Sandboxed workspace tools
```
