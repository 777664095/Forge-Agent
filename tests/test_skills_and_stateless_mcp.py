from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from forge_agent.events import ApprovalDecision, ApprovalRequestEvent, DoneEvent
from forge_agent.runtime import AgentRuntime
from forge_agent.skills import (
    SkillEvolver,
    SkillRegistry,
    WorkspaceInstructionsLoader,
    register_skill_tools,
    sanitize_trajectory_text,
)
from forge_agent.storage import SQLiteStorage
from forge_agent.tools import (
    MCPClientManager,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
    ToolRegistry,
)


def test_layered_agents_md_discovery_and_claude_fallback(tmp_path: Path) -> None:
    (tmp_path / "CLAUDE.md").write_text("Root fallback rule: use pytest.", encoding="utf-8")
    sub = tmp_path / "packages" / "billing"
    sub.mkdir(parents=True)
    (sub / "AGENTS.md").write_text("Billing rule: never edit generated_pb2.py.", encoding="utf-8")

    loader = WorkspaceInstructionsLoader(tmp_path)
    block = loader.build_prompt_block(focus_paths=["packages/billing/service.py", "../outside.py"])
    assert "<workspace_instructions>" in block
    assert "CLAUDE.md" in block
    assert "packages/billing/AGENTS.md" in block
    assert "never edit generated_pb2.py" in block

    # AGENTS.md takes precedence over CLAUDE.md in the same directory.
    (tmp_path / "AGENTS.md").write_text("Root AGENTS rule: use uv run.", encoding="utf-8")
    block2 = loader.build_prompt_block()
    assert "Root AGENTS rule: use uv run." in block2
    assert "CLAUDE.md" not in block2


async def test_skill_progressive_disclosure_and_propose_revision(tmp_path: Path) -> None:
    skill_dir = tmp_path / ".agents" / "skills" / "pytest-triage"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "scripts" / "collect.py").write_text("print('ok')\n", encoding="utf-8")
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: pytest-triage\n"
        "description: Diagnose failing pytest suites and isolate flaky assertions.\n"
        "compatibility: Requires Python 3.10+ and pytest\n"
        "allowed-tools: read_file run_command\n"
        "---\n\n"
        "# Pytest Triage\n\n"
        "1. Run `pytest -q --tb=short`.\n"
        "2. Inspect the failing line before patching.\n",
        encoding="utf-8",
    )

    skill_reg = SkillRegistry(tmp_path)
    discovery = skill_reg.build_discovery_prompt_block()
    assert "<available_skills>" in discovery
    assert "pytest-triage" in discovery
    # Discovery stage must NOT dump the full SKILL.md body into startup prompt.
    assert "pytest -q --tb=short" not in discovery

    registry = ToolRegistry()
    register_skill_tools(registry, skill_reg)

    st, loaded = await registry.execute_validated("load_skill", {"name": "pytest-triage"})
    assert st == "success"
    assert "pytest -q --tb=short" in loaded
    assert ".agents/skills/pytest-triage/scripts/collect.py" in loaded
    assert "Allowed Tools: read_file, run_command" in loaded

    summary, preview = registry.build_approval_preview(
        "propose_skill",
        {
            "name": "pytest-triage",
            "description": "Diagnose failing pytest suites and verify fixes.",
            "body": "# Pytest Triage\n\n1. Run `pytest -v`.\n",
            "compatibility": "Python 3.10+",
        },
    )
    assert "Revise skill `pytest-triage`" in summary
    assert "+1. Run `pytest -v`." in preview

    st_save, save_out = await registry.execute_validated(
        "propose_skill",
        {
            "name": "pytest-triage",
            "description": "Diagnose failing pytest suites and verify fixes.",
            "body": "# Pytest Triage\n\n1. Run `pytest -v`.\n",
            "compatibility": "Python 3.10+",
        },
    )
    assert st_save == "success"
    assert "[SKILL_REVISED]" in save_out


async def test_skill_evolver_trigger_sanitization_and_revision_priority(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "evolve.db")
    await storage.initialize()
    try:
        skill_reg = SkillRegistry(tmp_path)
        skill_reg.save_skill(
            name="pytest-repair",
            description="Repair failing pytest unit tests in Python repositories.",
            body="# Pytest Repair\n\nRun pytest after edits.",
        )
        evolver = SkillEvolver(skill_reg)

        # Session 1: read-only calls only (no verified fix) -> must NOT trigger evolution.
        s1 = await storage.create_session(tmp_path, title="read-only")
        for i in range(6):
            await storage.record_tool_execution(
                session_id=s1.id,
                tool_call_id=f"c{i}",
                tool_name="read_file",
                arguments={"path": "app.py"},
                status="success",
                duration_ms=5,
                output_preview="ok",
            )
        assert await evolver.draft_from_session(storage, s1.id) is None

        # Session 2: edit_file + passing run_command with leaked secret -> triggers, redacts, revises existing skill.
        s2 = await storage.create_session(tmp_path, title="verified-fix")
        await storage.record_tool_execution(
            session_id=s2.id,
            tool_call_id="c_edit",
            tool_name="edit_file",
            arguments={"path": "tests/test_app.py", "token": "sk-secret1234567890abcdef"},
            status="success",
            duration_ms=10,
            output_preview="Fixed pytest assertion with FORGE_API_KEY=supersecret999",
        )
        await storage.record_tool_execution(
            session_id=s2.id,
            tool_call_id="c_run",
            tool_name="run_command",
            arguments={"command": "pytest -v"},
            status="success",
            duration_ms=50,
            output_preview="exit_code: 0\n2 passed in pytest",
        )

        draft = await evolver.draft_from_session(storage, s2.id)
        assert draft is not None
        assert draft.action == "revise"
        assert draft.name == "pytest-repair"
        assert "sk-secret1234567890abcdef" not in draft.body
        assert "supersecret999" not in draft.body
        assert "[REDACTED]" in draft.body
        assert "sk-[REDACTED]" in sanitize_trajectory_text("key sk-abcdefghijkl12345")
    finally:
        await storage.close()


async def test_stateless_mcp_2026_http_discover_headers_and_meta(tmp_path: Path) -> None:
    app = FastAPI()
    seen_methods: list[str] = []
    seen_routing_headers: list[tuple[str | None, str | None]] = []
    delete_called = False

    @app.post("/mcp")
    async def stateless_mcp(request: Request) -> Response:
        body = await request.json()
        method = body.get("method")
        req_id = body.get("id")
        params = body.get("params") or {}
        seen_methods.append(method)
        seen_routing_headers.append(
            (request.headers.get("mcp-method"), request.headers.get("mcp-name"))
        )

        # Stateless 2026-07-28 requires per-request _meta protocolVersion and never sends initialize.
        assert method != "initialize"
        meta = params.get("_meta") or {}
        assert meta.get("io.modelcontextprotocol/protocolVersion") == "2026-07-28"
        assert request.headers.get("mcp-session-id") is None

        if method == "server/discover":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "resultType": "complete",
                        "supportedVersions": ["2026-07-28"],
                        "capabilities": {"tools": {}},
                        "_meta": {
                            "io.modelcontextprotocol/serverInfo": {
                                "name": "stateless-demo",
                                "version": "1.0.0",
                            }
                        },
                        "instructions": "Stateless search service.",
                    },
                }
            )
        if method == "tools/list":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "ping_stateless",
                                "description": "Ping stateless MCP server.",
                                "annotations": {"readOnlyHint": True},
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"msg": {"type": "string"}},
                                    "required": ["msg"],
                                },
                            }
                        ]
                    },
                }
            )
        if method == "tools/call":
            msg = (params.get("arguments") or {}).get("msg", "")
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"pong:{msg}"}]},
                }
            )
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {}})

    @app.delete("/mcp")
    async def delete_endpoint() -> Response:
        nonlocal delete_called
        delete_called = True
        return Response(status_code=204)

    registry = ToolRegistry()
    manager = MCPClientManager(tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://stateless.test"
    ) as client:
        try:
            cfg = StreamableHTTPMCPServerConfig(
                url="http://stateless.test/mcp",
                protocol_mode="auto",
                permission="auto",
            )
            info = await manager.connect_server("cloud", cfg, registry, http_client=client)
            assert info.protocol_version == "2026-07-28"
            assert info.instructions == "Stateless search service."

            st, out = await registry.execute_validated("mcp__cloud__ping_stateless", {"msg": "hi"})
            assert st == "success" and out == "pong:hi"
        finally:
            await manager.close()

    assert seen_methods == ["server/discover", "tools/list", "tools/call"]
    assert seen_routing_headers == [
        ("server/discover", None),
        ("tools/list", None),
        ("tools/call", "ping_stateless"),
    ]
    assert delete_called is False


STATELESS_STDIO_SERVER = r'''
import json
import sys

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    meta = params.get("_meta") or {}
    if meta.get("io.modelcontextprotocol/protocolVersion") != "2026-07-28":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "missing stateless _meta"}}) + "\n")
        sys.stdout.flush()
        continue

    if method == "server/discover":
        res = {"resultType": "complete", "supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}
    elif method == "tools/list":
        res = {"tools": [{"name": "ver", "description": "Return protocol version", "annotations": {"readOnlyHint": True}, "inputSchema": {"type": "object", "properties": {}}}]}
    elif method == "tools/call":
        res = {"content": [{"type": "text", "text": "2026-07-28-ok"}]}
    else:
        res = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res}) + "\n")
    sys.stdout.flush()
'''


async def test_stateless_mcp_2026_stdio_and_runtime_prompt_injection(tmp_path: Path) -> None:
    srv_script = tmp_path / "stateless_stdio.py"
    srv_script.write_text(STATELESS_STDIO_SERVER, encoding="utf-8")

    (tmp_path / "AGENTS.md").write_text("Always use uv run pytest.", encoding="utf-8")
    skill_reg = SkillRegistry(tmp_path)
    skill_reg.save_skill(
        name="deploy-check",
        description="Verify release checklist before tagging.",
        body="# Deploy Check\n\nCheck tests.",
    )
    inst_loader = WorkspaceInstructionsLoader(tmp_path)

    storage = SQLiteStorage(tmp_path / "rt_pr4.db")
    await storage.initialize()
    registry = ToolRegistry()
    register_skill_tools(registry, skill_reg)
    manager = MCPClientManager(tmp_path)
    try:
        info = await manager.connect_server(
            "local",
            StdioMCPServerConfig(command=sys.executable, args=["-u", str(srv_script)], protocol_mode="auto"),
            registry,
        )
        assert info.protocol_version == "2026-07-28"
        st, out = await registry.execute_validated("mcp__local__ver", {})
        assert st == "success" and out == "2026-07-28-ok"

        captured_sys: list[str] = []

        class _MockClient:
            def __init__(self) -> None:
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs: Any) -> AsyncIterator[Any]:
                captured_sys.append(kwargs["messages"][0]["content"])

                async def _gen() -> AsyncIterator[Any]:
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Done.", tool_calls=None))],
                        usage=None,
                    )

                return _gen()

        runtime = AgentRuntime(
            client=_MockClient(),  # type: ignore[arg-type]
            model="mock",
            storage=storage,
            registry=registry,
            workspace_root=tmp_path,
            instructions_loader=inst_loader,
            skill_registry=skill_reg,
        )
        sess = await storage.create_session(tmp_path, title="pr4")
        events = [ev async for ev in runtime.run_turn(sess.id, "Check release")]
        assert any(isinstance(e, DoneEvent) for e in events)
        assert "<workspace_instructions>" in captured_sys[0]
        assert "Always use uv run pytest." in captured_sys[0]
        assert "<available_skills>" in captured_sys[0]
        assert "deploy-check" in captured_sys[0]
    finally:
        await manager.close()
        await storage.close()
