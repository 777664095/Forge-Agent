from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from forge_agent.events import ApprovalDecision, ApprovalRequestEvent, DoneEvent, ToolEndEvent
from forge_agent.runtime import AgentRuntime
from forge_agent.storage import SQLiteStorage
from forge_agent.tools import (
    MCPClientManager,
    PermissionLevel,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
    ToolRegistry,
)

STDIO_MOCK_SERVER = r'''
import json
import sys

# Diagnostic output on stderr must never corrupt JSON-RPC framing on stdout.
sys.stderr.write("mock stdio mcp server starting\n")
sys.stderr.flush()

TOOLS = [
    {
        "name": "lookup_metric",
        "description": "Look up a metric by key.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "metric": {"type": "string", "enum": ["latency", "errors"]},
            },
            "required": ["metric"],
            "additionalProperties": False,
        },
    },
    {
        "name": "purge_cache",
        "description": "Purge a cache namespace.",
        "annotations": {"destructiveHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {"namespace": {"type": "string"}},
            "required": ["namespace"],
        },
    },
]

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if req_id is None:
        continue

    if method == "initialize":
        result = {
            "protocolVersion": "2025-03-26",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "mock-stdio", "version": "0.1.0"},
        }
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "lookup_metric":
            val = "42ms" if args.get("metric") == "latency" else "0.1%"
            result = {"content": [{"type": "text", "text": f"{args['metric']}={val}"}], "isError": False}
        elif name == "purge_cache":
            if args.get("namespace") == "protected":
                result = {"content": [{"type": "text", "text": "cannot purge protected"}], "isError": True}
            else:
                result = {"content": [{"type": "text", "text": f"purged:{args['namespace']}"}]}
        else:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "unknown tool"}}) + "\n")
            sys.stdout.flush()
            continue
    else:
        result = {}

    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\n")
    sys.stdout.flush()
'''


async def test_stdio_mcp_end_to_end_discovery_validation_and_execution(tmp_path: Path) -> None:
    server_script = tmp_path / "mock_mcp_server.py"
    server_script.write_text(STDIO_MOCK_SERVER, encoding="utf-8")

    registry = ToolRegistry()
    manager = MCPClientManager(tmp_path)
    try:
        cfg = StdioMCPServerConfig(
            command=sys.executable,
            args=["-u", str(server_script)],
            permission="auto",
            timeout_seconds=10.0,
        )
        info = await manager.connect_server("ops", cfg, registry)
        assert info.transport == "stdio"
        assert set(info.tool_names) == {"mcp__ops__lookup_metric", "mcp__ops__purge_cache"}

        # Permission auto-resolution honors MCP annotations.readOnlyHint.
        lookup_meta = registry.get("mcp__ops__lookup_metric")
        purge_meta = registry.get("mcp__ops__purge_cache")
        assert lookup_meta is not None and lookup_meta.permission == PermissionLevel.READ_ONLY
        assert purge_meta is not None and purge_meta.permission == PermissionLevel.REQUIRE_APPROVAL

        # Strict JSON Schema validation catches invalid enum / extra properties.
        parsed_bad, err_bad = registry.validate_raw_arguments(
            "mcp__ops__lookup_metric", '{"metric": "unknown", "extra": 1}'
        )
        assert parsed_bad is None and err_bad is not None
        assert "PARAMETER_VALIDATION_ERROR" in err_bad

        parsed_ok, err_ok = registry.validate_raw_arguments(
            "mcp__ops__lookup_metric", '{"metric": "latency"}'
        )
        assert err_ok is None and parsed_ok == {"metric": "latency"}
        st, out = await registry.execute_validated("mcp__ops__lookup_metric", parsed_ok)
        assert st == "success"
        assert out == "latency=42ms"

        st_err, out_err = await registry.execute_validated(
            "mcp__ops__purge_cache", {"namespace": "protected"}
        )
        assert st_err == "success"
        assert "[MCP_TOOL_ERROR]" in out_err
    finally:
        await manager.close()


async def test_streamable_http_mcp_json_sse_pagination_and_session(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("TEST_MCP_TOKEN", "secret-token-42")
    app = FastAPI()
    session_closed = False

    @app.post("/mcp")
    async def mcp_endpoint(request: Request) -> Response:
        assert request.headers.get("authorization") == "Bearer secret-token-42"
        body = await request.json()
        req_id = body.get("id")
        method = body.get("method")
        params = body.get("params") or {}

        if req_id is None:
            return Response(status_code=202)

        if method == "initialize":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "mock-http", "version": "0.1.0"},
                    },
                },
                headers={"Mcp-Session-Id": "sess-http-99"},
            )

        assert request.headers.get("mcp-session-id") == "sess-http-99"

        if method == "tools/list":
            if params.get("cursor") == "page2":
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {
                                    "name": "stream_echo",
                                    "description": "Echo via SSE response",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {"text": {"type": "string"}},
                                        "required": ["text"],
                                    },
                                }
                            ]
                        },
                    }
                )
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "json_echo",
                                "description": "Echo via JSON response",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"text": {"type": "string"}},
                                    "required": ["text"],
                                },
                            }
                        ],
                        "nextCursor": "page2",
                    },
                }
            )

        if method == "tools/call":
            name = params.get("name")
            text = (params.get("arguments") or {}).get("text", "")
            if name == "stream_echo":
                payload = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": f"sse:{text}"}]},
                    }
                )

                async def _sse() -> AsyncIterator[str]:
                    yield f"event: message\ndata: {payload}\n\n"

                return StreamingResponse(_sse(), media_type="text/event-stream")

            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"json:{text}"}]},
                }
            )

        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {}})

    @app.delete("/mcp")
    async def mcp_close(request: Request) -> Response:
        nonlocal session_closed
        if request.headers.get("mcp-session-id") == "sess-http-99":
            session_closed = True
        return Response(status_code=204)

    registry = ToolRegistry()
    manager = MCPClientManager(tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://mcp.test"
    ) as client:
        try:
            cfg = StreamableHTTPMCPServerConfig(
                url="http://mcp.test/mcp",
                headers={"Authorization": "Bearer ${TEST_MCP_TOKEN}"},
                permission="read_only",
            )
            info = await manager.connect_server("rag", cfg, registry, http_client=client)
            assert info.tool_names == ["mcp__rag__json_echo", "mcp__rag__stream_echo"]

            st1, out1 = await registry.execute_validated("mcp__rag__json_echo", {"text": "alpha"})
            st2, out2 = await registry.execute_validated("mcp__rag__stream_echo", {"text": "beta"})
            assert st1 == "success" and out1 == "json:alpha"
            assert st2 == "success" and out2 == "sse:beta"
        finally:
            await manager.close()

    assert session_closed is True


async def test_mcp_config_loader_and_runtime_integration(tmp_path: Path) -> None:
    server_script = tmp_path / "srv.py"
    server_script.write_text(STDIO_MOCK_SERVER, encoding="utf-8")

    cfg_path = tmp_path / ".forge" / "mcp.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(
            {
                "servers": {
                    "ops": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": ["-u", str(server_script)],
                        "permission": "auto",
                    },
                    "disabled_srv": {
                        "transport": "stdio",
                        "command": "nonexistent-binary",
                        "enabled": False,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    storage = SQLiteStorage(tmp_path / "mcp_rt.db")
    await storage.initialize()
    registry = ToolRegistry()
    manager = MCPClientManager(tmp_path)
    try:
        loaded = await manager.load_from_config(cfg_path, registry)
        assert len(loaded) == 1
        assert loaded[0].name == "ops"

        sess = await storage.create_session(tmp_path, title="mcp-e2e")

        def _chunk(content: str | None = None, tool_calls: list[Any] | None = None) -> Any:
            delta = SimpleNamespace(content=content, tool_calls=tool_calls)
            return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)

        def _tc(cid: str, name: str, args: str) -> Any:
            return SimpleNamespace(index=0, id=cid, function=SimpleNamespace(name=name, arguments=args))

        turns = [
            [_chunk(tool_calls=[_tc("c1", "mcp__ops__lookup_metric", '{"metric": "latency"}')])],
            [_chunk(tool_calls=[_tc("c2", "mcp__ops__purge_cache", '{"namespace": "tmp"}')])],
            [_chunk(content="Latency is 42ms and tmp cache purged.")],
        ]

        class _MockClient:
            def __init__(self) -> None:
                self.i = 0
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs: Any) -> AsyncIterator[Any]:
                chunks = turns[self.i]
                self.i += 1

                async def _gen() -> AsyncIterator[Any]:
                    for ch in chunks:
                        yield ch

                return _gen()

        approvals: list[ApprovalRequestEvent] = []

        async def approve_all(req: ApprovalRequestEvent) -> ApprovalDecision:
            approvals.append(req)
            return ApprovalDecision(approved=True)

        runtime = AgentRuntime(
            client=_MockClient(),  # type: ignore[arg-type]
            model="mock",
            storage=storage,
            registry=registry,
            workspace_root=tmp_path,
        )
        events = [ev async for ev in runtime.run_turn(sess.id, "Check latency and purge tmp", approval_handler=approve_all)]

        # Only purge_cache triggered approval; lookup_metric ran as READ_ONLY without approval.
        assert [a.tool_name for a in approvals] == ["mcp__ops__purge_cache"]
        tool_ends = [e for e in events if isinstance(e, ToolEndEvent)]
        assert [(e.tool_name, e.status) for e in tool_ends] == [
            ("mcp__ops__lookup_metric", "success"),
            ("mcp__ops__purge_cache", "success"),
        ]
        done = [e for e in events if isinstance(e, DoneEvent)][0]
        assert "42ms" in done.final_text
    finally:
        await manager.close()
        await storage.close()
