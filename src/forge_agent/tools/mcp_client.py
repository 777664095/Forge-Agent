from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, Union

import httpx
from pydantic import BaseModel, Field

from .registry import PermissionLevel, ToolRegistry

logger = logging.getLogger(__name__)

MCP_STATELESS_VERSION = "2026-07-28"
MCP_LEGACY_VERSION = "2025-03-26"
MCP_PROTOCOL_VERSION = MCP_STATELESS_VERSION
MCP_CLIENT_INFO = {"name": "forge-agent", "version": "0.1.0"}

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


class MCPProtocolError(RuntimeError):
    pass


class StdioMCPServerConfig(BaseModel):
    transport: Literal["stdio"] = "stdio"
    command: str = Field(..., min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    protocol_mode: Literal["auto", "stateless_2026", "stateful_2025"] = "auto"
    permission: Literal["auto", "read_only", "require_approval"] = "auto"
    timeout_seconds: float = Field(default=30.0, gt=0, le=300.0)
    enabled: bool = True


class StreamableHTTPMCPServerConfig(BaseModel):
    transport: Literal["streamable_http"] = "streamable_http"
    url: str = Field(..., min_length=1)
    headers: dict[str, str] = Field(default_factory=dict)
    protocol_mode: Literal["auto", "stateless_2026", "stateful_2025"] = "auto"
    permission: Literal["auto", "read_only", "require_approval"] = "auto"
    timeout_seconds: float = Field(default=30.0, gt=0, le=300.0)
    enabled: bool = True


MCPServerConfig = Annotated[
    Union[StdioMCPServerConfig, StreamableHTTPMCPServerConfig],
    Field(discriminator="transport"),
]


class MCPConfigFile(BaseModel):
    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


@dataclass(frozen=True)
class ConnectedMCPServer:
    name: str
    transport: str
    protocol_version: str
    tool_names: list[str]
    instructions: str = ""


class _MCPTransport(Protocol):
    stateless_version: str | None

    async def start(self) -> None: ...
    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]: ...
    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None: ...
    async def close(self) -> None: ...


def _build_stateless_meta(version: str = MCP_STATELESS_VERSION) -> dict[str, Any]:
    return {
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientInfo": MCP_CLIENT_INFO,
        "io.modelcontextprotocol/clientCapabilities": {},
    }


def _attach_stateless_meta(
    params: dict[str, Any] | None, version: str
) -> dict[str, Any]:
    merged = dict(params or {})
    existing_meta = dict(merged.get("_meta") or {}) if isinstance(merged.get("_meta"), dict) else {}
    merged["_meta"] = {**_build_stateless_meta(version), **existing_meta}
    return merged


def _expand_env(value: str) -> str:
    return _ENV_VAR_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)


def _sanitize_identifier(name: str) -> str:
    return _SAFE_NAME_RE.sub("_", name).strip("_") or "tool"


def _resolve_tool_permission(
    server_policy: Literal["auto", "read_only", "require_approval"],
    tool_def: dict[str, Any],
) -> PermissionLevel:
    if server_policy == "read_only":
        return PermissionLevel.READ_ONLY
    if server_policy == "require_approval":
        return PermissionLevel.REQUIRE_APPROVAL

    annotations = tool_def.get("annotations")
    if isinstance(annotations, dict):
        if annotations.get("readOnlyHint") is True and annotations.get("destructiveHint") is not True:
            return PermissionLevel.READ_ONLY
    return PermissionLevel.REQUIRE_APPROVAL


def _format_mcp_tool_result(result: dict[str, Any]) -> str:
    content_blocks = result.get("content")
    parts: list[str] = []

    if isinstance(content_blocks, list):
        for block in content_blocks:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(str(block.get("text", "")))
            elif btype == "resource":
                res = block.get("resource", {})
                uri = res.get("uri", "")
                text = res.get("text", "")
                parts.append(f"[resource: {uri}]\n{text}".strip())
            elif btype == "image":
                mime = block.get("mimeType", "image/*")
                size = len(str(block.get("data", "")))
                parts.append(f"[image: {mime}, base64_len={size}]")
            else:
                parts.append(json.dumps(block, ensure_ascii=False))
    elif result:
        parts.append(json.dumps(result, ensure_ascii=False))

    body = "\n".join(p for p in parts if p).strip() or "(empty MCP tool response)"
    if result.get("isError") is True:
        return f"[MCP_TOOL_ERROR] {body}"
    return body


class StdioMCPConnection:
    def __init__(self, config: StdioMCPServerConfig, workspace_root: Path) -> None:
        self.config = config
        self.workspace_root = workspace_root.resolve()
        self.stateless_version: str | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()

    async def start(self) -> None:
        env = dict(os.environ)
        for k, v in self.config.env.items():
            env[k] = _expand_env(v)

        cwd = self.workspace_root
        if self.config.cwd:
            candidate = Path(self.config.cwd).expanduser()
            cwd = candidate if candidate.is_absolute() else (self.workspace_root / candidate).resolve()

        self._proc = await asyncio.create_subprocess_exec(
            self.config.command,
            *self.config.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(cwd),
            env=env,
        )
        self._stdout_task = asyncio.create_task(self._read_stdout_loop())
        self._stderr_task = asyncio.create_task(self._read_stderr_loop())

    async def _read_stdout_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                raw_line = await self._proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Ignoring non-JSON line on MCP stdio stdout: %s", line[:160])
                    continue

                if isinstance(msg, dict) and "id" in msg:
                    req_id = msg["id"]
                    fut = self._pending.pop(req_id, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("MCP stdio stdout reader exited: %s", exc)
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(MCPProtocolError("MCP stdio server closed unexpectedly"))
            self._pending.clear()

    async def _read_stderr_loop(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        try:
            while True:
                raw_line = await self._proc.stderr.readline()
                if not raw_line:
                    break
                text = raw_line.decode("utf-8", errors="replace").rstrip()
                if text:
                    logger.debug("mcp-stdio stderr: %s", text)
        except asyncio.CancelledError:
            raise

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise MCPProtocolError("MCP stdio transport is not started")
        encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(encoded)
            await self._proc.stdin.drain()

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut

        effective_params = (
            _attach_stateless_meta(params, self.stateless_version)
            if self.stateless_version
            else params
        )
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if effective_params is not None:
            payload["params"] = effective_params

        await self._send_json(payload)
        try:
            response = await asyncio.wait_for(fut, timeout=self.config.timeout_seconds)
        except asyncio.TimeoutError as exc:
            self._pending.pop(req_id, None)
            raise MCPProtocolError(f"MCP stdio request `{method}` timed out") from exc

        if "error" in response and response["error"] is not None:
            err = response["error"]
            raise MCPProtocolError(f"MCP error ({err.get('code')}): {err.get('message')}")
        return response.get("result") or {}

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        await self._send_json(payload)

    async def close(self) -> None:
        proc = self._proc
        self._proc = None

        if proc is not None:
            try:
                if proc.stdin is not None and not proc.stdin.is_closing():
                    proc.stdin.close()
            except Exception:
                pass

            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()

            transport = getattr(proc, "_transport", None)
            if transport is not None:
                transport.close()

        for task in (self._stdout_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._stdout_task = None
        self._stderr_task = None
        # Allow Windows ProactorEventLoop to complete pipe cleanup callbacks.
        await asyncio.sleep(0)


class StreamableHTTPMCPConnection:
    def __init__(
        self,
        config: StreamableHTTPMCPServerConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.stateless_version: str | None = None
        self._external_client = http_client is not None
        self._client = http_client
        self._session_id: str | None = None
        self._next_id = 0

    async def start(self) -> None:
        if self._client is None:
            timeout = httpx.Timeout(
                connect=10.0,
                read=self.config.timeout_seconds,
                write=10.0,
                pool=10.0,
            )
            self._client = httpx.AsyncClient(timeout=timeout)

    def _build_headers(
        self,
        *,
        method: str | None = None,
        params: dict[str, Any] | None = None,
        include_routing_headers: bool = False,
    ) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        for k, v in self.config.headers.items():
            headers[k] = _expand_env(v)
        if self._session_id and not self.stateless_version:
            headers["Mcp-Session-Id"] = self._session_id
        # MCP 2026-07-28 gateway routing headers allow proxies to inspect method/tool without JSON parsing.
        if (self.stateless_version or include_routing_headers) and method:
            headers["Mcp-Method"] = method
            if method == "tools/call" and isinstance(params, dict) and params.get("name"):
                headers["Mcp-Name"] = str(params["name"])
        return headers

    @staticmethod
    def _parse_sse_jsonrpc(body_text: str, expected_id: int) -> dict[str, Any]:
        frames = re.split(r"\r?\n\r?\n", body_text)
        last_msg: dict[str, Any] | None = None
        for frame in frames:
            data_lines = [
                line[5:].lstrip()
                for line in frame.splitlines()
                if line.startswith("data:")
            ]
            if not data_lines:
                continue
            raw_data = "\n".join(data_lines).strip()
            if not raw_data or raw_data == "[DONE]":
                continue
            try:
                parsed = json.loads(raw_data)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                last_msg = parsed
                if parsed.get("id") == expected_id:
                    return parsed

        if last_msg is not None:
            return last_msg
        raise MCPProtocolError("No JSON-RPC payload found in Streamable HTTP SSE response")

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._client is None:
            raise MCPProtocolError("Streamable HTTP transport is not started")

        self._next_id += 1
        req_id = self._next_id
        effective_params = (
            _attach_stateless_meta(params, self.stateless_version)
            if self.stateless_version
            else params
        )
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if effective_params is not None:
            payload["params"] = effective_params

        resp = await self._client.post(
            self.config.url,
            json=payload,
            headers=self._build_headers(
                method=method,
                params=effective_params,
                include_routing_headers=(method == "server/discover"),
            ),
        )
        resp.raise_for_status()

        if not self.stateless_version:
            session_header = resp.headers.get("mcp-session-id")
            if session_header:
                self._session_id = session_header

        content_type = resp.headers.get("content-type", "").lower()
        if "text/event-stream" in content_type:
            rpc_msg = self._parse_sse_jsonrpc(resp.text, expected_id=req_id)
        else:
            rpc_msg = resp.json()

        if "error" in rpc_msg and rpc_msg["error"] is not None:
            err = rpc_msg["error"]
            raise MCPProtocolError(f"MCP error ({err.get('code')}): {err.get('message')}")
        return rpc_msg.get("result") or {}

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._client is None:
            raise MCPProtocolError("Streamable HTTP transport is not started")

        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params

        resp = await self._client.post(
            self.config.url,
            json=payload,
            headers=self._build_headers(method=method, params=params),
        )
        if resp.status_code not in (200, 202, 204):
            resp.raise_for_status()

    async def close(self) -> None:
        if self._client is None:
            return
        if self._session_id and not self.stateless_version:
            try:
                await self._client.delete(self.config.url, headers=self._build_headers())
            except Exception:
                pass
        if not self._external_client:
            await self._client.aclose()
        self._client = None


class MCPClientManager:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self._stack = AsyncExitStack()
        self._connections: dict[str, _MCPTransport] = {}
        self._servers: list[ConnectedMCPServer] = []

    @property
    def connected_servers(self) -> list[ConnectedMCPServer]:
        return list(self._servers)

    async def _negotiate_protocol(
        self, transport: _MCPTransport, mode: Literal["auto", "stateless_2026", "stateful_2025"]
    ) -> tuple[str, str]:
        if mode in ("auto", "stateless_2026"):
            try:
                discover_res = await transport.request(
                    "server/discover",
                    {"_meta": _build_stateless_meta(MCP_STATELESS_VERSION)},
                )
                supported = discover_res.get("supportedVersions")
                if (
                    isinstance(supported, list) and MCP_STATELESS_VERSION in supported
                ) or discover_res.get("resultType") == "complete":
                    transport.stateless_version = MCP_STATELESS_VERSION
                    instructions = str(discover_res.get("instructions") or "").strip()
                    return MCP_STATELESS_VERSION, instructions
                if mode == "stateless_2026":
                    raise MCPProtocolError(
                        f"Server does not advertise {MCP_STATELESS_VERSION}: {supported!r}"
                    )
            except Exception as exc:
                if mode == "stateless_2026":
                    raise
                logger.debug("server/discover unsupported, falling back to %s: %s", MCP_LEGACY_VERSION, exc)

        # Legacy 2025-03-26 stateful initialization handshake.
        transport.stateless_version = None
        init_res = await transport.request(
            "initialize",
            {
                "protocolVersion": MCP_LEGACY_VERSION,
                "capabilities": {},
                "clientInfo": MCP_CLIENT_INFO,
            },
        )
        await transport.notify("notifications/initialized")
        instructions = str(init_res.get("instructions") or "").strip()
        negotiated = str(init_res.get("protocolVersion") or MCP_LEGACY_VERSION)
        return negotiated, instructions

    async def connect_server(
        self,
        server_name: str,
        config: MCPServerConfig,
        registry: ToolRegistry,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> ConnectedMCPServer:
        transport: _MCPTransport
        if isinstance(config, StdioMCPServerConfig):
            transport = StdioMCPConnection(config, self.workspace_root)
        else:
            transport = StreamableHTTPMCPConnection(config, http_client=http_client)

        await transport.start()
        self._stack.push_async_callback(transport.close)

        protocol_version, server_instructions = await self._negotiate_protocol(
            transport, config.protocol_mode
        )

        discovered_tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params = {"cursor": cursor} if cursor else {}
            res = await transport.request("tools/list", params)
            batch = res.get("tools") or []
            if isinstance(batch, list):
                discovered_tools.extend(batch)
            cursor = res.get("nextCursor")
            if not cursor:
                break

        registered_names: list[str] = []
        safe_server = _sanitize_identifier(server_name)
        self._connections[server_name] = transport

        for tool_def in discovered_tools:
            raw_tool_name = str(tool_def.get("name", "")).strip()
            if not raw_tool_name:
                continue
            namespaced = f"mcp__{safe_server}__{_sanitize_identifier(raw_tool_name)}"
            description = str(tool_def.get("description") or "").strip()
            full_desc = f"[MCP:{server_name}] {description}" if description else f"[MCP:{server_name}] {raw_tool_name}"
            input_schema = tool_def.get("inputSchema") or {"type": "object", "properties": {}}
            permission = _resolve_tool_permission(config.permission, tool_def)

            async def _invoke(
                arguments: dict[str, Any],
                _conn: _MCPTransport = transport,
                _tool: str = raw_tool_name,
            ) -> str:
                call_res = await _conn.request(
                    "tools/call",
                    {"name": _tool, "arguments": arguments},
                )
                return _format_mcp_tool_result(call_res)

            def _preview(
                arguments: dict[str, Any],
                _srv: str = server_name,
                _tool: str = raw_tool_name,
            ) -> tuple[str, str]:
                return (
                    f"MCP tool `{_srv}/{_tool}`",
                    json.dumps(arguments, ensure_ascii=False, indent=2),
                )

            registry.register_external(
                name=namespaced,
                description=full_desc,
                input_schema=input_schema,
                handler=_invoke,
                permission=permission,
                preview_builder=_preview,
            )
            registered_names.append(namespaced)

        info = ConnectedMCPServer(
            name=server_name,
            transport=config.transport,
            protocol_version=protocol_version,
            tool_names=registered_names,
            instructions=server_instructions,
        )
        self._servers.append(info)
        logger.info(
            "Connected MCP server `%s` (%s, protocol=%s) with %d tools",
            server_name,
            config.transport,
            protocol_version,
            len(registered_names),
        )
        return info

    async def load_from_config(
        self,
        config_path: Path,
        registry: ToolRegistry,
    ) -> list[ConnectedMCPServer]:
        if not config_path.exists():
            return []

        parsed = MCPConfigFile.model_validate_json(config_path.read_text(encoding="utf-8"))
        loaded: list[ConnectedMCPServer] = []
        for server_name, server_cfg in parsed.servers.items():
            if not server_cfg.enabled:
                continue
            try:
                info = await self.connect_server(server_name, server_cfg, registry)
                loaded.append(info)
            except Exception as exc:
                logger.warning("Failed to connect MCP server `%s`: %s", server_name, exc)
        return loaded

    async def close(self) -> None:
        await self._stack.aclose()
        self._connections.clear()
        self._servers.clear()
