from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from .config import get_settings, setup_logging
from .context import ContextManager
from .events import ApprovalDecision, ApprovalRequestEvent, ErrorEvent
from .memory import MemoryCategory, MemoryStore, register_memory_tools
from .multi_agent import SubAgentCoordinator, WorkspaceLockManager, register_multi_agent_tools
from .runtime import AgentRuntime
from .sandbox import CommandSandbox, SandboxConfig
from .skills import SkillEvolver, SkillRegistry, WorkspaceInstructionsLoader, register_skill_tools
from .snapshots import SnapshotManager, rewind_session_with_snapshots
from .storage import SQLiteStorage
from .tools import MCPClientManager, ToolRegistry, register_workspace_tools

logger = logging.getLogger(__name__)


class CreateSessionRequest(BaseModel):
    title: str = Field(default="New Session", min_length=1, max_length=120)


class ChatStreamRequest(BaseModel):
    message: str = Field(..., min_length=1)
    mode: Literal["agent", "plan"] = "agent"


class ApprovalSubmitRequest(BaseModel):
    approved: bool
    feedback: str = ""


class RewindRequest(BaseModel):
    target_message_id: str = Field(..., min_length=1)
    restore_files: bool = True


class ForkRequest(BaseModel):
    from_message_id: str = Field(..., min_length=1)
    title: str | None = Field(default=None, max_length=120)


class UpsertMemoryRequest(BaseModel):
    category: MemoryCategory
    fact_key: str = Field(..., min_length=1, max_length=80)
    content: str = Field(..., min_length=1, max_length=1000)
    confidence: float = Field(default=0.85, ge=0.1, le=1.0)


class EvolveSkillRequest(BaseModel):
    apply: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)

    workspace = settings.resolved_workspace_root()
    db_path = settings.resolved_db_path(workspace)

    storage = SQLiteStorage(db_path)
    await storage.initialize()

    memory_store = MemoryStore(storage.conn, workspace)
    await memory_store.initialize()
    snapshot_manager = SnapshotManager(storage.conn, workspace)
    await snapshot_manager.initialize()
    instructions_loader = WorkspaceInstructionsLoader(workspace)
    skill_registry = SkillRegistry(workspace)
    skill_registry.discover()
    skill_evolver = SkillEvolver(skill_registry)
    lock_manager = WorkspaceLockManager(workspace)
    sandbox = CommandSandbox(
        SandboxConfig(
            mode=settings.sandbox_mode,
            memory_limit_mb=settings.sandbox_memory_mb,
            max_processes=settings.sandbox_max_processes,
            docker_image=settings.sandbox_docker_image,
            docker_network_none=settings.sandbox_docker_network_none,
        )
    )

    registry = ToolRegistry()
    register_workspace_tools(
        registry,
        workspace,
        max_output_chars=settings.max_output_chars,
        on_before_edit=snapshot_manager.capture_before_edit,
        lock_manager=lock_manager,
        sandbox=sandbox,
    )
    register_memory_tools(registry, memory_store)
    register_skill_tools(registry, skill_registry)

    mcp_manager = MCPClientManager(workspace)
    await mcp_manager.load_from_config(settings.resolved_mcp_config_path(workspace), registry)

    client = AsyncOpenAI(
        api_key=settings.api_key.get_secret_value() or "sk-placeholder",
        base_url=settings.base_url,
    )
    coordinator = SubAgentCoordinator(
        client=client,
        model=settings.model,
        storage=storage,
        parent_registry=registry,
        workspace_root=workspace,
        lock_manager=lock_manager,
        snapshot_manager=snapshot_manager,
        memory_store=memory_store,
        instructions_loader=instructions_loader,
        skill_registry=skill_registry,
        tool_timeout_seconds=settings.tool_timeout_seconds,
    )
    register_multi_agent_tools(registry, coordinator)
    context_manager = ContextManager(
        workspace,
        token_budget=settings.context_token_budget,
        trigger_ratio=settings.compact_trigger_ratio,
        offload_threshold_chars=settings.offload_threshold_chars,
        keep_recent_units=settings.keep_recent_units,
    )
    runtime = AgentRuntime(
        client=client,
        model=settings.model,
        storage=storage,
        registry=registry,
        workspace_root=workspace,
        max_steps=settings.max_steps,
        tool_timeout_seconds=settings.tool_timeout_seconds,
        reasoning_effort=settings.reasoning_effort or None,
        context_manager=context_manager,
        memory_store=memory_store,
        instructions_loader=instructions_loader,
        skill_registry=skill_registry,
    )

    app.state.settings = settings
    app.state.workspace = workspace
    app.state.storage = storage
    app.state.memory_store = memory_store
    app.state.snapshots = snapshot_manager
    app.state.instructions_loader = instructions_loader
    app.state.skill_registry = skill_registry
    app.state.skill_evolver = skill_evolver
    app.state.lock_manager = lock_manager
    app.state.sandbox = sandbox
    app.state.coordinator = coordinator
    app.state.registry = registry
    app.state.mcp_manager = mcp_manager
    app.state.client = client
    app.state.runtime = runtime
    app.state.pending_approvals: dict[str, asyncio.Future[ApprovalDecision]] = {}

    logger.info("server started workspace=%s db=%s", workspace, db_path)
    try:
        yield
    finally:
        for fut in app.state.pending_approvals.values():
            if not fut.done():
                fut.cancel()
        app.state.pending_approvals.clear()
        await mcp_manager.close()
        await client.close()
        await storage.close()


app = FastAPI(title="forge-agent", version="0.1.0", lifespan=lifespan)

_WEB_INDEX_PATH = Path(__file__).resolve().parent / "web" / "index.html"


def _format_sse(event_name: str, payload_json: str) -> str:
    return f"event: {event_name}\ndata: {payload_json}\n\n"


@app.get("/", response_class=HTMLResponse)
async def web_console() -> HTMLResponse:
    if not _WEB_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Web console asset not found")
    return HTMLResponse(content=_WEB_INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/api/v1/health")
async def health_check(request: Request) -> dict[str, Any]:
    mcp_manager: MCPClientManager = request.app.state.mcp_manager
    return {
        "status": "ok",
        "model": request.app.state.settings.model,
        "workspace": str(request.app.state.workspace),
        "sandbox_backend": request.app.state.sandbox.resolved_backend(),
        "tools": request.app.state.registry.list_names(),
        "mcp_servers": [s.name for s in mcp_manager.connected_servers],
    }


@app.get("/api/v1/mcp/servers")
async def list_mcp_servers(request: Request) -> list[dict[str, Any]]:
    mcp_manager: MCPClientManager = request.app.state.mcp_manager
    return [
        {
            "name": s.name,
            "transport": s.transport,
            "protocol_version": s.protocol_version,
            "tools": s.tool_names,
            "instructions": s.instructions,
        }
        for s in mcp_manager.connected_servers
    ]


@app.get("/api/v1/skills")
async def list_skills(request: Request) -> list[dict[str, Any]]:
    skill_registry: SkillRegistry = request.app.state.skill_registry
    workspace = request.app.state.workspace
    return [
        {
            "name": s.meta.name,
            "description": s.meta.description,
            "compatibility": s.meta.compatibility,
            "source": s.skill_file.relative_to(workspace).as_posix(),
            "bundled_files": s.bundled_files,
        }
        for s in skill_registry.discover()
    ]


@app.post("/api/v1/sessions/{session_id}/evolve-skill")
async def evolve_skill(
    session_id: str, body: EvolveSkillRequest, request: Request
) -> dict[str, Any]:
    storage: SQLiteStorage = request.app.state.storage
    if await storage.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

    evolver: SkillEvolver = request.app.state.skill_evolver
    skill_registry: SkillRegistry = request.app.state.skill_registry
    settings = request.app.state.settings
    draft = await evolver.draft_from_session(
        storage,
        session_id,
        client=request.app.state.client,
        model=settings.model,
    )
    if draft is None:
        return {"triggered": False, "draft": None}

    _, preview = skill_registry.build_proposal_preview(
        name=draft.name,
        description=draft.description,
        body=draft.body,
        compatibility=draft.compatibility,
    )
    saved_path: str | None = None
    if body.apply:
        saved = skill_registry.save_skill(
            name=draft.name,
            description=draft.description,
            body=draft.body,
            compatibility=draft.compatibility,
        )
        saved_path = saved.relative_to(request.app.state.workspace).as_posix()

    return {
        "triggered": True,
        "applied": body.apply,
        "saved_path": saved_path,
        "draft": draft.model_dump(),
        "preview": preview,
    }


@app.post("/api/v1/sessions")
async def create_session(body: CreateSessionRequest, request: Request) -> dict[str, Any]:
    storage: SQLiteStorage = request.app.state.storage
    rec = await storage.create_session(request.app.state.workspace, title=body.title)
    return rec.model_dump()


@app.get("/api/v1/sessions")
async def list_sessions(request: Request, limit: int = 20) -> list[dict[str, Any]]:
    storage: SQLiteStorage = request.app.state.storage
    records = await storage.list_sessions(limit=min(max(limit, 1), 100))
    return [r.model_dump() for r in records]


@app.get("/api/v1/sessions/{session_id}/messages")
async def get_session_messages(session_id: str, request: Request) -> list[dict[str, Any]]:
    storage: SQLiteStorage = request.app.state.storage
    if await storage.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return await storage.load_openai_messages(session_id)


@app.get("/api/v1/sessions/{session_id}/tools")
async def get_session_tools(session_id: str, request: Request) -> list[dict[str, Any]]:
    storage: SQLiteStorage = request.app.state.storage
    if await storage.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    records = await storage.list_tool_executions(session_id)
    return [r.model_dump() for r in records]


@app.get("/api/v1/sessions/{session_id}/subagents")
async def get_session_subagents(session_id: str, request: Request) -> list[dict[str, Any]]:
    storage: SQLiteStorage = request.app.state.storage
    if await storage.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    coordinator: SubAgentCoordinator = request.app.state.coordinator
    return [rep.model_dump() for rep in coordinator.list_reports(session_id)]


@app.get("/api/v1/sessions/{session_id}/checkpoints")
async def get_session_checkpoints(session_id: str, request: Request) -> list[dict[str, Any]]:
    storage: SQLiteStorage = request.app.state.storage
    snapshots: SnapshotManager = request.app.state.snapshots
    if await storage.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    snap_ids = await snapshots.list_snapshot_message_ids(session_id)
    checkpoints = await storage.list_message_checkpoints(session_id, snapshot_message_ids=snap_ids)
    return [cp.model_dump() for cp in checkpoints]


@app.post("/api/v1/sessions/{session_id}/rewind")
async def rewind_session(
    session_id: str, body: RewindRequest, request: Request
) -> dict[str, Any]:
    storage: SQLiteStorage = request.app.state.storage
    snapshots: SnapshotManager = request.app.state.snapshots
    if await storage.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    try:
        res = await rewind_session_with_snapshots(
            storage,
            snapshots,
            session_id,
            body.target_message_id,
            restore_files=body.restore_files,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return res.model_dump()


@app.post("/api/v1/sessions/{session_id}/fork")
async def fork_session(
    session_id: str, body: ForkRequest, request: Request
) -> dict[str, Any]:
    storage: SQLiteStorage = request.app.state.storage
    if await storage.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    try:
        forked = await storage.fork_session(
            session_id, body.from_message_id, title=body.title
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return forked.model_dump()


@app.get("/api/v1/memories")
async def list_or_search_memories(
    request: Request, q: str = "", limit: int = 10
) -> list[dict[str, Any]]:
    memory_store: MemoryStore = request.app.state.memory_store
    clamped = min(max(limit, 1), 50)
    items = (
        await memory_store.search(q, limit=clamped)
        if q.strip()
        else await memory_store.list_recent(limit=clamped)
    )
    return [m.model_dump() for m in items]


@app.post("/api/v1/memories")
async def upsert_memory(body: UpsertMemoryRequest, request: Request) -> dict[str, Any]:
    memory_store: MemoryStore = request.app.state.memory_store
    saved = await memory_store.upsert(
        category=body.category,
        fact_key=body.fact_key,
        content=body.content,
        confidence=body.confidence,
    )
    return saved.model_dump()


@app.post("/api/v1/approvals/{approval_id}")
async def submit_approval(
    approval_id: str, body: ApprovalSubmitRequest, request: Request
) -> dict[str, str]:
    pending: dict[str, asyncio.Future[ApprovalDecision]] = request.app.state.pending_approvals
    fut = pending.get(approval_id)
    if fut is None or fut.done():
        raise HTTPException(status_code=404, detail=f"Approval not found or already resolved: {approval_id}")

    fut.set_result(ApprovalDecision(approved=body.approved, feedback=body.feedback))
    return {"status": "accepted", "approval_id": approval_id}


@app.post("/api/v1/sessions/{session_id}/chat/stream")
async def chat_stream(
    session_id: str, body: ChatStreamRequest, request: Request
) -> StreamingResponse:
    storage: SQLiteStorage = request.app.state.storage
    if await storage.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

    runtime: AgentRuntime = request.app.state.runtime
    pending: dict[str, asyncio.Future[ApprovalDecision]] = request.app.state.pending_approvals

    async def event_generator() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        created_approval_ids: list[str] = []

        async def _sse_approval_handler(req_event: ApprovalRequestEvent) -> ApprovalDecision:
            fut: asyncio.Future[ApprovalDecision] = loop.create_future()
            pending[req_event.approval_id] = fut
            created_approval_ids.append(req_event.approval_id)
            try:
                return await asyncio.wait_for(fut, timeout=300.0)
            except asyncio.TimeoutError:
                return ApprovalDecision(approved=False, feedback="Approval timed out")
            finally:
                pending.pop(req_event.approval_id, None)

        try:
            async for event in runtime.run_turn(
                session_id,
                body.message,
                mode=body.mode,
                approval_handler=_sse_approval_handler,
            ):
                if await request.is_disconnected():
                    logger.info("client disconnected session=%s", session_id)
                    break
                yield _format_sse(event.type, event.model_dump_json())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("stream error session=%s: %s", session_id, exc, exc_info=True)
            err = ErrorEvent(message=f"Internal error: {exc}")
            yield _format_sse(err.type, err.model_dump_json())
        finally:
            for aid in created_approval_ids:
                fut = pending.pop(aid, None)
                if fut is not None and not fut.done():
                    fut.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def main() -> None:
    uvicorn.run("forge_agent.server:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
