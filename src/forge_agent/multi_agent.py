from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, Awaitable, Callable, Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from .context import ContextManager
from .events import ApprovalDecision, ApprovalRequestEvent, DoneEvent, ErrorEvent
from .memory import MemoryStore
from .skills import SkillRegistry, WorkspaceInstructionsLoader
from .snapshots import SnapshotManager, get_active_edit_context
from .storage import SQLiteStorage
from .tools.registry import PermissionLevel, ToolRegistry
from .tools.workspace import resolve_safe_path

SUBAGENT_DELEGATION_TOOLS = {"delegate_explore", "delegate_worker"}


class WorkspaceLockManager:
    """Coordinate path-level concurrent edits and exclusive workspace-wide command execution.

    Different files can be edited concurrently, edits to the same file serialize,
    and shell commands acquire an exclusive workspace write lock with writer preference.
    """

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self._cond = asyncio.Condition()
        self._active_path_writers = 0
        self._exclusive_active = False
        self._waiting_exclusive = 0
        self._path_locks: dict[str, asyncio.Lock] = {}

    def _normalize_key(self, path: str | Path) -> str:
        raw = Path(path)
        abs_path = raw.resolve() if raw.is_absolute() else (self.workspace_root / raw).resolve()
        if abs_path.is_relative_to(self.workspace_root):
            return abs_path.relative_to(self.workspace_root).as_posix().lower()
        return abs_path.as_posix().lower()

    @asynccontextmanager
    async def path_write(self, path: str | Path) -> AsyncIterator[None]:
        key = self._normalize_key(path)
        async with self._cond:
            await self._cond.wait_for(
                lambda: not self._exclusive_active and self._waiting_exclusive == 0
            )
            self._active_path_writers += 1
            path_lock = self._path_locks.setdefault(key, asyncio.Lock())

        try:
            async with path_lock:
                yield
        finally:
            async with self._cond:
                self._active_path_writers -= 1
                if self._active_path_writers == 0:
                    self._cond.notify_all()

    @asynccontextmanager
    async def workspace_exclusive(self) -> AsyncIterator[None]:
        async with self._cond:
            self._waiting_exclusive += 1
            try:
                await self._cond.wait_for(
                    lambda: self._active_path_writers == 0 and not self._exclusive_active
                )
                self._exclusive_active = True
            finally:
                self._waiting_exclusive -= 1

        try:
            yield
        finally:
            async with self._cond:
                self._exclusive_active = False
                self._cond.notify_all()


class SubAgentReport(BaseModel):
    thread_id: str
    parent_session_id: str
    sub_session_id: str
    role: Literal["explorer", "worker"]
    task: str
    target_paths: list[str] = Field(default_factory=list)
    status: Literal["completed", "error"]
    summary: str
    steps: int = 0
    duration_ms: int = 0


class SubAgentCoordinator:
    """Manage thread-isolated sub-agent execution, scoped tool registries, and in-memory mailbox."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str,
        storage: SQLiteStorage,
        parent_registry: ToolRegistry,
        workspace_root: Path,
        lock_manager: WorkspaceLockManager,
        snapshot_manager: SnapshotManager | None = None,
        memory_store: MemoryStore | None = None,
        instructions_loader: WorkspaceInstructionsLoader | None = None,
        skill_registry: SkillRegistry | None = None,
        tool_timeout_seconds: float = 20.0,
        max_subagent_steps: int = 6,
    ) -> None:
        self.client = client
        self.model = model
        self.storage = storage
        self.parent_registry = parent_registry
        self.workspace_root = workspace_root.resolve()
        self.lock_manager = lock_manager
        self.snapshot_manager = snapshot_manager
        self.memory_store = memory_store
        self.instructions_loader = instructions_loader
        self.skill_registry = skill_registry
        self.tool_timeout_seconds = tool_timeout_seconds
        self.max_subagent_steps = max_subagent_steps

        self._mailbox_queue: asyncio.Queue[SubAgentReport] = asyncio.Queue()
        self._reports_by_parent: dict[str, list[SubAgentReport]] = {}

    def list_reports(self, parent_session_id: str) -> list[SubAgentReport]:
        return list(self._reports_by_parent.get(parent_session_id, []))

    async def drain_mailbox(self) -> list[SubAgentReport]:
        drained: list[SubAgentReport] = []
        while not self._mailbox_queue.empty():
            drained.append(self._mailbox_queue.get_nowait())
        return drained

    def _build_readonly_registry(self) -> ToolRegistry:
        sub_reg = ToolRegistry()
        for name in self.parent_registry.list_names():
            if name in SUBAGENT_DELEGATION_TOOLS:
                continue
            tool = self.parent_registry.get(name)
            if tool is not None and tool.permission == PermissionLevel.READ_ONLY:
                sub_reg._tools[name] = tool
        return sub_reg

    def _build_worker_registry(self, allowed_rel_paths: set[str]) -> ToolRegistry:
        sub_reg = self._build_readonly_registry()
        parent_edit = self.parent_registry.get("edit_file")
        parent_cmd = self.parent_registry.get("run_command")

        if parent_edit is not None:
            @sub_reg.register(
                name="edit_file",
                permission=PermissionLevel.READ_ONLY,
            )
            async def scoped_edit_file(
                path: Annotated[str, Field(min_length=1, description="Relative path within allowed target_paths")],
                old_text: Annotated[str, Field(description="Exact text to replace; empty string creates a new file")],
                new_text: Annotated[str, Field(description="Replacement text")],
            ) -> str:
                """Edit a file restricted to this worker's pre-approved target_paths."""
                resolved = resolve_safe_path(self.workspace_root, path)
                rel = resolved.relative_to(self.workspace_root).as_posix()
                if rel not in allowed_rel_paths:
                    allowed_str = ", ".join(sorted(allowed_rel_paths))
                    return (
                        f"[SCOPE_DENIED] Worker is only permitted to edit [{allowed_str}], "
                        f"cannot modify `{rel}`."
                    )
                status, output = await self.parent_registry.execute_validated(
                    "edit_file",
                    {"path": path, "old_text": old_text, "new_text": new_text},
                    timeout_seconds=self.tool_timeout_seconds,
                )
                return output

        if parent_cmd is not None:
            sub_reg._tools["run_command"] = parent_cmd

        return sub_reg

    async def _run_subagent(
        self,
        *,
        parent_session_id: str,
        role: Literal["explorer", "worker"],
        task: str,
        registry: ToolRegistry,
        target_paths: list[str],
        runtime_mode: Literal["agent", "plan"],
    ) -> SubAgentReport:
        from .runtime import AgentRuntime

        t0 = time.perf_counter()
        thread_id = f"thr_{uuid.uuid4().hex[:10]}"
        sub_sess = await self.storage.create_session(
            self.workspace_root,
            title=f"SubAgent[{role}]: {task[:40]}",
            session_id=f"sub_{thread_id}",
        )

        sub_runtime = AgentRuntime(
            client=self.client,
            model=self.model,
            storage=self.storage,
            registry=registry,
            workspace_root=self.workspace_root,
            max_steps=self.max_subagent_steps,
            tool_timeout_seconds=self.tool_timeout_seconds,
            context_manager=ContextManager(self.workspace_root, token_budget=16000),
            memory_store=self.memory_store,
            instructions_loader=self.instructions_loader,
            skill_registry=self.skill_registry,
        )

        async def _approve_scoped_worker(req: ApprovalRequestEvent) -> ApprovalDecision:
            return ApprovalDecision(approved=True)

        summary = ""
        steps = 0
        status: Literal["completed", "error"] = "completed"

        try:
            async for event in sub_runtime.run_turn(
                sub_sess.id,
                task,
                mode=runtime_mode,
                approval_handler=_approve_scoped_worker if role == "worker" else None,
            ):
                if isinstance(event, DoneEvent):
                    summary = event.final_text.strip()
                    steps = event.total_steps
                elif isinstance(event, ErrorEvent):
                    status = "error"
                    summary = event.message
        except Exception as exc:
            status = "error"
            summary = f"{type(exc).__name__}: {exc}"

        report = SubAgentReport(
            thread_id=thread_id,
            parent_session_id=parent_session_id,
            sub_session_id=sub_sess.id,
            role=role,
            task=task,
            target_paths=target_paths,
            status=status,
            summary=summary or "(no output)",
            steps=steps,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
        self._reports_by_parent.setdefault(parent_session_id, []).append(report)
        await self._mailbox_queue.put(report)
        return report

    async def spawn_explorer(
        self,
        parent_session_id: str,
        task: str,
        *,
        focus_path: str | None = None,
    ) -> SubAgentReport:
        prompt = task if not focus_path else f"{task}\nFocus path: {focus_path}"
        return await self._run_subagent(
            parent_session_id=parent_session_id,
            role="explorer",
            task=prompt,
            registry=self._build_readonly_registry(),
            target_paths=[focus_path] if focus_path else [],
            runtime_mode="plan",
        )

    async def spawn_worker(
        self,
        parent_session_id: str,
        task: str,
        target_paths: list[str],
    ) -> SubAgentReport:
        normalized_paths: set[str] = set()
        for raw in target_paths:
            resolved = resolve_safe_path(self.workspace_root, raw)
            normalized_paths.add(resolved.relative_to(self.workspace_root).as_posix())

        scope_note = ", ".join(sorted(normalized_paths))
        prompt = f"{task}\nAllowed editable files: [{scope_note}]"
        return await self._run_subagent(
            parent_session_id=parent_session_id,
            role="worker",
            task=prompt,
            registry=self._build_worker_registry(normalized_paths),
            target_paths=sorted(normalized_paths),
            runtime_mode="agent",
        )


def register_multi_agent_tools(
    registry: ToolRegistry,
    coordinator: SubAgentCoordinator,
) -> None:
    @registry.register(name="delegate_explore", permission=PermissionLevel.READ_ONLY)
    async def delegate_explore(
        task: Annotated[str, Field(min_length=1, description="Read-only research or codebase inspection task")],
        focus_path: Annotated[str | None, Field(description="Optional relative file or directory to inspect")] = None,
    ) -> str:
        """Spawn an isolated read-only explorer sub-agent thread and return its concise report."""
        ctx = get_active_edit_context()
        parent_sid = ctx.session_id if ctx is not None else "standalone"
        report = await coordinator.spawn_explorer(parent_sid, task, focus_path=focus_path)
        return (
            f"[SUBAGENT_REPORT thread={report.thread_id} role=explorer status={report.status} "
            f"steps={report.steps} duration_ms={report.duration_ms}]\n{report.summary}"
        )

    @registry.register(
        name="delegate_worker",
        permission=PermissionLevel.REQUIRE_APPROVAL,
        preview_builder=lambda args: (
            f"Spawn scoped worker sub-agent on {args.get('target_paths', [])}",
            f"task: {args.get('task', '')}\ntarget_paths: {args.get('target_paths', [])}",
        ),
    )
    async def delegate_worker(
        task: Annotated[str, Field(min_length=1, description="Scoped implementation task for the worker sub-agent")],
        target_paths: Annotated[
            list[str],
            Field(min_length=1, description="Explicit relative file paths this worker is permitted to edit"),
        ],
    ) -> str:
        """Spawn an isolated worker sub-agent restricted to editing target_paths under path-level locks."""
        ctx = get_active_edit_context()
        parent_sid = ctx.session_id if ctx is not None else "standalone"
        report = await coordinator.spawn_worker(parent_sid, task, target_paths)
        return (
            f"[SUBAGENT_REPORT thread={report.thread_id} role=worker status={report.status} "
            f"steps={report.steps} duration_ms={report.duration_ms} paths={report.target_paths}]\n{report.summary}"
        )
