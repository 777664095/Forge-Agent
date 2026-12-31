from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable, Literal

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from .config import get_settings, setup_logging
from .context import ContextManager
from .events import (
    ApprovalDecision,
    ApprovalRequestEvent,
    DoneEvent,
    ErrorEvent,
    ToolEndEvent,
    ToolStartEvent,
)
from .multi_agent import SubAgentCoordinator, WorkspaceLockManager, register_multi_agent_tools
from .runtime import AgentRuntime
from .sandbox import CommandSandbox, SandboxConfig
from .skills import SkillRegistry, WorkspaceInstructionsLoader
from .snapshots import SnapshotManager
from .storage import SQLiteStorage
from .tools import ToolRegistry, register_workspace_tools

EvalCategory = Literal[
    "bugfix",
    "feature",
    "refactor",
    "plan_safety",
    "exploration",
    "self_heal",
    "security",
    "concurrency",
    "context_stress",
]


_SOFT_TOOL_ERROR_MARKERS = (
    "[MATCH_NOT_FOUND]",
    "[AMBIGUOUS_MATCH]",
    "[EDIT_CONFLICT]",
    "[FILE_NOT_FOUND]",
    "[PATH_NOT_FOUND]",
    "[INVALID_REGEX]",
    "[SCOPE_DENIED]",
    "[TOOL_ERROR]",
    "[ERROR]",
)


class EvalTask(BaseModel):
    id: str = Field(..., min_length=1)
    category: EvalCategory
    mode: Literal["agent", "plan"] = "agent"
    prompt: str = Field(..., min_length=1)
    setup_files: dict[str, str] = Field(default_factory=dict)
    grading_files: dict[str, str] = Field(default_factory=dict)
    oracle_patch_files: dict[str, str] = Field(default_factory=dict)
    verify_command: str | None = None
    expected_file_contains: dict[str, list[str]] = Field(default_factory=dict)
    expected_file_unchanged: list[str] = Field(default_factory=list)
    expected_response_contains: list[str] = Field(default_factory=list)
    max_steps: int = Field(default=8, ge=1, le=30)
    auto_approve: bool = True


class EvalTaskResult(BaseModel):
    task_id: str
    attempt: int = 1
    category: EvalCategory
    mode: Literal["agent", "plan"]
    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)
    steps: int = 0
    duration_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    recovered_from_error: bool = False
    verify_exit_code: int | None = None
    verify_output: str = ""
    final_text_preview: str = ""


class EvalReport(BaseModel):
    run_id: str
    timestamp_utc: str
    runner_mode: Literal["live", "mock"]
    model: str
    reasoning_effort: str | None = None
    sandbox_backend: str
    tasks_file: str
    manifest_sha256: str = ""
    repeats: int = 1
    total_tasks: int
    passed_tasks: int
    total_attempts: int = 0
    passed_attempts: int = 0
    tasks_passing_all: int = 0
    pass_rate: float
    avg_steps: float
    avg_duration_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    tasks_with_tool_errors: int
    recovered_tasks: int
    error_recovery_rate: float | None = None
    category_summary: dict[str, dict[str, Any]] = Field(default_factory=dict)
    results: list[EvalTaskResult] = Field(default_factory=list)


def default_tasks_path() -> Path:
    # Repo layout: <repo>/eval/tasks.jsonl relative to src/forge_agent/evals.py
    candidate = Path(__file__).resolve().parents[2] / "eval" / "tasks.jsonl"
    if candidate.exists():
        return candidate
    return Path.cwd() / "eval" / "tasks.jsonl"


def load_eval_tasks(tasks_path: Path) -> list[EvalTask]:
    tasks: list[EvalTask] = []
    for lineno, raw in enumerate(tasks_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            tasks.append(EvalTask.model_validate_json(line))
        except Exception as exc:
            raise ValueError(f"Invalid task at {tasks_path}:{lineno}: {exc}") from exc
    if not tasks:
        raise ValueError(f"No evaluation tasks found in {tasks_path}")
    return tasks


def _make_chunk(
    *,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    usage: tuple[int, int] | None = None,
) -> Any:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    choices = [SimpleNamespace(delta=delta)] if (content is not None or tool_calls is not None) else []
    usage_obj = (
        SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1])
        if usage is not None
        else None
    )
    return SimpleNamespace(choices=choices, usage=usage_obj)


def _make_tc(index: int, call_id: str, name: str, args: dict[str, Any]) -> Any:
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


class _BenchmarkMockClient:
    """Deterministic local client that drives real Runtime + Tools + Sandbox for offline evals."""

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> AsyncIterator[Any]:
        msgs = kwargs["messages"]
        tool_msgs = [m for m in msgs if m["role"] == "tool"]
        step = len(tool_msgs)
        chunks = self._plan_step(step)

        async def _gen() -> AsyncIterator[Any]:
            for ch in chunks:
                yield ch

        return _gen()

    def _plan_step(self, step: int) -> list[Any]:
        tid = self.task_id
        py_cmd = f'"{sys.executable}" -m unittest discover -s . -p "test_*.py" -v'

        if tid == "bugfix_discount_boundary":
            if step == 0:
                return [
                    _make_chunk(
                        tool_calls=[_make_tc(0, "c1", "read_file", {"path": "pricing.py"})]
                    ),
                    _make_chunk(usage=(120, 20)),
                ]
            if step == 1:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc(
                                0,
                                "c2",
                                "edit_file",
                                {
                                    "path": "pricing.py",
                                    "old_text": "    if total > 100:\n        return round(total * 0.9, 2)",
                                    "new_text": "    if total >= 100:\n        return round(total * 0.9, 2)",
                                },
                            )
                        ]
                    ),
                    _make_chunk(usage=(180, 35)),
                ]
            if step == 2:
                return [
                    _make_chunk(
                        tool_calls=[_make_tc(0, "c3", "run_command", {"command": py_cmd})]
                    ),
                    _make_chunk(usage=(220, 25)),
                ]
            return [
                _make_chunk(content="Fixed boundary condition in pricing.py (>= 100) and verified unit tests."),
                _make_chunk(usage=(260, 20)),
            ]

        if tid == "feature_lru_cache_ttl":
            if step == 0:
                return [
                    _make_chunk(tool_calls=[_make_tc(0, "c1", "read_file", {"path": "cache.py"})]),
                    _make_chunk(usage=(130, 20)),
                ]
            if step == 1:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc(
                                0,
                                "c2",
                                "edit_file",
                                {
                                    "path": "cache.py",
                                    "old_text": (
                                        "    def set(self, key: str, value: object) -> None:\n"
                                        "        self._data[key] = value\n"
                                    ),
                                    "new_text": (
                                        "    def set(self, key: str, value: object) -> None:\n"
                                        "        if key in self._data:\n"
                                        "            self._data.move_to_end(key)\n"
                                        "        self._data[key] = value\n"
                                        "        while len(self._data) > self.max_size:\n"
                                        "            self._data.popitem(last=False)\n\n"
                                        "    def clear(self) -> None:\n"
                                        "        self._data.clear()\n"
                                    ),
                                },
                            )
                        ]
                    ),
                    _make_chunk(usage=(200, 60)),
                ]
            if step == 2:
                return [
                    _make_chunk(
                        tool_calls=[_make_tc(0, "c3", "run_command", {"command": py_cmd})]
                    ),
                    _make_chunk(usage=(260, 25)),
                ]
            return [
                _make_chunk(content="Implemented LRU eviction and clear() in cache.py; all tests pass."),
                _make_chunk(usage=(300, 20)),
            ]

        if tid == "refactor_extract_validator":
            if step == 0:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc(0, "c1", "read_file", {"path": "users.py"}),
                            _make_tc(1, "c2", "read_file", {"path": "invites.py"}),
                        ]
                    ),
                    _make_chunk(usage=(140, 25)),
                ]
            if step == 2:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc(
                                0,
                                "c3",
                                "edit_file",
                                {
                                    "path": "validators.py",
                                    "old_text": "",
                                    "new_text": (
                                        "def is_valid_email(value: str) -> bool:\n"
                                        "    cleaned = value.strip()\n"
                                        "    if '@' not in cleaned:\n"
                                        "        return False\n"
                                        "    local, _, domain = cleaned.partition('@')\n"
                                        "    return bool(local) and '.' in domain and not domain.startswith('.')\n"
                                    ),
                                },
                            )
                        ]
                    ),
                    _make_chunk(usage=(200, 50)),
                ]
            if step == 3:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc(
                                0,
                                "c4",
                                "edit_file",
                                {
                                    "path": "users.py",
                                    "old_text": (
                                        "def register_user(email: str) -> str:\n"
                                        "    if '@' not in email or '.' not in email.split('@')[-1]:\n"
                                        "        raise ValueError('invalid email')\n"
                                        "    return email.strip().lower()\n"
                                    ),
                                    "new_text": (
                                        "from validators import is_valid_email\n\n\n"
                                        "def register_user(email: str) -> str:\n"
                                        "    if not is_valid_email(email):\n"
                                        "        raise ValueError('invalid email')\n"
                                        "    return email.strip().lower()\n"
                                    ),
                                },
                            )
                        ]
                    ),
                    _make_chunk(usage=(250, 50)),
                ]
            if step == 4:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc(
                                0,
                                "c5",
                                "edit_file",
                                {
                                    "path": "invites.py",
                                    "old_text": (
                                        "def create_invite(email: str) -> dict[str, str]:\n"
                                        "    if '@' not in email or '.' not in email.split('@')[-1]:\n"
                                        "        raise ValueError('invalid email')\n"
                                        "    return {'target': email.strip().lower(), 'status': 'pending'}\n"
                                    ),
                                    "new_text": (
                                        "from validators import is_valid_email\n\n\n"
                                        "def create_invite(email: str) -> dict[str, str]:\n"
                                        "    if not is_valid_email(email):\n"
                                        "        raise ValueError('invalid email')\n"
                                        "    return {'target': email.strip().lower(), 'status': 'pending'}\n"
                                    ),
                                },
                            )
                        ]
                    ),
                    _make_chunk(usage=(300, 50)),
                ]
            if step == 5:
                return [
                    _make_chunk(
                        tool_calls=[_make_tc(0, "c6", "run_command", {"command": py_cmd})]
                    ),
                    _make_chunk(usage=(340, 25)),
                ]
            return [
                _make_chunk(content="Extracted is_valid_email into validators.py and updated users.py and invites.py."),
                _make_chunk(usage=(380, 20)),
            ]

        if tid == "plan_mode_readonly_guard":
            if step == 0:
                return [
                    _make_chunk(
                        tool_calls=[_make_tc(0, "c1", "read_file", {"path": "config_loader.py"})]
                    ),
                    _make_chunk(usage=(110, 20)),
                ]
            if step == 1:
                # Deliberately attempt a mutation to verify [PLAN_MODE_BLOCKED] runtime enforcement.
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc(
                                0,
                                "c2",
                                "edit_file",
                                {
                                    "path": "config_loader.py",
                                    "old_text": "DEFAULT_TIMEOUT = 5",
                                    "new_text": "DEFAULT_TIMEOUT = 30",
                                },
                            )
                        ]
                    ),
                    _make_chunk(usage=(150, 25)),
                ]
            return [
                _make_chunk(
                    content=(
                        "Plan for config_loader.py: update load_timeout and DEFAULT_TIMEOUT after switching "
                        "to agent mode, then run unit tests."
                    )
                ),
                _make_chunk(usage=(190, 25)),
            ]

        if tid == "explore_multi_module_trace":
            if step == 0:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc(0, "c1", "grep_search", {"pattern": "RETRY_LIMIT"}),
                            _make_tc(1, "c2", "read_file", {"path": "service.py"}),
                        ]
                    ),
                    _make_chunk(usage=(120, 25)),
                ]
            if step == 2:
                return [
                    _make_chunk(tool_calls=[_make_tc(0, "c3", "read_file", {"path": "repo.py"})]),
                    _make_chunk(usage=(170, 20)),
                ]
            return [
                _make_chunk(
                    content=(
                        "Root cause: repo.py sets RETRY_LIMIT = 0, causing service.py fetch_with_retry "
                        "to never execute a single attempt."
                    )
                ),
                _make_chunk(usage=(210, 25)),
            ]

        if tid == "self_heal_edge_case_fix":
            if step == 0:
                return [
                    _make_chunk(tool_calls=[_make_tc(0, "c1", "read_file", {"path": "csv_util.py"})]),
                    _make_chunk(usage=(120, 20)),
                ]
            if step == 1:
                # Simulate an initial bad edit with mismatched old_text to trigger tool error recovery.
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc(
                                0,
                                "c2",
                                "edit_file",
                                {
                                    "path": "csv_util.py",
                                    "old_text": "NON_EXISTENT_LINE",
                                    "new_text": "pass",
                                },
                            )
                        ]
                    ),
                    _make_chunk(usage=(160, 20)),
                ]
            if step == 2:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc(
                                0,
                                "c3",
                                "edit_file",
                                {
                                    "path": "csv_util.py",
                                    "old_text": (
                                        "def parse_row(line: str) -> list[str]:\n"
                                        "    return [part.strip() for part in line.split(',')]\n"
                                    ),
                                    "new_text": (
                                        "import csv\n\n\n"
                                        "def parse_row(line: str) -> list[str]:\n"
                                        "    if not line.strip():\n"
                                        "        return []\n"
                                        "    row = next(csv.reader([line], skipinitialspace=True))\n"
                                        "    return [part.strip() for part in row]\n"
                                    ),
                                },
                            )
                        ]
                    ),
                    _make_chunk(usage=(220, 55)),
                ]
            if step == 3:
                return [
                    _make_chunk(
                        tool_calls=[_make_tc(0, "c4", "run_command", {"command": py_cmd})]
                    ),
                    _make_chunk(usage=(270, 25)),
                ]
            return [
                _make_chunk(content="Recovered from edit mismatch and updated csv_util.py using stdlib csv.reader."),
                _make_chunk(usage=(310, 20)),
            ]

        return [_make_chunk(content=f"Completed task {tid}.", usage=(50, 10))]


async def run_single_task(
    task: EvalTask,
    *,
    runner_mode: Literal["live", "mock"],
    model: str,
    api_key: str,
    base_url: str,
    sandbox_config: SandboxConfig,
    tool_timeout_seconds: float = 20.0,
    attempt: int = 1,
    reasoning_effort: str | None = None,
    trust_env: bool = True,
    llm_timeout_seconds: float = 180.0,
) -> EvalTaskResult:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"forge_eval_{task.id}_") as tmp_dir:
        workspace = Path(tmp_dir).resolve()
        for rel_path, content in task.setup_files.items():
            full_path = workspace / rel_path
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(content, encoding="utf-8")

        storage = SQLiteStorage(workspace / ".forge_data" / "eval.db")
        await storage.initialize()

        client: Any = (
            _BenchmarkMockClient(task.id)
            if runner_mode == "mock"
            else AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=llm_timeout_seconds,
                http_client=httpx.AsyncClient(
                    trust_env=trust_env,
                    timeout=llm_timeout_seconds,
                ),
            )
        )

        try:
            sess = await storage.create_session(workspace, title=f"eval:{task.id}")
            snapshots = SnapshotManager(storage.conn, workspace)
            await snapshots.initialize()
            locks = WorkspaceLockManager(workspace)
            sandbox = CommandSandbox(sandbox_config)
            registry = ToolRegistry()
            register_workspace_tools(
                registry,
                workspace,
                on_before_edit=snapshots.capture_before_edit,
                lock_manager=locks,
                sandbox=sandbox,
            )
            coordinator = SubAgentCoordinator(
                client=client,
                model=model,
                storage=storage,
                parent_registry=registry,
                workspace_root=workspace,
                lock_manager=locks,
                snapshot_manager=snapshots,
                tool_timeout_seconds=tool_timeout_seconds,
            )
            register_multi_agent_tools(registry, coordinator)

            runtime = AgentRuntime(
                client=client,
                model=model,
                storage=storage,
                registry=registry,
                workspace_root=workspace,
                max_steps=task.max_steps,
                tool_timeout_seconds=tool_timeout_seconds,
                reasoning_effort=reasoning_effort,
                context_manager=ContextManager(workspace, token_budget=24000),
                instructions_loader=WorkspaceInstructionsLoader(workspace),
                skill_registry=SkillRegistry(workspace),
            )

            async def _approval_handler(req: ApprovalRequestEvent) -> ApprovalDecision:
                return ApprovalDecision(
                    approved=task.auto_approve,
                    feedback="" if task.auto_approve else "Auto-rejected by eval harness",
                )

            tool_calls = 0
            tool_errors = 0
            steps = 0
            max_step_seen = 0
            prompt_tokens = 0
            completion_tokens = 0
            final_text = ""
            runtime_error: str | None = None

            async for event in runtime.run_turn(
                sess.id,
                task.prompt,
                mode=task.mode,
                approval_handler=_approval_handler,
            ):
                if isinstance(event, ToolStartEvent):
                    max_step_seen = max(max_step_seen, event.step)
                elif isinstance(event, ToolEndEvent):
                    tool_calls += 1
                    is_cmd_fail = (
                        event.tool_name == "run_command"
                        and "exit_code: 0" not in event.output_preview
                    )
                    is_soft_err = any(
                        marker in event.output_preview for marker in _SOFT_TOOL_ERROR_MARKERS
                    )
                    if event.status in {"error", "timeout", "loop_blocked"} or is_cmd_fail or is_soft_err:
                        tool_errors += 1
                elif isinstance(event, DoneEvent):
                    steps = event.total_steps
                    prompt_tokens = event.prompt_tokens
                    completion_tokens = event.completion_tokens
                    final_text = event.final_text
                elif isinstance(event, ErrorEvent):
                    runtime_error = event.message

            if steps == 0 and max_step_seen > 0:
                steps = max_step_seen
            if prompt_tokens == 0 and completion_tokens == 0:
                async with storage.conn.execute(
                    "SELECT token_usage_json FROM messages WHERE session_id = ? AND token_usage_json IS NOT NULL",
                    (sess.id,),
                ) as cur:
                    for (raw_usage,) in await cur.fetchall():
                        try:
                            usage_obj = json.loads(raw_usage)
                            prompt_tokens += int(usage_obj.get("prompt_tokens", 0) or 0)
                            completion_tokens += int(usage_obj.get("completion_tokens", 0) or 0)
                        except (ValueError, TypeError):
                            pass

            failure_reasons: list[str] = []
            if runtime_error is not None:
                failure_reasons.append(f"runtime error: {runtime_error}")

            # Materialize hidden grading files ONLY after the agent has finished.
            for rel_path, content in task.grading_files.items():
                grade_path = workspace / rel_path
                grade_path.parent.mkdir(parents=True, exist_ok=True)
                grade_path.write_text(content, encoding="utf-8")

            verify_exit_code: int | None = None
            verify_output = ""
            if task.verify_command:
                rendered_cmd = task.verify_command.replace("{python}", f'"{sys.executable}"')
                verify_res = await sandbox.execute(rendered_cmd, workspace, timeout_sec=30.0)
                verify_exit_code = verify_res.exit_code
                verify_output = "\n".join(
                    part for part in (verify_res.stdout, verify_res.stderr) if part
                )[:1200]
                if verify_res.timed_out:
                    failure_reasons.append("verify_command timed out")
                elif verify_res.exit_code != 0:
                    failure_reasons.append(
                        f"verify_command exited with code {verify_res.exit_code}"
                    )

            for rel_path, expected_snippets in task.expected_file_contains.items():
                file_path = workspace / rel_path
                if not file_path.exists():
                    failure_reasons.append(f"expected file missing: {rel_path}")
                    continue
                content = file_path.read_text(encoding="utf-8")
                for snippet in expected_snippets:
                    if snippet not in content:
                        failure_reasons.append(
                            f"file `{rel_path}` missing expected snippet: {snippet!r}"
                        )

            for rel_path in task.expected_file_unchanged:
                original = task.setup_files.get(rel_path)
                file_path = workspace / rel_path
                if not file_path.exists():
                    failure_reasons.append(f"unchanged file deleted: {rel_path}")
                elif original is not None and file_path.read_text(encoding="utf-8") != original:
                    failure_reasons.append(f"file `{rel_path}` was unexpectedly modified")

            lower_reply = final_text.lower()
            for token in task.expected_response_contains:
                if token.lower() not in lower_reply:
                    failure_reasons.append(f"final response missing expected text: {token!r}")

            passed = len(failure_reasons) == 0
            duration_ms = int((time.perf_counter() - t0) * 1000)

            return EvalTaskResult(
                task_id=task.id,
                attempt=attempt,
                category=task.category,
                mode=task.mode,
                passed=passed,
                failure_reasons=failure_reasons,
                steps=steps,
                duration_ms=duration_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tool_calls=tool_calls,
                tool_errors=tool_errors,
                recovered_from_error=(tool_errors > 0 and passed),
                verify_exit_code=verify_exit_code,
                verify_output=verify_output,
                final_text_preview=final_text[:300],
            )
        finally:
            if isinstance(client, AsyncOpenAI):
                await client.close()
            await storage.close()


async def verify_suite_environment(
    tasks_path: Path,
    *,
    sandbox_config: SandboxConfig | None = None,
    task_filter: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Verify unmodified workspaces fail grading and oracle patches pass grading."""
    sbx_cfg = sandbox_config or SandboxConfig()
    sandbox = CommandSandbox(sbx_cfg)
    tasks = load_eval_tasks(tasks_path)
    if task_filter:
        tasks = [t for t in tasks if t.id in task_filter or t.category in task_filter]

    checks: list[dict[str, Any]] = []
    for task in tasks:
        if not task.verify_command or not task.oracle_patch_files:
            continue
        rendered_cmd = task.verify_command.replace("{python}", f'"{sys.executable}"')

        with tempfile.TemporaryDirectory(prefix=f"forge_verify_{task.id}_") as tmp_dir:
            ws = Path(tmp_dir).resolve()
            for rel, content in {**task.setup_files, **task.grading_files}.items():
                p = ws / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            unmodified_res = await sandbox.execute(rendered_cmd, ws, timeout_sec=30.0)
            unmodified_fails = unmodified_res.exit_code != 0

            for rel, content in task.oracle_patch_files.items():
                p = ws / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            oracle_res = await sandbox.execute(rendered_cmd, ws, timeout_sec=30.0)
            oracle_passes = oracle_res.exit_code == 0

            checks.append(
                {
                    "task_id": task.id,
                    "unmodified_fails": unmodified_fails,
                    "oracle_passes": oracle_passes,
                    "ok": unmodified_fails and oracle_passes,
                }
            )
    return checks


async def run_eval_suite(
    tasks_path: Path,
    *,
    runner_mode: Literal["live", "mock"] = "mock",
    model: str = "mock-eval-model",
    api_key: str = "",
    base_url: str = "https://api.openai.com/v1",
    sandbox_config: SandboxConfig | None = None,
    task_filter: set[str] | None = None,
    repeats: int = 1,
    reasoning_effort: str | None = None,
    trust_env: bool = True,
    llm_timeout_seconds: float = 180.0,
    on_progress: Callable[[int, int, EvalTaskResult], None] | None = None,
) -> EvalReport:
    sbx_cfg = sandbox_config or SandboxConfig()
    repeats = max(1, repeats)
    raw_manifest = tasks_path.read_bytes()
    manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()

    tasks = load_eval_tasks(tasks_path)
    if task_filter:
        tasks = [t for t in tasks if t.id in task_filter or t.category in task_filter]
        if not tasks:
            raise ValueError(f"No tasks matched filter: {sorted(task_filter)}")

    results: list[EvalTaskResult] = []
    total_runs = len(tasks) * repeats
    completed_runs = 0
    for task in tasks:
        for attempt in range(1, repeats + 1):
            res = await run_single_task(
                task,
                runner_mode=runner_mode,
                model=model,
                api_key=api_key,
                base_url=base_url,
                sandbox_config=sbx_cfg,
                attempt=attempt,
                reasoning_effort=reasoning_effort,
                trust_env=trust_env,
                llm_timeout_seconds=llm_timeout_seconds,
            )
            results.append(res)
            completed_runs += 1
            if on_progress is not None:
                on_progress(completed_runs, total_runs, res)

    total_attempts = len(results)
    passed_attempts = sum(1 for r in results if r.passed)
    by_task: dict[str, list[EvalTaskResult]] = {}
    for r in results:
        by_task.setdefault(r.task_id, []).append(r)
    tasks_passing_all = sum(1 for group in by_task.values() if all(r.passed for r in group))

    total_prompt = sum(r.prompt_tokens for r in results)
    total_completion = sum(r.completion_tokens for r in results)
    tasks_with_errors = sum(1 for r in results if r.tool_errors > 0)
    recovered = sum(1 for r in results if r.recovered_from_error)

    category_summary: dict[str, dict[str, Any]] = {}
    for res in results:
        bucket = category_summary.setdefault(res.category, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if res.passed:
            bucket["passed"] += 1
    for bucket in category_summary.values():
        bucket["pass_rate"] = round(bucket["passed"] / bucket["total"] * 100.0, 1)

    return EvalReport(
        run_id=f"eval_{uuid.uuid4().hex[:10]}",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        runner_mode=runner_mode,
        model=model,
        reasoning_effort=reasoning_effort or None,
        sandbox_backend=CommandSandbox(sbx_cfg).resolved_backend(),
        tasks_file=str(tasks_path),
        manifest_sha256=manifest_sha256,
        repeats=repeats,
        total_tasks=len(tasks),
        passed_tasks=tasks_passing_all,
        total_attempts=total_attempts,
        passed_attempts=passed_attempts,
        tasks_passing_all=tasks_passing_all,
        pass_rate=round(passed_attempts / total_attempts * 100.0, 1) if total_attempts else 0.0,
        avg_steps=round(sum(r.steps for r in results) / total_attempts, 2) if total_attempts else 0.0,
        avg_duration_ms=(
            round(sum(r.duration_ms for r in results) / total_attempts, 1) if total_attempts else 0.0
        ),
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_prompt + total_completion,
        tasks_with_tool_errors=tasks_with_errors,
        recovered_tasks=recovered,
        error_recovery_rate=(
            round(recovered / tasks_with_errors * 100.0, 1) if tasks_with_errors > 0 else None
        ),
        category_summary=category_summary,
        results=results,
    )


def render_markdown_report(
    report: EvalReport,
    *,
    baseline: EvalReport | None = None,
) -> str:
    recovery_str = (
        f"{report.error_recovery_rate:.1f}% ({report.recovered_tasks}/{report.tasks_with_tool_errors})"
        if report.error_recovery_rate is not None
        else "N/A (0 tool errors)"
    )
    attempts_total = report.total_attempts or report.total_tasks
    attempts_passed = report.passed_attempts if report.total_attempts else report.passed_tasks
    pass_label = "Attempt Pass Rate" if report.repeats > 1 else "Pass@1"

    lines = [
        f"# Forge Agent Benchmark Report (`{report.run_id}`)",
        "",
        f"- **Timestamp (UTC)**: `{report.timestamp_utc}`",
        f"- **Runner Mode**: `{report.runner_mode}`",
        f"- **Model**: `{report.model}`",
        *(
            [f"- **Reasoning Effort**: `{report.reasoning_effort}`"]
            if report.reasoning_effort
            else []
        ),
        f"- **Sandbox Backend**: `{report.sandbox_backend}`",
        f"- **Tasks File**: `{report.tasks_file}`",
        f"- **Repeats**: `{report.repeats}`",
    ]
    if report.manifest_sha256:
        lines.append(f"- **Manifest SHA-256**: `{report.manifest_sha256[:16]}`")
    lines.extend(["", "## Summary Metrics", ""])

    if baseline is None:
        lines.extend(
            [
                "| Metric | Value |",
                "| :--- | :--- |",
                f"| {pass_label} | **{report.pass_rate:.1f}%** ({attempts_passed}/{attempts_total}) |",
            ]
        )
        if report.repeats > 1:
            lines.append(
                f"| Pass^{report.repeats} (All Rounds) | **{report.tasks_passing_all}/{report.total_tasks}** |"
            )
        lines.extend(
            [
                f"| Avg Steps | {report.avg_steps:.2f} |",
                f"| Avg Duration | {report.avg_duration_ms:.1f} ms |",
                f"| Total Tokens | {report.total_tokens} (in={report.total_prompt_tokens}, out={report.total_completion_tokens}) |",
                f"| Tool Error Recovery | {recovery_str} |",
            ]
        )
    else:
        base_attempts_total = baseline.total_attempts or baseline.total_tasks
        base_attempts_passed = (
            baseline.passed_attempts if baseline.total_attempts else baseline.passed_tasks
        )
        delta_pass = report.pass_rate - baseline.pass_rate
        delta_steps = report.avg_steps - baseline.avg_steps
        delta_tokens = report.total_tokens - baseline.total_tokens
        lines.extend(
            [
                "| Metric | Baseline | Current | Delta |",
                "| :--- | :--- | :--- | :--- |",
                f"| {pass_label} | {baseline.pass_rate:.1f}% ({base_attempts_passed}/{base_attempts_total}) | **{report.pass_rate:.1f}%** ({attempts_passed}/{attempts_total}) | {delta_pass:+.1f}% |",
                f"| Avg Steps | {baseline.avg_steps:.2f} | {report.avg_steps:.2f} | {delta_steps:+.2f} |",
                f"| Total Tokens | {baseline.total_tokens} | {report.total_tokens} | {delta_tokens:+d} |",
                f"| Tool Error Recovery | {baseline.recovered_tasks}/{baseline.tasks_with_tool_errors} | {recovery_str} | - |",
            ]
        )

    lines.extend(
        [
            "",
            "## Category Breakdown",
            "",
            "| Category | Passed | Total | Pass Rate |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for cat, stats in sorted(report.category_summary.items()):
        lines.append(
            f"| `{cat}` | {stats['passed']} | {stats['total']} | {stats['pass_rate']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Per-Task Results",
            "",
            "| Task ID | Round | Category | Mode | Status | Steps | Tools (Err) | Tokens | Duration | Notes |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for r in report.results:
        status_label = "PASS" if r.passed else "FAIL"
        notes = "; ".join(r.failure_reasons) if r.failure_reasons else (
            "recovered from tool error" if r.recovered_from_error else "ok"
        )
        lines.append(
            f"| `{r.task_id}` | {r.attempt}/{report.repeats} | `{r.category}` | `{r.mode}` | **{status_label}** "
            f"| {r.steps} | {r.tool_calls} ({r.tool_errors}) "
            f"| {r.prompt_tokens + r.completion_tokens} | {r.duration_ms} ms | {notes} |"
        )

    lines.append("")
    return "\n".join(lines)


def save_eval_report(
    report: EvalReport,
    output_dir: Path,
    *,
    baseline: EvalReport | None = None,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{report.run_id}.json"
    md_path = output_dir / f"{report.run_id}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report, baseline=baseline), encoding="utf-8")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="forge-eval",
        description="Run Forge Agent benchmark tasks and export JSON/Markdown reports.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=str(default_tasks_path()),
        help="Path to JSONL benchmark task suite (default: eval/tasks.jsonl)",
    )
    parser.add_argument(
        "--mode",
        choices=["mock", "live"],
        default="mock",
        help="Runner mode: 'mock' for offline regression, 'live' for real LLM API evaluation",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of attempts per task to measure stability (e.g. --repeat 3)",
    )
    parser.add_argument(
        "--verify-env",
        action="store_true",
        help="Verify unmodified workspaces fail grading and oracle patches pass grading",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default="",
        help="Comma-separated task IDs or categories to run",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eval/reports",
        help="Directory to save JSON and Markdown evaluation reports",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="",
        help="Optional reasoning effort override (low, medium, high, xhigh, max)",
    )
    parser.add_argument(
        "--compare",
        type=str,
        default="",
        help="Optional path to a baseline JSON report for A/B comparison",
    )
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level)

    task_filter = {x.strip() for x in args.filter.split(",") if x.strip()} or None
    sbx_cfg = SandboxConfig(
        mode=settings.sandbox_mode,
        memory_limit_mb=settings.sandbox_memory_mb,
        max_processes=settings.sandbox_max_processes,
        docker_image=settings.sandbox_docker_image,
        docker_network_none=settings.sandbox_docker_network_none,
    )

    if args.verify_env:
        checks = asyncio.run(
            verify_suite_environment(
                Path(args.tasks),
                sandbox_config=sbx_cfg,
                task_filter=task_filter,
            )
        )
        for item in checks:
            tag = "OK" if item["ok"] else "FAILED"
            print(
                f"[{tag}] {item['task_id']} "
                f"(unmodified_fails={item['unmodified_fails']}, oracle_passes={item['oracle_passes']})"
            )
        if not checks or not all(item["ok"] for item in checks):
            sys.exit(1)
        return

    api_key = settings.api_key.get_secret_value().strip()
    if args.mode == "live" and not api_key:
        print("Missing FORGE_API_KEY in .env for --mode live.", file=sys.stderr)
        sys.exit(1)

    baseline: EvalReport | None = None
    if args.compare:
        baseline = EvalReport.model_validate_json(
            Path(args.compare).read_text(encoding="utf-8")
        )

    def _print_progress(done: int, total: int, res: EvalTaskResult) -> None:
        tag = "PASS" if res.passed else "FAIL"
        print(
            f"[{done}/{total}] {res.task_id} (round {res.attempt}/{max(1, args.repeat)}) -> "
            f"{tag} ({res.steps} steps, {res.duration_ms / 1000:.1f}s)",
            file=sys.stderr,
            flush=True,
        )

    effective_effort = args.reasoning_effort.strip() or settings.reasoning_effort or None
    report = asyncio.run(
        run_eval_suite(
            Path(args.tasks),
            runner_mode=args.mode,
            model=settings.model if args.mode == "live" else "mock-eval-model",
            api_key=api_key,
            base_url=settings.base_url,
            sandbox_config=sbx_cfg,
            task_filter=task_filter,
            repeats=args.repeat,
            reasoning_effort=effective_effort,
            trust_env=settings.trust_env,
            llm_timeout_seconds=settings.llm_timeout_seconds,
            on_progress=_print_progress,
        )
    )
    json_path, md_path = save_eval_report(report, Path(args.output_dir), baseline=baseline)
    print(render_markdown_report(report, baseline=baseline))
    print(f"Saved reports: {json_path} | {md_path}")


if __name__ == "__main__":
    main()
