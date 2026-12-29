from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import pytest

from forge_agent.events import (
    ApprovalDecision,
    ApprovalRequestEvent,
    DoneEvent,
    ToolEndEvent,
)
from forge_agent.multi_agent import (
    SubAgentCoordinator,
    WorkspaceLockManager,
    register_multi_agent_tools,
)
from forge_agent.runtime import AgentRuntime
from forge_agent.sandbox import CommandSandbox, SandboxConfig, build_sanitized_env
from forge_agent.storage import SQLiteStorage
from forge_agent.tools import ToolRegistry, register_workspace_tools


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


def _make_tc_delta(
    index: int,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> Any:
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class _ScriptedAsyncOpenAI:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> AsyncIterator[Any]:
        self.calls.append(kwargs)
        chunks = self._handler(kwargs)

        async def _gen() -> AsyncIterator[Any]:
            for ch in chunks:
                yield ch

        return _gen()


async def test_plan_mode_filters_tools_and_blocks_forced_mutations(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")

    storage = SQLiteStorage(tmp_path / "plan.db")
    await storage.initialize()
    try:
        sess = await storage.create_session(tmp_path, title="plan-mode")
        locks = WorkspaceLockManager(tmp_path)
        registry = ToolRegistry()
        register_workspace_tools(registry, tmp_path, lock_manager=locks)

        turn_counter = {"n": 0}

        def _handler(kwargs: dict[str, Any]) -> list[Any]:
            turn_counter["n"] += 1
            if turn_counter["n"] == 1:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc_delta(
                                0,
                                call_id="call_force_edit",
                                name="edit_file",
                                arguments=json.dumps(
                                    {"path": "app.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"}
                                ),
                            )
                        ]
                    ),
                    _make_chunk(usage=(80, 15)),
                ]
            return [
                _make_chunk(content="Plan: update VALUE in app.py after switching to agent mode."),
                _make_chunk(usage=(120, 20)),
            ]

        fake_client = _ScriptedAsyncOpenAI(_handler)
        coordinator = SubAgentCoordinator(
            client=fake_client,  # type: ignore[arg-type]
            model="mock-model",
            storage=storage,
            parent_registry=registry,
            workspace_root=tmp_path,
            lock_manager=locks,
        )
        register_multi_agent_tools(registry, coordinator)

        runtime = AgentRuntime(
            client=fake_client,  # type: ignore[arg-type]
            model="mock-model",
            storage=storage,
            registry=registry,
            workspace_root=tmp_path,
            max_steps=4,
        )

        approval_called = False

        async def _approve(req: ApprovalRequestEvent) -> ApprovalDecision:
            nonlocal approval_called
            approval_called = True
            return ApprovalDecision(approved=True)

        events = [
            ev
            async for ev in runtime.run_turn(
                sess.id,
                "Plan how to change app.py",
                mode="plan",
                approval_handler=_approve,
            )
        ]

        first_call = fake_client.calls[0]
        sent_tool_names = [t["function"]["name"] for t in (first_call.get("tools") or [])]
        assert "read_file" in sent_tool_names
        assert "grep_search" in sent_tool_names
        assert "delegate_explore" in sent_tool_names
        assert "edit_file" not in sent_tool_names
        assert "run_command" not in sent_tool_names
        assert "delegate_worker" not in sent_tool_names

        system_prompt = first_call["messages"][0]["content"]
        assert "<mode_directive>" in system_prompt
        assert "Runtime mode: `plan`" in system_prompt

        tool_ends = [e for e in events if isinstance(e, ToolEndEvent)]
        assert len(tool_ends) == 1
        assert tool_ends[0].status == "rejected"
        assert "[PLAN_MODE_BLOCKED]" in tool_ends[0].output_preview
        assert approval_called is False
        assert target.read_text(encoding="utf-8") == "VALUE = 1\n"

        done_events = [e for e in events if isinstance(e, DoneEvent)]
        assert len(done_events) == 1
        assert "Plan:" in done_events[0].final_text
    finally:
        await storage.close()


async def test_workspace_lock_manager_concurrency_and_exclusivity(tmp_path: Path) -> None:
    locks = WorkspaceLockManager(tmp_path)

    # 1. Different files can be edited concurrently.
    active_different = 0
    peak_different = 0

    async def _edit_file_a() -> None:
        nonlocal active_different, peak_different
        async with locks.path_write("a.py"):
            active_different += 1
            peak_different = max(peak_different, active_different)
            await asyncio.sleep(0.08)
            active_different -= 1

    async def _edit_file_b() -> None:
        nonlocal active_different, peak_different
        async with locks.path_write("b.py"):
            active_different += 1
            peak_different = max(peak_different, active_different)
            await asyncio.sleep(0.08)
            active_different -= 1

    await asyncio.gather(_edit_file_a(), _edit_file_b())
    assert peak_different == 2

    # 2. Same file edits serialize strictly without overlap.
    active_same = 0
    peak_same = 0

    async def _edit_same() -> None:
        nonlocal active_same, peak_same
        async with locks.path_write("a.py"):
            active_same += 1
            peak_same = max(peak_same, active_same)
            await asyncio.sleep(0.05)
            active_same -= 1

    await asyncio.gather(_edit_same(), _edit_same())
    assert peak_same == 1

    # 3. Exclusive workspace lock waits for active path writer and blocks subsequent writers.
    timeline: list[str] = []
    first_acquired = asyncio.Event()
    exclusive_waiting = asyncio.Event()

    async def _initial_writer() -> None:
        async with locks.path_write("a.py"):
            timeline.append("w1_enter")
            first_acquired.set()
            await asyncio.sleep(0.1)
            timeline.append("w1_exit")

    async def _exclusive_cmd() -> None:
        await first_acquired.wait()
        exclusive_waiting.set()
        async with locks.workspace_exclusive():
            timeline.append("excl_enter")
            await asyncio.sleep(0.08)
            timeline.append("excl_exit")

    async def _subsequent_writer() -> None:
        await exclusive_waiting.wait()
        await asyncio.sleep(0.02)
        async with locks.path_write("b.py"):
            timeline.append("w2_enter")
            timeline.append("w2_exit")

    await asyncio.gather(_initial_writer(), _exclusive_cmd(), _subsequent_writer())
    assert timeline.index("w1_exit") < timeline.index("excl_enter")
    assert timeline.index("excl_exit") < timeline.index("w2_enter")


async def test_subagent_parallel_explorers_and_scoped_worker(tmp_path: Path) -> None:
    alpha = tmp_path / "alpha.py"
    beta = tmp_path / "beta.py"
    alpha.write_text("ALPHA = 1\n", encoding="utf-8")
    beta.write_text("BETA = 2\n", encoding="utf-8")

    storage = SQLiteStorage(tmp_path / "subagents.db")
    await storage.initialize()
    try:
        parent_sess = await storage.create_session(tmp_path, title="parent")
        locks = WorkspaceLockManager(tmp_path)
        registry = ToolRegistry()
        register_workspace_tools(registry, tmp_path, lock_manager=locks)

        subagent_tool_snapshots: dict[str, list[str]] = {}
        worker_scope_denied_seen = False

        def _handler(kwargs: dict[str, Any]) -> list[Any]:
            nonlocal worker_scope_denied_seen
            msgs = kwargs["messages"]
            user_prompt = msgs[1]["content"] if len(msgs) > 1 else ""
            tool_names = [t["function"]["name"] for t in (kwargs.get("tools") or [])]
            tool_msgs = [m for m in msgs if m["role"] == "tool"]

            # Explorer sub-agent branches
            if user_prompt.startswith("Explore alpha.py"):
                subagent_tool_snapshots["explorer_alpha"] = tool_names
                if not tool_msgs:
                    return [
                        _make_chunk(
                            tool_calls=[
                                _make_tc_delta(
                                    0,
                                    call_id="call_exp_a",
                                    name="read_file",
                                    arguments='{"path": "alpha.py"}',
                                )
                            ]
                        ),
                        _make_chunk(usage=(40, 10)),
                    ]
                return [_make_chunk(content="alpha.py defines ALPHA = 1"), _make_chunk(usage=(50, 10))]

            if user_prompt.startswith("Explore beta.py"):
                subagent_tool_snapshots["explorer_beta"] = tool_names
                if not tool_msgs:
                    return [
                        _make_chunk(
                            tool_calls=[
                                _make_tc_delta(
                                    0,
                                    call_id="call_exp_b",
                                    name="read_file",
                                    arguments='{"path": "beta.py"}',
                                )
                            ]
                        ),
                        _make_chunk(usage=(40, 10)),
                    ]
                return [_make_chunk(content="beta.py defines BETA = 2"), _make_chunk(usage=(50, 10))]

            # Worker sub-agent branch: attempts out-of-scope edit first, then allowed edit
            if "Allowed editable files: [alpha.py]" in user_prompt:
                subagent_tool_snapshots["worker_alpha"] = tool_names
                if len(tool_msgs) == 0:
                    return [
                        _make_chunk(
                            tool_calls=[
                                _make_tc_delta(
                                    0,
                                    call_id="call_w_denied",
                                    name="edit_file",
                                    arguments=json.dumps(
                                        {"path": "beta.py", "old_text": "BETA = 2", "new_text": "BETA = 9"}
                                    ),
                                )
                            ]
                        ),
                        _make_chunk(usage=(50, 15)),
                    ]
                if len(tool_msgs) == 1:
                    if "[SCOPE_DENIED]" in tool_msgs[0]["content"]:
                        worker_scope_denied_seen = True
                    return [
                        _make_chunk(
                            tool_calls=[
                                _make_tc_delta(
                                    0,
                                    call_id="call_w_ok",
                                    name="edit_file",
                                    arguments=json.dumps(
                                        {"path": "alpha.py", "old_text": "ALPHA = 1", "new_text": "ALPHA = 42"}
                                    ),
                                )
                            ]
                        ),
                        _make_chunk(usage=(60, 15)),
                    ]
                return [
                    _make_chunk(content="Updated alpha.py to ALPHA = 42."),
                    _make_chunk(usage=(70, 12)),
                ]

            # Parent agent flow: 2 parallel explorers -> 1 scoped worker -> final answer
            if len(tool_msgs) == 0:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc_delta(
                                0,
                                call_id="call_p_exp1",
                                name="delegate_explore",
                                arguments=json.dumps(
                                    {"task": "Explore alpha.py", "focus_path": "alpha.py"}
                                ),
                            ),
                            _make_tc_delta(
                                1,
                                call_id="call_p_exp2",
                                name="delegate_explore",
                                arguments=json.dumps(
                                    {"task": "Explore beta.py", "focus_path": "beta.py"}
                                ),
                            ),
                        ]
                    ),
                    _make_chunk(usage=(100, 25)),
                ]
            if len(tool_msgs) == 2:
                return [
                    _make_chunk(
                        tool_calls=[
                            _make_tc_delta(
                                0,
                                call_id="call_p_worker",
                                name="delegate_worker",
                                arguments=json.dumps(
                                    {"task": "Update ALPHA to 42", "target_paths": ["alpha.py"]}
                                ),
                            )
                        ]
                    ),
                    _make_chunk(usage=(140, 20)),
                ]
            return [
                _make_chunk(content="All sub-agents finished; alpha.py is now updated."),
                _make_chunk(usage=(180, 15)),
            ]

        fake_client = _ScriptedAsyncOpenAI(_handler)
        coordinator = SubAgentCoordinator(
            client=fake_client,  # type: ignore[arg-type]
            model="mock-model",
            storage=storage,
            parent_registry=registry,
            workspace_root=tmp_path,
            lock_manager=locks,
            max_subagent_steps=6,
        )
        register_multi_agent_tools(registry, coordinator)

        runtime = AgentRuntime(
            client=fake_client,  # type: ignore[arg-type]
            model="mock-model",
            storage=storage,
            registry=registry,
            workspace_root=tmp_path,
            max_steps=6,
        )

        approvals: list[ApprovalRequestEvent] = []

        async def _approve(req: ApprovalRequestEvent) -> ApprovalDecision:
            approvals.append(req)
            return ApprovalDecision(approved=True)

        events = [
            ev
            async for ev in runtime.run_turn(
                parent_sess.id,
                "Inspect alpha.py and beta.py in parallel, then update alpha.py.",
                approval_handler=_approve,
            )
        ]

        # Delegation tools must never be exposed recursively to sub-agents.
        for key in ("explorer_alpha", "explorer_beta", "worker_alpha"):
            assert "delegate_explore" not in subagent_tool_snapshots[key]
            assert "delegate_worker" not in subagent_tool_snapshots[key]

        assert "edit_file" not in subagent_tool_snapshots["explorer_alpha"]
        assert "edit_file" in subagent_tool_snapshots["worker_alpha"]

        # Only parent's delegate_worker requires user approval; explorers are read-only.
        assert [a.tool_name for a in approvals] == ["delegate_worker"]
        assert worker_scope_denied_seen is True
        assert alpha.read_text(encoding="utf-8") == "ALPHA = 42\n"
        assert beta.read_text(encoding="utf-8") == "BETA = 2\n"

        reports = coordinator.list_reports(parent_sess.id)
        assert len(reports) == 3
        assert sum(1 for r in reports if r.role == "explorer") == 2
        worker_reports = [r for r in reports if r.role == "worker"]
        assert len(worker_reports) == 1
        assert worker_reports[0].target_paths == ["alpha.py"]
        assert all(r.sub_session_id.startswith("sub_thr_") for r in reports)

        mailbox_items = await coordinator.drain_mailbox()
        assert len(mailbox_items) == 3

        done_ev = [e for e in events if isinstance(e, DoneEvent)][0]
        assert "alpha.py is now updated" in done_ev.final_text
    finally:
        await storage.close()


async def test_command_sandbox_env_sanitization_and_timeout_tree_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FORGE_API_KEY", "sk-secret-forge-key")
    monkeypatch.setenv("CUSTOM_SECRET_TOKEN", "tok-secret-123")

    sanitized = build_sanitized_env()
    assert "FORGE_API_KEY" not in sanitized
    assert "CUSTOM_SECRET_TOKEN" not in sanitized
    assert sanitized["PYTHONDONTWRITEBYTECODE"] == "1"

    sandbox = CommandSandbox(SandboxConfig(mode="auto", memory_limit_mb=512, max_processes=32))
    expected_backend = "windows_job" if sys.platform == "win32" else "posix_rlimit"
    assert sandbox.resolved_backend() == expected_backend

    # Verify child process cannot observe stripped secrets.
    py_exe = f'"{sys.executable}"'
    res_env = await sandbox.execute(
        f'{py_exe} -c "import os; print(os.environ.get(\'FORGE_API_KEY\', \'MISSING\'))"',
        tmp_path,
        timeout_sec=10.0,
    )
    assert res_env.timed_out is False
    assert res_env.exit_code == 0
    assert res_env.stdout == "MISSING"

    # Verify timeout terminates the entire process tree promptly without waiting out a 5s sleep.
    res_timeout = await sandbox.execute(
        f'{py_exe} -c "import time; time.sleep(5)"',
        tmp_path,
        timeout_sec=0.6,
    )
    assert res_timeout.timed_out is True
    assert res_timeout.duration_ms < 3500


def test_command_sandbox_docker_hardened_args(tmp_path: Path) -> None:
    sandbox = CommandSandbox(
        SandboxConfig(
            mode="docker",
            memory_limit_mb=512,
            max_processes=32,
            docker_image="python:3.12-slim",
            docker_network_none=True,
            docker_cpus=1.5,
        )
    )
    assert sandbox.resolved_backend() == "docker"

    args = sandbox.build_docker_args("pytest -q", tmp_path, "forge-sbx-test")
    assert args[:5] == ["docker", "run", "--rm", "--name", "forge-sbx-test"]
    assert "--memory=512m" in args
    assert "--memory-swap=512m" in args
    assert "--cpus=1.5" in args
    assert "--pids-limit=32" in args
    assert "--read-only" in args
    assert "--cap-drop=ALL" in args
    assert "--security-opt=no-new-privileges:true" in args
    assert "--network=none" in args
    assert args[-4:] == ["python:3.12-slim", "sh", "-c", "pytest -q"]
