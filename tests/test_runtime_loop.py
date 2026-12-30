from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import httpx
from openai import APIConnectionError

from forge_agent.events import (
    ApprovalDecision,
    ApprovalRequestEvent,
    DoneEvent,
    TextDeltaEvent,
    ToolEndEvent,
)
from forge_agent.runtime import AgentRuntime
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


class _FakeAsyncOpenAI:
    def __init__(self, turns: list[list[Any]]) -> None:
        self._turns = turns
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> AsyncIterator[Any]:
        idx = len(self.calls)
        self.calls.append(kwargs)
        chunks = self._turns[idx]

        async def _gen() -> AsyncIterator[Any]:
            for ch in chunks:
                yield ch

        return _gen()


async def test_runtime_streaming_tool_approval_and_persistence(tmp_path: Path) -> None:
    target = tmp_path / "hello.txt"
    target.write_text("line1: original\n", encoding="utf-8")

    storage = SQLiteStorage(tmp_path / "test.db")
    await storage.initialize()
    try:
        sess = await storage.create_session(tmp_path, title="mock-e2e")
        registry = ToolRegistry()
        register_workspace_tools(registry, tmp_path)

        turn1 = [
            _make_chunk(tool_calls=[_make_tc_delta(0, call_id="call_r1", name="read_file", arguments='{"path":')]),
            _make_chunk(tool_calls=[_make_tc_delta(0, arguments=' "hello.txt"}')]),
            _make_chunk(usage=(100, 20)),
        ]
        turn2 = [
            _make_chunk(
                tool_calls=[
                    _make_tc_delta(
                        0,
                        call_id="call_e1",
                        name="edit_file",
                        arguments='{"path": "hello.txt", "old_text": "original", "new_text": "modified"}',
                    )
                ]
            ),
            _make_chunk(usage=(150, 30)),
        ]
        turn3 = [
            _make_chunk(content="Understood, skipped editing "),
            _make_chunk(content="hello.txt."),
            _make_chunk(usage=(200, 15)),
        ]

        fake_client = _FakeAsyncOpenAI([turn1, turn2, turn3])
        runtime = AgentRuntime(
            client=fake_client,  # type: ignore[arg-type]
            model="mock-model",
            storage=storage,
            registry=registry,
            workspace_root=tmp_path,
            max_steps=5,
            reasoning_effort="high",
        )

        approval_seen: list[ApprovalRequestEvent] = []

        async def reject_edit(req: ApprovalRequestEvent) -> ApprovalDecision:
            approval_seen.append(req)
            return ApprovalDecision(approved=False, feedback="Keep hello.txt unchanged")

        events = [
            ev
            async for ev in runtime.run_turn(
                sess.id, "Read and edit hello.txt", approval_handler=reject_edit
            )
        ]

        assert len(approval_seen) == 1
        assert fake_client.calls[0]["reasoning_effort"] == "high"
        assert approval_seen[0].tool_name == "edit_file"
        assert "+line1: modified" in approval_seen[0].preview
        assert target.read_text(encoding="utf-8") == "line1: original\n"

        tool_ends = [e for e in events if isinstance(e, ToolEndEvent)]
        assert [e.status for e in tool_ends] == ["success", "rejected"]
        deltas = "".join(e.delta for e in events if isinstance(e, TextDeltaEvent))
        assert "skipped editing hello.txt" in deltas
        done_ev = [e for e in events if isinstance(e, DoneEvent)][0]
        assert done_ev.total_steps == 3
        assert done_ev.prompt_tokens == 450
        assert done_ev.completion_tokens == 65

        saved_msgs = await storage.load_openai_messages(sess.id)
        assert [m["role"] for m in saved_msgs] == [
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "assistant",
        ]
        exec_logs = await storage.list_tool_executions(sess.id)
        assert [r.tool_name for r in exec_logs] == ["read_file", "edit_file"]
    finally:
        await storage.close()


async def test_runtime_retries_mid_stream_connection_drop(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    target.write_text("hello world\n", encoding="utf-8")

    storage = SQLiteStorage(tmp_path / "retry.db")
    await storage.initialize()
    try:
        sess = await storage.create_session(tmp_path, title="stream-retry")
        registry = ToolRegistry()
        register_workspace_tools(registry, tmp_path)

        attempts = {"count": 0}

        class _FlakyStreamClient:
            def __init__(self) -> None:
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs: Any) -> AsyncIterator[Any]:
                attempts["count"] += 1
                current = attempts["count"]

                async def _gen() -> AsyncIterator[Any]:
                    if current == 1:
                        # Emit partial tool call fragment then drop connection mid-stream.
                        yield _make_chunk(
                            tool_calls=[
                                _make_tc_delta(0, call_id="call_drop", name="read_file", arguments='{"pa')
                            ]
                        )
                        raise APIConnectionError(
                            request=httpx.Request("POST", "https://api.example.com/v1/chat/completions")
                        )
                    if current == 2:
                        yield _make_chunk(
                            tool_calls=[
                                _make_tc_delta(
                                    0,
                                    call_id="call_ok",
                                    name="read_file",
                                    arguments='{"path": "note.txt"}',
                                )
                            ]
                        )
                        yield _make_chunk(usage=(60, 15))
                        return
                    yield _make_chunk(content="Read note.txt successfully after retry.")
                    yield _make_chunk(usage=(90, 10))

                return _gen()

        runtime = AgentRuntime(
            client=_FlakyStreamClient(),  # type: ignore[arg-type]
            model="mock-model",
            storage=storage,
            registry=registry,
            workspace_root=tmp_path,
            max_steps=4,
            max_stream_retries=2,
            retry_backoff_seconds=0.01,
        )

        events = [ev async for ev in runtime.run_turn(sess.id, "Read note.txt")]
        assert attempts["count"] == 3
        tool_ends = [e for e in events if isinstance(e, ToolEndEvent)]
        assert len(tool_ends) == 1
        assert tool_ends[0].status == "success"
        done_ev = [e for e in events if isinstance(e, DoneEvent)][0]
        assert done_ev.total_steps == 2
        assert "after retry" in done_ev.final_text
    finally:
        await storage.close()
