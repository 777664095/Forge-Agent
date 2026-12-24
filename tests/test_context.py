from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

from forge_agent.context import (
    ContextManager,
    OutputOffloader,
    TokenEstimator,
    prune_stale_tool_outputs,
    split_atomic_units,
    validate_message_sequence,
)
from forge_agent.events import ContextCompactedEvent, DoneEvent
from forge_agent.runtime import AgentRuntime
from forge_agent.storage import SQLiteStorage
from forge_agent.tools import PermissionLevel, ToolRegistry, register_workspace_tools


def test_token_estimator_and_calibration() -> None:
    est = TokenEstimator()
    msgs = [{"role": "user", "content": "a" * 400}]
    initial = est.estimate_payload(msgs)
    assert initial >= 100

    est.calibrate(estimated_tokens=100, actual_prompt_tokens=150)
    assert est.scale > 1.0
    assert est.estimate_payload(msgs) > initial


async def test_output_offloader_integrates_with_read_file(tmp_path: Path) -> None:
    offloader = OutputOffloader(tmp_path, threshold_chars=500)
    raw = "\n".join(f"log line {i:03d}: payload data" for i in range(1, 80))

    result = offloader.offload_if_large("call_abc-123", raw)
    assert "[OFFLOADED_OUTPUT]" in result
    assert ".forge_data/scratch/call_abc-123.txt" in result
    assert (tmp_path / ".forge_data/scratch/call_abc-123.txt").read_text(encoding="utf-8") == raw

    registry = ToolRegistry()
    register_workspace_tools(registry, tmp_path)
    st, page = await registry.execute_validated(
        "read_file",
        {"path": ".forge_data/scratch/call_abc-123.txt", "start_line": 40, "end_line": 45},
    )
    assert st == "success"
    assert "0040 | log line 040" in page
    assert "0045 | log line 045" in page


def test_split_atomic_units_and_prune_preserves_protocol() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Investigate logs"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "grep_search", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "X" * 1200},
        {"role": "tool", "tool_call_id": "c2", "content": "Y" * 1200},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c3", "content": "Z" * 1200},
    ]

    units = split_atomic_units(messages)
    assert [u.kind for u in units] == ["user", "assistant_tool_round", "assistant_tool_round"]
    assert len(units[1].messages) == 3

    pruned_units, count = prune_stale_tool_outputs(units, keep_recent_units=1, min_prune_chars=500)
    assert count == 2
    flat = [m for u in pruned_units for m in u.messages]
    assert validate_message_sequence(flat) == []
    assert "[ARCHIVED_TOOL_OUTPUT]" in flat[2]["content"]
    assert "[ARCHIVED_TOOL_OUTPUT]" in flat[3]["content"]
    # Recent unit remains untouched.
    assert flat[5]["content"] == "Z" * 1200


async def test_rolling_summarization_and_fallback(tmp_path: Path) -> None:
    cm = ContextManager(
        tmp_path,
        token_budget=600,
        trigger_ratio=0.5,
        keep_recent_units=2,
    )

    messages: list[dict[str, Any]] = [{"role": "system", "content": "System prompt"}]
    for i in range(6):
        messages.append({"role": "user", "content": f"Turn {i} question: " + ("detail " * 40)})
        messages.append({"role": "assistant", "content": f"Turn {i} answer: " + ("result " * 40)})

    class _FakeSummarizerClient:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs: Any) -> Any:
            if self.fail:
                raise RuntimeError("upstream unavailable")
            msg = SimpleNamespace(content="## Current Goal\n- Test compaction\n## Pending Todos\n- Finish")
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    res = await cm.prepare_messages(
        messages,
        client=_FakeSummarizerClient(fail=False),  # type: ignore[arg-type]
        model="mock-model",
    )
    assert res.strategy == "summarize"
    assert res.after_tokens < res.before_tokens
    assert validate_message_sequence(res.messages) == []
    assert res.messages[0]["role"] == "system"
    assert "<context_summary>" in res.messages[1]["content"]
    # Bridge message prevents consecutive user->user roles when recent tail starts with user.
    assert res.messages[2]["role"] == "assistant"
    assert res.messages[3]["role"] == "user"

    res_fallback = await cm.prepare_messages(
        messages,
        client=_FakeSummarizerClient(fail=True),  # type: ignore[arg-type]
        model="mock-model",
    )
    assert res_fallback.strategy == "summarize"
    assert validate_message_sequence(res_fallback.messages) == []
    assert "## Current Goal" in res_fallback.messages[1]["content"]


async def test_runtime_offload_and_compaction_e2e(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "ctx.db")
    await storage.initialize()
    try:
        sess = await storage.create_session(tmp_path, title="ctx-e2e")
        registry = ToolRegistry()

        @registry.register(name="dump_log", permission=PermissionLevel.READ_ONLY)
        def dump_log(tag: str) -> str:
            """Return a large synthetic log blob."""
            return f"TAG={tag}\n" + ("entry=0123456789abcdef\n" * 200)

        def _chunk(
            *,
            content: str | None = None,
            tool_calls: list[Any] | None = None,
            usage: tuple[int, int] | None = None,
        ) -> Any:
            delta = SimpleNamespace(content=content, tool_calls=tool_calls)
            choices = [SimpleNamespace(delta=delta)] if (content is not None or tool_calls is not None) else []
            u = SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]) if usage else None
            return SimpleNamespace(choices=choices, usage=u)

        def _tc(idx: int, cid: str, name: str, args: str) -> Any:
            return SimpleNamespace(index=idx, id=cid, function=SimpleNamespace(name=name, arguments=args))

        stream_turns = [
            [_chunk(tool_calls=[_tc(0, "c1", "dump_log", '{"tag": "t1"}')]), _chunk(usage=(200, 15))],
            [_chunk(tool_calls=[_tc(0, "c2", "dump_log", '{"tag": "t2"}')]), _chunk(usage=(500, 15))],
            [_chunk(tool_calls=[_tc(0, "c3", "dump_log", '{"tag": "t3"}')]), _chunk(usage=(700, 15))],
            [_chunk(content="All logs inspected."), _chunk(usage=(400, 10))],
        ]

        recorded_requests: list[list[dict[str, Any]]] = []

        class _MockClient:
            def __init__(self) -> None:
                self.stream_idx = 0
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs: Any) -> Any:
                if not kwargs.get("stream"):
                    msg = SimpleNamespace(content="## Current Goal\n- Inspect logs\n## Pending Todos\n- Summarize")
                    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

                msgs = kwargs["messages"]
                recorded_requests.append(list(msgs))
                # Every outgoing LLM request must satisfy strict OpenAI message pairing.
                assert validate_message_sequence(msgs) == []

                chunks = stream_turns[self.stream_idx]
                self.stream_idx += 1

                async def _gen() -> AsyncIterator[Any]:
                    for ch in chunks:
                        yield ch

                return _gen()

        cm = ContextManager(
            tmp_path,
            token_budget=900,
            trigger_ratio=0.6,
            offload_threshold_chars=800,
            keep_recent_units=2,
        )
        runtime = AgentRuntime(
            client=_MockClient(),  # type: ignore[arg-type]
            model="mock-model",
            storage=storage,
            registry=registry,
            workspace_root=tmp_path,
            max_steps=6,
            context_manager=cm,
        )

        events = [ev async for ev in runtime.run_turn(sess.id, "Inspect logs t1, t2, t3")]
        assert (tmp_path / ".forge_data/scratch/c1.txt").exists()
        assert any(isinstance(e, ContextCompactedEvent) for e in events)
        done = [e for e in events if isinstance(e, DoneEvent)][0]
        assert "All logs inspected." in done.final_text
        assert len(recorded_requests) == 4
    finally:
        await storage.close()
