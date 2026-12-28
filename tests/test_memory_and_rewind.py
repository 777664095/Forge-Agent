from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

from forge_agent.events import ApprovalDecision, ApprovalRequestEvent, DoneEvent
from forge_agent.memory import MemoryStore, register_memory_tools
from forge_agent.runtime import AgentRuntime
from forge_agent.snapshots import SnapshotManager, rewind_session_with_snapshots
from forge_agent.storage import SQLiteStorage
from forge_agent.tools import ToolRegistry, register_workspace_tools


async def test_fts5_memory_upsert_dedup_and_rerank(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "mem.db")
    await storage.initialize()
    try:
        store = MemoryStore(storage.conn, tmp_path)
        await store.initialize()

        m1 = await store.upsert(
            category="command",
            fact_key="test_cmd",
            content="Run tests with uv run pytest -v",
            confidence=0.6,
        )
        assert m1.evidence_count == 1

        # Upserting same (workspace, category, fact_key) updates content and increments evidence_count.
        m1_updated = await store.upsert(
            category="command",
            fact_key="test_cmd",
            content="Always run tests with uv run pytest -v in repo root",
            confidence=0.95,
        )
        assert m1_updated.id == m1.id
        assert m1_updated.evidence_count == 2
        assert m1_updated.confidence == 0.95

        await store.upsert(
            category="convention",
            fact_key="linter",
            content="Use pytest fixtures for temporary files",
            confidence=0.5,
        )

        # Punctuation / FTS5 operators in query must be sanitized safely.
        hits = await store.search('pytest: "test_cmd" (uv)!', limit=5)
        assert len(hits) >= 2
        assert hits[0].fact_key == "test_cmd"
        assert hits[0].score >= hits[1].score
    finally:
        await storage.close()


async def test_memory_tools_and_cross_session_recall(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "cross.db")
    await storage.initialize()
    try:
        store = MemoryStore(storage.conn, tmp_path)
        await store.initialize()

        registry = ToolRegistry()
        register_memory_tools(registry, store)

        def _chunk(content: str | None = None, tool_calls: list[Any] | None = None) -> Any:
            delta = SimpleNamespace(content=content, tool_calls=tool_calls)
            return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)

        def _tc(cid: str, name: str, args: str) -> Any:
            return SimpleNamespace(index=0, id=cid, function=SimpleNamespace(name=name, arguments=args))

        captured_system_prompts: list[str] = []
        turns = [
            [
                _chunk(
                    tool_calls=[
                        _tc(
                            "c1",
                            "save_memory",
                            '{"category": "preference", "fact_key": "http_lib", "content": "Prefer httpx AsyncClient over requests"}',
                        )
                    ]
                )
            ],
            [_chunk(content="Saved your preference.")],
            [_chunk(content="Using httpx AsyncClient as preferred.")],
        ]

        class _MockClient:
            def __init__(self) -> None:
                self.i = 0
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            async def _create(self, **kwargs: Any) -> AsyncIterator[Any]:
                captured_system_prompts.append(kwargs["messages"][0]["content"])
                chunks = turns[self.i]
                self.i += 1

                async def _gen() -> AsyncIterator[Any]:
                    for ch in chunks:
                        yield ch

                return _gen()

        runtime = AgentRuntime(
            client=_MockClient(),  # type: ignore[arg-type]
            model="mock",
            storage=storage,
            registry=registry,
            workspace_root=tmp_path,
            memory_store=store,
        )

        sess_a = await storage.create_session(tmp_path, title="Session A")
        _ = [ev async for ev in runtime.run_turn(sess_a.id, "Remember I prefer httpx AsyncClient")]

        # Start a brand-new Session B and verify automatic prompt injection of saved memory.
        sess_b = await storage.create_session(tmp_path, title="Session B")
        events_b = [ev async for ev in runtime.run_turn(sess_b.id, "Write an async httpx client")]
        assert any(isinstance(e, DoneEvent) for e in events_b)
        assert "<project_memory>" in captured_system_prompts[-1]
        assert "Prefer httpx AsyncClient over requests" in captured_system_prompts[-1]
    finally:
        await storage.close()


async def test_rewind_restores_multi_edited_and_deletes_created_files(tmp_path: Path) -> None:
    app_file = tmp_path / "app.py"
    app_file.write_text("VALUE = 0\n", encoding="utf-8")

    storage = SQLiteStorage(tmp_path / "rewind.db")
    await storage.initialize()
    try:
        snapshots = SnapshotManager(storage.conn, tmp_path)
        await snapshots.initialize()

        registry = ToolRegistry()
        register_workspace_tools(registry, tmp_path, on_before_edit=snapshots.capture_before_edit)

        def _chunk(content: str | None = None, tool_calls: list[Any] | None = None) -> Any:
            delta = SimpleNamespace(content=content, tool_calls=tool_calls)
            return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)

        def _tc(idx: int, cid: str, name: str, args: str) -> Any:
            return SimpleNamespace(index=idx, id=cid, function=SimpleNamespace(name=name, arguments=args))

        turns = [
            # Turn 1: app.py 0 -> 1
            [_chunk(tool_calls=[_tc(0, "c1", "edit_file", '{"path": "app.py", "old_text": "VALUE = 0", "new_text": "VALUE = 1"}')])],
            [_chunk(content="Updated VALUE to 1.")],
            # Turn 2: app.py 1 -> 2 and create extra.py
            [
                _chunk(
                    tool_calls=[
                        _tc(0, "c2", "edit_file", '{"path": "app.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"}'),
                        _tc(1, "c3", "edit_file", '{"path": "extra.py", "old_text": "", "new_text": "EXTRA = True\\n"}'),
                    ]
                )
            ],
            [_chunk(content="Updated VALUE to 2 and created extra.py.")],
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

        async def approve_all(req: ApprovalRequestEvent) -> ApprovalDecision:
            return ApprovalDecision(approved=True)

        runtime = AgentRuntime(
            client=_MockClient(),  # type: ignore[arg-type]
            model="mock",
            storage=storage,
            registry=registry,
            workspace_root=tmp_path,
        )

        sess = await storage.create_session(tmp_path, title="Rewind Test")
        _ = [ev async for ev in runtime.run_turn(sess.id, "Set VALUE to 1", approval_handler=approve_all)]
        assert app_file.read_text(encoding="utf-8") == "VALUE = 1\n"

        cps_after_turn1 = await storage.list_message_checkpoints(
            sess.id, snapshot_message_ids=await snapshots.list_snapshot_message_ids(sess.id)
        )
        turn1_user_id = cps_after_turn1[0].id
        turn1_final_id = cps_after_turn1[-1].id
        assert any(cp.has_file_snapshots for cp in cps_after_turn1)

        _ = [ev async for ev in runtime.run_turn(sess.id, "Set VALUE to 2 and create extra.py", approval_handler=approve_all)]
        assert app_file.read_text(encoding="utf-8") == "VALUE = 2\n"
        assert (tmp_path / "extra.py").exists()

        # Rewind back to end of Turn 1: app.py -> 1, extra.py deleted.
        res1 = await rewind_session_with_snapshots(storage, snapshots, sess.id, turn1_final_id)
        assert res1.rolled_back_messages > 0
        assert "app.py" in res1.restored_files
        assert "extra.py" in res1.deleted_files
        assert app_file.read_text(encoding="utf-8") == "VALUE = 1\n"
        assert not (tmp_path / "extra.py").exists()

        # Rewind further back to Turn 1 initial user message: app.py -> 0.
        res2 = await rewind_session_with_snapshots(storage, snapshots, sess.id, turn1_user_id)
        assert "app.py" in res2.restored_files
        assert app_file.read_text(encoding="utf-8") == "VALUE = 0\n"
        remaining_msgs = await storage.load_openai_messages(sess.id)
        assert len(remaining_msgs) == 1
        assert remaining_msgs[0]["role"] == "user"
    finally:
        await storage.close()


async def test_fork_session_creates_isolated_branch(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "fork.db")
    await storage.initialize()
    try:
        sess = await storage.create_session(tmp_path, title="Main")
        m1 = await storage.append_message(sess.id, "user", "Step 1")
        m2 = await storage.append_message(sess.id, "assistant", "Reply 1")
        await storage.append_message(sess.id, "user", "Main branch step 2")

        forked = await storage.fork_session(sess.id, m2, title="Experiment")
        await storage.append_message(forked.id, "user", "Fork branch step 2")

        main_msgs = await storage.load_openai_messages(sess.id)
        fork_msgs = await storage.load_openai_messages(forked.id)

        assert [m["content"] for m in main_msgs] == ["Step 1", "Reply 1", "Main branch step 2"]
        assert [m["content"] for m in fork_msgs] == ["Step 1", "Reply 1", "Fork branch step 2"]
        assert m1 != forked.head_message_id
    finally:
        await storage.close()
