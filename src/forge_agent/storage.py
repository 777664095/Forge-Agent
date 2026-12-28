from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite
from pydantic import BaseModel


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionRecord(BaseModel):
    id: str
    workspace_root: str
    title: str
    head_message_id: str | None = None
    created_at: str
    updated_at: str


class MessageCheckpoint(BaseModel):
    id: str
    parent_id: str | None = None
    role: str
    content_preview: str
    tool_calls_count: int = 0
    has_file_snapshots: bool = False
    created_at: str


class ToolExecutionRecord(BaseModel):
    id: str
    session_id: str
    tool_call_id: str
    tool_name: str
    args_json: str
    status: str
    duration_ms: int
    output_preview: str
    created_at: str


class SQLiteStorage:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")

        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                workspace_root TEXT NOT NULL,
                title TEXT NOT NULL,
                head_message_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                parent_id TEXT,
                role TEXT NOT NULL,
                content TEXT,
                tool_calls_json TEXT,
                tool_call_id TEXT,
                token_usage_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session_created
                ON messages(session_id, created_at);

            CREATE TABLE IF NOT EXISTS tool_executions (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                tool_call_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                args_json TEXT NOT NULL,
                status TEXT NOT NULL,
                duration_ms INTEGER NOT NULL,
                output_preview TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_tool_exec_session_created
                ON tool_executions(session_id, created_at);
            """
        )

        # Backfill head_message_id column transparently for databases created by earlier versions.
        cursor = await self._conn.execute("PRAGMA table_info(sessions)")
        cols = {str(row["name"]) for row in await cursor.fetchall()}
        if "head_message_id" not in cols:
            await self._conn.execute("ALTER TABLE sessions ADD COLUMN head_message_id TEXT")
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteStorage is not initialized")
        return self._conn

    async def create_session(
        self,
        workspace_root: Path | str,
        title: str = "New Session",
        session_id: str | None = None,
    ) -> SessionRecord:
        sid = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        ws = str(Path(workspace_root).resolve())
        await self.conn.execute(
            """
            INSERT INTO sessions (id, workspace_root, title, head_message_id, created_at, updated_at)
            VALUES (?, ?, ?, NULL, ?, ?)
            """,
            (sid, ws, title, now, now),
        )
        await self.conn.commit()
        return SessionRecord(
            id=sid,
            workspace_root=ws,
            title=title,
            head_message_id=None,
            created_at=now,
            updated_at=now,
        )

    async def get_session(self, session_id: str) -> SessionRecord | None:
        cursor = await self.conn.execute(
            """
            SELECT id, workspace_root, title, head_message_id, created_at, updated_at
            FROM sessions
            WHERE id = ?
            """,
            (session_id,),
        )
        row = await cursor.fetchone()
        return SessionRecord(**dict(row)) if row is not None else None

    async def list_sessions(self, limit: int = 20) -> list[SessionRecord]:
        cursor = await self.conn.execute(
            """
            SELECT id, workspace_root, title, head_message_id, created_at, updated_at
            FROM sessions
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [SessionRecord(**dict(r)) for r in await cursor.fetchall()]

    async def append_message(
        self,
        session_id: str,
        role: str,
        content: str | None = None,
        *,
        parent_id: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        token_usage: dict[str, int] | None = None,
    ) -> str:
        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        now = _utc_now()

        if parent_id is None:
            sess = await self.get_session(session_id)
            if sess is not None and sess.head_message_id is not None:
                parent_id = sess.head_message_id
            else:
                cursor = await self.conn.execute(
                    "SELECT id FROM messages WHERE session_id = ? ORDER BY rowid DESC LIMIT 1",
                    (session_id,),
                )
                prev = await cursor.fetchone()
                if prev is not None:
                    parent_id = str(prev["id"])

        await self.conn.execute(
            """
            INSERT INTO messages (
                id, session_id, parent_id, role, content,
                tool_calls_json, tool_call_id, token_usage_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg_id,
                session_id,
                parent_id,
                role,
                content,
                json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None,
                tool_call_id,
                json.dumps(token_usage, ensure_ascii=False) if token_usage else None,
                now,
            ),
        )
        await self.conn.execute(
            "UPDATE sessions SET head_message_id = ?, updated_at = ? WHERE id = ?",
            (msg_id, now, session_id),
        )
        await self.conn.commit()
        return msg_id

    async def _load_all_session_rows(self, session_id: str) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            """
            SELECT id, parent_id, role, content, tool_calls_json, tool_call_id, token_usage_json, created_at
            FROM messages
            WHERE session_id = ?
            ORDER BY rowid ASC
            """,
            (session_id,),
        )
        return [dict(r) for r in await cursor.fetchall()]

    async def get_lineage_to_message(
        self, session_id: str, tip_message_id: str
    ) -> list[dict[str, Any]]:
        all_rows = await self._load_all_session_rows(session_id)
        by_id = {str(r["id"]): r for r in all_rows}
        if tip_message_id not in by_id:
            raise ValueError(f"Message `{tip_message_id}` does not exist in session `{session_id}`")

        chain: list[dict[str, Any]] = []
        visited: set[str] = set()
        cur_id: str | None = tip_message_id
        while cur_id is not None and cur_id not in visited:
            visited.add(cur_id)
            row = by_id.get(cur_id)
            if row is None:
                break
            chain.append(row)
            cur_id = row["parent_id"]
        chain.reverse()
        return chain

    async def get_active_lineage_rows(self, session_id: str) -> list[dict[str, Any]]:
        sess = await self.get_session(session_id)
        if sess is None:
            return []
        all_rows = await self._load_all_session_rows(session_id)
        if not all_rows:
            return []
        if sess.head_message_id is None:
            return all_rows
        return await self.get_lineage_to_message(session_id, sess.head_message_id)

    async def load_openai_messages(self, session_id: str) -> list[dict[str, Any]]:
        rows = await self.get_active_lineage_rows(session_id)
        messages: list[dict[str, Any]] = []
        for row in rows:
            msg: dict[str, Any] = {"role": row["role"]}
            if row["content"] is not None:
                msg["content"] = row["content"]
            elif row["role"] == "assistant" and not row["tool_calls_json"]:
                msg["content"] = ""
            if row["tool_calls_json"]:
                msg["tool_calls"] = json.loads(row["tool_calls_json"])
            if row["tool_call_id"]:
                msg["tool_call_id"] = row["tool_call_id"]
            messages.append(msg)
        return messages

    async def list_message_checkpoints(
        self,
        session_id: str,
        *,
        snapshot_message_ids: set[str] | None = None,
    ) -> list[MessageCheckpoint]:
        rows = await self.get_active_lineage_rows(session_id)
        snap_ids = snapshot_message_ids or set()
        checkpoints: list[MessageCheckpoint] = []
        for row in rows:
            tc_list = json.loads(row["tool_calls_json"]) if row["tool_calls_json"] else []
            raw_content = str(row["content"] or "").replace("\n", " ").strip()
            if not raw_content and tc_list:
                names = ", ".join(tc.get("function", {}).get("name", "?") for tc in tc_list)
                raw_content = f"[tool_calls: {names}]"
            checkpoints.append(
                MessageCheckpoint(
                    id=str(row["id"]),
                    parent_id=row["parent_id"],
                    role=str(row["role"]),
                    content_preview=raw_content[:100],
                    tool_calls_count=len(tc_list),
                    has_file_snapshots=str(row["id"]) in snap_ids,
                    created_at=str(row["created_at"]),
                )
            )
        return checkpoints

    async def rewind_session(self, session_id: str, target_message_id: str) -> list[str]:
        lineage = await self.get_active_lineage_rows(session_id)
        ids = [str(r["id"]) for r in lineage]
        if target_message_id not in ids:
            raise ValueError(
                f"Target message `{target_message_id}` is not on the active branch of session `{session_id}`"
            )

        target_idx = ids.index(target_message_id)
        abandoned_ids = ids[target_idx + 1 :]
        now = _utc_now()
        await self.conn.execute(
            "UPDATE sessions SET head_message_id = ?, updated_at = ? WHERE id = ?",
            (target_message_id, now, session_id),
        )
        await self.conn.commit()
        return abandoned_ids

    async def fork_session(
        self,
        source_session_id: str,
        from_message_id: str,
        *,
        title: str | None = None,
    ) -> SessionRecord:
        src = await self.get_session(source_session_id)
        if src is None:
            raise ValueError(f"Source session `{source_session_id}` not found")

        lineage = await self.get_lineage_to_message(source_session_id, from_message_id)
        fork_title = title or f"{src.title} (fork)"
        new_sess = await self.create_session(src.workspace_root, title=fork_title)

        prev_new_id: str | None = None
        for row in lineage:
            new_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            await self.conn.execute(
                """
                INSERT INTO messages (
                    id, session_id, parent_id, role, content,
                    tool_calls_json, tool_call_id, token_usage_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_msg_id,
                    new_sess.id,
                    prev_new_id,
                    row["role"],
                    row["content"],
                    row["tool_calls_json"],
                    row["tool_call_id"],
                    row["token_usage_json"],
                    row["created_at"],
                ),
            )
            prev_new_id = new_msg_id

        now = _utc_now()
        await self.conn.execute(
            "UPDATE sessions SET head_message_id = ?, updated_at = ? WHERE id = ?",
            (prev_new_id, now, new_sess.id),
        )
        await self.conn.commit()
        return SessionRecord(
            id=new_sess.id,
            workspace_root=new_sess.workspace_root,
            title=new_sess.title,
            head_message_id=prev_new_id,
            created_at=new_sess.created_at,
            updated_at=now,
        )

    async def record_tool_execution(
        self,
        *,
        session_id: str,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        status: str,
        duration_ms: int,
        output_preview: str,
    ) -> str:
        rec_id = f"texec_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        await self.conn.execute(
            """
            INSERT INTO tool_executions (
                id, session_id, tool_call_id, tool_name,
                args_json, status, duration_ms, output_preview, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec_id,
                session_id,
                tool_call_id,
                tool_name,
                json.dumps(arguments, ensure_ascii=False),
                status,
                duration_ms,
                output_preview[:2000],
                now,
            ),
        )
        await self.conn.commit()
        return rec_id

    async def list_tool_executions(self, session_id: str) -> list[ToolExecutionRecord]:
        cursor = await self.conn.execute(
            """
            SELECT id, session_id, tool_call_id, tool_name, args_json,
                   status, duration_ms, output_preview, created_at
            FROM tool_executions
            WHERE session_id = ?
            ORDER BY rowid ASC
            """,
            (session_id,),
        )
        return [ToolExecutionRecord(**dict(r)) for r in await cursor.fetchall()]
