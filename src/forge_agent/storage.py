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
    created_at: str
    updated_at: str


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
            "INSERT INTO sessions (id, workspace_root, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (sid, ws, title, now, now),
        )
        await self.conn.commit()
        return SessionRecord(id=sid, workspace_root=ws, title=title, created_at=now, updated_at=now)

    async def get_session(self, session_id: str) -> SessionRecord | None:
        cursor = await self.conn.execute(
            "SELECT id, workspace_root, title, created_at, updated_at FROM sessions WHERE id = ?",
            (session_id,),
        )
        row = await cursor.fetchone()
        return SessionRecord(**dict(row)) if row is not None else None

    async def list_sessions(self, limit: int = 20) -> list[SessionRecord]:
        cursor = await self.conn.execute(
            "SELECT id, workspace_root, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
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
            cursor = await self.conn.execute(
                "SELECT id FROM messages WHERE session_id = ? ORDER BY rowid DESC LIMIT 1",
                (session_id,),
            )
            prev = await cursor.fetchone()
            if prev is not None:
                parent_id = prev["id"]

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
        await self.conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        await self.conn.commit()
        return msg_id

    async def load_openai_messages(self, session_id: str) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            "SELECT role, content, tool_calls_json, tool_call_id FROM messages WHERE session_id = ? ORDER BY rowid ASC",
            (session_id,),
        )
        messages: list[dict[str, Any]] = []
        for row in await cursor.fetchall():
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
