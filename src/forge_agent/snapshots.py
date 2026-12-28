from __future__ import annotations

import shutil
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import aiosqlite
from pydantic import BaseModel, Field


@dataclass(frozen=True)
class ActiveEditContext:
    session_id: str
    anchor_message_id: str
    tool_call_id: str


_ACTIVE_EDIT_CTX: ContextVar[ActiveEditContext | None] = ContextVar(
    "forge_active_edit_ctx", default=None
)


@contextmanager
def active_edit_context(
    session_id: str, anchor_message_id: str, tool_call_id: str
) -> Iterator[None]:
    token = _ACTIVE_EDIT_CTX.set(
        ActiveEditContext(
            session_id=session_id,
            anchor_message_id=anchor_message_id,
            tool_call_id=tool_call_id,
        )
    )
    try:
        yield
    finally:
        _ACTIVE_EDIT_CTX.reset(token)


def get_active_edit_context() -> ActiveEditContext | None:
    return _ACTIVE_EDIT_CTX.get()


class FileSnapshotRecord(BaseModel):
    id: str
    session_id: str
    anchor_message_id: str
    tool_call_id: str
    rel_path: str
    existed_before: bool
    backup_path: str | None = None
    created_at: str


class RewindResult(BaseModel):
    session_id: str
    target_message_id: str
    rolled_back_messages: int
    restored_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)


class SnapshotManager:
    def __init__(
        self,
        conn: aiosqlite.Connection,
        workspace_root: Path,
        *,
        snapshot_rel_dir: str = ".forge_data/snapshots",
    ) -> None:
        self._conn = conn
        self.workspace_root = workspace_root.resolve()
        self.snapshot_dir = (self.workspace_root / snapshot_rel_dir).resolve()

    async def initialize(self) -> None:
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS file_snapshots (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                anchor_message_id TEXT NOT NULL,
                tool_call_id TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                existed_before INTEGER NOT NULL,
                backup_path TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_snapshots_session_anchor
                ON file_snapshots(session_id, anchor_message_id);
            """
        )
        await self._conn.commit()

    async def capture_before_edit(self, target_file: Path) -> FileSnapshotRecord | None:
        ctx = get_active_edit_context()
        if ctx is None:
            return None

        resolved = target_file.resolve()
        if not resolved.is_relative_to(self.workspace_root):
            return None

        rel_path = resolved.relative_to(self.workspace_root).as_posix()
        snap_id = f"snap_{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc).isoformat()
        existed = resolved.exists() and resolved.is_file()
        backup_rel: str | None = None

        if existed:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            backup_abs = self.snapshot_dir / f"{snap_id}.bak"
            shutil.copy2(resolved, backup_abs)
            backup_rel = backup_abs.relative_to(self.workspace_root).as_posix()

        await self._conn.execute(
            """
            INSERT INTO file_snapshots (
                id, session_id, anchor_message_id, tool_call_id,
                rel_path, existed_before, backup_path, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snap_id,
                ctx.session_id,
                ctx.anchor_message_id,
                ctx.tool_call_id,
                rel_path,
                1 if existed else 0,
                backup_rel,
                now,
            ),
        )
        await self._conn.commit()
        return FileSnapshotRecord(
            id=snap_id,
            session_id=ctx.session_id,
            anchor_message_id=ctx.anchor_message_id,
            tool_call_id=ctx.tool_call_id,
            rel_path=rel_path,
            existed_before=existed,
            backup_path=backup_rel,
            created_at=now,
        )

    async def restore_for_messages(
        self, session_id: str, abandoned_message_ids: list[str]
    ) -> tuple[list[str], list[str]]:
        if not abandoned_message_ids:
            return [], []

        placeholders = ", ".join("?" for _ in abandoned_message_ids)
        cursor = await self._conn.execute(
            f"""
            SELECT id, session_id, anchor_message_id, tool_call_id,
                   rel_path, existed_before, backup_path, created_at
            FROM file_snapshots
            WHERE session_id = ? AND anchor_message_id IN ({placeholders})
            ORDER BY rowid DESC
            """,
            (session_id, *abandoned_message_ids),
        )
        rows = await cursor.fetchall()

        restored: list[str] = []
        deleted: list[str] = []

        # Apply snapshots in strict reverse order so multi-edit files revert accurately.
        for row in rows:
            rel_path = str(row["rel_path"])
            target = (self.workspace_root / rel_path).resolve()
            if not target.is_relative_to(self.workspace_root):
                continue

            if row["existed_before"]:
                backup_rel = row["backup_path"]
                if backup_rel:
                    backup_abs = (self.workspace_root / str(backup_rel)).resolve()
                    if backup_abs.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(backup_abs, target)
                        if rel_path not in restored:
                            restored.append(rel_path)
            else:
                if target.exists() and target.is_file():
                    target.unlink()
                    if rel_path not in deleted:
                        deleted.append(rel_path)

        return restored, deleted

    async def list_snapshot_message_ids(self, session_id: str) -> set[str]:
        cursor = await self._conn.execute(
            "SELECT DISTINCT anchor_message_id FROM file_snapshots WHERE session_id = ?",
            (session_id,),
        )
        return {str(row["anchor_message_id"]) for row in await cursor.fetchall()}


async def rewind_session_with_snapshots(
    storage: object,
    snapshots: SnapshotManager,
    session_id: str,
    target_message_id: str,
    *,
    restore_files: bool = True,
) -> RewindResult:
    abandoned_ids = await storage.rewind_session(session_id, target_message_id)  # type: ignore[attr-defined]
    restored: list[str] = []
    deleted: list[str] = []
    if restore_files and abandoned_ids:
        restored, deleted = await snapshots.restore_for_messages(session_id, abandoned_ids)
    return RewindResult(
        session_id=session_id,
        target_message_id=target_message_id,
        rolled_back_messages=len(abandoned_ids),
        restored_files=restored,
        deleted_files=deleted,
    )
