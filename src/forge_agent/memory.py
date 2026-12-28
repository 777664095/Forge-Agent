from __future__ import annotations

import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

import aiosqlite
from pydantic import BaseModel, Field

from .tools.registry import PermissionLevel, ToolRegistry

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")

MemoryCategory = Literal["convention", "architecture", "bugfix", "command", "preference"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _age_days(iso_ts: str) -> float:
    try:
        dt = datetime.fromisoformat(iso_ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - dt
        return max(0.0, delta.total_seconds() / 86400.0)
    except ValueError:
        return 0.0


def _build_fts_query(raw_query: str) -> str:
    tokens = _FTS_TOKEN_RE.findall(raw_query)
    if not tokens:
        return ""
    unique = list(dict.fromkeys(tokens))[:12]
    return " OR ".join(f'"{tok}"' for tok in unique)


def compute_memory_score(
    *,
    raw_bm25: float,
    updated_at: str,
    confidence: float,
    evidence_count: int,
) -> float:
    # SQLite FTS5 bm25() returns negative values where more negative means stronger relevance.
    pos_bm25 = max(0.0, -raw_bm25)
    relevance = pos_bm25 / (1.0 + pos_bm25)
    recency = math.exp(-_age_days(updated_at) / 30.0)
    conf = max(0.1, min(1.0, confidence))
    evidence = min(1.0, math.log1p(max(1, evidence_count)) / math.log1p(5))
    return round(0.50 * relevance + 0.20 * recency + 0.20 * conf + 0.10 * evidence, 4)


class MemoryItem(BaseModel):
    id: str
    workspace_root: str
    category: str
    fact_key: str
    content: str
    confidence: float
    evidence_count: int
    created_at: str
    updated_at: str
    score: float = 0.0


class MemoryStore:
    def __init__(self, conn: aiosqlite.Connection, workspace_root: Path) -> None:
        self._conn = conn
        self.workspace_root = str(workspace_root.resolve())

    async def initialize(self) -> None:
        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                workspace_root TEXT NOT NULL,
                category TEXT NOT NULL,
                fact_key TEXT NOT NULL,
                content TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.8,
                evidence_count INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(workspace_root, category, fact_key)
            );

            CREATE INDEX IF NOT EXISTS idx_memories_ws_updated
                ON memories(workspace_root, updated_at DESC);

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                fact_key,
                content,
                category,
                content='memories',
                content_rowid='rowid',
                tokenize='unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, fact_key, content, category)
                VALUES (new.rowid, new.fact_key, new.content, new.category);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, fact_key, content, category)
                VALUES ('delete', old.rowid, old.fact_key, old.content, old.category);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, fact_key, content, category)
                VALUES ('delete', old.rowid, old.fact_key, old.content, old.category);
                INSERT INTO memories_fts(rowid, fact_key, content, category)
                VALUES (new.rowid, new.fact_key, new.content, new.category);
            END;
            """
        )
        await self._conn.commit()

    async def upsert(
        self,
        *,
        category: MemoryCategory,
        fact_key: str,
        content: str,
        confidence: float = 0.8,
    ) -> MemoryItem:
        now = _utc_now_iso()
        mem_id = f"mem_{uuid.uuid4().hex[:12]}"
        clamped_conf = max(0.1, min(1.0, float(confidence)))

        await self._conn.execute(
            """
            INSERT INTO memories (
                id, workspace_root, category, fact_key, content,
                confidence, evidence_count, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT(workspace_root, category, fact_key) DO UPDATE SET
                content = excluded.content,
                confidence = MAX(memories.confidence, excluded.confidence),
                evidence_count = memories.evidence_count + 1,
                updated_at = excluded.updated_at
            """,
            (
                mem_id,
                self.workspace_root,
                category,
                fact_key.strip(),
                content.strip(),
                clamped_conf,
                now,
                now,
            ),
        )
        await self._conn.commit()

        cursor = await self._conn.execute(
            """
            SELECT id, workspace_root, category, fact_key, content,
                   confidence, evidence_count, created_at, updated_at
            FROM memories
            WHERE workspace_root = ? AND category = ? AND fact_key = ?
            """,
            (self.workspace_root, category, fact_key.strip()),
        )
        row = await cursor.fetchone()
        assert row is not None
        return MemoryItem(**dict(row))

    async def list_recent(self, limit: int = 10) -> list[MemoryItem]:
        cursor = await self._conn.execute(
            """
            SELECT id, workspace_root, category, fact_key, content,
                   confidence, evidence_count, created_at, updated_at
            FROM memories
            WHERE workspace_root = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (self.workspace_root, limit),
        )
        items: list[MemoryItem] = []
        for row in await cursor.fetchall():
            item = MemoryItem(**dict(row))
            item.score = compute_memory_score(
                raw_bm25=-0.5,
                updated_at=item.updated_at,
                confidence=item.confidence,
                evidence_count=item.evidence_count,
            )
            items.append(item)
        return items

    async def search(self, query: str, *, limit: int = 5) -> list[MemoryItem]:
        cleaned = query.strip()
        if not cleaned:
            return await self.list_recent(limit=limit)

        fts_expr = _build_fts_query(cleaned)
        candidates: dict[str, MemoryItem] = {}

        if fts_expr:
            cursor = await self._conn.execute(
                """
                SELECT m.id, m.workspace_root, m.category, m.fact_key, m.content,
                       m.confidence, m.evidence_count, m.created_at, m.updated_at,
                       bm25(memories_fts) AS raw_bm25
                FROM memories_fts
                JOIN memories m ON m.rowid = memories_fts.rowid
                WHERE memories_fts MATCH ? AND m.workspace_root = ?
                ORDER BY raw_bm25 ASC
                LIMIT ?
                """,
                (fts_expr, self.workspace_root, max(limit * 4, 20)),
            )
            for row in await cursor.fetchall():
                data = dict(row)
                raw_bm25 = float(data.pop("raw_bm25"))
                item = MemoryItem(**data)
                item.score = compute_memory_score(
                    raw_bm25=raw_bm25,
                    updated_at=item.updated_at,
                    confidence=item.confidence,
                    evidence_count=item.evidence_count,
                )
                candidates[item.id] = item

        # Substring fallback helps match partial code identifiers and contiguous CJK phrases.
        if len(candidates) < limit:
            like_pattern = f"%{cleaned}%"
            cursor = await self._conn.execute(
                """
                SELECT id, workspace_root, category, fact_key, content,
                       confidence, evidence_count, created_at, updated_at
                FROM memories
                WHERE workspace_root = ?
                  AND (fact_key LIKE ? OR content LIKE ? OR category LIKE ?)
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (self.workspace_root, like_pattern, like_pattern, like_pattern, limit * 2),
            )
            for row in await cursor.fetchall():
                item = MemoryItem(**dict(row))
                if item.id not in candidates:
                    item.score = compute_memory_score(
                        raw_bm25=-0.8,
                        updated_at=item.updated_at,
                        confidence=item.confidence,
                        evidence_count=item.evidence_count,
                    )
                    candidates[item.id] = item

        ranked = sorted(candidates.values(), key=lambda m: (m.score, m.updated_at), reverse=True)
        return ranked[:limit]

    async def delete(self, memory_id: str) -> bool:
        cursor = await self._conn.execute(
            "DELETE FROM memories WHERE id = ? AND workspace_root = ?",
            (memory_id, self.workspace_root),
        )
        await self._conn.commit()
        return cursor.rowcount > 0

    async def build_prompt_context(self, query: str, *, limit: int = 5) -> str:
        items = await self.search(query, limit=limit)
        if not items:
            items = await self.list_recent(limit=min(limit, 3))
        if not items:
            return ""
        lines = ["<project_memory>"]
        for item in items:
            lines.append(
                f"- [{item.category}:{item.fact_key}] (conf={item.confidence:.2f}, evidence={item.evidence_count}): {item.content}"
            )
        lines.append("</project_memory>")
        return "\n".join(lines)


def register_memory_tools(registry: ToolRegistry, store: MemoryStore) -> None:
    @registry.register(name="save_memory", permission=PermissionLevel.READ_ONLY)
    async def save_memory(
        category: Annotated[
            MemoryCategory,
            Field(description="Memory category: convention, architecture, bugfix, command, or preference"),
        ],
        fact_key: Annotated[
            str,
            Field(min_length=1, max_length=80, description="Stable short key used to deduplicate and update this memory"),
        ],
        content: Annotated[
            str,
            Field(min_length=1, max_length=1000, description="Concise factual detail to remember across sessions"),
        ],
        confidence: Annotated[
            float,
            Field(ge=0.1, le=1.0, description="Confidence score in [0.1, 1.0]"),
        ] = 0.85,
    ) -> str:
        """Persist or update a reusable project memory fact for future sessions in this workspace."""
        saved = await store.upsert(
            category=category,
            fact_key=fact_key,
            content=content,
            confidence=confidence,
        )
        return (
            f"[MEMORY_SAVED] id={saved.id} [{saved.category}:{saved.fact_key}] "
            f"(confidence={saved.confidence:.2f}, evidence={saved.evidence_count})"
        )

    @registry.register(name="search_memory", permission=PermissionLevel.READ_ONLY)
    async def search_memory(
        query: Annotated[str, Field(description="Keywords or topic to search in project memory")],
        limit: Annotated[int, Field(ge=1, le=20, description="Maximum number of memories to return")] = 5,
    ) -> str:
        """Search workspace project memories using SQLite FTS5 BM25 plus recency, confidence, and evidence reranking."""
        results = await store.search(query, limit=limit)
        if not results:
            return "No matching project memories found."
        lines = [f"Found {len(results)} project memory item(s):"]
        for idx, item in enumerate(results, start=1):
            lines.append(
                f"{idx}. [{item.category}:{item.fact_key}] score={item.score:.3f} "
                f"(conf={item.confidence:.2f}, evidence={item.evidence_count}) -> {item.content}"
            )
        return "\n".join(lines)
