from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_.-]+")

COMPACTION_SYSTEM_PROMPT = """You compress an earlier portion of a coding agent's conversation history.
Produce a concise, high-signal structured summary preserving every critical engineering detail.

Use these exact markdown sections:
## Current Goal
- The user's active objective and constraints.

## Completed Steps & Modified Files
- Files read or edited (with key paths/line ranges) and commands run with outcomes.

## Key Findings
- Root causes, important code symbols, error messages, and offloaded scratch file paths.

## Pending Todos
- Remaining steps required to finish the task.

Do not invent facts or file paths not present in the transcript.
"""


@dataclass
class AtomicUnit:
    kind: Literal["user", "assistant_tool_round", "assistant_reply"]
    messages: list[dict[str, Any]]


@dataclass
class CompactionResult:
    messages: list[dict[str, Any]]
    strategy: Literal["none", "prune", "summarize"]
    before_tokens: int
    after_tokens: int
    compacted_messages: int = 0


class TokenEstimator:
    def __init__(self, initial_scale: float = 1.0) -> None:
        self.scale = initial_scale

    @staticmethod
    def _estimate_raw_text(text: str) -> float:
        if not text:
            return 0.0
        ascii_chars = sum(1 for ch in text if ord(ch) < 128)
        non_ascii_chars = len(text) - ascii_chars
        return (ascii_chars / 4.0) + (non_ascii_chars / 1.5)

    def estimate_message(self, message: dict[str, Any]) -> int:
        raw = 4.0
        content = message.get("content")
        if isinstance(content, str):
            raw += self._estimate_raw_text(content)
        elif content is not None:
            raw += self._estimate_raw_text(json.dumps(content, ensure_ascii=False))

        tool_calls = message.get("tool_calls")
        if tool_calls:
            raw += self._estimate_raw_text(json.dumps(tool_calls, ensure_ascii=False)) + 6.0

        return max(1, int(raw * self.scale))

    def estimate_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        total = sum(self.estimate_message(m) for m in messages)
        if tools:
            tools_json = json.dumps(tools, ensure_ascii=False)
            total += int(self._estimate_raw_text(tools_json) * self.scale)
        return total

    def calibrate(self, estimated_tokens: int, actual_prompt_tokens: int) -> None:
        if estimated_tokens <= 0 or actual_prompt_tokens <= 0:
            return
        observed = actual_prompt_tokens / estimated_tokens
        updated = (0.7 * self.scale) + (0.3 * self.scale * observed)
        self.scale = max(0.5, min(2.0, updated))


class OutputOffloader:
    def __init__(
        self,
        workspace_root: Path,
        *,
        threshold_chars: int = 4000,
        scratch_rel_dir: str = ".forge_data/scratch",
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.threshold_chars = threshold_chars
        self.scratch_rel_dir = scratch_rel_dir

    def offload_if_large(self, tool_call_id: str, output: str) -> str:
        if len(output) <= self.threshold_chars:
            return output

        safe_id = _SAFE_ID_RE.sub("_", tool_call_id).strip("_") or "output"
        rel_path = f"{self.scratch_rel_dir}/{safe_id}.txt"
        abs_path = (self.workspace_root / rel_path).resolve()
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(output, encoding="utf-8")

        total_lines = output.count("\n") + 1
        head_budget = min(1500, self.threshold_chars // 2)
        tail_budget = min(600, self.threshold_chars // 4)
        head = output[:head_budget]
        tail = output[-tail_budget:] if tail_budget > 0 else ""

        return (
            f"[OFFLOADED_OUTPUT] Full output ({len(output)} chars, {total_lines} lines) "
            f"saved to `{rel_path}`. Use `read_file` with line ranges to inspect details.\n\n"
            f"--- HEAD PREVIEW ---\n{head}\n\n"
            f"... [omitted middle; see `{rel_path}`] ...\n\n"
            f"--- TAIL PREVIEW ---\n{tail}"
        )


def split_atomic_units(messages: list[dict[str, Any]]) -> list[AtomicUnit]:
    units: list[AtomicUnit] = []
    i = 0
    n = len(messages)

    while i < n:
        msg = messages[i]
        role = msg.get("role")

        if role == "user":
            units.append(AtomicUnit(kind="user", messages=[msg]))
            i += 1
        elif role == "assistant" and msg.get("tool_calls"):
            group = [msg]
            i += 1
            while i < n and messages[i].get("role") == "tool":
                group.append(messages[i])
                i += 1
            units.append(AtomicUnit(kind="assistant_tool_round", messages=group))
        elif role == "assistant":
            units.append(AtomicUnit(kind="assistant_reply", messages=[msg]))
            i += 1
        else:
            # Drop stray orphan tool messages that lack a preceding assistant tool_calls turn.
            i += 1

    return units


def validate_message_sequence(messages: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    pending_ids: set[str] = set()

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "tool":
            tc_id = msg.get("tool_call_id")
            if not pending_ids:
                errors.append(f"msg[{idx}]: orphan tool message (tool_call_id={tc_id})")
            elif tc_id not in pending_ids:
                errors.append(f"msg[{idx}]: unexpected tool_call_id={tc_id}")
            else:
                pending_ids.discard(tc_id)
            continue

        if pending_ids:
            errors.append(f"msg[{idx}]: role={role} appeared before resolving tool_call_ids={sorted(pending_ids)}")
            pending_ids.clear()

        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tc_id = tc.get("id")
                if tc_id:
                    pending_ids.add(tc_id)

    if pending_ids:
        errors.append(f"end of sequence: unresolved tool_call_ids={sorted(pending_ids)}")

    return errors


def prune_stale_tool_outputs(
    units: list[AtomicUnit],
    *,
    keep_recent_units: int = 4,
    min_prune_chars: int = 600,
) -> tuple[list[AtomicUnit], int]:
    if len(units) <= keep_recent_units:
        return units, 0

    cutoff = len(units) - keep_recent_units
    pruned_units: list[AtomicUnit] = []
    pruned_count = 0

    for idx, unit in enumerate(units):
        if idx >= cutoff or unit.kind != "assistant_tool_round":
            pruned_units.append(unit)
            continue

        new_msgs: list[dict[str, Any]] = []
        for msg in unit.messages:
            if msg.get("role") == "tool":
                content = str(msg.get("content") or "")
                if len(content) > min_prune_chars and not content.startswith("[ARCHIVED_TOOL_OUTPUT]"):
                    pruned_count += 1
                    new_msgs.append(
                        {
                            **msg,
                            "content": (
                                f"[ARCHIVED_TOOL_OUTPUT] Omitted {len(content)} chars from earlier turn "
                                "(tool_call_id preserved; conclusions captured in subsequent turns)."
                            ),
                        }
                    )
                    continue
            new_msgs.append(msg)
        pruned_units.append(AtomicUnit(kind=unit.kind, messages=new_msgs))

    return pruned_units, pruned_count


def _format_transcript_for_summary(units: list[AtomicUnit], max_chars: int = 24000) -> str:
    lines: list[str] = []
    for unit in units:
        for msg in unit.messages:
            role = msg.get("role", "unknown")
            content = str(msg.get("content") or "").strip()
            if role == "assistant" and msg.get("tool_calls"):
                calls = ", ".join(
                    f"{tc.get('function', {}).get('name')}({str(tc.get('function', {}).get('arguments', ''))[:160]})"
                    for tc in msg["tool_calls"]
                )
                lines.append(f"[assistant -> tools]: {calls}")
                if content:
                    lines.append(f"[assistant]: {content[:400]}")
            elif role == "tool":
                lines.append(f"[tool {msg.get('tool_call_id', '')}]: {content[:600]}")
            else:
                lines.append(f"[{role}]: {content[:1000]}")
    joined = "\n".join(lines)
    return joined[:max_chars]


def _deterministic_fallback_summary(units: list[AtomicUnit]) -> str:
    user_goals: list[str] = []
    tool_actions: list[str] = []
    for unit in units:
        for msg in unit.messages:
            role = msg.get("role")
            if role == "user":
                text = str(msg.get("content") or "").strip()
                if text and not text.startswith("<context_summary>"):
                    user_goals.append(text[:240])
            elif role == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    tool_actions.append(f"{fn.get('name')}({str(fn.get('arguments', ''))[:100]})")

    goal_block = "\n".join(f"- {g}" for g in user_goals[-3:]) or "- Continue active workspace task."
    action_block = "\n".join(f"- {a}" for a in tool_actions[-8:]) or "- No tool calls recorded."
    return (
        "## Current Goal\n"
        f"{goal_block}\n\n"
        "## Completed Steps & Modified Files\n"
        f"{action_block}\n\n"
        "## Key Findings\n"
        "- Earlier turns were compacted via fallback summary.\n\n"
        "## Pending Todos\n"
        "- Continue based on the recent conversation turns below."
    )


class ContextManager:
    def __init__(
        self,
        workspace_root: Path,
        *,
        token_budget: int = 32000,
        trigger_ratio: float = 0.75,
        offload_threshold_chars: int = 4000,
        keep_recent_units: int = 4,
    ) -> None:
        self.token_budget = token_budget
        self.trigger_ratio = trigger_ratio
        self.keep_recent_units = keep_recent_units
        self.estimator = TokenEstimator()
        self.offloader = OutputOffloader(workspace_root, threshold_chars=offload_threshold_chars)

    @property
    def trigger_tokens(self) -> int:
        return int(self.token_budget * self.trigger_ratio)

    def offload_tool_output(self, tool_call_id: str, output: str) -> str:
        return self.offloader.offload_if_large(tool_call_id, output)

    async def prepare_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        client: AsyncOpenAI | None = None,
        model: str | None = None,
    ) -> CompactionResult:
        before_tokens = self.estimator.estimate_payload(messages, tools)
        if before_tokens <= self.trigger_tokens:
            return CompactionResult(
                messages=messages,
                strategy="none",
                before_tokens=before_tokens,
                after_tokens=before_tokens,
            )

        system_msgs = [m for m in messages if m.get("role") == "system"]
        conv_msgs = [m for m in messages if m.get("role") != "system"]
        units = split_atomic_units(conv_msgs)

        # Pass 1: zero-cost pruning of stale tool outputs while preserving tool_call_id pairing.
        pruned_units, pruned_count = prune_stale_tool_outputs(
            units, keep_recent_units=self.keep_recent_units
        )
        if pruned_count > 0:
            pruned_messages = [*system_msgs, *(m for u in pruned_units for m in u.messages)]
            after_prune = self.estimator.estimate_payload(pruned_messages, tools)
            if after_prune <= self.trigger_tokens:
                return CompactionResult(
                    messages=pruned_messages,
                    strategy="prune",
                    before_tokens=before_tokens,
                    after_tokens=after_prune,
                    compacted_messages=pruned_count,
                )
            units = pruned_units

        # Pass 2: rolling summarization over older atomic units.
        if len(units) <= self.keep_recent_units:
            rebuilt = [*system_msgs, *(m for u in units for m in u.messages)]
            after_tokens = self.estimator.estimate_payload(rebuilt, tools)
            return CompactionResult(
                messages=rebuilt,
                strategy="prune" if pruned_count > 0 else "none",
                before_tokens=before_tokens,
                after_tokens=after_tokens,
                compacted_messages=pruned_count,
            )

        old_units = units[: -self.keep_recent_units]
        recent_units = units[-self.keep_recent_units :]
        old_msg_count = sum(len(u.messages) for u in old_units)

        summary_text = await self._summarize_units(old_units, client=client, model=model)
        summary_msg = {
            "role": "user",
            "content": (
                f"<context_summary>\n{summary_text}\n</context_summary>\n"
                "Continue from the recent turns below."
            ),
        }

        recent_msgs = [m for u in recent_units for m in u.messages]
        compacted: list[dict[str, Any]] = [*system_msgs, summary_msg]
        # Avoid consecutive user->user messages on strict API gateways.
        if recent_msgs and recent_msgs[0].get("role") == "user":
            compacted.append(
                {
                    "role": "assistant",
                    "content": "Context summary loaded. Continuing with recent conversation.",
                }
            )
        compacted.extend(recent_msgs)

        after_tokens = self.estimator.estimate_payload(compacted, tools)
        return CompactionResult(
            messages=compacted,
            strategy="summarize",
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            compacted_messages=old_msg_count,
        )

    async def _summarize_units(
        self,
        old_units: list[AtomicUnit],
        *,
        client: AsyncOpenAI | None,
        model: str | None,
    ) -> str:
        if client is None or not model:
            return _deterministic_fallback_summary(old_units)

        transcript = _format_transcript_for_summary(old_units)
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Compress the following history:\n\n{transcript}"},
                ],
                temperature=0.0,
                max_tokens=800,
            )
            content = (resp.choices[0].message.content or "").strip() if resp.choices else ""
            if content:
                return content
        except Exception as exc:
            logger.warning("context summarization fell back to deterministic mode: %s", exc)

        return _deterministic_fallback_summary(old_units)
