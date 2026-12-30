from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Literal

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from .context import ContextManager
from .events import (
    AgentEvent,
    ApprovalDecision,
    ApprovalRequestEvent,
    ContextCompactedEvent,
    DoneEvent,
    ErrorEvent,
    TextDeltaEvent,
    ToolEndEvent,
    ToolStartEvent,
)
from .memory import MemoryStore
from .skills import SkillRegistry, WorkspaceInstructionsLoader
from .snapshots import active_edit_context
from .storage import SQLiteStorage
from .tools.registry import PermissionLevel, ToolRegistry

logger = logging.getLogger(__name__)

_PATH_HINT_RE = re.compile(r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+")

ApprovalHandler = Callable[[ApprovalRequestEvent], Awaitable[ApprovalDecision]]

CORE_SYSTEM_PROMPT = """You are Forge Agent, a local software engineering assistant operating inside a workspace directory.

Guidelines:
1. Verify before editing: use `grep_search` and `read_file` to inspect actual files and line numbers before making claims or edits.
2. Minimal targeted edits: pass a unique `old_text` block to `edit_file` rather than rewriting entire files.
3. Verify changes: run tests or scripts via `run_command` when applicable, inspect stderr on failure, and iterate.
4. Respect approvals: if a user rejects an action with feedback, adjust your plan immediately instead of repeating the rejected call.
5. Be concise: summarize modified files, line ranges, and verification results.
"""


@dataclass
class _StreamToolCallBuffer:
    call_id: str = ""
    name: str = ""
    arg_chunks: list[str] = field(default_factory=list)

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.call_id or f"call_{uuid.uuid4().hex[:10]}",
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": "".join(self.arg_chunks) or "{}",
            },
        }


class _LoopDetector:
    def __init__(self, window: int = 8, block_at: int = 3) -> None:
        self._recent: deque[str] = deque(maxlen=window)
        self._block_at = block_at

    def check(self, tool_name: str, raw_args: str) -> tuple[int, str | None]:
        try:
            canonical = json.dumps(
                json.loads(raw_args or "{}"),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        except json.JSONDecodeError:
            canonical = (raw_args or "").strip()

        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        fp = f"{tool_name}:{digest}"
        self._recent.append(fp)
        count = Counter(self._recent)[fp]

        if count >= self._block_at:
            return (
                count,
                f"[LOOP_BLOCKED] Repeated identical call to `{tool_name}` ({count}x). "
                "Change arguments, try another approach, or answer with gathered evidence.",
            )
        if count == 2:
            return (
                count,
                f"\n\n[LOOP_WARNING] Second identical call to `{tool_name}`; next repeat will be blocked.",
            )
        return count, None


async def _default_deny_approval(req: ApprovalRequestEvent) -> ApprovalDecision:
    return ApprovalDecision(approved=False, feedback="No approval handler configured.")


_TRANSIENT_LLM_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)


class AgentRuntime:
    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str,
        storage: SQLiteStorage,
        registry: ToolRegistry,
        workspace_root: Path,
        max_steps: int = 12,
        tool_timeout_seconds: float = 20.0,
        max_stream_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        reasoning_effort: str | None = None,
        context_manager: ContextManager | None = None,
        memory_store: MemoryStore | None = None,
        instructions_loader: WorkspaceInstructionsLoader | None = None,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.storage = storage
        self.registry = registry
        self.workspace_root = workspace_root.resolve()
        self.max_steps = max_steps
        self.tool_timeout_seconds = tool_timeout_seconds
        self.max_stream_retries = max_stream_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.reasoning_effort = (reasoning_effort or "").strip() or None
        self.context_manager = context_manager or ContextManager(self.workspace_root)
        self.memory_store = memory_store
        self.instructions_loader = instructions_loader
        self.skill_registry = skill_registry

    def _build_system_prompt(
        self,
        *,
        mode: Literal["agent", "plan"] = "agent",
        allowed_tool_names: list[str] | None = None,
        instructions_block: str = "",
        skills_block: str = "",
        memory_block: str = "",
    ) -> str:
        tool_list = allowed_tool_names if allowed_tool_names is not None else self.registry.list_names()
        sections = [
            (
                f"{CORE_SYSTEM_PROMPT}\n"
                f"Workspace root: `{self.workspace_root}`\n"
                f"Runtime mode: `{mode}`\n"
                f"Available tools: {', '.join(tool_list)}"
            )
        ]
        if mode == "plan":
            sections.append(
                "<mode_directive>\n"
                "PLAN MODE ACTIVE: Read-only tools only. Inspect the codebase thoroughly and output a "
                "concrete implementation plan (files, line ranges, risks, verification commands) "
                "without modifying files or executing shell commands.\n"
                "</mode_directive>"
            )
        for block in (instructions_block, skills_block, memory_block):
            if block:
                sections.append(block)
        return "\n\n".join(sections)

    def _active_tool_schemas(self, mode: Literal["agent", "plan"]) -> tuple[list[dict[str, Any]], list[str]]:
        if mode != "plan":
            return self.registry.openai_schemas, self.registry.list_names()
        schemas: list[dict[str, Any]] = []
        names: list[str] = []
        for name in self.registry.list_names():
            tool = self.registry.get(name)
            if tool is not None and tool.permission == PermissionLevel.READ_ONLY:
                schemas.append(tool.openai_schema)
                names.append(name)
        return schemas, names

    async def run_turn(
        self,
        session_id: str,
        user_input: str,
        *,
        mode: Literal["agent", "plan"] = "agent",
        approval_handler: ApprovalHandler | None = None,
        on_approval_request: Callable[[ApprovalRequestEvent], Awaitable[None]] | None = None,
    ) -> AsyncIterator[AgentEvent]:
        handler = approval_handler or _default_deny_approval
        loop_detector = _LoopDetector()

        await self.storage.append_message(session_id, "user", user_input)
        history = await self.storage.load_openai_messages(session_id)
        tool_schemas, allowed_tool_names = self._active_tool_schemas(mode)
        focus_paths = _PATH_HINT_RE.findall(user_input)
        instructions_block = (
            self.instructions_loader.build_prompt_block(focus_paths=focus_paths)
            if self.instructions_loader is not None
            else ""
        )
        skills_block = (
            self.skill_registry.build_discovery_prompt_block()
            if self.skill_registry is not None
            else ""
        )
        memory_block = (
            await self.memory_store.build_prompt_context(user_input, limit=5)
            if self.memory_store is not None
            else ""
        )
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": self._build_system_prompt(
                    mode=mode,
                    allowed_tool_names=allowed_tool_names,
                    instructions_block=instructions_block,
                    skills_block=skills_block,
                    memory_block=memory_block,
                ),
            },
            *history,
        ]

        total_prompt_tokens = 0
        total_completion_tokens = 0
        final_text = ""

        for step in range(1, self.max_steps + 1):
            compaction = await self.context_manager.prepare_messages(
                messages,
                tools=tool_schemas if tool_schemas else None,
                client=self.client,
                model=self.model,
            )
            if compaction.strategy != "none":
                messages = compaction.messages
                yield ContextCompactedEvent(
                    strategy=compaction.strategy,
                    before_tokens=compaction.before_tokens,
                    after_tokens=compaction.after_tokens,
                    compacted_messages=compaction.compacted_messages,
                )
            estimated_input_tokens = compaction.after_tokens

            is_last_step = step == self.max_steps
            # Keep `tools` unchanged on the final step to preserve prefix KV cache.
            tool_choice = "none" if is_last_step else "auto"

            request_messages = messages
            if is_last_step:
                request_messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "[Step limit reached] Tool calls are disabled for this turn. "
                            "Provide the best summary based on information collected so far."
                        ),
                    },
                ]

            content_parts: list[str] = []
            tool_buffers: dict[int, _StreamToolCallBuffer] = {}
            step_prompt_tokens = 0
            step_completion_tokens = 0

            for attempt in range(self.max_stream_retries + 1):
                content_parts = []
                tool_buffers = {}
                step_prompt_tokens = 0
                step_completion_tokens = 0
                try:
                    create_kwargs: dict[str, Any] = {
                        "model": self.model,
                        "messages": request_messages,
                        "tools": tool_schemas if tool_schemas else None,
                        "tool_choice": tool_choice if tool_schemas else None,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    if self.reasoning_effort:
                        create_kwargs["reasoning_effort"] = self.reasoning_effort
                    stream = await self.client.chat.completions.create(**create_kwargs)
                    async for chunk in stream:
                        if getattr(chunk, "usage", None) is not None:
                            step_prompt_tokens = chunk.usage.prompt_tokens or 0
                            step_completion_tokens = chunk.usage.completion_tokens or 0

                        if not chunk.choices:
                            continue
                        delta = chunk.choices[0].delta

                        if getattr(delta, "content", None):
                            content_parts.append(delta.content)
                            yield TextDeltaEvent(delta=delta.content)

                        if getattr(delta, "tool_calls", None):
                            for tc_delta in delta.tool_calls:
                                buf = tool_buffers.setdefault(tc_delta.index, _StreamToolCallBuffer())
                                if tc_delta.id:
                                    buf.call_id = tc_delta.id
                                if tc_delta.function:
                                    if tc_delta.function.name:
                                        buf.name += tc_delta.function.name
                                    if tc_delta.function.arguments:
                                        buf.arg_chunks.append(tc_delta.function.arguments)
                    break
                except asyncio.CancelledError:
                    logger.info("session=%s cancelled at step=%d", session_id, step)
                    raise
                except _TRANSIENT_LLM_ERRORS as exc:
                    if attempt < self.max_stream_retries:
                        delay = self.retry_backoff_seconds * (2**attempt)
                        logger.warning(
                            "transient LLM stream error at step=%d (attempt %d/%d): %s; retrying in %.2fs",
                            step,
                            attempt + 1,
                            self.max_stream_retries + 1,
                            exc,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    logger.error(
                        "LLM request failed at step=%d after %d attempts: %s",
                        step,
                        attempt + 1,
                        exc,
                        exc_info=True,
                    )
                    yield ErrorEvent(message=f"LLM request failed ({type(exc).__name__}): {exc}")
                    return
                except Exception as exc:
                    logger.error("LLM request failed at step=%d: %s", step, exc, exc_info=True)
                    yield ErrorEvent(message=f"LLM request failed ({type(exc).__name__}): {exc}")
                    return

            total_prompt_tokens += step_prompt_tokens
            total_completion_tokens += step_completion_tokens
            if step_prompt_tokens > 0:
                self.context_manager.estimator.calibrate(estimated_input_tokens, step_prompt_tokens)

            assistant_text = "".join(content_parts)
            ordered_tool_calls = [
                tool_buffers[idx].to_openai_dict() for idx in sorted(tool_buffers.keys())
            ]

            usage_dict = (
                {
                    "prompt_tokens": step_prompt_tokens,
                    "completion_tokens": step_completion_tokens,
                }
                if (step_prompt_tokens or step_completion_tokens)
                else None
            )
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": assistant_text}
            if ordered_tool_calls:
                assistant_msg["tool_calls"] = ordered_tool_calls

            messages.append(assistant_msg)
            assistant_msg_id = await self.storage.append_message(
                session_id,
                "assistant",
                assistant_text,
                tool_calls=ordered_tool_calls or None,
                token_usage=usage_dict,
            )

            if not ordered_tool_calls:
                final_text = assistant_text
                yield DoneEvent(
                    session_id=session_id,
                    total_steps=step,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    final_text=final_text,
                )
                return

            can_parallel = len(ordered_tool_calls) > 1 and all(
                (t := self.registry.get(tc["function"]["name"])) is not None
                and t.permission == PermissionLevel.READ_ONLY
                for tc in ordered_tool_calls
            )

            if can_parallel:
                prepared: list[tuple[dict[str, Any], dict[str, Any] | None, str | None, str | None]] = []
                for tc in ordered_tool_calls:
                    t_name = tc["function"]["name"]
                    raw_args = tc["function"]["arguments"]
                    parsed_args, val_err = self.registry.validate_raw_arguments(t_name, raw_args)
                    loop_cnt, loop_msg = loop_detector.check(t_name, raw_args)
                    yield ToolStartEvent(
                        step=step,
                        tool_call_id=tc["id"],
                        tool_name=t_name,
                        arguments=parsed_args or {},
                    )
                    prepared.append(
                        (tc, parsed_args, val_err, loop_msg if loop_cnt >= 2 else None)
                    )

                async def _exec_readonly(
                    item: tuple[dict[str, Any], dict[str, Any] | None, str | None, str | None]
                ) -> tuple[str, str, dict[str, Any], str, int, str]:
                    tc, parsed_args, val_err, loop_note = item
                    t_call_id = tc["id"]
                    t_name = tc["function"]["name"]
                    t0 = time.perf_counter()

                    if loop_note and loop_note.startswith("[LOOP_BLOCKED]"):
                        status, output = "loop_blocked", loop_note
                    elif val_err is not None or parsed_args is None:
                        status, output = "error", val_err or "[INVALID_ARGUMENTS]"
                    else:
                        with active_edit_context(session_id, assistant_msg_id, t_call_id):
                            status, output = await self.registry.execute_validated(
                                t_name, parsed_args, timeout_seconds=self.tool_timeout_seconds
                            )
                        if loop_note:
                            output = output + loop_note

                    dur_ms = int((time.perf_counter() - t0) * 1000)
                    return t_call_id, t_name, parsed_args or {}, status, dur_ms, output

                batch_results = await asyncio.gather(*(_exec_readonly(it) for it in prepared))
                for t_call_id, t_name, parsed_args, status, dur_ms, output in batch_results:
                    managed_output = await self._persist_tool_result(
                        session_id=session_id,
                        messages=messages,
                        tool_call_id=t_call_id,
                        tool_name=t_name,
                        arguments=parsed_args,
                        status=status,
                        duration_ms=dur_ms,
                        output=output,
                    )
                    yield ToolEndEvent(
                        tool_call_id=t_call_id,
                        tool_name=t_name,
                        status=status,  # type: ignore[arg-type]
                        duration_ms=dur_ms,
                        output_preview=managed_output[:600],
                    )
            else:
                for tc in ordered_tool_calls:
                    t_call_id = tc["id"]
                    t_name = tc["function"]["name"]
                    raw_args = tc["function"]["arguments"]
                    t0 = time.perf_counter()

                    parsed_args, val_err = self.registry.validate_raw_arguments(t_name, raw_args)
                    loop_cnt, loop_note = loop_detector.check(t_name, raw_args)

                    yield ToolStartEvent(
                        step=step,
                        tool_call_id=t_call_id,
                        tool_name=t_name,
                        arguments=parsed_args or {},
                    )

                    if loop_cnt >= 3 and loop_note:
                        status, output = "loop_blocked", loop_note
                    elif val_err is not None or parsed_args is None:
                        status, output = "error", val_err or "[INVALID_ARGUMENTS]"
                    else:
                        tool_meta = self.registry.get(t_name)
                        if (
                            mode == "plan"
                            and tool_meta is not None
                            and tool_meta.permission != PermissionLevel.READ_ONLY
                        ):
                            status = "rejected"
                            output = (
                                f"[PLAN_MODE_BLOCKED] Tool `{t_name}` is disabled in plan mode. "
                                "Include this action in your written plan instead of executing it."
                            )
                        else:
                            approved = True
                            reject_feedback = ""

                            if (
                                tool_meta is not None
                                and tool_meta.permission == PermissionLevel.REQUIRE_APPROVAL
                            ):
                                summary, preview = self.registry.build_approval_preview(
                                    t_name, parsed_args
                                )
                                approval_req = ApprovalRequestEvent(
                                    approval_id=f"apr_{uuid.uuid4().hex[:10]}",
                                    tool_call_id=t_call_id,
                                    tool_name=t_name,
                                    summary=summary,
                                    preview=preview,
                                )
                                yield approval_req
                                if on_approval_request is not None:
                                    await on_approval_request(approval_req)
                                decision = await handler(approval_req)
                                approved = decision.approved
                                reject_feedback = decision.feedback.strip()

                            if not approved:
                                status = "rejected"
                                reason = reject_feedback or "Rejected by user"
                                output = (
                                    f"[APPROVAL_REJECTED] `{t_name}` rejected. Feedback: {reason}. "
                                    "Adjust your plan accordingly and do not repeat this request."
                                )
                            else:
                                with active_edit_context(session_id, assistant_msg_id, t_call_id):
                                    status, output = await self.registry.execute_validated(
                                        t_name,
                                        parsed_args,
                                        timeout_seconds=self.tool_timeout_seconds,
                                    )
                                if loop_cnt == 2 and loop_note:
                                    output = output + loop_note

                    dur_ms = int((time.perf_counter() - t0) * 1000)
                    managed_output = await self._persist_tool_result(
                        session_id=session_id,
                        messages=messages,
                        tool_call_id=t_call_id,
                        tool_name=t_name,
                        arguments=parsed_args or {},
                        status=status,
                        duration_ms=dur_ms,
                        output=output,
                    )
                    yield ToolEndEvent(
                        tool_call_id=t_call_id,
                        tool_name=t_name,
                        status=status,  # type: ignore[arg-type]
                        duration_ms=dur_ms,
                        output_preview=managed_output[:600],
                    )

        yield DoneEvent(
            session_id=session_id,
            total_steps=self.max_steps,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            final_text=final_text,
        )

    async def _persist_tool_result(
        self,
        *,
        session_id: str,
        messages: list[dict[str, Any]],
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        status: str,
        duration_ms: int,
        output: str,
    ) -> str:
        managed_output = self.context_manager.offload_tool_output(tool_call_id, output)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": managed_output,
            }
        )
        await self.storage.append_message(
            session_id,
            "tool",
            managed_output,
            tool_call_id=tool_call_id,
        )
        await self.storage.record_tool_execution(
            session_id=session_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            arguments=arguments,
            status=status,
            duration_ms=duration_ms,
            output_preview=managed_output,
        )
        return managed_output
