from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field


class TextDeltaEvent(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    delta: str


class ToolStartEvent(BaseModel):
    type: Literal["tool_start"] = "tool_start"
    step: int
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ApprovalRequestEvent(BaseModel):
    type: Literal["approval_required"] = "approval_required"
    approval_id: str
    tool_call_id: str
    tool_name: str
    summary: str
    preview: str = ""


class ApprovalDecision(BaseModel):
    approved: bool
    feedback: str = ""


class ToolEndEvent(BaseModel):
    type: Literal["tool_end"] = "tool_end"
    tool_call_id: str
    tool_name: str
    status: Literal["success", "error", "rejected", "timeout", "loop_blocked"]
    duration_ms: int
    output_preview: str


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    session_id: str
    total_steps: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    final_text: str = ""


class ContextCompactedEvent(BaseModel):
    type: Literal["context_compacted"] = "context_compacted"
    strategy: Literal["prune", "summarize"]
    before_tokens: int
    after_tokens: int
    compacted_messages: int


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


AgentEvent = Annotated[
    Union[
        TextDeltaEvent,
        ToolStartEvent,
        ApprovalRequestEvent,
        ToolEndEvent,
        ContextCompactedEvent,
        DoneEvent,
        ErrorEvent,
    ],
    Field(discriminator="type"),
]
