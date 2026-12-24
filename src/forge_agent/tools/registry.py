from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model


class PermissionLevel(str, Enum):
    READ_ONLY = "read_only"
    REQUIRE_APPROVAL = "require_approval"


PreviewBuilder = Callable[[dict[str, Any]], tuple[str, str]]


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    permission: PermissionLevel
    func: Callable[..., Any]
    is_async: bool
    args_model: type[BaseModel]
    openai_schema: dict[str, Any]
    preview_builder: PreviewBuilder | None = None


def _strip_titles(schema: dict[str, Any]) -> dict[str, Any]:
    cleaned = {k: v for k, v in schema.items() if k != "title"}
    if isinstance(cleaned.get("properties"), dict):
        cleaned["properties"] = {
            k: _strip_titles(v) if isinstance(v, dict) else v
            for k, v in cleaned["properties"].items()
        }
    if isinstance(cleaned.get("items"), dict):
        cleaned["items"] = _strip_titles(cleaned["items"])
    if isinstance(cleaned.get("$defs"), dict):
        cleaned["$defs"] = {
            k: _strip_titles(v) if isinstance(v, dict) else v
            for k, v in cleaned["$defs"].items()
        }
    return cleaned


def format_validation_error(tool_name: str, exc: ValidationError) -> str:
    lines = [f"[PARAMETER_VALIDATION_ERROR] Invalid arguments for `{tool_name}`:"]
    for err in exc.errors(include_url=False):
        loc = ".".join(str(part) for part in err["loc"]) or "<arguments>"
        lines.append(f"- `{loc}`: {err['msg']} (got: {err.get('input')!r})")
    lines.append("Fix the arguments according to the tool JSON schema and retry.")
    return "\n".join(lines)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        permission: PermissionLevel = PermissionLevel.READ_ONLY,
        preview_builder: PreviewBuilder | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or func.__name__
            tool_desc = (description or inspect.getdoc(func) or "").strip()
            if not tool_desc:
                raise ValueError(f"Tool `{tool_name}` requires a description or docstring")

            sig = inspect.signature(func)
            type_hints = get_type_hints(func, include_extras=True)

            fields: dict[str, tuple[Any, Any]] = {}
            for param_name, param in sig.parameters.items():
                if param_name in ("self", "cls"):
                    continue
                if param.kind in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                ):
                    raise TypeError(f"Tool `{tool_name}` does not support *args/**kwargs")
                annotation = type_hints.get(param_name, Any)
                default = ... if param.default is inspect.Parameter.empty else param.default
                fields[param_name] = (annotation, default)

            args_model = create_model(
                f"{tool_name}_Args",
                __config__=ConfigDict(extra="forbid"),
                **fields,  # type: ignore[call-overload]
            )
            openai_schema = {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": tool_desc,
                    "parameters": _strip_titles(args_model.model_json_schema()),
                },
            }

            self._tools[tool_name] = RegisteredTool(
                name=tool_name,
                description=tool_desc,
                permission=permission,
                func=func,
                is_async=inspect.iscoroutinefunction(func),
                args_model=args_model,
                openai_schema=openai_schema,
                preview_builder=preview_builder,
            )
            return func

        return decorator

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    @property
    def openai_schemas(self) -> list[dict[str, Any]]:
        return [tool.openai_schema for tool in self._tools.values()]

    def validate_raw_arguments(
        self, tool_name: str, raw_arguments: str
    ) -> tuple[dict[str, Any] | None, str | None]:
        tool = self._tools.get(tool_name)
        if tool is None:
            available = ", ".join(self._tools.keys())
            return None, f"[TOOL_NOT_FOUND] Unknown tool `{tool_name}`. Available: [{available}]"

        raw = (raw_arguments or "{}").strip()
        try:
            validated = tool.args_model.model_validate_json(raw)
        except ValidationError as exc:
            for err in exc.errors():
                if err.get("type") == "json_invalid":
                    return (
                        None,
                        f"[INVALID_JSON_ARGUMENTS] Malformed JSON for `{tool_name}`: {err['msg']}",
                    )
            return None, format_validation_error(tool_name, exc)

        return validated.model_dump(), None

    def build_approval_preview(
        self, tool_name: str, validated_args: dict[str, Any]
    ) -> tuple[str, str]:
        tool = self._tools[tool_name]
        if tool.preview_builder is not None:
            return tool.preview_builder(validated_args)
        return f"Execute `{tool_name}`", json.dumps(validated_args, ensure_ascii=False, indent=2)

    async def execute_validated(
        self,
        tool_name: str,
        validated_args: dict[str, Any],
        *,
        timeout_seconds: float = 20.0,
    ) -> tuple[str, str]:
        tool = self._tools[tool_name]
        try:
            coro = (
                tool.func(**validated_args)
                if tool.is_async
                else asyncio.to_thread(tool.func, **validated_args)
            )
            result = await asyncio.wait_for(coro, timeout=timeout_seconds)
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            return "success", text
        except asyncio.TimeoutError:
            return "timeout", f"[TOOL_TIMEOUT] `{tool_name}` exceeded {timeout_seconds:.1f}s timeout."
        except Exception as exc:
            return "error", f"[TOOL_RUNTIME_ERROR] `{tool_name}` failed ({type(exc).__name__}: {exc})."
