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
    openai_schema: dict[str, Any]
    args_model: type[BaseModel] | None = None
    json_schema: dict[str, Any] | None = None
    takes_args_dict: bool = False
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


def _matches_json_type(value: Any, expected_type: str | list[str]) -> bool:
    if isinstance(expected_type, list):
        return any(_matches_json_type(value, t) for t in expected_type)
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def _validate_against_json_schema(
    tool_name: str, data: dict[str, Any], schema: dict[str, Any]
) -> str | None:
    errors: list[str] = []
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []

    for req_key in required:
        if req_key not in data:
            errors.append(f"- `{req_key}`: Field required")

    if schema.get("additionalProperties") is False:
        for key in data:
            if key not in props:
                errors.append(f"- `{key}`: Extra inputs are not permitted")

    for key, val in data.items():
        prop_schema = props.get(key)
        if not isinstance(prop_schema, dict):
            continue
        expected_type = prop_schema.get("type")
        if expected_type is not None and not _matches_json_type(val, expected_type):
            errors.append(f"- `{key}`: Expected type {expected_type} (got: {val!r})")
            continue
        enum_vals = prop_schema.get("enum")
        if isinstance(enum_vals, list) and val not in enum_vals:
            errors.append(f"- `{key}`: Must be one of {enum_vals} (got: {val!r})")

    if not errors:
        return None
    header = f"[PARAMETER_VALIDATION_ERROR] Invalid arguments for `{tool_name}`:"
    footer = "Fix the arguments according to the tool JSON schema and retry."
    return "\n".join([header, *errors, footer])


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

    def register_external(
        self,
        *,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[[dict[str, Any]], Any],
        permission: PermissionLevel = PermissionLevel.REQUIRE_APPROVAL,
        preview_builder: PreviewBuilder | None = None,
    ) -> None:
        normalized_schema = _strip_titles(dict(input_schema or {}))
        normalized_schema.setdefault("type", "object")
        normalized_schema.setdefault("properties", {})

        openai_schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description.strip() or f"External tool {name}",
                "parameters": normalized_schema,
            },
        }
        self._tools[name] = RegisteredTool(
            name=name,
            description=description.strip() or f"External tool {name}",
            permission=permission,
            func=handler,
            is_async=inspect.iscoroutinefunction(handler),
            openai_schema=openai_schema,
            json_schema=normalized_schema,
            takes_args_dict=True,
            preview_builder=preview_builder,
        )

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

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
        if tool.args_model is not None:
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

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, f"[INVALID_JSON_ARGUMENTS] Malformed JSON for `{tool_name}`: {exc.msg}"

        if not isinstance(parsed, dict):
            return None, f"[PARAMETER_VALIDATION_ERROR] Arguments for `{tool_name}` must be a JSON object."

        if tool.json_schema is not None:
            schema_err = _validate_against_json_schema(tool_name, parsed, tool.json_schema)
            if schema_err is not None:
                return None, schema_err
        return parsed, None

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
            if tool.takes_args_dict:
                coro = (
                    tool.func(validated_args)
                    if tool.is_async
                    else asyncio.to_thread(tool.func, validated_args)
                )
            else:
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
