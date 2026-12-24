from __future__ import annotations

import asyncio
from typing import Annotated, Literal

from pydantic import Field

from forge_agent.tools.registry import PermissionLevel, ToolRegistry


def test_schema_generation_and_strict_validation() -> None:
    registry = ToolRegistry()

    @registry.register(name="search_docs", permission=PermissionLevel.READ_ONLY)
    def search_docs(
        query: Annotated[str, Field(min_length=2, description="Search query")],
        mode: Annotated[Literal["fast", "deep"], Field(description="Search mode")] = "fast",
    ) -> str:
        """Search documents in the local index."""
        return f"{mode}:{query}"

    schemas = registry.openai_schemas
    assert len(schemas) == 1
    params = schemas[0]["function"]["parameters"]
    assert "title" not in params
    assert params["additionalProperties"] is False
    assert params["properties"]["mode"]["enum"] == ["fast", "deep"]

    parsed, err = registry.validate_raw_arguments("search_docs", '{"query": "FastAPI"}')
    assert err is None
    assert parsed == {"query": "FastAPI", "mode": "fast"}

    parsed_bad, err_bad = registry.validate_raw_arguments(
        "search_docs", '{"query": "a", "mode": "ultra", "ghost": 1}'
    )
    assert parsed_bad is None
    assert err_bad is not None
    assert "PARAMETER_VALIDATION_ERROR" in err_bad
    assert "mode" in err_bad
    assert "ghost" in err_bad

    parsed_json_err, err_json = registry.validate_raw_arguments("search_docs", '{"query": ')
    assert parsed_json_err is None
    assert err_json is not None
    assert "INVALID_JSON_ARGUMENTS" in err_json


async def test_async_tool_timeout_isolation() -> None:
    registry = ToolRegistry()

    @registry.register(name="slow_task", permission=PermissionLevel.READ_ONLY)
    async def slow_task() -> str:
        """Sleep longer than timeout."""
        await asyncio.sleep(2.0)
        return "done"

    status, output = await registry.execute_validated("slow_task", {}, timeout_seconds=0.05)
    assert status == "timeout"
    assert "TOOL_TIMEOUT" in output
