from __future__ import annotations

import sys
from pathlib import Path

import pytest

from forge_agent.tools.registry import ToolRegistry
from forge_agent.tools.workspace import WorkspacePathError, register_workspace_tools, resolve_safe_path


def test_path_traversal_is_blocked(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    (tmp_path / ".env").write_text("SECRET=123", encoding="utf-8")

    with pytest.raises(WorkspacePathError):
        resolve_safe_path(ws, "../.env")


async def test_read_grep_and_edit_uniqueness(tmp_path: Path) -> None:
    sample = tmp_path / "demo.py"
    sample.write_text("def foo():\n    return 1\n\ndef bar():\n    return 1\n", encoding="utf-8")

    registry = ToolRegistry()
    register_workspace_tools(registry, tmp_path)

    st, out = await registry.execute_validated("read_file", {"path": "demo.py", "start_line": 1, "end_line": 10})
    assert st == "success"
    assert "0001 | def foo():" in out

    st, grep_out = await registry.execute_validated("grep_search", {"pattern": "return 1"})
    assert st == "success"
    assert "demo.py:2:" in grep_out
    assert "demo.py:5:" in grep_out

    st, amb_out = await registry.execute_validated(
        "edit_file", {"path": "demo.py", "old_text": "return 1", "new_text": "return 2"}
    )
    assert st == "success"
    assert "AMBIGUOUS_MATCH" in amb_out
    assert "L2" in amb_out and "L5" in amb_out

    st, ok_out = await registry.execute_validated(
        "edit_file",
        {
            "path": "demo.py",
            "old_text": "def bar():\n    return 1",
            "new_text": "def bar():\n    return 42",
        },
    )
    assert st == "success"
    assert "[APPLIED]" in ok_out
    assert "+    return 42" in ok_out
    assert "return 42" in sample.read_text(encoding="utf-8")


async def test_run_command_and_timeout(tmp_path: Path) -> None:
    registry = ToolRegistry()
    register_workspace_tools(registry, tmp_path)

    py = f'"{sys.executable}"'
    st, out = await registry.execute_validated(
        "run_command", {"command": f"{py} -c \"print('hello-forge')\"", "timeout_sec": 5.0}
    )
    assert st == "success"
    assert "exit_code: 0" in out
    assert "hello-forge" in out

    st_to, out_to = await registry.execute_validated(
        "run_command",
        {"command": f"{py} -c \"import time; time.sleep(5)\"", "timeout_sec": 0.2},
    )
    assert st_to == "success"
    assert "COMMAND_TIMEOUT" in out_to
