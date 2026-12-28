from __future__ import annotations

import asyncio
import difflib
import re
from pathlib import Path
from typing import Annotated, Any, Awaitable, Callable

from pydantic import Field

from .registry import PermissionLevel, ToolRegistry

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".forge_data",
    "dist",
    "build",
}
MAX_READ_LINES = 150
MAX_GREP_HITS = 50


class WorkspacePathError(ValueError):
    pass


def resolve_safe_path(workspace_root: Path, rel_or_abs_path: str) -> Path:
    root = workspace_root.resolve()
    raw = Path(rel_or_abs_path)
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()

    if not candidate.is_relative_to(root):
        raise WorkspacePathError(
            f"Path '{rel_or_abs_path}' resolves outside workspace root '{root}'"
        )
    return candidate


def _truncate_head_tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head_len = max_chars // 2
    tail_len = max_chars - head_len - 80
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n\n... [{omitted} chars omitted] ...\n\n{text[-tail_len:]}"


def _find_all_match_lines(content: str, snippet: str) -> list[int]:
    lines: list[int] = []
    start = 0
    while True:
        idx = content.find(snippet, start)
        if idx == -1:
            break
        lines.append(content[:idx].count("\n") + 1)
        start = idx + 1
    return lines


def _compute_edit_preview(workspace_root: Path, args: dict[str, Any]) -> tuple[str, str]:
    path_str = str(args.get("path", ""))
    old_text = str(args.get("old_text", ""))
    new_text = str(args.get("new_text", ""))

    try:
        target = resolve_safe_path(workspace_root, path_str)
    except WorkspacePathError as exc:
        return f"Blocked edit: {path_str}", str(exc)

    if not target.exists():
        if old_text == "":
            preview_lines = [f"+ {ln}" for ln in new_text.splitlines()[:40]]
            return f"Create `{path_str}`", "\n".join(preview_lines)
        return f"Edit `{path_str}` (missing)", f"File not found: {path_str}"

    orig = target.read_text(encoding="utf-8", errors="replace")
    hits = _find_all_match_lines(orig, old_text)
    if len(hits) != 1:
        return (
            f"Edit `{path_str}` ({len(hits)} matches)",
            f"old_text matched {len(hits)} times in `{path_str}` (lines: {hits}).",
        )

    updated = orig.replace(old_text, new_text, 1)
    diff_text = "".join(
        difflib.unified_diff(
            orig.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{path_str}",
            tofile=f"b/{path_str}",
            n=3,
        )
    )
    return f"Edit `{path_str}` (L{hits[0]})", diff_text or "(no diff)"


def _iter_workspace_files(base: Path) -> list[Path]:
    results: list[Path] = []
    stack = [base]
    while stack:
        current = stack.pop()
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for child in children:
            if child.name in IGNORED_DIRS:
                continue
            if child.is_dir():
                stack.append(child)
            elif child.is_file():
                results.append(child)
    return results


def register_workspace_tools(
    registry: ToolRegistry,
    workspace_root: Path,
    *,
    max_output_chars: int = 8000,
    on_before_edit: Callable[[Path], Awaitable[Any]] | None = None,
) -> None:
    root = workspace_root.resolve()

    @registry.register(name="read_file", permission=PermissionLevel.READ_ONLY)
    def read_file(
        path: Annotated[str, Field(min_length=1, description="Relative path within workspace")],
        start_line: Annotated[int, Field(ge=1, description="1-based inclusive start line")] = 1,
        end_line: Annotated[int, Field(ge=1, description="1-based inclusive end line (max 150 lines)")] = 120,
    ) -> str:
        """Read a line range from a workspace file with line numbers, or list a directory."""
        target = resolve_safe_path(root, path)
        if not target.exists():
            return f"[FILE_NOT_FOUND] {path}"
        if target.is_dir():
            entries = sorted(
                p.name + ("/" if p.is_dir() else "")
                for p in target.iterdir()
                if p.name not in IGNORED_DIRS
            )
            return f"[DIRECTORY] {path} ({len(entries)} entries):\n" + "\n".join(entries[:80])

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total == 0:
            return f"[EMPTY_FILE] {path}"

        s = min(start_line, total)
        e = min(end_line, s + MAX_READ_LINES - 1, total)
        numbered = [f"{i:04d} | {lines[i - 1]}" for i in range(s, e + 1)]
        header = f"# {path} (L{s}-L{e} / {total})\n"
        return _truncate_head_tail(header + "\n".join(numbered), max_output_chars)

    @registry.register(name="grep_search", permission=PermissionLevel.READ_ONLY)
    def grep_search(
        pattern: Annotated[str, Field(min_length=1, description="Regex pattern to search for")],
        path: Annotated[str, Field(min_length=1, description="Subpath to search, defaults to '.'")] = ".",
        case_sensitive: Annotated[bool, Field(description="Case-sensitive match")] = False,
    ) -> str:
        """Search workspace text files with a regex pattern and return path:line:text matches."""
        base = resolve_safe_path(root, path)
        if not base.exists():
            return f"[PATH_NOT_FOUND] {path}"

        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            regex = re.compile(pattern, flags)
        except re.error as exc:
            return f"[INVALID_REGEX] {exc}"

        files = [base] if base.is_file() else _iter_workspace_files(base)
        hits: list[str] = []
        truncated = False

        for file_path in files:
            try:
                if file_path.stat().st_size > 1_000_000:
                    continue
                raw = file_path.read_bytes()
                if b"\x00" in raw[:1024]:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue

            rel = file_path.relative_to(root).as_posix()
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:160]}")
                    if len(hits) >= MAX_GREP_HITS:
                        truncated = True
                        break
            if truncated:
                break

        if not hits:
            return f"No matches for `{pattern}` in `{path}`."
        footer = f"\n... (truncated to first {MAX_GREP_HITS} matches)" if truncated else ""
        return "\n".join(hits) + footer

    @registry.register(
        name="edit_file",
        permission=PermissionLevel.REQUIRE_APPROVAL,
        preview_builder=lambda args: _compute_edit_preview(root, args),
    )
    async def edit_file(
        path: Annotated[str, Field(min_length=1, description="Relative path to target file")],
        old_text: Annotated[str, Field(description="Exact text to replace; empty string creates a new file")],
        new_text: Annotated[str, Field(description="Replacement text")],
    ) -> str:
        """Apply an exact search/replace edit to a workspace file. old_text must match uniquely."""
        target = resolve_safe_path(root, path)

        if not target.exists():
            if old_text != "":
                return f"[FILE_NOT_FOUND] `{path}` does not exist. Pass empty old_text to create it."
            if on_before_edit is not None:
                await on_before_edit(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(new_text, encoding="utf-8")
            return f"[CREATED] {path} ({len(new_text.splitlines())} lines)"

        if old_text == "":
            return f"[EDIT_CONFLICT] `{path}` already exists; provide a unique old_text snippet."

        orig = target.read_text(encoding="utf-8")
        hits = _find_all_match_lines(orig, old_text)
        if len(hits) == 0:
            return f"[MATCH_NOT_FOUND] old_text not found in `{path}`. Re-read the file before retrying."
        if len(hits) > 1:
            locs = ", ".join(f"L{ln}" for ln in hits[:8])
            return (
                f"[AMBIGUOUS_MATCH] old_text matched {len(hits)} times in `{path}` ({locs}). "
                "Include more surrounding context lines."
            )

        if on_before_edit is not None:
            await on_before_edit(target)
        updated = orig.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        diff_text = "".join(
            difflib.unified_diff(
                orig.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                n=2,
            )
        )
        return f"[APPLIED] {path} (L{hits[0]}):\n{diff_text}"

    @registry.register(
        name="run_command",
        permission=PermissionLevel.REQUIRE_APPROVAL,
        preview_builder=lambda args: (
            f"Run command (timeout {args.get('timeout_sec', 15)}s)",
            f"cwd: {root}\ncmd: {args.get('command', '')}",
        ),
    )
    async def run_command(
        command: Annotated[str, Field(min_length=1, description="Shell command to execute in workspace root")],
        timeout_sec: Annotated[float, Field(gt=0, le=120.0, description="Timeout in seconds")] = 15.0,
    ) -> str:
        """Run a shell command in the workspace root and return exit code, stdout, and stderr."""
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            except asyncio.TimeoutError:
                proc.kill()
                try:
                    await asyncio.wait_for(proc.communicate(), timeout=2.0)
                except asyncio.TimeoutError:
                    await proc.wait()
                return f"[COMMAND_TIMEOUT] Killed after {timeout_sec:.1f}s: {command}"
        finally:
            transport = getattr(proc, "_transport", None)
            if transport is not None:
                transport.close()
            # Yield one loop tick so Windows ProactorEventLoop finishes pipe cleanup before loop shutdown.
            await asyncio.sleep(0)

        stdout_s = stdout_b.decode("utf-8", errors="replace").strip()
        stderr_s = stderr_b.decode("utf-8", errors="replace").strip()
        parts = [f"exit_code: {proc.returncode}"]
        if stdout_s:
            parts.append(f"--- STDOUT ---\n{stdout_s}")
        if stderr_s:
            parts.append(f"--- STDERR ---\n{stderr_s}")
        return _truncate_head_tail("\n".join(parts), max_output_chars)
