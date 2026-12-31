from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import httpx
from openai import AsyncOpenAI
from pydantic import Field

from .config import Settings
from .context import ContextManager
from .events import (
    ApprovalDecision,
    ApprovalRequestEvent,
    ContextCompactedEvent,
    DoneEvent,
    ErrorEvent,
    TextDeltaEvent,
    ToolEndEvent,
    ToolStartEvent,
)
from .runtime import AgentRuntime
from .storage import SQLiteStorage
from .tools.registry import PermissionLevel, ToolRegistry

try:
    from harbor.agents.base import BaseAgent as _HarborBaseAgent
    from harbor.agents.capabilities import AgentCapabilities as _HarborCapabilities
except ImportError:
    _HarborCapabilities = None  # type: ignore[assignment]

    class _HarborBaseAgent:  # type: ignore[no-redef]
        """Fallback base class when optional `harbor` package is not installed."""

        def __init__(
            self,
            logs_dir: Path,
            model_name: str | None = None,
            logger: logging.Logger | None = None,
            **kwargs: Any,
        ) -> None:
            self.logs_dir = Path(logs_dir)
            self.model_name = model_name
            self.logger = logger or logging.getLogger(__name__)

logger = logging.getLogger(__name__)

_CONTAINER_EDIT_SCRIPT = r"""
import base64, json, pathlib, sys
payload = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
target = pathlib.Path(payload["path"])
old_text = payload["old_text"]
new_text = payload["new_text"]
if not target.exists():
    print(f"[FILE_NOT_FOUND] `{payload['path']}` does not exist. Pass empty old_text to create it.")
    sys.exit(0)
orig = target.read_text(encoding="utf-8")
count = orig.count(old_text)
if count == 0:
    print(f"[MATCH_NOT_FOUND] old_text not found in `{payload['path']}`. Re-read the file before retrying.")
    sys.exit(0)
if count > 1:
    print(f"[AMBIGUOUS_MATCH] old_text matched {count} times in `{payload['path']}`. Include more surrounding context.")
    sys.exit(0)
updated = orig.replace(old_text, new_text, 1)
target.write_text(updated, encoding="utf-8")
print(f"[UPDATED] {payload['path']} ({len(updated.splitlines())} lines)")
""".strip()


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    omitted = len(text) - max_chars
    return f"{text[:half]}\n... [truncated {omitted} chars] ...\n{text[-half:]}"


def register_harbor_container_tools(
    registry: ToolRegistry,
    environment: Any,
    *,
    host_state_dir: Path | None = None,
    max_output_chars: int = 12000,
    default_timeout_sec: int = 180,
) -> None:
    """Register container-bridged tools that operate exclusively via Harbor's BaseEnvironment.exec."""
    scratch_root = (
        (host_state_dir / ".forge_data" / "scratch").resolve()
        if host_state_dir is not None
        else None
    )

    @registry.register(name="run_command", permission=PermissionLevel.REQUIRE_APPROVAL)
    async def run_command(
        command: Annotated[str, Field(min_length=1, description="Shell command to execute inside the container")],
        cwd: Annotated[str | None, Field(description="Optional working directory inside the container")] = None,
        timeout_sec: Annotated[int, Field(ge=1, le=600, description="Timeout in seconds")] = default_timeout_sec,
    ) -> str:
        """Execute a shell command inside the isolated benchmark container and return exit code, stdout, and stderr."""
        res = await environment.exec(command=command, cwd=cwd, timeout_sec=timeout_sec)
        stdout = (res.stdout or "").strip()
        stderr = (res.stderr or "").strip()
        parts = [f"exit_code: {res.return_code}"]
        if stdout:
            parts.append(f"stdout:\n{stdout}")
        if stderr:
            parts.append(f"stderr:\n{stderr}")
        return _truncate_text("\n\n".join(parts), max_output_chars)

    @registry.register(name="read_file", permission=PermissionLevel.READ_ONLY)
    async def read_file(
        path: Annotated[str, Field(min_length=1, description="Path to a file inside the container")],
        start_line: Annotated[int, Field(ge=1, description="1-based start line")] = 1,
        end_line: Annotated[int, Field(ge=1, description="1-based inclusive end line")] = 200,
    ) -> str:
        """Read a line range from a text file inside the container with line numbers."""
        if end_line < start_line:
            return "[INVALID_RANGE] end_line must be >= start_line"

        # Serve host-side offloaded tool outputs seamlessly even when prefixed with a container cwd.
        normalized = path.replace("\\", "/")
        scratch_marker = ".forge_data/scratch/"
        if scratch_root is not None and (
            normalized.startswith(scratch_marker) or f"/{scratch_marker}" in normalized
        ):
            rel_inside = normalized.split(scratch_marker, 1)[1]
            candidate = (scratch_root / rel_inside).resolve()
            if not candidate.is_relative_to(scratch_root):
                return f"[ACCESS_DENIED] Path escapes scratch directory: `{path}`"
            if not candidate.is_file():
                return f"[FILE_NOT_FOUND] `{path}`"
            all_lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
            total_lines = len(all_lines)
            slice_lines = all_lines[start_line - 1 : end_line]
            numbered = [
                f"{idx:4d} | {line}" for idx, line in enumerate(slice_lines, start=start_line)
            ]
            header = f"File: {path} (lines {start_line}-{min(end_line, total_lines)} of {total_lines})"
            body = "\n".join(numbered) if numbered else "(empty range)"
            return _truncate_text(f"{header}\n{body}", max_output_chars)

        quoted = shlex.quote(path)
        cmd = (
            f"if [ ! -e {quoted} ]; then echo '[FILE_NOT_FOUND]'; exit 0; fi; "
            f"if [ -d {quoted} ]; then echo '[IS_DIRECTORY]'; exit 0; fi; "
            f"awk -v s={start_line} -v e={end_line} "
            f"'NR>=s && NR<=e {{printf \"%4d | %s\\n\", NR, $0}} END {{printf \"__TOTAL_LINES__:%d\\n\", NR}}' {quoted}"
        )
        res = await environment.exec(command=cmd, timeout_sec=20)
        raw = (res.stdout or "").rstrip("\n")
        if raw == "[FILE_NOT_FOUND]":
            return f"[FILE_NOT_FOUND] `{path}`"
        if raw == "[IS_DIRECTORY]":
            return f"[IS_DIRECTORY] `{path}` is a directory; list it with run_command."
        if res.return_code != 0:
            err = (res.stderr or "").strip()
            return f"[READ_ERROR] exit_code={res.return_code}: {err}"

        lines = raw.splitlines()
        total_lines = 0
        if lines and lines[-1].startswith("__TOTAL_LINES__:"):
            try:
                total_lines = int(lines[-1].split(":", 1)[1])
            except ValueError:
                total_lines = 0
            lines = lines[:-1]

        header = f"File: {path} (lines {start_line}-{min(end_line, total_lines)} of {total_lines})"
        body = "\n".join(lines) if lines else "(empty range)"
        return _truncate_text(f"{header}\n{body}", max_output_chars)

    @registry.register(name="grep_search", permission=PermissionLevel.READ_ONLY)
    async def grep_search(
        pattern: Annotated[str, Field(min_length=1, description="Extended regex pattern to search for")],
        path: Annotated[str, Field(min_length=1, description="Directory or file path inside the container")] = ".",
        case_sensitive: Annotated[bool, Field(description="Case-sensitive match")] = False,
    ) -> str:
        """Search text files inside the container with grep -rnE and return matching lines."""
        flag = "-rnE" if case_sensitive else "-rniE"
        cmd = (
            f"grep {flag} --binary-files=without-match --exclude-dir=.git --exclude-dir=__pycache__ "
            f"-- {shlex.quote(pattern)} {shlex.quote(path)} | head -n 80"
        )
        res = await environment.exec(command=cmd, timeout_sec=30)
        stdout = (res.stdout or "").strip()
        if not stdout:
            return f"No matches for `{pattern}` in `{path}`."
        return _truncate_text(stdout, max_output_chars)

    @registry.register(name="edit_file", permission=PermissionLevel.REQUIRE_APPROVAL)
    async def edit_file(
        path: Annotated[str, Field(min_length=1, description="Path to target file inside the container")],
        old_text: Annotated[str, Field(description="Exact unique text to replace; empty string writes/creates file")],
        new_text: Annotated[str, Field(description="Replacement or new file content")],
    ) -> str:
        """Create a file (empty old_text) or apply an exact unique search/replace edit inside the container."""
        if old_text == "":
            b64 = base64.b64encode(new_text.encode("utf-8")).decode("ascii")
            quoted = shlex.quote(path)
            cmd = (
                f"mkdir -p \"$(dirname {quoted})\" && "
                f"printf '%s' {shlex.quote(b64)} | base64 -d > {quoted}"
            )
            res = await environment.exec(command=cmd, timeout_sec=20)
            if res.return_code != 0:
                return f"[WRITE_ERROR] exit_code={res.return_code}: {(res.stderr or '').strip()}"
            return f"[WRITTEN] {path} ({len(new_text.splitlines())} lines)"

        payload_b64 = base64.b64encode(
            json.dumps({"path": path, "old_text": old_text, "new_text": new_text}).encode("utf-8")
        ).decode("ascii")
        cmd = f"python3 -c {shlex.quote(_CONTAINER_EDIT_SCRIPT)} {shlex.quote(payload_b64)}"
        res = await environment.exec(command=cmd, timeout_sec=20)
        stdout = (res.stdout or "").strip()
        stderr = (res.stderr or "").strip()
        if res.return_code != 0:
            return f"[EDIT_ERROR] exit_code={res.return_code}: {stderr or stdout}"
        return stdout or f"[UPDATED] {path}"


class ForgeHarborAgent(_HarborBaseAgent):
    """Harbor external agent adapter running Forge Agent's ReAct runtime against Harbor containers."""

    if _HarborCapabilities is not None:
        capabilities = _HarborCapabilities(reasoning_effort=True)

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        logger: logging.Logger | None = None,
        *,
        max_steps: int = 30,
        tool_timeout_seconds: float = 180.0,
        max_output_chars: int = 12000,
        context_token_budget: int = 64000,
        reasoning_effort: str | None = None,
        effort: str | None = None,
        trust_env: bool | str | None = None,
        llm_timeout_seconds: float | None = None,
        env_file: str | None = None,
        client_factory: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, logger=logger, **kwargs)
        self.max_steps = int(max_steps)
        self.tool_timeout_seconds = float(tool_timeout_seconds)
        self.max_output_chars = int(max_output_chars)
        self.context_token_budget = int(context_token_budget)
        self.reasoning_effort = (reasoning_effort or effort or "").strip() or None
        if isinstance(trust_env, str):
            self.trust_env_override: bool | None = trust_env.strip().lower() not in {"0", "false", "no"}
        else:
            self.trust_env_override = trust_env
        self.llm_timeout_override = (
            float(llm_timeout_seconds) if llm_timeout_seconds is not None else None
        )
        self.env_file = env_file
        self._client_factory = client_factory
        self._container_cwd = "/app"

    @staticmethod
    def name() -> str:
        return "forge-agent"

    def version(self) -> str | None:
        return "0.1.0"

    def _resolve_model_connection(self) -> tuple[str, str, str, str | None, bool, float]:
        if self.env_file:
            settings = Settings(_env_file=self.env_file)  # type: ignore[call-arg]
        else:
            settings = Settings()

        api_key = settings.api_key.get_secret_value().strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        base_url = settings.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

        chosen_model = settings.model
        if self.model_name:
            raw_name = self.model_name.strip()
            if "/" in raw_name:
                _, suffix = raw_name.split("/", 1)
                chosen_model = suffix or raw_name
            else:
                chosen_model = raw_name

        resolved_effort = self.reasoning_effort or settings.reasoning_effort or None
        resolved_trust_env = (
            self.trust_env_override if self.trust_env_override is not None else settings.trust_env
        )
        resolved_llm_timeout = (
            self.llm_timeout_override
            if self.llm_timeout_override is not None
            else settings.llm_timeout_seconds
        )

        if not api_key and self._client_factory is None:
            raise ValueError(
                "Missing FORGE_API_KEY (or OPENAI_API_KEY) for ForgeHarborAgent. "
                "Configure .env or pass --ak env_file=/path/to/.env."
            )
        return (
            api_key,
            base_url,
            chosen_model,
            resolved_effort,
            resolved_trust_env,
            resolved_llm_timeout,
        )

    async def setup(self, environment: Any) -> None:
        res = await environment.exec(command="pwd", timeout_sec=15)
        if res.return_code == 0 and res.stdout:
            self._container_cwd = res.stdout.strip().splitlines()[-1]

    async def run(
        self,
        instruction: str,
        environment: Any,
        context: Any,
    ) -> None:
        t0 = time.perf_counter()
        self.logs_dir = Path(self.logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        state_dir = self.logs_dir / "forge_state"
        state_dir.mkdir(parents=True, exist_ok=True)
        trace_path = self.logs_dir / "forge-trace.jsonl"

        (
            api_key,
            base_url,
            resolved_model,
            resolved_effort,
            resolved_trust_env,
            resolved_llm_timeout,
        ) = self._resolve_model_connection()
        storage = SQLiteStorage(state_dir / "trial.db")
        await storage.initialize()

        client: Any = (
            self._client_factory()
            if self._client_factory is not None
            else AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=resolved_llm_timeout,
                http_client=httpx.AsyncClient(
                    trust_env=resolved_trust_env,
                    timeout=resolved_llm_timeout,
                ),
            )
        )

        trace_records: list[dict[str, Any]] = [
            {
                "event": "trial_start",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model": resolved_model,
                "reasoning_effort": resolved_effort,
                "container_cwd": self._container_cwd,
                "max_steps": self.max_steps,
            }
        ]
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_steps = 0
        tool_calls = 0
        tool_errors = 0
        error_message: str | None = None

        try:
            sess = await storage.create_session(state_dir, title="harbor-trial")
            registry = ToolRegistry()
            register_harbor_container_tools(
                registry,
                environment,
                host_state_dir=state_dir,
                max_output_chars=self.max_output_chars,
                default_timeout_sec=int(self.tool_timeout_seconds),
            )

            runtime = AgentRuntime(
                client=client,
                model=resolved_model,
                storage=storage,
                registry=registry,
                workspace_root=state_dir,
                max_steps=self.max_steps,
                tool_timeout_seconds=self.tool_timeout_seconds,
                reasoning_effort=resolved_effort,
                context_manager=ContextManager(
                    state_dir,
                    token_budget=self.context_token_budget,
                ),
            )

            async def _auto_approve(req: ApprovalRequestEvent) -> ApprovalDecision:
                return ApprovalDecision(approved=True)

            container_prompt = (
                f"Container working directory: `{self._container_cwd}`.\n"
                "All tools operate directly inside this isolated Linux container.\n"
                "Execution discipline:\n"
                "1. Verify before finishing: run a real script or test inside the container covering "
                "all stated requirements, edge cases, concurrency bounds, and preference/tie-breaker rules.\n"
                "2. Compute programmatically: for scheduling, parsing, or data aggregation, write a short "
                "script to check all candidates and constraints rather than computing by hand.\n"
                "3. Keep changes scoped: do not rewrite Git commit history unless the task explicitly requires it.\n"
                "4. Large tool outputs offloaded to `.forge_data/scratch/*.txt` can be inspected via `read_file`.\n\n"
                f"Task instruction:\n{instruction}"
            )

            step_text_buf: list[str] = []
            async for event in runtime.run_turn(
                sess.id,
                container_prompt,
                mode="agent",
                approval_handler=_auto_approve,
            ):
                if isinstance(event, TextDeltaEvent):
                    step_text_buf.append(event.delta)
                elif isinstance(event, ToolStartEvent):
                    if step_text_buf:
                        trace_records.append({"event": "assistant_text", "text": "".join(step_text_buf)})
                        step_text_buf.clear()
                    trace_records.append(
                        {
                            "event": "tool_start",
                            "step": event.step,
                            "tool_call_id": event.tool_call_id,
                            "tool_name": event.tool_name,
                            "arguments": event.arguments,
                        }
                    )
                elif isinstance(event, ToolEndEvent):
                    tool_calls += 1
                    if event.status in {"error", "timeout", "loop_blocked"}:
                        tool_errors += 1
                    trace_records.append(
                        {
                            "event": "tool_end",
                            "tool_call_id": event.tool_call_id,
                            "tool_name": event.tool_name,
                            "status": event.status,
                            "duration_ms": event.duration_ms,
                            "output_preview": event.output_preview,
                        }
                    )
                elif isinstance(event, ContextCompactedEvent):
                    trace_records.append(
                        {
                            "event": "context_compacted",
                            "strategy": event.strategy,
                            "before_tokens": event.before_tokens,
                            "after_tokens": event.after_tokens,
                        }
                    )
                elif isinstance(event, ErrorEvent):
                    error_message = event.message
                    trace_records.append({"event": "error", "message": event.message})
                elif isinstance(event, DoneEvent):
                    if step_text_buf:
                        trace_records.append({"event": "assistant_text", "text": "".join(step_text_buf)})
                        step_text_buf.clear()
                    total_steps = event.total_steps
                    total_prompt_tokens = event.prompt_tokens
                    total_completion_tokens = event.completion_tokens
                    trace_records.append(
                        {
                            "event": "done",
                            "total_steps": event.total_steps,
                            "prompt_tokens": event.prompt_tokens,
                            "completion_tokens": event.completion_tokens,
                        }
                    )
        except asyncio.CancelledError:
            trace_records.append({"event": "cancelled"})
            raise
        finally:
            duration_ms = int((time.perf_counter() - t0) * 1000)
            trace_records.append(
                {
                    "event": "trial_end",
                    "duration_ms": duration_ms,
                    "steps": total_steps,
                    "tool_calls": tool_calls,
                    "tool_errors": tool_errors,
                    "error": error_message,
                }
            )
            trace_path.write_text(
                "\n".join(json.dumps(rec, ensure_ascii=False) for rec in trace_records) + "\n",
                encoding="utf-8",
            )

            if context is not None:
                if hasattr(context, "n_input_tokens"):
                    context.n_input_tokens = total_prompt_tokens
                if hasattr(context, "n_output_tokens"):
                    context.n_output_tokens = total_completion_tokens
                if hasattr(context, "metadata"):
                    existing_meta = dict(getattr(context, "metadata", None) or {})
                    existing_meta.update(
                        {
                            "agent": self.name(),
                            "version": self.version(),
                            "model": resolved_model,
                            "reasoning_effort": resolved_effort,
                            "steps": total_steps,
                            "tool_calls": tool_calls,
                            "tool_errors": tool_errors,
                            "duration_ms": duration_ms,
                            "trace_path": str(trace_path),
                            "error": error_message,
                        }
                    )
                    context.metadata = existing_meta

            if isinstance(client, AsyncOpenAI):
                await client.close()
            await storage.close()


_VERIFIER_INFRA_SIGNATURES = (
    "502  Bad Gateway",
    "502 Bad Gateway",
    "curl: command not found",
    "uvx: command not found",
    "Unable to fetch some archives",
    "Temporary failure resolving",
)


def summarize_harbor_jobs(job_dirs: list[Path]) -> dict[str, Any]:
    """Aggregate one or more Harbor job directories into a unified multi-round report."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    total_input = 0
    total_output = 0
    models_seen: set[str] = set()
    efforts_seen: set[str] = set()
    infra_anomalies: list[str] = []

    for job_dir in job_dirs:
        if not job_dir.is_dir():
            raise FileNotFoundError(f"Harbor job directory not found: {job_dir}")
        for trial_dir in sorted(job_dir.iterdir()):
            res_file = trial_dir / "result.json"
            if not res_file.is_file():
                continue
            data = json.loads(res_file.read_text(encoding="utf-8"))
            task_name = str(data.get("task_name") or trial_dir.name)
            verifier_res = data.get("verifier_result") or {}
            rewards = verifier_res.get("rewards") or {}
            reward = float(rewards.get("reward", 0.0) or 0.0)
            passed = reward >= 1.0

            agent_res = data.get("agent_result") or {}
            meta = agent_res.get("metadata") or {}
            n_in = int(agent_res.get("n_input_tokens") or 0)
            n_out = int(agent_res.get("n_output_tokens") or 0)
            total_input += n_in
            total_output += n_out
            if meta.get("model"):
                models_seen.add(str(meta["model"]))
            if meta.get("reasoning_effort"):
                efforts_seen.add(str(meta["reasoning_effort"]))

            infra_error = False
            verifier_stdout = trial_dir / "verifier" / "test-stdout.txt"
            if not passed and verifier_stdout.is_file():
                vtxt = verifier_stdout.read_text(encoding="utf-8", errors="replace")
                if any(sig in vtxt for sig in _VERIFIER_INFRA_SIGNATURES):
                    infra_error = True
                    infra_anomalies.append(f"{job_dir.name}/{trial_dir.name}")

            by_task.setdefault(task_name, []).append(
                {
                    "job_dir": job_dir.name,
                    "trial_name": trial_dir.name,
                    "passed": passed,
                    "reward": reward,
                    "steps": int(meta.get("steps") or 0),
                    "tool_calls": int(meta.get("tool_calls") or 0),
                    "tool_errors": int(meta.get("tool_errors") or 0),
                    "duration_ms": int(meta.get("duration_ms") or 0),
                    "input_tokens": n_in,
                    "output_tokens": n_out,
                    "infra_error": infra_error,
                    "error": meta.get("error"),
                }
            )

    all_attempts = [item for group in by_task.values() for item in group]
    total_attempts = len(all_attempts)
    passed_attempts = sum(1 for item in all_attempts if item["passed"])
    tasks_passing_all = sum(
        1 for group in by_task.values() if group and all(item["passed"] for item in group)
    )
    tasks_passing_any = sum(
        1 for group in by_task.values() if any(item["passed"] for item in group)
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "job_dirs": [str(d) for d in job_dirs],
        "models": sorted(models_seen),
        "reasoning_efforts": sorted(efforts_seen),
        "total_tasks": len(by_task),
        "total_attempts": total_attempts,
        "passed_attempts": passed_attempts,
        "attempt_pass_rate": (
            round(passed_attempts / total_attempts * 100.0, 2) if total_attempts else 0.0
        ),
        "tasks_passing_all": tasks_passing_all,
        "tasks_passing_any": tasks_passing_any,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_tokens": total_input + total_output,
        "avg_steps": (
            round(sum(a["steps"] for a in all_attempts) / total_attempts, 2)
            if total_attempts
            else 0.0
        ),
        "avg_duration_ms": (
            round(sum(a["duration_ms"] for a in all_attempts) / total_attempts, 1)
            if total_attempts
            else 0.0
        ),
        "verifier_infra_anomalies": infra_anomalies,
        "tasks": by_task,
    }


def render_harbor_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Forge Agent — Harbor Terminal-Bench 2.0 Summary",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Models**: `{', '.join(summary['models']) or 'unknown'}`",
        f"- **Reasoning Effort**: `{', '.join(summary['reasoning_efforts']) or 'default'}`",
        f"- **Total Tasks**: `{summary['total_tasks']}`",
        f"- **Total Attempts**: `{summary['total_attempts']}`",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Attempt Pass Rate | **{summary['attempt_pass_rate']:.2f}%** ({summary['passed_attempts']}/{summary['total_attempts']}) |",
        f"| Tasks Passing All Rounds | **{summary['tasks_passing_all']}/{summary['total_tasks']}** |",
        f"| Tasks Passing >= 1 Round | **{summary['tasks_passing_any']}/{summary['total_tasks']}** |",
        f"| Avg Steps | {summary['avg_steps']:.2f} |",
        f"| Avg Duration | {summary['avg_duration_ms'] / 1000:.1f} s |",
        f"| Total Tokens | {summary['total_tokens']} (in={summary['total_input_tokens']}, out={summary['total_output_tokens']}) |",
        f"| Verifier Infra Anomalies | {len(summary['verifier_infra_anomalies'])} |",
        "",
        "## Per-Task Breakdown",
        "",
        "| Task | Passed / Rounds | Avg Steps | Avg Duration | Notes |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for task_name in sorted(summary["tasks"].keys()):
        group = summary["tasks"][task_name]
        p_cnt = sum(1 for a in group if a["passed"])
        avg_st = sum(a["steps"] for a in group) / len(group)
        avg_s = sum(a["duration_ms"] for a in group) / len(group) / 1000.0
        infra_cnt = sum(1 for a in group if a["infra_error"])
        note = f"{infra_cnt} verifier infra error(s)" if infra_cnt else ("all pass" if p_cnt == len(group) else "")
        lines.append(
            f"| `{task_name}` | **{p_cnt}/{len(group)}** | {avg_st:.1f} | {avg_s:.1f} s | {note or '-'} |"
        )
    lines.append("")
    return "\n".join(lines)


def _cli_main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m forge_agent.harbor_agent",
        description="Aggregate Harbor benchmark job directories into JSON and Markdown summaries.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sum = sub.add_parser("summarize", help="Summarize one or more Harbor job directories")
    p_sum.add_argument("job_dirs", nargs="+", help="Paths to Harbor job directories")
    p_sum.add_argument("--out", default="", help="Optional output prefix (writes <prefix>.json and <prefix>.md)")
    args = parser.parse_args()

    if args.cmd == "summarize":
        summary = summarize_harbor_jobs([Path(p) for p in args.job_dirs])
        md = render_harbor_summary_markdown(summary)
        print(md)
        if args.out:
            prefix = Path(args.out)
            prefix.parent.mkdir(parents=True, exist_ok=True)
            json_p = prefix.with_suffix(".json")
            md_p = prefix.with_suffix(".md")
            json_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            md_p.write_text(md, encoding="utf-8")
            print(f"Saved: {json_p} | {md_p}", file=sys.stderr)


if __name__ == "__main__":
    _cli_main()
