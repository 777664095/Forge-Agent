from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import httpx
import pytest

from forge_agent.config import Settings
from forge_agent.evals import (
    EvalReport,
    default_tasks_path,
    load_eval_tasks,
    render_markdown_report,
    run_eval_suite,
    save_eval_report,
    verify_suite_environment,
)
from forge_agent.harbor_agent import (
    ForgeHarborAgent,
    register_harbor_container_tools,
    render_harbor_summary_markdown,
    summarize_harbor_jobs,
)
from forge_agent.server import app, lifespan
from forge_agent.tools import ToolRegistry


async def test_eval_suite_mock_end_to_end_and_ab_report(tmp_path: Path) -> None:
    tasks_path = default_tasks_path()
    tasks = load_eval_tasks(tasks_path)
    assert len(tasks) == 6

    report = await run_eval_suite(
        tasks_path,
        runner_mode="mock",
        model="mock-eval-model",
    )

    assert report.total_tasks == 6
    assert report.passed_tasks == 6
    assert report.pass_rate == 100.0
    assert report.total_tokens > 0
    assert report.tasks_with_tool_errors >= 1
    assert report.recovered_tasks >= 1
    assert report.error_recovery_rate == 100.0
    assert set(report.category_summary.keys()) == {
        "bugfix",
        "feature",
        "refactor",
        "plan_safety",
        "exploration",
        "self_heal",
    }

    # Build a synthetic weaker baseline to verify A/B comparison rendering.
    baseline = EvalReport.model_validate(
        {
            **report.model_dump(),
            "run_id": "eval_baseline",
            "passed_tasks": 4,
            "pass_rate": 66.7,
            "avg_steps": report.avg_steps + 1.5,
            "total_tokens": report.total_tokens + 400,
        }
    )

    json_path, md_path = save_eval_report(report, tmp_path / "reports", baseline=baseline)
    assert json_path.exists()
    assert md_path.exists()

    reloaded = EvalReport.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert reloaded.run_id == report.run_id

    md_text = md_path.read_text(encoding="utf-8")
    assert "| Metric | Baseline | Current | Delta |" in md_text
    assert "+33.3%" in md_text
    assert "bugfix_discount_boundary" in md_text
    assert "recovered from tool error" in md_text

    standalone_md = render_markdown_report(report)
    assert "| Metric | Value |" in standalone_md


async def test_eval_suite_detects_failed_assertions(tmp_path: Path) -> None:
    custom_tasks = tmp_path / "custom.jsonl"
    task_payload = {
        "id": "unsolved_task",
        "category": "bugfix",
        "mode": "agent",
        "prompt": "Fix math_mod.py",
        "setup_files": {"math_mod.py": "def add(a, b):\n    return a - b\n"},
        "expected_file_contains": {"math_mod.py": ["return a + b"]},
        "expected_response_contains": ["verified"],
        "max_steps": 3,
    }
    custom_tasks.write_text(json.dumps(task_payload) + "\n", encoding="utf-8")

    report = await run_eval_suite(custom_tasks, runner_mode="mock")
    assert report.total_tasks == 1
    assert report.passed_tasks == 0
    assert report.pass_rate == 0.0
    assert report.results[0].passed is False
    assert any("missing expected snippet" in r for r in report.results[0].failure_reasons)
    assert any("final response missing" in r for r in report.results[0].failure_reasons)


async def test_web_console_and_server_endpoints_with_lifespan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FORGE_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("FORGE_API_KEY", "sk-test-placeholder")
    monkeypatch.setenv("FORGE_MODEL", "test-model-v1")

    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            index_res = await client.get("/")
            assert index_res.status_code == 200
            assert "text/html" in index_res.headers["content-type"]
            assert "forge-agent" in index_res.text
            assert "/api/v1/approvals/" in index_res.text
            assert 'data-mode="plan"' in index_res.text

            health_res = await client.get("/api/v1/health")
            assert health_res.status_code == 200
            health = health_res.json()
            assert health["status"] == "ok"
            assert health["model"] == "test-model-v1"
            assert health["sandbox_backend"] in {"windows_job", "posix_rlimit", "docker", "basic"}
            assert "delegate_explore" in health["tools"]

            sess_res = await client.post("/api/v1/sessions", json={"title": "Console Test"})
            assert sess_res.status_code == 200
            sid = sess_res.json()["id"]

            sub_res = await client.get(f"/api/v1/sessions/{sid}/subagents")
            assert sub_res.status_code == 200
            assert sub_res.json() == []

            cp_res = await client.get(f"/api/v1/sessions/{sid}/checkpoints")
            assert cp_res.status_code == 200
            assert cp_res.json() == []


async def test_hard_suite_verify_env_and_eval_repeats() -> None:
    hard_tasks_path = default_tasks_path().parent / "hard_tasks.jsonl"
    assert hard_tasks_path.exists()

    checks = await verify_suite_environment(hard_tasks_path)
    assert len(checks) == 4
    for item in checks:
        assert item["unmodified_fails"] is True, item
        assert item["oracle_passes"] is True, item
        assert item["ok"] is True, item

    progress_events: list[tuple[int, int, str]] = []
    report = await run_eval_suite(
        default_tasks_path(),
        runner_mode="mock",
        task_filter={"bugfix_discount_boundary", "plan_mode_readonly_guard"},
        repeats=2,
        on_progress=lambda d, t, r: progress_events.append((d, t, r.task_id)),
    )
    assert report.repeats == 2
    assert report.total_tasks == 2
    assert report.total_attempts == 4
    assert report.passed_attempts == 4
    assert report.tasks_passing_all == 2
    assert report.pass_rate == 100.0
    assert len(report.manifest_sha256) == 64
    assert len(progress_events) == 4

    md = render_markdown_report(report)
    assert "Pass^2 (All Rounds)" in md
    assert "Manifest SHA-256" in md


async def test_harbor_agent_container_tools_context_and_trace(tmp_path: Path) -> None:
    class _FakeHarborEnv:
        def __init__(self) -> None:
            self.commands: list[str] = []
            self.files: dict[str, str] = {"/app/demo.txt": "line1\nhello\n"}

        async def exec(
            self,
            command: str,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int | None = None,
            user: str | int | None = None,
        ) -> Any:
            self.commands.append(command)
            if command == "pwd":
                return SimpleNamespace(stdout="/app\n", stderr="", return_code=0)
            if "awk -v s=" in command:
                return SimpleNamespace(
                    stdout="   1 | line1\n   2 | hello\n__TOTAL_LINES__:2\n",
                    stderr="",
                    return_code=0,
                )
            if "grep " in command:
                return SimpleNamespace(stdout="/app/demo.txt:2:hello\n", stderr="", return_code=0)
            if "base64 -d >" in command:
                return SimpleNamespace(stdout="", stderr="", return_code=0)
            if "python3 -c" in command:
                # Decode payload to verify valid base64 JSON edit request.
                b64_token = command.rsplit(" ", 1)[-1].strip("'\"")
                payload = json.loads(base64.b64decode(b64_token).decode("utf-8"))
                assert payload["path"] == "/app/demo.txt"
                return SimpleNamespace(stdout="[UPDATED] /app/demo.txt (2 lines)\n", stderr="", return_code=0)
            return SimpleNamespace(stdout="ok\n", stderr="", return_code=0)

    def _mk_chunk(content: str | None = None, tc: list[Any] | None = None, usage: tuple[int, int] | None = None) -> Any:
        delta = SimpleNamespace(content=content, tool_calls=tc)
        choices = [SimpleNamespace(delta=delta)] if (content is not None or tc is not None) else []
        usage_obj = SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]) if usage else None
        return SimpleNamespace(choices=choices, usage=usage_obj)

    def _mk_tc(idx: int, cid: str, name: str, args: dict[str, Any]) -> Any:
        return SimpleNamespace(
            index=idx,
            id=cid,
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )

    class _FakeLLM:
        def __init__(self) -> None:
            self.turn = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs: Any) -> AsyncIterator[Any]:
            self.turn += 1
            t = self.turn
            if t == 1:
                chunks = [
                    _mk_chunk(
                        tc=[
                            _mk_tc(0, "c1", "read_file", {"path": "/app/demo.txt"}),
                            _mk_tc(1, "c2", "grep_search", {"pattern": "hello", "path": "/app"}),
                        ]
                    ),
                    _mk_chunk(usage=(100, 20)),
                ]
            elif t == 2:
                chunks = [
                    _mk_chunk(
                        tc=[
                            _mk_tc(
                                0,
                                "c3",
                                "edit_file",
                                {"path": "/app/demo.txt", "old_text": "hello", "new_text": "world"},
                            )
                        ]
                    ),
                    _mk_chunk(usage=(150, 25)),
                ]
            elif t == 3:
                chunks = [
                    _mk_chunk(
                        tc=[_mk_tc(0, "c4", "run_command", {"command": "echo done"})]
                    ),
                    _mk_chunk(usage=(180, 15)),
                ]
            else:
                chunks = [
                    _mk_chunk(content="Updated /app/demo.txt inside container."),
                    _mk_chunk(usage=(200, 12)),
                ]

            async def _gen() -> AsyncIterator[Any]:
                for c in chunks:
                    yield c

            return _gen()

    env = _FakeHarborEnv()
    ctx = SimpleNamespace(n_input_tokens=None, n_output_tokens=None, metadata=None)
    logs_dir = tmp_path / "harbor_logs"

    agent = ForgeHarborAgent(
        logs_dir=logs_dir,
        model_name="openai/mock-harbor-model",
        max_steps=6,
        client_factory=_FakeLLM,
    )
    assert agent.name() == "forge-agent"
    assert agent.version() == "0.1.0"

    await agent.setup(env)
    await agent.run("Update /app/demo.txt inside container.", env, ctx)

    assert ctx.n_input_tokens == 630
    assert ctx.n_output_tokens == 72
    assert ctx.metadata["agent"] == "forge-agent"
    assert ctx.metadata["model"] == "mock-harbor-model"
    assert ctx.metadata["tool_calls"] == 4
    assert ctx.metadata["steps"] == 4

    trace_path = logs_dir / "forge-trace.jsonl"
    assert trace_path.exists()
    events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    event_types = [e["event"] for e in events]
    assert "trial_start" in event_types
    assert "tool_start" in event_types
    assert "tool_end" in event_types
    assert "done" in event_types
    assert "trial_end" in event_types

    # Verify host-side offloaded scratch files can be read cleanly without hitting container exec.
    scratch_dir = logs_dir / "forge_state" / ".forge_data" / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    (scratch_dir / "call_big.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    scratch_reg = ToolRegistry()
    register_harbor_container_tools(scratch_reg, env, host_state_dir=logs_dir / "forge_state")
    before_cmds = len(env.commands)
    st, out = await scratch_reg.execute_validated(
        "read_file",
        {"path": ".forge_data/scratch/call_big.txt", "start_line": 2, "end_line": 3},
    )
    assert st == "success"
    assert "2 | beta" in out
    assert "3 | gamma" in out
    assert len(env.commands) == before_cmds

    # Container-prefixed scratch paths (e.g. /app/repo/.forge_data/scratch/...) must also resolve cleanly.
    st_pref, out_pref = await scratch_reg.execute_validated(
        "read_file",
        {"path": "/app/dclm/.forge_data/scratch/call_big.txt", "start_line": 1, "end_line": 2},
    )
    assert st_pref == "success"
    assert "1 | alpha" in out_pref
    assert len(env.commands) == before_cmds

    st_esc, out_esc = await scratch_reg.execute_validated(
        "read_file",
        {"path": ".forge_data/scratch/../../secret.txt"},
    )
    assert st_esc == "success"
    assert "[ACCESS_DENIED]" in out_esc


async def test_settings_build_openai_client_and_harbor_summarizer(tmp_path: Path) -> None:
    cfg = Settings(
        api_key="sk-test",  # type: ignore[arg-type]
        base_url="https://relay.example.com/v1",
        trust_env=False,
        llm_timeout_seconds=120.0,
    )
    client = cfg.build_openai_client()
    try:
        assert client._client._trust_env is False
        assert client.timeout == 120.0
    finally:
        await client.close()

    # Build two fake Harbor job directories with 1 pass, 1 normal fail, and 1 verifier 502 anomaly.
    job1 = tmp_path / "job1"
    t1 = job1 / "task-a__1"
    t1.mkdir(parents=True)
    (t1 / "result.json").write_text(
        json.dumps(
            {
                "task_name": "task-a",
                "verifier_result": {"rewards": {"reward": 1.0}},
                "agent_result": {
                    "n_input_tokens": 1000,
                    "n_output_tokens": 100,
                    "metadata": {
                        "model": "gpt-6.1-sol",
                        "reasoning_effort": "high",
                        "steps": 4,
                        "tool_calls": 4,
                        "tool_errors": 0,
                        "duration_ms": 10000,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    t2 = job1 / "task-a__2"
    (t2 / "verifier").mkdir(parents=True)
    (t2 / "result.json").write_text(
        json.dumps(
            {
                "task_name": "task-a",
                "verifier_result": {"rewards": {"reward": 0.0}},
                "agent_result": {
                    "n_input_tokens": 1200,
                    "n_output_tokens": 150,
                    "metadata": {
                        "model": "gpt-6.1-sol",
                        "reasoning_effort": "high",
                        "steps": 5,
                        "tool_calls": 5,
                        "tool_errors": 0,
                        "duration_ms": 12000,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (t2 / "verifier" / "test-stdout.txt").write_text(
        "E: 502 Bad Gateway\n/tests/test.sh: curl: command not found\n",
        encoding="utf-8",
    )

    summary = summarize_harbor_jobs([job1])
    assert summary["total_tasks"] == 1
    assert summary["total_attempts"] == 2
    assert summary["passed_attempts"] == 1
    assert summary["attempt_pass_rate"] == 50.0
    assert summary["tasks_passing_all"] == 0
    assert summary["tasks_passing_any"] == 1
    assert len(summary["verifier_infra_anomalies"]) == 1

    md = render_harbor_summary_markdown(summary)
    assert "Attempt Pass Rate" in md
    assert "verifier infra error" in md


