from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from forge_agent.evals import (
    EvalReport,
    default_tasks_path,
    load_eval_tasks,
    render_markdown_report,
    run_eval_suite,
    save_eval_report,
)
from forge_agent.server import app, lifespan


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
