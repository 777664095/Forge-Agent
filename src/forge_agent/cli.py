from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Literal

from openai import AsyncOpenAI
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from .config import get_settings, setup_logging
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
from .memory import MemoryStore, register_memory_tools
from .multi_agent import SubAgentCoordinator, WorkspaceLockManager, register_multi_agent_tools
from .runtime import AgentRuntime
from .sandbox import CommandSandbox, SandboxConfig
from .skills import SkillEvolver, SkillRegistry, WorkspaceInstructionsLoader, register_skill_tools
from .snapshots import SnapshotManager, rewind_session_with_snapshots
from .storage import SQLiteStorage
from .tools import MCPClientManager, ToolRegistry, register_workspace_tools

console = Console()


async def _terminal_approval_prompt(
    req: ApprovalRequestEvent, *, auto_approve: bool = False
) -> ApprovalDecision:
    if req.tool_name in ("edit_file", "propose_skill") and req.preview.startswith("---"):
        body = Syntax(req.preview, "diff", theme="monokai", word_wrap=True)
    else:
        body = req.preview or "(empty)"

    console.print()
    console.print(
        Panel(
            body,
            title=f"[bold yellow]Approval Required | {req.summary}[/bold yellow]",
            border_style="yellow",
        )
    )

    if auto_approve:
        console.print("[dim]auto-approved[/dim]")
        return ApprovalDecision(approved=True)

    raw = await asyncio.to_thread(input, "Approve? [y/n or feedback]: ")
    choice = raw.strip()
    if choice.lower() in ("y", "yes", ""):
        return ApprovalDecision(approved=True)
    if choice.lower() in ("n", "no"):
        return ApprovalDecision(approved=False, feedback="Rejected by user")
    return ApprovalDecision(approved=False, feedback=choice)


def _print_banner(
    workspace: Path,
    model: str,
    session_id: str,
    mode: str,
    sandbox_backend: str,
    tools: list[str],
) -> None:
    info = (
        f"[bold cyan]workspace[/bold cyan]: {workspace}\n"
        f"[bold cyan]model[/bold cyan]    : {model}  ([bold]{mode}[/bold] mode | sandbox={sandbox_backend})\n"
        f"[bold cyan]session[/bold cyan]  : {session_id}\n"
        f"[bold cyan]tools[/bold cyan]    : {', '.join(tools)}\n"
        "[dim]commands : /mode [plan|agent]  /subagents  /new  /sessions  /tools  /mcp  /skills  /evolve  /memory  /checkpoints  /rewind <id>  /fork <id>  /exit[/dim]"
    )
    console.print(Panel(info, title="[bold green]forge-agent[/bold green]", border_style="green"))


async def _run_repl(args: argparse.Namespace) -> None:
    settings = get_settings()
    setup_logging(settings.log_level)

    api_key = settings.api_key.get_secret_value().strip()
    if not api_key or "your-api-key" in api_key:
        console.print("[bold red]Missing FORGE_API_KEY. Copy .env.example to .env and configure it.[/bold red]")
        sys.exit(1)

    workspace = settings.resolved_workspace_root(args.workspace)
    db_path = settings.resolved_db_path(workspace)
    model = args.model or settings.model

    storage = SQLiteStorage(db_path)
    await storage.initialize()

    memory_store = MemoryStore(storage.conn, workspace)
    await memory_store.initialize()
    snapshot_manager = SnapshotManager(storage.conn, workspace)
    await snapshot_manager.initialize()
    instructions_loader = WorkspaceInstructionsLoader(workspace)
    skill_registry = SkillRegistry(workspace)
    skill_registry.discover()
    skill_evolver = SkillEvolver(skill_registry)
    lock_manager = WorkspaceLockManager(workspace)
    sandbox = CommandSandbox(
        SandboxConfig(
            mode=settings.sandbox_mode,
            memory_limit_mb=settings.sandbox_memory_mb,
            max_processes=settings.sandbox_max_processes,
            docker_image=settings.sandbox_docker_image,
            docker_network_none=settings.sandbox_docker_network_none,
        )
    )

    registry = ToolRegistry()
    register_workspace_tools(
        registry,
        workspace,
        max_output_chars=settings.max_output_chars,
        on_before_edit=snapshot_manager.capture_before_edit,
        lock_manager=lock_manager,
        sandbox=sandbox,
    )
    register_memory_tools(registry, memory_store)
    register_skill_tools(registry, skill_registry)

    mcp_manager = MCPClientManager(workspace)
    await mcp_manager.load_from_config(settings.resolved_mcp_config_path(workspace), registry)

    client = AsyncOpenAI(api_key=api_key, base_url=settings.base_url)
    coordinator = SubAgentCoordinator(
        client=client,
        model=model,
        storage=storage,
        parent_registry=registry,
        workspace_root=workspace,
        lock_manager=lock_manager,
        snapshot_manager=snapshot_manager,
        memory_store=memory_store,
        instructions_loader=instructions_loader,
        skill_registry=skill_registry,
        tool_timeout_seconds=settings.tool_timeout_seconds,
    )
    register_multi_agent_tools(registry, coordinator)
    context_manager = ContextManager(
        workspace,
        token_budget=settings.context_token_budget,
        trigger_ratio=settings.compact_trigger_ratio,
        offload_threshold_chars=settings.offload_threshold_chars,
        keep_recent_units=settings.keep_recent_units,
    )
    runtime = AgentRuntime(
        client=client,
        model=model,
        storage=storage,
        registry=registry,
        workspace_root=workspace,
        max_steps=settings.max_steps,
        tool_timeout_seconds=settings.tool_timeout_seconds,
        reasoning_effort=settings.reasoning_effort or None,
        context_manager=context_manager,
        memory_store=memory_store,
        instructions_loader=instructions_loader,
        skill_registry=skill_registry,
    )

    try:
        if args.session:
            sess = await storage.get_session(args.session)
            if sess is None:
                sess = await storage.create_session(workspace, session_id=args.session)
        else:
            sess = await storage.create_session(workspace, title=workspace.name)

        session_id = sess.id
        current_mode: Literal["agent", "plan"] = args.mode
        _print_banner(
            workspace,
            model,
            session_id,
            current_mode,
            sandbox.resolved_backend(),
            registry.list_names(),
        )

        while True:
            prompt_str = "\n[plan] > " if current_mode == "plan" else "\n> "
            try:
                user_text = (await asyncio.to_thread(input, prompt_str)).strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break

            if not user_text:
                continue
            if user_text in ("/exit", "/quit"):
                break
            if user_text == "/mode" or user_text.startswith("/mode "):
                arg = user_text[len("/mode") :].strip().lower()
                if not arg:
                    console.print(f"[cyan]Current mode: {current_mode}[/cyan]")
                elif arg in ("agent", "plan"):
                    current_mode = arg  # type: ignore[assignment]
                    console.print(f"[green]Switched to {current_mode} mode[/green]")
                else:
                    console.print("[red]Usage: /mode [plan|agent][/red]")
                continue
            if user_text == "/subagents":
                reports = coordinator.list_reports(session_id)
                if not reports:
                    console.print("[dim]No sub-agent reports in current session.[/dim]")
                    continue
                tbl = Table(title=f"Sub-Agent Reports ({session_id})")
                tbl.add_column("Thread", style="cyan")
                tbl.add_column("Role")
                tbl.add_column("Status")
                tbl.add_column("ms", justify="right")
                tbl.add_column("Summary")
                for rep in reports:
                    tbl.add_row(rep.thread_id, rep.role, rep.status, str(rep.duration_ms), rep.summary[:80])
                console.print(tbl)
                continue
            if user_text == "/new":
                sess = await storage.create_session(workspace, title=workspace.name)
                session_id = sess.id
                console.print(f"[green]Switched to session {session_id}[/green]")
                continue
            if user_text == "/sessions":
                sessions = await storage.list_sessions(limit=15)
                tbl = Table(title="Sessions")
                tbl.add_column("ID", style="cyan")
                tbl.add_column("Title")
                tbl.add_column("Updated", style="dim")
                for s in sessions:
                    tbl.add_row(s.id, s.title, s.updated_at)
                console.print(tbl)
                continue
            if user_text == "/mcp":
                servers = mcp_manager.connected_servers
                if not servers:
                    console.print("[dim]No MCP servers connected.[/dim]")
                    continue
                tbl = Table(title="Connected MCP Servers")
                tbl.add_column("Server", style="cyan")
                tbl.add_column("Transport")
                tbl.add_column("Protocol")
                tbl.add_column("Tools")
                for srv in servers:
                    tbl.add_row(srv.name, srv.transport, srv.protocol_version, ", ".join(srv.tool_names))
                console.print(tbl)
                continue
            if user_text == "/skills":
                skills = skill_registry.discover()
                if not skills:
                    console.print("[dim]No skills found in .forge/skills/ or .agents/skills/.[/dim]")
                    continue
                tbl = Table(title="Discovered Agent Skills")
                tbl.add_column("Name", style="cyan")
                tbl.add_column("Source", style="dim")
                tbl.add_column("Description")
                for sk in skills:
                    rel = sk.skill_file.relative_to(workspace).as_posix()
                    tbl.add_row(sk.meta.name, rel, sk.meta.description[:90])
                console.print(tbl)
                continue
            if user_text == "/evolve":
                draft = await skill_evolver.draft_from_session(
                    storage, session_id, client=client, model=model
                )
                if draft is None:
                    console.print("[dim]No verified repair trajectory in current session to distill.[/dim]")
                    continue
                summary, preview = skill_registry.build_proposal_preview(
                    name=draft.name,
                    description=draft.description,
                    body=draft.body,
                    compatibility=draft.compatibility,
                )
                req = ApprovalRequestEvent(
                    approval_id="cli_evolve",
                    tool_call_id="cli_evolve",
                    tool_name="propose_skill",
                    summary=f"{summary} ({draft.evidence_summary})",
                    preview=preview,
                )
                decision = await _terminal_approval_prompt(req, auto_approve=args.auto_approve)
                if decision.approved:
                    saved_path = skill_registry.save_skill(
                        name=draft.name,
                        description=draft.description,
                        body=draft.body,
                        compatibility=draft.compatibility,
                    )
                    console.print(f"[green]Saved skill `{draft.name}` -> {saved_path}[/green]")
                else:
                    console.print("[yellow]Skill draft discarded.[/yellow]")
                continue
            if user_text == "/memory" or user_text.startswith("/memory "):
                query = user_text[len("/memory") :].strip()
                items = await memory_store.search(query, limit=10) if query else await memory_store.list_recent(limit=10)
                if not items:
                    console.print("[dim]No project memories recorded yet.[/dim]")
                    continue
                tbl = Table(title=f"Project Memory ({query or 'recent'})")
                tbl.add_column("Category", style="cyan")
                tbl.add_column("Key")
                tbl.add_column("Score", justify="right")
                tbl.add_column("Ev", justify="right")
                tbl.add_column("Content")
                for m in items:
                    tbl.add_row(m.category, m.fact_key, f"{m.score:.2f}", str(m.evidence_count), m.content[:80])
                console.print(tbl)
                continue
            if user_text == "/checkpoints":
                snap_ids = await snapshot_manager.list_snapshot_message_ids(session_id)
                cps = await storage.list_message_checkpoints(session_id, snapshot_message_ids=snap_ids)
                tbl = Table(title=f"Checkpoints ({session_id})")
                tbl.add_column("Message ID", style="cyan")
                tbl.add_column("Role")
                tbl.add_column("Disk Snap")
                tbl.add_column("Preview")
                for cp in cps:
                    tbl.add_row(cp.id, cp.role, "yes" if cp.has_file_snapshots else "", cp.content_preview)
                console.print(tbl)
                continue
            if user_text.startswith("/rewind "):
                target_id = user_text[len("/rewind ") :].strip()
                try:
                    res = await rewind_session_with_snapshots(storage, snapshot_manager, session_id, target_id)
                    console.print(
                        f"[green]Rewound to {res.target_message_id} "
                        f"(rolled back {res.rolled_back_messages} msgs, "
                        f"restored={res.restored_files}, deleted={res.deleted_files})[/green]"
                    )
                except ValueError as exc:
                    console.print(f"[red]{exc}[/red]")
                continue
            if user_text.startswith("/fork "):
                parts = user_text[len("/fork ") :].strip().split(maxsplit=1)
                from_id = parts[0]
                fork_title = parts[1] if len(parts) > 1 else None
                try:
                    forked = await storage.fork_session(session_id, from_id, title=fork_title)
                    session_id = forked.id
                    console.print(f"[green]Forked and switched to session {session_id} from {from_id}[/green]")
                except ValueError as exc:
                    console.print(f"[red]{exc}[/red]")
                continue
            if user_text == "/tools":
                records = await storage.list_tool_executions(session_id)
                tbl = Table(title=f"Tool Calls ({session_id})")
                tbl.add_column("Tool", style="cyan")
                tbl.add_column("Status")
                tbl.add_column("ms", justify="right")
                tbl.add_column("Args")
                for r in records:
                    tbl.add_row(r.tool_name, r.status, str(r.duration_ms), r.args_json[:80])
                console.print(tbl)
                continue
            if user_text == "/mcp":
                servers = mcp_manager.connected_servers
                if not servers:
                    console.print("[dim]No MCP servers connected.[/dim]")
                    continue
                tbl = Table(title="Connected MCP Servers")
                tbl.add_column("Server", style="cyan")
                tbl.add_column("Transport")
                tbl.add_column("Protocol")
                tbl.add_column("Tools")
                for srv in servers:
                    tbl.add_row(srv.name, srv.transport, srv.protocol_version, ", ".join(srv.tool_names))
                console.print(tbl)
                continue
            if user_text == "/skills":
                skills = skill_registry.discover()
                if not skills:
                    console.print("[dim]No skills found in .forge/skills/ or .agents/skills/.[/dim]")
                    continue
                tbl = Table(title="Discovered Agent Skills")
                tbl.add_column("Name", style="cyan")
                tbl.add_column("Source", style="dim")
                tbl.add_column("Description")
                for sk in skills:
                    rel = sk.skill_file.relative_to(workspace).as_posix()
                    tbl.add_row(sk.meta.name, rel, sk.meta.description[:90])
                console.print(tbl)
                continue
            if user_text == "/evolve":
                draft = await skill_evolver.draft_from_session(
                    storage, session_id, client=client, model=model
                )
                if draft is None:
                    console.print("[dim]No verified repair trajectory in current session to distill.[/dim]")
                    continue
                summary, preview = skill_registry.build_proposal_preview(
                    name=draft.name,
                    description=draft.description,
                    body=draft.body,
                    compatibility=draft.compatibility,
                )
                req = ApprovalRequestEvent(
                    approval_id="cli_evolve",
                    tool_call_id="cli_evolve",
                    tool_name="propose_skill",
                    summary=f"{summary} ({draft.evidence_summary})",
                    preview=preview,
                )
                decision = await _terminal_approval_prompt(req, auto_approve=args.auto_approve)
                if decision.approved:
                    saved_path = skill_registry.save_skill(
                        name=draft.name,
                        description=draft.description,
                        body=draft.body,
                        compatibility=draft.compatibility,
                    )
                    console.print(f"[green]Saved skill `{draft.name}` -> {saved_path}[/green]")
                else:
                    console.print("[yellow]Skill draft discarded.[/yellow]")
                continue
            if user_text == "/memory" or user_text.startswith("/memory "):
                query = user_text[len("/memory") :].strip()
                items = await memory_store.search(query, limit=10) if query else await memory_store.list_recent(limit=10)
                if not items:
                    console.print("[dim]No project memories recorded yet.[/dim]")
                    continue
                tbl = Table(title=f"Project Memory ({query or 'recent'})")
                tbl.add_column("Category", style="cyan")
                tbl.add_column("Key")
                tbl.add_column("Score", justify="right")
                tbl.add_column("Ev", justify="right")
                tbl.add_column("Content")
                for m in items:
                    tbl.add_row(m.category, m.fact_key, f"{m.score:.2f}", str(m.evidence_count), m.content[:80])
                console.print(tbl)
                continue
            if user_text == "/checkpoints":
                snap_ids = await snapshot_manager.list_snapshot_message_ids(session_id)
                cps = await storage.list_message_checkpoints(session_id, snapshot_message_ids=snap_ids)
                tbl = Table(title=f"Checkpoints ({session_id})")
                tbl.add_column("Message ID", style="cyan")
                tbl.add_column("Role")
                tbl.add_column("Disk Snap")
                tbl.add_column("Preview")
                for cp in cps:
                    tbl.add_row(cp.id, cp.role, "yes" if cp.has_file_snapshots else "", cp.content_preview)
                console.print(tbl)
                continue
            if user_text.startswith("/rewind "):
                target_id = user_text[len("/rewind ") :].strip()
                try:
                    res = await rewind_session_with_snapshots(storage, snapshot_manager, session_id, target_id)
                    console.print(
                        f"[green]Rewound to {res.target_message_id} "
                        f"(rolled back {res.rolled_back_messages} msgs, "
                        f"restored={res.restored_files}, deleted={res.deleted_files})[/green]"
                    )
                except ValueError as exc:
                    console.print(f"[red]{exc}[/red]")
                continue
            if user_text.startswith("/fork "):
                parts = user_text[len("/fork ") :].strip().split(maxsplit=1)
                from_id = parts[0]
                fork_title = parts[1] if len(parts) > 1 else None
                try:
                    forked = await storage.fork_session(session_id, from_id, title=fork_title)
                    session_id = forked.id
                    console.print(f"[green]Forked and switched to session {session_id} from {from_id}[/green]")
                except ValueError as exc:
                    console.print(f"[red]{exc}[/red]")
                continue

            in_text_stream = False
            try:
                async for event in runtime.run_turn(
                    session_id,
                    user_text,
                    mode=current_mode,
                    approval_handler=lambda req: _terminal_approval_prompt(
                        req, auto_approve=args.auto_approve
                    ),
                ):
                    if isinstance(event, TextDeltaEvent):
                        console.print(event.delta, end="", markup=False, highlight=False)
                        in_text_stream = True
                    elif isinstance(event, ToolStartEvent):
                        if in_text_stream:
                            console.print()
                            in_text_stream = False
                        args_brief = json.dumps(event.arguments, ensure_ascii=False)[:140]
                        console.print(f"  [cyan][step {event.step}] {event.tool_name}[/cyan] [dim]{args_brief}[/dim]")
                    elif isinstance(event, ApprovalRequestEvent):
                        pass
                    elif isinstance(event, ToolEndEvent):
                        preview = event.output_preview.replace("\n", " ")[:120]
                        console.print(
                            f"  [dim]-> {event.tool_name} [{event.status}, {event.duration_ms}ms]: {preview}[/dim]"
                        )
                    elif isinstance(event, ContextCompactedEvent):
                        console.print(
                            f"  [dim][context {event.strategy}] {event.before_tokens} -> {event.after_tokens} tokens "
                            f"({event.compacted_messages} msgs compacted)[/dim]"
                        )
                    elif isinstance(event, DoneEvent):
                        if in_text_stream:
                            console.print()
                        console.print(
                            f"[dim]steps={event.total_steps} tokens={event.prompt_tokens}/{event.completion_tokens}[/dim]"
                        )
                    elif isinstance(event, ErrorEvent):
                        console.print(f"\n[bold red]error: {event.message}[/bold red]")
            except KeyboardInterrupt:
                console.print("\n[yellow]interrupted[/yellow]")
    finally:
        await mcp_manager.close()
        await client.close()
        await storage.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="forge-agent interactive CLI")
    parser.add_argument("-w", "--workspace", default=None, help="Workspace directory path")
    parser.add_argument("-s", "--session", default=None, help="Resume an existing session id")
    parser.add_argument("-m", "--model", default=None, help="Override model name")
    parser.add_argument("--mode", choices=("agent", "plan"), default="agent", help="Initial runtime mode")
    parser.add_argument("--auto-approve", action="store_true", help="Auto-approve mutating tools")
    asyncio.run(_run_repl(parser.parse_args()))


if __name__ == "__main__":
    main()
