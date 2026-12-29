from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .storage import SQLiteStorage, ToolExecutionRecord
from .tools.registry import PermissionLevel, ToolRegistry

logger = logging.getLogger(__name__)

_SKILL_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._-]{12,}"),
    re.compile(r"(?i)([A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD)\s*=\s*)[^\s\"']+"),
]

SKILL_EVOLVE_SYSTEM_PROMPT = """You distill a reusable Agent Skill (`SKILL.md`) from a sanitized coding agent execution trajectory.
Return a strict JSON object with fields:
- name: lowercase slug (a-z, 0-9, hyphens only, max 64 chars)
- description: imperative trigger description explaining what the skill does and when to use it (max 1024 chars)
- body: concise markdown workflow instructions with concrete verification steps
- compatibility: optional short environment note (or null)

If an existing skill closely matches the same task domain, reuse its exact `name` to revise and strengthen it instead of creating a duplicate.
"""


def sanitize_trajectory_text(text: str) -> str:
    cleaned = text
    cleaned = _SECRET_PATTERNS[0].sub("sk-[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", cleaned)
    return cleaned


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    text = raw_text.lstrip("\ufeff")
    if not text.startswith("---"):
        raise ValueError("SKILL.md must begin with YAML frontmatter delimited by `---`")

    lines = text.splitlines()
    end_idx: int | None = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        raise ValueError("Unterminated YAML frontmatter in SKILL.md")

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :]).strip()

    data: dict[str, Any] = {}
    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        if ":" not in line:
            i += 1
            continue

        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()

        if val == "":
            # Parse simple indented block (either key: val mapping or `- item` list).
            block_dict: dict[str, str] = {}
            block_list: list[str] = []
            j = i + 1
            while j < len(fm_lines):
                sub = fm_lines[j]
                if not sub.strip():
                    j += 1
                    continue
                if not sub.startswith((" ", "\t")):
                    break
                sub_s = sub.strip()
                if sub_s.startswith("- "):
                    block_list.append(_unquote(sub_s[2:].strip()))
                elif ":" in sub_s:
                    sk, sv = sub_s.split(":", 1)
                    block_dict[sk.strip()] = _unquote(sv.strip())
                j += 1
            if block_list:
                data[key] = block_list
            elif block_dict:
                data[key] = block_dict
            else:
                data[key] = ""
            i = j
            continue

        if val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            data[key] = [_unquote(x.strip()) for x in inner.split(",") if x.strip()] if inner else []
        else:
            data[key] = _unquote(val)
        i += 1

    return data, body


def _unquote(val: str) -> str:
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


class SkillMetadata(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=1024)
    license: str | None = None
    compatibility: str | None = Field(default=None, max_length=500)
    metadata: dict[str, str] = Field(default_factory=dict)
    allowed_tools: list[str] = Field(default_factory=list, alias="allowed-tools")

    @field_validator("name")
    @classmethod
    def validate_skill_name(cls, v: str) -> str:
        val = v.strip()
        if not _SKILL_NAME_RE.match(val):
            raise ValueError(
                "Skill name must be 1-64 chars of lowercase letters, digits, and hyphens, "
                "without leading or trailing hyphens"
            )
        return val

    @field_validator("allowed_tools", mode="before")
    @classmethod
    def normalize_allowed_tools(cls, v: Any) -> list[str]:
        if v is None or v == "":
            return []
        if isinstance(v, str):
            return [tok for tok in v.split() if tok]
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        return []


@dataclass(frozen=True)
class LoadedSkill:
    meta: SkillMetadata
    skill_dir: Path
    skill_file: Path
    body: str
    bundled_files: list[str]


class SkillDraft(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=1024)
    body: str = Field(..., min_length=1)
    compatibility: str | None = Field(default=None, max_length=500)
    action: Literal["create", "revise"] = "create"
    target_rel_path: str = ""
    evidence_summary: str = ""

    @field_validator("name")
    @classmethod
    def validate_draft_name(cls, v: str) -> str:
        slug = re.sub(r"[^a-z0-9-]+", "-", v.strip().lower()).strip("-")[:64]
        if not slug or not _SKILL_NAME_RE.match(slug):
            raise ValueError(f"Invalid skill name: {v!r}")
        return slug


def render_skill_markdown(
    *,
    name: str,
    description: str,
    body: str,
    compatibility: str | None = None,
    metadata: dict[str, str] | None = None,
) -> str:
    lines = ["---", f"name: {name}", f"description: {description}"]
    if compatibility:
        lines.append(f"compatibility: {compatibility}")
    if metadata:
        lines.append("metadata:")
        for k, v in metadata.items():
            lines.append(f"  {k}: \"{v}\"")
    lines.append("---")
    lines.append("")
    lines.append(body.strip())
    lines.append("")
    return "\n".join(lines)


class WorkspaceInstructionsLoader:
    """Discover layered AGENTS.md files (with CLAUDE.md fallback) from workspace root to subdirectories."""

    def __init__(self, workspace_root: Path, *, max_total_chars: int = 8000) -> None:
        self.workspace_root = workspace_root.resolve()
        self.max_total_chars = max_total_chars

    def _find_dir_instruction(self, directory: Path) -> Path | None:
        for filename in ("AGENTS.md", "CLAUDE.md"):
            candidate = directory / filename
            if candidate.exists() and candidate.is_file():
                return candidate
        return None

    def discover_files(self, focus_paths: list[str] | None = None) -> list[Path]:
        found: list[Path] = []
        seen: set[Path] = set()

        def _check_dir(d: Path) -> None:
            hit = self._find_dir_instruction(d)
            if hit is not None and hit not in seen:
                seen.add(hit)
                found.append(hit)

        _check_dir(self.workspace_root)

        for raw in focus_paths or []:
            candidate = Path(raw)
            abs_path = (
                candidate.resolve()
                if candidate.is_absolute()
                else (self.workspace_root / candidate).resolve()
            )
            if not abs_path.is_relative_to(self.workspace_root):
                continue
            target_dir = abs_path if abs_path.is_dir() else abs_path.parent
            rel_parts = target_dir.relative_to(self.workspace_root).parts
            cur = self.workspace_root
            for part in rel_parts:
                cur = cur / part
                _check_dir(cur)

        return found

    def build_prompt_block(self, focus_paths: list[str] | None = None) -> str:
        files = self.discover_files(focus_paths)
        if not files:
            return ""

        sections: list[str] = ["<workspace_instructions>"]
        remaining = self.max_total_chars
        for path in files:
            rel = path.relative_to(self.workspace_root).as_posix()
            content = path.read_text(encoding="utf-8", errors="replace").strip()
            if not content or remaining <= 0:
                continue
            snippet = content[:remaining]
            remaining -= len(snippet)
            sections.append(f"## {rel}\n{snippet}")
        sections.append("</workspace_instructions>")
        return "\n\n".join(sections) if len(sections) > 2 else ""


class SkillRegistry:
    """Agent Skills (agentskills.io) progressive-disclosure loader and writer."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        search_rel_dirs: tuple[str, ...] = (".forge/skills", ".agents/skills"),
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.search_rel_dirs = search_rel_dirs
        self._skills: dict[str, LoadedSkill] = {}

    def discover(self) -> list[LoadedSkill]:
        self._skills.clear()
        for rel_dir in self.search_rel_dirs:
            base = (self.workspace_root / rel_dir).resolve()
            if not base.exists() or not base.is_dir():
                continue
            for skill_dir in sorted(base.iterdir(), key=lambda p: p.name):
                if not skill_dir.is_dir():
                    continue
                skill_file = skill_dir / "SKILL.md"
                if not skill_file.exists() or not skill_file.is_file():
                    continue
                try:
                    raw = skill_file.read_text(encoding="utf-8", errors="replace")
                    fm, body = _parse_frontmatter(raw)
                    meta = SkillMetadata.model_validate(fm)
                except (ValueError, ValidationError) as exc:
                    logger.warning("Skipping invalid skill at %s: %s", skill_file, exc)
                    continue

                bundled: list[str] = []
                for sub_name in ("scripts", "references", "assets"):
                    sub_dir = skill_dir / sub_name
                    if sub_dir.exists() and sub_dir.is_dir():
                        for f in sorted(sub_dir.rglob("*")):
                            if f.is_file():
                                bundled.append(f.relative_to(self.workspace_root).as_posix())

                # Earlier search directories take precedence on duplicate skill names.
                if meta.name not in self._skills:
                    self._skills[meta.name] = LoadedSkill(
                        meta=meta,
                        skill_dir=skill_dir,
                        skill_file=skill_file,
                        body=body,
                        bundled_files=bundled,
                    )
        return list(self._skills.values())

    def list_skills(self) -> list[LoadedSkill]:
        if not self._skills:
            self.discover()
        return list(self._skills.values())

    def get(self, name: str) -> LoadedSkill | None:
        if not self._skills:
            self.discover()
        return self._skills.get(name)

    def build_discovery_prompt_block(self) -> str:
        skills = self.discover()
        if not skills:
            return ""
        lines = [
            "<available_skills>",
            "Call `load_skill(name)` to read full workflow instructions only when a task matches a skill.",
        ]
        for sk in skills:
            lines.append(f"- `{sk.meta.name}`: {sk.meta.description}")
        lines.append("</available_skills>")
        return "\n".join(lines)

    def target_skill_path(self, name: str) -> Path:
        existing = self.get(name)
        if existing is not None:
            return existing.skill_file
        return (self.workspace_root / self.search_rel_dirs[0] / name / "SKILL.md").resolve()

    def build_proposal_preview(
        self,
        *,
        name: str,
        description: str,
        body: str,
        compatibility: str | None = None,
    ) -> tuple[str, str]:
        target = self.target_skill_path(name)
        rel = target.relative_to(self.workspace_root).as_posix()
        rendered = render_skill_markdown(
            name=name,
            description=description,
            body=body,
            compatibility=compatibility,
        )
        if target.exists():
            orig = target.read_text(encoding="utf-8", errors="replace")
            diff = "".join(
                difflib.unified_diff(
                    orig.splitlines(keepends=True),
                    rendered.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=3,
                )
            )
            return f"Revise skill `{name}` ({rel})", diff or "(no diff)"
        return f"Create skill `{name}` ({rel})", rendered

    def save_skill(
        self,
        *,
        name: str,
        description: str,
        body: str,
        compatibility: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> Path:
        SkillMetadata(name=name, description=description, compatibility=compatibility)
        target = self.target_skill_path(name)
        if not target.is_relative_to(self.workspace_root):
            raise ValueError("Skill path escapes workspace root")
        target.parent.mkdir(parents=True, exist_ok=True)
        rendered = render_skill_markdown(
            name=name,
            description=description,
            body=body,
            compatibility=compatibility,
            metadata=metadata,
        )
        target.write_text(rendered, encoding="utf-8")
        self.discover()
        return target


class SkillEvolver:
    """Distill reusable SKILL.md drafts from verified fix trajectories."""

    def __init__(self, skill_registry: SkillRegistry) -> None:
        self.skill_registry = skill_registry

    @staticmethod
    def evaluate_trigger(records: list[ToolExecutionRecord]) -> tuple[bool, str]:
        if not records:
            return False, "No tool execution records in session."

        # Trigger on verified repair evidence rather than raw tool call count.
        saw_edit = False
        saw_verified_after_edit = False
        saw_error_recovery = False
        prior_failed_tools: set[str] = set()

        for rec in records:
            if rec.status in ("error", "timeout"):
                prior_failed_tools.add(rec.tool_name)
            elif rec.status == "success" and rec.tool_name in prior_failed_tools:
                saw_error_recovery = True

            if rec.tool_name == "edit_file" and rec.status == "success":
                saw_edit = True
            elif saw_edit and rec.tool_name == "run_command" and rec.status == "success":
                if "exit_code: 0" in rec.output_preview:
                    saw_verified_after_edit = True

        if saw_verified_after_edit:
            return True, "Detected code edit followed by passing command verification (exit_code: 0)."
        if saw_error_recovery and saw_edit:
            return True, "Detected error recovery and successful file repair."
        return (
            False,
            "Skipped evolution: session lacks a verified fix (edit + passing verification or error recovery).",
        )

    def _find_similar_existing(self, text: str) -> LoadedSkill | None:
        tokens = set(re.findall(r"[a-z0-9]{3,}", text.lower()))
        if not tokens:
            return None
        best: LoadedSkill | None = None
        best_overlap = 0
        for sk in self.skill_registry.list_skills():
            sk_tokens = set(re.findall(r"[a-z0-9]{3,}", f"{sk.meta.name} {sk.meta.description}".lower()))
            overlap = len(tokens & sk_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best = sk
        return best if best_overlap >= 2 else None

    async def draft_from_session(
        self,
        storage: SQLiteStorage,
        session_id: str,
        *,
        client: AsyncOpenAI | None = None,
        model: str | None = None,
    ) -> SkillDraft | None:
        records = await storage.list_tool_executions(session_id)
        triggered, reason = self.evaluate_trigger(records)
        if not triggered:
            return None

        sanitized_lines: list[str] = []
        for idx, rec in enumerate(records, start=1):
            args_clean = sanitize_trajectory_text(rec.args_json)
            out_clean = sanitize_trajectory_text(rec.output_preview[:400])
            sanitized_lines.append(
                f"{idx}. {rec.tool_name} [{rec.status}] args={args_clean} -> {out_clean}"
            )
        trajectory_text = "\n".join(sanitized_lines)
        existing_skills = self.skill_registry.list_skills()
        existing_catalog = "\n".join(
            f"- {s.meta.name}: {s.meta.description}" for s in existing_skills
        ) or "(none)"

        draft: SkillDraft | None = None
        if client is not None and model:
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SKILL_EVOLVE_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Existing skills:\n{existing_catalog}\n\n"
                                f"Sanitized trajectory ({reason}):\n{trajectory_text}"
                            ),
                        },
                    ],
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                raw = (resp.choices[0].message.content or "").strip() if resp.choices else ""
                if raw:
                    draft = SkillDraft.model_validate_json(raw)
            except Exception as exc:
                logger.warning("LLM skill distillation failed, using deterministic draft: %s", exc)

        if draft is None:
            similar = self._find_similar_existing(trajectory_text)
            name = similar.meta.name if similar is not None else f"workflow-{session_id[-6:].lower()}"
            description = (
                similar.meta.description
                if similar is not None
                else "Apply verified edit-and-test workflow distilled from a completed workspace fix."
            )
            body = (
                "# Distilled Workflow\n\n"
                "## Verification Trigger\n"
                f"- {reason}\n\n"
                "## Observed Steps\n"
                + "\n".join(f"- {ln}" for ln in sanitized_lines[-6:])
            )
            draft = SkillDraft(name=name, description=description, body=body)

        is_revision = self.skill_registry.get(draft.name) is not None
        draft.action = "revise" if is_revision else "create"
        draft.target_rel_path = (
            self.skill_registry.target_skill_path(draft.name)
            .relative_to(self.skill_registry.workspace_root)
            .as_posix()
        )
        draft.evidence_summary = reason
        return draft


def register_skill_tools(registry: ToolRegistry, skill_registry: SkillRegistry) -> None:
    @registry.register(name="load_skill", permission=PermissionLevel.READ_ONLY)
    def load_skill(
        name: Annotated[str, Field(min_length=1, max_length=64, description="Exact skill name from <available_skills>")],
    ) -> str:
        """Load the full SKILL.md instructions and bundled resource paths for an available skill."""
        skill_registry.discover()
        skill = skill_registry.get(name.strip())
        if skill is None:
            names = ", ".join(s.meta.name for s in skill_registry.list_skills()) or "(none)"
            return f"[SKILL_NOT_FOUND] Skill `{name}` not found. Available: [{names}]"

        lines = [
            f"# Skill: {skill.meta.name}",
            f"Source: `{skill.skill_file.relative_to(skill_registry.workspace_root).as_posix()}`",
        ]
        if skill.meta.compatibility:
            lines.append(f"Compatibility: {skill.meta.compatibility}")
        if skill.meta.allowed_tools:
            lines.append(f"Allowed Tools: {', '.join(skill.meta.allowed_tools)}")
        if skill.bundled_files:
            lines.append("Bundled Files:")
            lines.extend(f"- `{p}`" for p in skill.bundled_files)
        lines.append("")
        lines.append(skill.body)
        return "\n".join(lines)

    @registry.register(
        name="propose_skill",
        permission=PermissionLevel.REQUIRE_APPROVAL,
        preview_builder=lambda args: skill_registry.build_proposal_preview(
            name=str(args.get("name", "")),
            description=str(args.get("description", "")),
            body=str(args.get("body", "")),
            compatibility=args.get("compatibility"),
        ),
    )
    def propose_skill(
        name: Annotated[str, Field(min_length=1, max_length=64, description="Skill slug (a-z, 0-9, hyphens)")],
        description: Annotated[str, Field(min_length=1, max_length=1024, description="When and why to trigger this skill")],
        body: Annotated[str, Field(min_length=1, description="Full Markdown workflow instructions for SKILL.md")],
        compatibility: Annotated[str | None, Field(max_length=500, description="Optional environment requirements")] = None,
    ) -> str:
        """Create or revise a SKILL.md card under .forge/skills/ after user approval."""
        existed = skill_registry.get(name) is not None
        saved = skill_registry.save_skill(
            name=name,
            description=description,
            body=body,
            compatibility=compatibility,
        )
        rel = saved.relative_to(skill_registry.workspace_root).as_posix()
        verb = "REVISED" if existed else "CREATED"
        return f"[SKILL_{verb}] Saved `{name}` at `{rel}`."
