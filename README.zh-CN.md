# forge-agent

[English](./README.md) | 中文

一个基于 Python、`aiosqlite`、`FastAPI` 和 `Rich` 构建的轻量级本地编码 Agent 工作空间。

## 概述

`forge-agent` 在指定本地目录内运行异步工具调用循环，提供会话持久化、工具参数强校验以及针对修改类操作的人工审批机制。

核心模块：
- **运行时引擎**（`runtime.py`）：兼容 OpenAI 协议的流式 ReAct 循环，支持 `plan`（纯只读规划）与 `agent` 双模式切换、分片 `tool_calls` 拼装、只读工具并发执行、重复调用死循环拦截以及步数上限收敛。
- **多 Agent 协作与路径并发锁**（`multi_agent.py`）：按独立线程隔离 `explorer`（只读并行）与 `worker`（路径受限）子 Agent 上下文并通过内存信箱回传报告；以路径为单位协调并发写入（不同文件并行修改，执行命令时独占工作区写权限）。
- **命令执行沙箱**（`sandbox.py`）：自动净化敏感环境变量，原生支持 Windows Job Object（整棵进程树原子强杀、内存与进程数配额）、POSIX 进程组隔离以及可选的加固 Docker 沙箱后端（`--network=none`、`--read-only`、`--pids-limit`）。
- **上下文治理**（`context.py`）：支持动态校准的 Token 预算估算、超长工具输出落盘 `.forge_data/scratch/`、陈旧工具输出折叠以及按原子轮次切分的安全摘要压缩（不破坏 `tool_calls`/`tool` 配对）。
- **工具注册表**（`tools/registry.py`）：基于 Pydantic v2 从 Python 类型注解自动导出 JSON Schema，执行严格参数校验（`extra="forbid"`），并将校验错误信息格式化回传给模型。
- **工作区工具**（`tools/workspace.py`）：提供 `read_file`、`grep_search`、`edit_file`（唯一匹配局部替换与 Unified Diff 预览）和 `run_command`（带超时控制的子进程执行），所有路径操作严格限定在工作区根目录内。
- **MCP 客户端**（`tools/mcp_client.py`）：基于 JSON-RPC 2.0 原生支持 `stdio` 与 `streamable_http` 双传输，自动协商 **`2026-07-28` 无状态协议**（`server/discover`、`_meta`、`Mcp-Method`/`Mcp-Name` 路由头）并向下兼容 `2025-03-26` 有状态会话协议。
- **项目规则与技能体系**（`skills.py`）：支持根目录及子目录分层 `AGENTS.md`（兼容 `CLAUDE.md`）发现、符合 `agentskills.io` 规范的 `SKILL.md` 三阶段渐进式披露（`load_skill` / `propose_skill`）以及基于验证修复轨迹的 Skill 自进化提炼（`/evolve`）。
- **持久化与磁盘快照**（`storage.py`、`snapshots.py`）：基于单文件 SQLite（WAL 模式）保存会话、可分叉消息树（`parent_id` + `head_message_id`）、工具执行记录以及文件修改前快照，支持 `/fork` 分支与 `/rewind` 磁盘回退。
- **项目记忆**（`memory.py`）：基于 SQLite FTS5 + BM25 召回项目记忆并按时效性、置信度与证据数重排，提供 `save_memory` / `search_memory` 工具与会话启动自动召回。
- **自动化评测套件**（`evals.py`、`eval/tasks.jsonl`）：按任务创建隔离临时工作区，支持离线 `mock` 回归与 `live` 真实模型跑分，输出 Pass@1、平均步数、Token 消耗、耗时、工具报错自愈率以及 JSON/Markdown 基线对比报表。
- **交互入口**（`cli.py`、`server.py`、`web/index.html`）：提供终端交互 REPL、FastAPI SSE 服务（`/api/v1/sessions/{id}/chat/stream` + `/api/v1/approvals/{id}`）以及 `GET /` 零构建浏览器控制台。

## 环境准备

需要 Python 3.10+ 与 [`uv`](https://docs.astral.sh/uv/)。

```bash
uv sync
cp .env.example .env
```

在 `.env` 中填入 `FORGE_API_KEY`、`FORGE_BASE_URL` 与 `FORGE_MODEL`（兼容 OpenAI、DeepSeek、通义千问 DashScope 或任意 OpenAI 协议接口）。

## 使用方式

### 交互式终端

```bash
uv run forge --workspace /path/to/repo
```

终端内置命令：`/mode [plan|agent]`、`/subagents`、`/new`、`/sessions`、`/tools`、`/mcp`、`/skills`、`/evolve`、`/memory`、`/checkpoints`、`/rewind <id>`、`/fork <id>`、`/exit`。

### 接入外部 MCP 服务（可选）

在工作区根目录创建 `.forge/mcp.json`，即可挂载 `stdio` 或 `streamable_http` 协议的外部 MCP 服务：

```json
{
  "servers": {
    "local_docs": {
      "transport": "stdio",
      "command": "python",
      "args": ["path/to/mcp_server.py"],
      "permission": "auto"
    },
    "remote_rag": {
      "transport": "streamable_http",
      "url": "http://127.0.0.1:9000/mcp",
      "headers": {
        "Authorization": "Bearer ${MCP_API_TOKEN}"
      },
      "permission": "read_only"
    }
  }
}
```

### HTTP / SSE 服务与 Web 控制台

```bash
uv run forge-server
```

启动后浏览器访问 `http://127.0.0.1:8000/` 即可使用内置 Web 控制台（支持实时 SSE 流式渲染、高危工具 Unified Diff 审批抽屉、`agent`/`plan` 模式切换、Checkpoint 一键 Fork/Rewind 以及 Sub-Agent/Skills/MCP/Memory 侧边栏巡检）。

主要接口：
- `GET /`（Web 控制台）
- `GET /api/v1/health`
- `GET /api/v1/mcp/servers`
- `GET /api/v1/skills`
- `POST /api/v1/sessions/{session_id}/evolve-skill`
- `POST /api/v1/sessions`
- `GET /api/v1/sessions`
- `GET /api/v1/sessions/{session_id}/messages`
- `GET /api/v1/sessions/{session_id}/tools`
- `GET /api/v1/sessions/{session_id}/subagents`
- `GET /api/v1/sessions/{session_id}/checkpoints`
- `POST /api/v1/sessions/{session_id}/rewind`
- `POST /api/v1/sessions/{session_id}/fork`
- `GET /api/v1/memories` / `POST /api/v1/memories`
- `POST /api/v1/sessions/{session_id}/chat/stream`
- `POST /api/v1/approvals/{approval_id}`

## 量化评测

### 本地基准题库（`eval/tasks.jsonl` 与隐藏测试难题集 `eval/hard_tasks.jsonl`）

支持环境验真（`--verify-env`）、离线 `mock` 回归以及带多轮稳定性统计（`--repeat N`）的真实模型评测：

```bash
# 校验隐藏测试环境：未修改必失败、参考补丁必通过
uv run python -m forge_agent.evals --tasks eval/hard_tasks.jsonl --verify-env

# 离线回归评测（无需 API Key）
uv run python -m forge_agent.evals --mode mock

# 运行高难度隐藏测试集（每题重复 3 轮测 Pass^3 稳定性）
uv run python -m forge_agent.evals --tasks eval/hard_tasks.jsonl --mode live --repeat 3

# 与历史基线报告做 A/B 对比
uv run python -m forge_agent.evals --tasks eval/hard_tasks.jsonl --mode live --repeat 3 --compare eval/reports/<baseline>.json
```

### 接入 Harbor 官方框架跑 Terminal-Bench 2.0（需 Docker Desktop）

`forge_agent.harbor_agent:ForgeHarborAgent` 实现了 Harbor 官方外部 `BaseAgent` 接口（所有工具经 `environment.exec` 在隔离 Docker 容器内执行，关闭记忆/技能保持纯净基线，并导出 `forge-trace.jsonl` 轨迹）：

```powershell
# 在独立 uv tool 环境中安装 harbor 并挂载当前项目（不污染主依赖）
uv tool install harbor --python 3.12 --with-editable .

# 在本机 Docker Desktop 中运行 Terminal-Bench 2.0 官方公开题
harbor run -d terminal-bench@2.0 -t <task-name> -a forge_agent.harbor_agent:ForgeHarborAgent -m openai/<your-model> --ak env_file="$PWD\.env"
```

## 测试

```bash
uv run pytest -v
```

全部测试在本地运行，不依赖外部模型 API。

## 目录结构

```text
src/forge_agent/
├── config.py           # 环境变量配置
├── context.py          # Token 预算、大输出落盘与安全压缩
├── events.py           # CLI 与 SSE 共用的事件类型定义
├── memory.py           # SQLite FTS5 + BM25 项目记忆库
├── multi_agent.py      # 路径级并发锁与线程隔离 Sub-Agent 协作
├── sandbox.py          # Windows Job Object / POSIX / Docker 命令沙箱
├── skills.py           # 分层 AGENTS.md、SKILL.md 渐进加载与轨迹自进化
├── snapshots.py        # 写前文件快照与磁盘回滚
├── storage.py          # 异步 SQLite 持久化与分支消息树
├── runtime.py          # 流式 ReAct 循环
├── cli.py              # Rich 终端客户端
├── evals.py            # 基准评测引擎、隐藏评分、多轮重复与 A/B 报表
├── harbor_agent.py     # Harbor 外部 BaseAgent 适配器（对接 Terminal-Bench 2.0）
├── server.py           # FastAPI SSE 服务与 Web 控制台托管
├── web/
│   └── index.html      # 零构建浏览器控制台（SSE 流与 Diff 审批界面）
└── tools/
    ├── mcp_client.py   # MCP JSON-RPC 2.0 客户端（stdio 与 Streamable HTTP）
    ├── registry.py     # Schema 导出、参数校验与执行封装
    └── workspace.py    # 工作区受限工具集
eval/
├── tasks.jsonl         # 内置 6 题回归评测集
└── hard_tasks.jsonl    # 含隐藏测试与参考补丁的高难度压测集
```
