# Customer Service Data Analyst Agent

> Nebius LLM Course — Assignment 03
> **Mikhail Chekin** · [github.com/Chekinm/mikhail-chekin-nebius-assignment-03-rag](https://github.com/Chekinm/mikhail-chekin-nebius-assignment-03-rag)

A LangGraph-based ReAct agent that answers questions about the
[Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
dataset. Supports structured queries ("How many refund requests?"),
unstructured queries ("Summarize the FEEDBACK category"), and personal
queries ("What do you remember about me?"). Out-of-scope questions are
declined politely. Persistent conversation memory and per-user profiles
survive restarts. Dataset tools are also exposed via a FastMCP server
(stdio + HTTP transports).

---

## Setup

Requirements: Python 3.14.5, [uv](https://docs.astral.sh/uv/), git.

```bash
git clone https://github.com/Chekinm/mikhail-chekin-nebius-assignment-03-rag.git
cd mikhail-chekin-nebius-assignment-03-rag
uv sync
cp env.example .env
# then edit .env and set NEBIUS_API_KEY
```

The dataset is fetched from Hugging Face Hub on first run and cached
under `data/`. The SQLite state file is created automatically under
`database/`.

### Environment variables

```dotenv
# Nebius AI Studio API
NEBIUS_API_KEY=your_nebius_api_key_here
NEBIUS_BASE_URL=https://api.tokenfactory.nebius.com/v1

# Models — same model used for both roles (see Architecture below)
ROUTER_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507
AGENT_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507

# Persistence
SQLITE_DB_PATH=./database/agent_state.sqlite

# Logging
LOG_LEVEL=INFO

# Optional — LangSmith tracing
LANGCHAIN_TRACING_V2=false
# LANGCHAIN_API_KEY=lsv2_...
# LANGCHAIN_PROJECT=nebius-llm-course-assignment-03
```

---

## Running the CLI

```bash
uv run python main.py
```

Options:

```bash
uv run python main.py --session my_session --user alice --verbose 2
```

| Flag | Default | Meaning |
|---|---|---|
| `--session` | `default` | Conversation thread ID. Reusing restores history. |
| `--user` | `default` | User ID for the persistent profile. |
| `--verbose` | `1` | 0=quiet, 1=tool calls, 2=+results, 3=+meta and full results. |

In-session commands:

```
:help            Show command list
:profile         Show stored profile for current user
:clear_profile   Erase profile
:history         Print full message history of this session
:clear_history   Erase conversation history of current session
exit | quit | :q Quit
```

---

## MCP Server

The dataset tools are exposed via [FastMCP](https://gofastmcp.com/),
with two transports.

**stdio** — for MCP clients that spawn the server as a subprocess
(Claude Desktop, MCP Inspector, etc.):

```bash
uv run python -m src.mcp_server.stdio_server
```

**HTTP (SSE)** — for remote clients and web UIs:

```bash
uv run python -m src.mcp_server.http_server
```

Listens on `http://127.0.0.1:8765/sse` by default (configurable via
`MCP_SERVER_HOST` / `MCP_SERVER_PORT` in `.env`).

### Connecting a client

Minimal example using the FastMCP client library:

```python
import asyncio
from fastmcp import Client

async def main():
    async with Client("http://127.0.0.1:8765/sse") as client:
        tools = await client.list_tools()
        print(f"Tools: {[t.name for t in tools]}")

        result = await client.call_tool("count_rows", {"category": "REFUND"})
        print(result.data)  # {'count': 2992, 'category': 'REFUND', 'intent': None}

asyncio.run(main())
```

For interactive exploration:

```bash
npx @modelcontextprotocol/inspector
# Transport: SSE  ·  URL: http://127.0.0.1:8765/sse
```

---

## Architecture

### Project layout

```
src/
    common/              shared by both agent and MCP server
        config.py        Pydantic settings (env-driven)
        constants.py     iteration limits, dataset paths
        dataset.py       Bitext loader, filters, lookups
    agent/               LangGraph ReAct agent
        graph.py         node wiring
        state.py         AgentState TypedDict
        router.py        query classifier
        nodes.py         agent step, tool execution, decline, fallback
        user_profile_nodes.py   load_profile, update_profile
        tools.py         8 LangChain @tool wrappers
        prompts.py       system prompts
        persistence.py   SqliteProfileStore + ProfileStore protocol
        llm.py           ChatOpenAI factory
    mcp_server/          FastMCP server (depends only on common/)
        server.py        7 @mcp.tool wrappers
        stdio_server.py  entry point — stdio transport
        http_server.py   entry point — SSE transport
main.py                  CLI entry point (typer + rich)
database/                SQLite state (gitignored)
experiments/             smoke-test results for model selection
```

### Graph topology

```
START → load_profile → router ─┬─ out_of_scope → decline ────────┐
                               └─ structured/unstructured/personal
                                              ↓                   │
                                            agent ←──── tools    │
                                              ↓                   │
                                       (final / fallback) ────────┤
                                              ↓                   │
                                       update_profile ←───────────┘
                                              ↓
                                            END
```

The router classifies into 4 buckets. `personal` answers from the user
profile only (no tools bound). `structured` / `unstructured` go through
the ReAct loop with all 8 dataset tools available. `out_of_scope`
short-circuits to a canned decline. Every branch ends at
`update_profile`, which distills durable facts from the turn into the
user profile.

### Models

A single Nebius Token Factory model is used for both router and agent:

- **`Qwen/Qwen3-30B-A3B-Instruct-2507`**

**Selection methodology.** Smoke-tested 9 candidates from the Nebius
catalog (Qwen3-30B-A3B, Gemma-3-27B, Llama-3.3-70B, Hermes-4-70B,
gpt-oss-120b-fast, DeepSeek-V3.2-fast, Kimi-K2.6, DeepSeek-V4-Pro,
GLM-5.1). Raw results in `experiments/results/`.

**Why Qwen3-30B-A3B-Instruct-2507 won:**

- 15/15 tool-call correctness on the test suite
- 0.14s plain latency, 0.28s tool-call latency (median)
- MoE architecture (30B total / 3B active) — cost-efficient
- Correct argument type coercion (e.g. `n=5` as `int`, not `"5"`)

**Fallbacks** if availability or quality regresses:
`NousResearch/Hermes-4-70B` (15/15, slower, 70B dense) and
`openai/gpt-oss-120b-fast` (15/15, slower still, 120B; also performed
well on the RAG assignment).

Both router and agent run at `temperature=0` for reproducibility. The
router is capped at 32 tokens (it only emits a one-word classification);
the agent at 2048.

### Tools (8)

Stateless operations over the cached DataFrame:

| Tool | Purpose |
|---|---|
| `list_categories` | All categories. |
| `list_intents` | Intents, optionally scoped to a category. |
| `count_rows` | Row count by category/intent. |
| `get_examples` | Paginated rows by filter. |
| `get_intent_distribution` | `{intent: count}` for a category. |
| `search_by_keywords` | AND-search over customer messages. |
| `get_dataset_stats` | Global totals. |
| `summarize_subset` | LLM-driven summary of a filtered subset (agent only — not exposed via MCP). |

Each tool has a Pydantic schema, case-insensitive filters, and returns
either a structured payload or a `{error, available}` payload that lets
the agent self-correct on bad inputs.

### Memory

- **Conversation history**: LangGraph's `SqliteSaver`, keyed by
  `--session`. Survives restarts.
- **User profile**: separate `user_profiles` table managed by
  `SqliteProfileStore`, keyed by `--user`. Updated each turn by an LLM
  extractor that captures durable facts (name, recurring topics,
  preferences) and ignores ephemeral details. Both live in the same
  SQLite file for operational simplicity; the `ProfileStore` protocol
  allows swapping to Postgres without touching graph nodes.
- **Context window**: the agent trims message history to 20000 tokens
  per call (`trim_messages`, last-strategy), keeping checkpoints
  intact while preventing context blow-up on long sessions.

### Design decisions

**MCP server scope.** The MCP server exposes 7 of the 8 tools, omitting
`summarize_subset`. That tool wraps an per-call LLM call and would
shift API cost onto the server operator. MCP servers should expose
deterministic, free, stateless operations; LLM-backed summarization
remains internal to the agent.

**Two MCP transports, one factory.** `server.py` builds the FastMCP
instance and registers all tools; `stdio_server.py` and
`http_server.py` are three-line entry points that pick a transport.
No duplication.

**`common/` package.** Modules touched by both `agent/` and
`mcp_server/` (config, constants, dataset) live in `common/`. The MCP
server has no imports from `agent/`, keeping the dependency arrow
clean in one direction only.

**Single SQLite file with multiple tables.** `agent_state.sqlite`
holds both the checkpointer's tables and `user_profiles`. One file is
easier to back up, gitignore, and reason about than two.

**Iteration limit.** Hard-capped at 12 ReAct steps (`MAX_ITERATIONS`).
On exhaustion, the agent emits a graceful fallback message instead of
looping forever.