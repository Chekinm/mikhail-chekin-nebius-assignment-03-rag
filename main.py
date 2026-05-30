"""CLI entry point for the customer-service data-analyst agent.

Runs an interactive REPL backed by the LangGraph app. Each user turn is
one `app.invoke(...)` call against the same `thread_id`, so the
checkpointer restores conversation state across turns and across
process restarts.

Verbosity levels:
    0  quiet — final answer only.
    1  default — final answer plus tool calls (compact).
    2  verbose — adds tool results (truncated).
    3  trace — adds router classification, iteration count, full tool results.

In-session commands:
    exit, quit, :q        Quit the REPL.
    :help                 Show command list.
    :profile              Show the stored profile for the current user.
    :clear_profile        Erase the stored profile for the current user.
    :history              Print the full message history of this session.

Ctrl-C during a turn cancels that turn and returns to the prompt.
Ctrl-D (EOF) exits cleanly.
"""

import logging

import typer
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from src.common.config import settings
from src.common.constants import RECURSION_LIMIT
from src.agent.graph import build_graph
from src.agent.persistence import get_profile_store
from src.agent.state import make_initial_state

console = Console()

TOOL_RESULT_TRUNCATE = 300  # characters shown for tool results at verbose=2

app_cli = typer.Typer(add_completion=False, help=__doc__)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _render_tool_call(name: str, args: dict) -> None:
    """Render a single tool invocation."""
    args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
    console.print(f"[cyan]→ {name}({args_str})[/cyan]")


def _render_tool_result(content: str, full: bool) -> None:
    """Render a tool's return value, truncated unless `full` is True."""
    text = content if full else content[:TOOL_RESULT_TRUNCATE]
    suffix = "" if full or len(content) <= TOOL_RESULT_TRUNCATE else " …"
    console.print(f"[dim]← {text}{suffix}[/dim]")


def _render_final_answer(content: str) -> None:
    """Render the agent's final answer inside a bordered panel."""
    console.print(Panel(Text(content), title="Agent", border_style="green"))


def _render_meta(state: dict) -> None:
    """At trace verbosity, print router classification and iteration count."""
    console.print(
        f"[yellow][meta] query_type={state.get('query_type')!r}  iterations={state.get('iterations')}[/yellow]"
    )


def _render_turn(result: dict, verbose: int) -> None:
    """Walk the messages produced by `app.invoke` and render reasoning steps.

    Only NEW messages from this turn are rendered — `app.invoke` returns
    the full accumulated history, but at verbose < 3 we focus on the
    current turn's tool activity and the final answer.
    """
    messages = result["messages"]

    # Find the index of the latest HumanMessage; everything after it is "this turn".
    turn_start = 0
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            turn_start = i + 1
            break

    if verbose >= 3:
        _render_meta(result)

    for msg in messages[turn_start:]:
        if isinstance(msg, AIMessage):
            tool_calls = getattr(msg, "tool_calls", None) or []
            if verbose >= 1:
                for tc in tool_calls:
                    _render_tool_call(tc["name"], tc["args"])
            # AIMessage without tool_calls is the final answer (or a
            # canned decline/fallback). Render it as the answer panel.
            if not tool_calls and msg.content:
                _render_final_answer(str(msg.content))
        elif isinstance(msg, ToolMessage) and verbose >= 2:
            _render_tool_result(str(msg.content), full=verbose >= 3)


# ---------------------------------------------------------------------------
# In-session commands
# ---------------------------------------------------------------------------


HELP_TEXT = """Available commands:
  exit, quit, :q        Quit the REPL.
  :help                 Show this message.
  :profile              Show the stored profile for the current user.
  :clear_profile        Erase the stored profile for the current user.
  :history              Print the message history of this session.
  :clear_history        Erase the conversation history of the current session.

Anything else is sent to the agent as a query."""


def _cmd_help() -> None:
    console.print(HELP_TEXT)


def _cmd_profile(user_id: str) -> None:
    profile = get_profile_store().get(user_id)
    if not profile.strip():
        console.print(f"[dim](no profile stored for user {user_id!r})[/dim]")
    else:
        console.print(Panel(Text(profile), title=f"Profile: {user_id}", border_style="blue"))


def _cmd_clear_profile(user_id: str) -> None:
    get_profile_store().upsert(user_id, "")
    console.print(f"[yellow]Cleared profile for user {user_id!r}.[/yellow]")


def _cmd_history(app, config: dict) -> None:
    """Print every message stored in the checkpointer for this thread."""
    snapshot = app.get_state(config)
    if snapshot is None or not snapshot.values.get("messages"):
        console.print("[dim](no history yet)[/dim]")
        return
    for i, msg in enumerate(snapshot.values["messages"]):
        kind = type(msg).__name__
        content = str(msg.content) if msg.content else ""
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            calls = ", ".join(f"{tc['name']}({tc['args']})" for tc in msg.tool_calls)
            content = f"[tool_calls: {calls}]"
        console.print(f"[bold]{i:>2}. {kind}[/bold]: {content[:200]}")


def _cmd_clear_history(app, config: dict) -> None:
    """Delete all checkpoints for the current thread."""
    thread_id = config["configurable"]["thread_id"]
    try:
        app.checkpointer.delete_thread(thread_id)
        console.print(f"[yellow]Cleared history for session {thread_id!r}.[/yellow]")
    except Exception as exc:
        console.print(f"[red]! Failed to clear history: {exc}[/red]")


def _handle_command(cmd: str, user_id: str, app, config: dict) -> bool:
    """Dispatch an in-session command. Returns True if `cmd` was a command."""
    match cmd.strip().lower():
        case "exit" | "quit" | ":q":
            raise typer.Exit(code=0)
        case ":help":
            _cmd_help()
            return True
        case ":profile":
            _cmd_profile(user_id)
            return True
        case ":clear_profile":
            _cmd_clear_profile(user_id)
            return True
        case ":history":
            _cmd_history(app, config)
            return True
        case ":clear_history":
            _cmd_clear_history(app, config)
            return True
        case _:
            return False


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------


def _repl(app, user_id: str, session_id: str, verbose: int) -> None:
    """Interactive prompt loop."""
    config = {
        "configurable": {"thread_id": session_id},
        "recursion_limit": RECURSION_LIMIT,
    }
    console.print(
        f"[bold green]Customer-service data-analyst agent[/bold green]\n"
        f"session=[cyan]{session_id}[/cyan]  user=[cyan]{user_id}[/cyan]  "
        f"verbose=[cyan]{verbose}[/cyan]\n"
        f"Type [bold]:help[/bold] for commands, [bold]exit[/bold] to quit.\n"
    )

    while True:
        try:
            user_input = console.input("[bold]>>> [/bold]").strip()
        except EOFError:
            console.print()
            break
        except KeyboardInterrupt:
            console.print("\n[dim](use 'exit' to quit)[/dim]")
            continue

        if not user_input:
            continue

        if _handle_command(user_input, user_id, app, config):
            continue

        state = make_initial_state(user_input, user_id=user_id)
        try:
            result = app.invoke(state, config=config)
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted.[/yellow]")
            continue
        except Exception as exc:
            console.print(f"[red]! Error: {exc}[/red]")
            if verbose >= 3:
                console.print_exception()
            continue

        _render_turn(result, verbose=verbose)


# ---------------------------------------------------------------------------
# Typer entry
# ---------------------------------------------------------------------------


@app_cli.command()
def main(
    session: str = typer.Option(
        "default",
        "--session",
        help="Conversation thread ID. Reusing the same value restores prior history.",
    ),
    user: str = typer.Option(
        "default",
        "--user",
        help="User ID for the persistent profile (separate from session).",
    ),
    verbose: int = typer.Option(
        1,
        "--verbose",
        min=0,
        max=3,
        help="0=quiet, 1=tool calls, 2=+results, 3=+meta and full results.",
    ),
) -> None:
    """Start an interactive conversation with the agent."""
    if verbose >= 2:
        logging.basicConfig(level=logging.INFO)
    if verbose >= 3:
        logging.basicConfig(level=logging.DEBUG, force=True)

    db_path = settings.sqlite_db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        _repl(graph, user_id=user, session_id=session, verbose=verbose)


if __name__ == "__main__":
    app_cli()
