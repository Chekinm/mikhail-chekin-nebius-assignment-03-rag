"""
Benchmark Nebius Token Factory models for the customer service agent.

Measures:
- Plain generation latency (no tools).
- Tool calling correctness and latency (1 tool, obvious choice).
- Tool selection quality (multiple tools, model must pick the right one).

Errors are surfaced verbatim, and tool-call mismatches show the actual
arguments returned by the model.

Results are saved to experiments/results/ as both JSON (full detail) and CSV
(summary table), with timestamped filenames for history.

Usage:
    uv run python experiments/model_benchmark.py
"""

import csv
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.table import Table

load_dotenv()

NEBIUS_API_KEY = os.getenv("NEBIUS_API_KEY")
NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"

if not NEBIUS_API_KEY:
    raise SystemExit("NEBIUS_API_KEY is not set. Put it in .env or export it.")

client = OpenAI(api_key=NEBIUS_API_KEY, base_url=NEBIUS_BASE_URL)
console = Console()

RESULTS_DIR = Path(__file__).parent / "results"

MODELS: list[str] = [
    # Routers candidates (small, fast)
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "google/gemma-3-27b-it",

    # Agent baseline + tool-tuned
    "meta-llama/Llama-3.3-70B-Instruct",
    "NousResearch/Hermes-4-70B",

    # Mid-large MoE
    "openai/gpt-oss-120b-fast",
    "deepseek-ai/DeepSeek-V3.2-fast",

    # Frontier
    "moonshotai/Kimi-K2.6",
    "deepseek-ai/DeepSeek-V4-Pro",
    "zai-org/GLM-5.1",
]

RUNS_PER_TEST = 3
REQUEST_TIMEOUT_S = 60


# ---------------------------------------------------------------------------
# Tool definitions.
# ---------------------------------------------------------------------------

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather in a given city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. 'Paris'"},
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                },
            },
            "required": ["city"],
        },
    },
}

DATASET_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "count_rows",
            "description": "Count rows in the dataset, optionally filtered by category or intent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "intent": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_examples",
            "description": "Get N example rows from the dataset, optionally filtered.",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "description": "Number of examples"},
                    "category": {"type": "string"},
                    "intent": {"type": "string"},
                },
                "required": ["n"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_categories",
            "description": "List all available categories in the dataset.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# ---------------------------------------------------------------------------
# Test cases.
# ---------------------------------------------------------------------------

@dataclass
class TestCase:
    """A single benchmark scenario."""

    name: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    expected_tool: str | None = None
    expected_args_subset: dict[str, Any] | None = None


TEST_CASES: list[TestCase] = [
    TestCase(
        name="plain_short",
        messages=[{"role": "user", "content": "Say 'hello' and nothing else."}],
    ),
    TestCase(
        name="plain_classification",
        messages=[
            {
                "role": "user",
                "content": (
                    "Classify the following query as 'structured', 'unstructured', "
                    "or 'out_of_scope'. Reply with only the single word.\n\n"
                    "Query: How many refund requests are in the dataset?"
                ),
            }
        ],
    ),
    TestCase(
        name="tool_single_obvious",
        messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
        tools=[WEATHER_TOOL],
        expected_tool="get_current_weather",
        expected_args_subset={"city": "Paris"},
    ),
    TestCase(
        name="tool_multi_must_pick_count",
        messages=[
            {
                "role": "user",
                "content": (
                    "How many rows are there in the REFUND category? "
                    "Use the available tools."
                ),
            }
        ],
        tools=DATASET_TOOLS,
        expected_tool="count_rows",
        expected_args_subset={"category": "REFUND"},
    ),
    TestCase(
        name="tool_multi_must_pick_examples",
        messages=[
            {
                "role": "user",
                "content": (
                    "Show me 5 examples from the SHIPPING category. "
                    "Use the available tools."
                ),
            }
        ],
        tools=DATASET_TOOLS,
        expected_tool="get_examples",
        expected_args_subset={"n": 5, "category": "SHIPPING"},
    ),
]


# ---------------------------------------------------------------------------
# Execution.
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    """Result of one single API call."""

    latency_s: float
    completion_tokens: int
    tool_call_name: str | None = None
    tool_call_args: dict[str, Any] | None = None
    text: str = ""
    error: str | None = None
    tool_correct: bool | None = None
    mismatch_reason: str | None = None


@dataclass
class CaseSummary:
    """Aggregated results across runs for one (model, case) pair."""

    model: str
    case: str
    runs: list[RunResult] = field(default_factory=list)

    @property
    def latencies(self) -> list[float]:
        return [r.latency_s for r in self.runs if r.error is None]

    @property
    def completion_tokens(self) -> list[int]:
        return [r.completion_tokens for r in self.runs if r.error is None]

    @property
    def errors(self) -> list[str]:
        return [r.error for r in self.runs if r.error is not None]

    @property
    def mismatches(self) -> list[str]:
        return [r.mismatch_reason for r in self.runs if r.mismatch_reason is not None]

    @property
    def tool_correct_count(self) -> int:
        return sum(1 for r in self.runs if r.tool_correct is True)

    @property
    def tool_total_count(self) -> int:
        return sum(1 for r in self.runs if r.tool_correct is not None)

    @property
    def median_latency(self) -> float:
        return statistics.median(self.latencies) if self.latencies else float("nan")

    @property
    def median_tokens(self) -> int:
        return int(statistics.median(self.completion_tokens)) if self.completion_tokens else 0

    @property
    def tokens_per_sec(self) -> float:
        if not self.latencies or not self.completion_tokens or self.median_latency == 0:
            return float("nan")
        return self.median_tokens / self.median_latency

    @property
    def tool_accuracy(self) -> str:
        if self.tool_total_count == 0:
            return "n/a"
        return f"{self.tool_correct_count}/{self.tool_total_count}"


def run_one(model: str, case: TestCase) -> RunResult:
    """Execute one API call and return measurements."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": case.messages,
        "temperature": 0.0,
        "max_tokens": 4096,
        "timeout": REQUEST_TIMEOUT_S,
    }
    if case.tools:
        kwargs["tools"] = case.tools
        kwargs["tool_choice"] = "auto"

    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as e:
        return RunResult(
            latency_s=time.perf_counter() - t0,
            completion_tokens=0,
            error=f"{type(e).__name__}: {e}",
        )
    latency = time.perf_counter() - t0

    msg = resp.choices[0].message
    completion_tokens = resp.usage.completion_tokens if resp.usage else 0

    tool_name = None
    tool_args = None
    if msg.tool_calls:
        first = msg.tool_calls[0]
        tool_name = first.function.name
        try:
            tool_args = json.loads(first.function.arguments)
        except json.JSONDecodeError:
            tool_args = {"_raw": first.function.arguments}

    return RunResult(
        latency_s=latency,
        completion_tokens=completion_tokens,
        tool_call_name=tool_name,
        tool_call_args=tool_args,
        text=msg.content or "",
    )


def check_tool_correctness(case: TestCase, result: RunResult) -> tuple[bool, str | None]:
    """Verify expected tool + args. Return (is_correct, mismatch_reason)."""
    if case.expected_tool is None:
        return True, None
    if result.tool_call_name != case.expected_tool:
        return False, (
            f"expected tool={case.expected_tool}, got tool={result.tool_call_name}, "
            f"args={result.tool_call_args}, text={result.text!r}"
        )
    if case.expected_args_subset:
        args = result.tool_call_args or {}
        for k, v in case.expected_args_subset.items():
            if args.get(k) != v:
                return False, (
                    f"tool ok, but arg mismatch: expected {k}={v!r}, "
                    f"got {k}={args.get(k)!r}, full args={args}"
                )
    return True, None


def benchmark(model: str, case: TestCase, runs: int) -> CaseSummary:
    """Run one case `runs` times against one model and aggregate."""
    summary = CaseSummary(model=model, case=case.name)
    for i in range(runs):
        result = run_one(model, case)
        if case.expected_tool is not None and result.error is None:
            ok, reason = check_tool_correctness(case, result)
            result.tool_correct = ok
            result.mismatch_reason = reason
        summary.runs.append(result)
        if result.error:
            console.print(f"  [red]run {i + 1}/{runs}: ERROR — {result.error}[/red]")
        else:
            console.print(
                f"  run {i + 1}/{runs}: {result.latency_s:.2f}s, "
                f"{result.completion_tokens} tokens"
                + (f", tool={result.tool_call_name}" if result.tool_call_name else "")
            )
    return summary


# ---------------------------------------------------------------------------
# Output to console.
# ---------------------------------------------------------------------------

def print_results(summaries: list[CaseSummary]) -> None:
    """Print summary table and per-case detail blocks."""
    table = Table(title="Nebius model benchmark", show_lines=True)
    table.add_column("Model", style="cyan", no_wrap=False)
    table.add_column("Case", style="magenta")
    table.add_column("Latency (s, median)", justify="right")
    table.add_column("Tokens (median)", justify="right")
    table.add_column("Tok/s", justify="right")
    table.add_column("Tool ok", justify="right")
    table.add_column("Errors", style="red", justify="right")

    for s in summaries:
        table.add_row(
            s.model.split("/")[-1],
            s.case,
            f"{s.median_latency:.2f}" if s.latencies else "—",
            str(s.median_tokens) if s.completion_tokens else "—",
            f"{s.tokens_per_sec:.1f}" if s.latencies else "—",
            s.tool_accuracy,
            str(len(s.errors)) if s.errors else "",
        )
    console.print(table)

    for s in summaries:
        if not s.errors and not s.mismatches:
            continue
        console.rule(f"[yellow]{s.model} :: {s.case}")
        for err in s.errors:
            console.print(f"  [red]ERROR:[/red] {err}")
        for mm in s.mismatches:
            console.print(f"  [yellow]MISMATCH:[/yellow] {mm}")


# ---------------------------------------------------------------------------
# Persisting results to disk.
# ---------------------------------------------------------------------------

def save_results(summaries: list[CaseSummary], started_at: str) -> tuple[Path, Path]:
    """Write benchmark results as JSON (full detail) and CSV (summary)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Use the same timestamp prefix for both files so they pair visually.
    json_path = RESULTS_DIR / f"benchmark_{started_at}.json"
    csv_path = RESULTS_DIR / f"benchmark_{started_at}.csv"

    # JSON: full detail including all individual runs.
    payload = {
        "started_at_utc": started_at,
        "base_url": NEBIUS_BASE_URL,
        "runs_per_test": RUNS_PER_TEST,
        "models": MODELS,
        "summaries": [
            {
                "model": s.model,
                "case": s.case,
                "median_latency_s": s.median_latency,
                "median_tokens": s.median_tokens,
                "tokens_per_sec": s.tokens_per_sec,
                "tool_correct": s.tool_correct_count,
                "tool_total": s.tool_total_count,
                "error_count": len(s.errors),
                "runs": [asdict(r) for r in s.runs],
            }
            for s in summaries
        ],
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)

    # CSV: one row per (model, case) for quick eyeballing in a spreadsheet.
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model",
            "case",
            "median_latency_s",
            "median_tokens",
            "tokens_per_sec",
            "tool_correct",
            "tool_total",
            "error_count",
        ])
        for s in summaries:
            writer.writerow([
                s.model,
                s.case,
                f"{s.median_latency:.3f}" if s.latencies else "",
                s.median_tokens if s.completion_tokens else "",
                f"{s.tokens_per_sec:.2f}" if s.latencies else "",
                s.tool_correct_count,
                s.tool_total_count,
                len(s.errors),
            ])

    return json_path, csv_path


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full benchmark grid, print results, and save to disk."""
    started_at = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    console.print(
        f"[bold]Benchmarking {len(MODELS)} models x "
        f"{len(TEST_CASES)} cases x {RUNS_PER_TEST} runs[/bold]"
    )
    summaries: list[CaseSummary] = []
    for model in MODELS:
        console.rule(f"[bold cyan]{model}")
        for case in TEST_CASES:
            console.print(f"[yellow]Case: {case.name}[/yellow]")
            summary = benchmark(model, case, RUNS_PER_TEST)
            summaries.append(summary)
    console.rule("[bold green]Results")
    print_results(summaries)

    json_path, csv_path = save_results(summaries, started_at)
    console.rule("[bold green]Saved")
    console.print(f"  JSON: [cyan]{json_path}[/cyan]")
    console.print(f"  CSV:  [cyan]{csv_path}[/cyan]")


if __name__ == "__main__":
    main()