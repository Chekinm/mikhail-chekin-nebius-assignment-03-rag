"""LangChain tools for the Customer Service Data Analyst Agent.

Exposes a stateless toolkit over the Bitext customer-service dataset.
Each tool has a Pydantic args schema (visible to the LLM via JSON-schema)
and returns a JSON string for structured outputs, or plain text for
LLM-generated summaries.

Conventions:
- All filters (`category`, `intent`) are case-insensitive.
- Unknown filter values return a structured `{"error": ..., "available": [...]}`
  payload so the agent can self-correct by inspecting valid options.
- Empty result sets are not errors; they return `count: 0` or empty lists.
- The `flags` column in the Bitext dataset is a stylistic-annotation field
  (B = Colloquial, K = Keyword, etc.) and is included in raw examples
  but agents may safely ignore it.
"""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.agent.llm import get_agent_llm
from src.agent.prompts import SUMMARIZER_SYSTEM, SUMMARIZER_USER_TEMPLATE
from src.common.dataset import (
    filter_df,
    get_categories,
    get_intents,
    load_dataset,
)

# Maximum number of rows fed to the LLM summarizer. Larger subsets are
# randomly sampled down to this size to keep cost and context bounded.
SUMMARY_MAX_ROWS = 30


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize(value: str | None) -> str | None:
    """Lowercase and strip a filter value, or return None unchanged."""
    if value is None:
        return None
    return value.strip().lower()


def _validate_category(category: str | None) -> dict | None:
    """Return an error payload if the category is unknown, else None."""
    if category is None:
        return None
    available = get_categories()
    if _normalize(category) not in {c.lower() for c in available}:
        return {
            "error": f"Category {category!r} not found.",
            "available": sorted(available),
        }
    return None


def _validate_intent(intent: str | None, category: str | None = None) -> dict | None:
    """Return an error payload if the intent is unknown (optionally scoped to a category)."""
    if intent is None:
        return None
    available = get_intents(category=category)
    if _normalize(intent) not in {i.lower() for i in available}:
        scope = f" in category {category!r}" if category else ""
        return {
            "error": f"Intent {intent!r} not found{scope}.",
            "available": sorted(available),
        }
    return None


def _dumps(payload: dict | list) -> str:
    """Serialize a structured tool result to a compact JSON string."""
    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Argument schemas
# ---------------------------------------------------------------------------


class ListCategoriesInput(BaseModel):
    """No arguments — returns every category in the dataset."""


class ListIntentsInput(BaseModel):
    """Arguments for `list_intents`: optional category scope."""

    category: str | None = Field(
        default=None,
        description="Optional category to scope the intent list. Case-insensitive.",
    )


class CountRowsInput(BaseModel):
    """Arguments for `count_rows`: optional category and intent filters."""

    category: str | None = Field(
        default=None,
        description="Optional category filter. Case-insensitive.",
    )
    intent: str | None = Field(
        default=None,
        description="Optional intent filter. Case-insensitive.",
    )


class GetExamplesInput(BaseModel):
    """Arguments for `get_examples`: paginated retrieval of dataset rows."""

    limit: int = Field(
        ...,
        ge=1,
        le=100,
        description="Number of examples to return (1-100).",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Number of rows to skip from the start of the filtered set, for pagination.",
    )
    category: str | None = Field(
        default=None,
        description="Optional category filter. Case-insensitive.",
    )
    intent: str | None = Field(
        default=None,
        description="Optional intent filter. Case-insensitive.",
    )


class GetIntentDistributionInput(BaseModel):
    """Arguments for `get_intent_distribution`: optional category scope."""

    category: str | None = Field(
        default=None,
        description="Optional category to compute the intent distribution within. Case-insensitive.",
    )


class SearchByKeywordsInput(BaseModel):
    """Arguments for `search_by_keywords`: keyword AND-search over instructions."""

    keywords: str = Field(
        ...,
        description=(
            "Space-separated keywords. All keywords must appear (case-insensitively) "
            "in the `instruction` field for a row to match. Use this for fuzzy phrasing "
            "like 'people wanting their money back'."
        ),
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum number of matching rows to return.",
    )


class SummarizeSubsetInput(BaseModel):
    """Arguments for `summarize_subset`: LLM-driven summary of a filtered text column."""

    field: Literal["instruction", "response"] = Field(
        ...,
        description="Which text column to summarize: customer messages (`instruction`) or agent replies (`response`).",
    )
    focus: str = Field(
        ...,
        description="What aspect to focus the summary on, e.g. 'common refund reasons' or 'tone of agent replies'.",
    )
    category: str | None = Field(
        default=None,
        description="Optional category filter. Case-insensitive.",
    )
    intent: str | None = Field(
        default=None,
        description="Optional intent filter. Case-insensitive.",
    )


class GetDatasetStatsInput(BaseModel):
    """No arguments — returns global dataset statistics."""


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool("list_categories", args_schema=ListCategoriesInput)
def list_categories_tool() -> str:
    """List every category present in the customer-service dataset.

    Use this as a first step when you need to filter by category but
    aren't sure of the exact name.
    """
    categories = sorted(get_categories())
    return _dumps({"categories": categories, "count": len(categories)})


@tool("list_intents", args_schema=ListIntentsInput)
def list_intents_tool(category: str | None = None) -> str:
    """List intents in the dataset, optionally scoped to one category.

    Intents are finer-grained than categories (e.g. category `REFUND`
    may contain intents like `track_refund`, `get_refund`, etc.).
    """
    if err := _validate_category(category):
        return _dumps(err)
    intents = sorted(get_intents(category=category))
    return _dumps({"intents": intents, "count": len(intents), "category": category})


@tool("count_rows", args_schema=CountRowsInput)
def count_rows_tool(category: str | None = None, intent: str | None = None) -> str:
    """Count how many rows match the given category and/or intent filter.

    Use this to answer questions like "how many refund requests are
    there?" with a single tool call instead of fetching examples.
    """
    if err := _validate_category(category):
        return _dumps(err)
    if err := _validate_intent(intent, category=category):
        return _dumps(err)

    df = filter_df(category=category, intent=intent)
    return _dumps(
        {
            "count": len(df),
            "category": category,
            "intent": intent,
        }
    )


@tool("get_examples", args_schema=GetExamplesInput)
def get_examples_tool(
    limit: int,
    offset: int = 0,
    category: str | None = None,
    intent: str | None = None,
) -> str:
    """Return up to `limit` example rows matching the filter.

    Each example includes `instruction` (customer message), `response`
    (agent reply), `category`, `intent`, and `flags` (stylistic annotations
    that may be ignored). Use `offset` to paginate beyond the first batch.
    """
    if err := _validate_category(category):
        return _dumps(err)
    if err := _validate_intent(intent, category=category):
        return _dumps(err)

    df = filter_df(category=category, intent=intent)
    total = len(df)
    rows = df.iloc[offset : offset + limit].to_dict(orient="records")
    return _dumps(
        {
            "examples": rows,
            "returned": len(rows),
            "total_matching": total,
            "offset": offset,
        }
    )


@tool("get_intent_distribution", args_schema=GetIntentDistributionInput)
def get_intent_distribution_tool(category: str | None = None) -> str:
    """Return a `{intent: count}` mapping for the given category (or the whole dataset).

    Useful for understanding the composition of a category before
    drilling into specific intents.
    """
    if err := _validate_category(category):
        return _dumps(err)

    df = filter_df(category=category)
    distribution = df["intent"].value_counts().to_dict()
    return _dumps(
        {
            "distribution": {k: int(v) for k, v in distribution.items()},
            "total": len(df),
            "category": category,
        }
    )


@tool("search_by_keywords", args_schema=SearchByKeywordsInput)
def search_by_keywords_tool(keywords: str, limit: int = 10) -> str:
    """Find rows whose `instruction` field contains ALL given keywords (case-insensitive).

    Use this for fuzzy semantic queries like "people wanting their money
    back" — pass the salient terms and the tool returns matching customer
    messages with their agent responses and intent labels.
    """
    df = load_dataset()
    terms = [t for t in keywords.lower().split() if t]
    if not terms:
        return _dumps({"error": "Keywords must contain at least one non-whitespace term."})

    instructions_lower = df["instruction"].str.lower()
    mask = instructions_lower.apply(lambda s: all(t in s for t in terms))
    matched = df[mask]

    rows = matched.head(limit).to_dict(orient="records")
    return _dumps(
        {
            "matches": rows,
            "returned": len(rows),
            "total_matching": len(matched),
            "keywords": terms,
        }
    )


@tool("summarize_subset", args_schema=SummarizeSubsetInput)
def summarize_subset_tool(
    field: Literal["instruction", "response"],
    focus: str,
    category: str | None = None,
    intent: str | None = None,
) -> str:
    """Summarize the `instruction` or `response` texts of a filtered subset.

    Internally samples up to `SUMMARY_MAX_ROWS` rows from the filtered
    set (taking all of them if fewer match), then asks an LLM to produce
    a focused summary. Returns a JSON object with the summary text and
    sampling metadata. Best for open-ended ("unstructured") questions
    where exact counts don't suffice — e.g. "what are common reasons
    customers ask for refunds?"
    """
    if err := _validate_category(category):
        return _dumps(err)
    if err := _validate_intent(intent, category=category):
        return _dumps(err)

    df = filter_df(category=category, intent=intent)
    total = len(df)

    if total == 0:
        return _dumps(
            {
                "error": "No rows match the filter.",
                "category": category,
                "intent": intent,
            }
        )

    sample_size = min(SUMMARY_MAX_ROWS, total)
    # Deterministic seed so the same query gives the same sample within
    # a session — easier to debug, easier for the agent to reason about.
    sample = df.sample(n=sample_size, random_state=42)
    texts = sample[field].tolist()

    formatted_texts = "\n".join(f"Text {i + 1}: {t}" for i, t in enumerate(texts))

    messages = [
        SystemMessage(content=SUMMARIZER_SYSTEM),
        HumanMessage(
            content=SUMMARIZER_USER_TEMPLATE.format(
                field=field,
                focus=focus,
                n=sample_size,
                texts=formatted_texts,
            )
        ),
    ]

    try:
        response = get_agent_llm().invoke(messages)
        summary = response.content if isinstance(response.content, str) else str(response.content)
    except Exception as exc:
        return _dumps(
            {
                "error": f"Summarization LLM call failed: {exc}",
                "field": field,
                "focus": focus,
            }
        )

    return _dumps(
        {
            "summary": summary.strip(),
            "field": field,
            "focus": focus,
            "rows_sampled": sample_size,
            "total_matching": total,
            "category": category,
            "intent": intent,
        }
    )


@tool("get_dataset_stats", args_schema=GetDatasetStatsInput)
def get_dataset_stats_tool() -> str:
    """Return high-level dataset statistics: total rows, number of categories, number of intents.

    Use this for warm-up questions like "how big is the dataset?" or as
    a sanity check before deeper analysis.
    """
    df = load_dataset()
    return _dumps(
        {
            "total_rows": len(df),
            "num_categories": int(df["category"].nunique()),
            "num_intents": int(df["intent"].nunique()),
        }
    )


# ---------------------------------------------------------------------------
# Exported registry
# ---------------------------------------------------------------------------

ALL_TOOLS = [
    list_categories_tool,
    list_intents_tool,
    count_rows_tool,
    get_examples_tool,
    get_intent_distribution_tool,
    search_by_keywords_tool,
    summarize_subset_tool,
    get_dataset_stats_tool,
]
