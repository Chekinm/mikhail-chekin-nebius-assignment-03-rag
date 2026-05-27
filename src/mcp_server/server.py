"""FastMCP server exposing dataset analysis tools.

Wraps the underlying dataset helpers (`src.agent.dataset`) in MCP tools.
Reuses the same business logic as the LangGraph agent's tools, but with
native dict/list return types (FastMCP serializes them to MCP content
blocks automatically) instead of the JSON-string convention used inside
LangChain tools.

Scope:
    Only deterministic, free, stateless operations over the dataset are
    exposed: counts, listings, filters, keyword search. The LLM-backed
    `summarize_subset` operation is intentionally NOT exposed here — it
    incurs per-call cost and is reserved for the internal agent. See
    README ("MCP server scope") for the full rationale.
"""

from fastmcp import FastMCP

from src.common.dataset import filter_df, get_categories, get_intents, load_dataset

# --- Validation helpers (same semantics as src.agent.tools) ---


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
    """Return an error payload if the intent is unknown, else None."""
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


# --- Server factory ---


def build_mcp() -> FastMCP:
    """Build a FastMCP server with all dataset tools registered."""
    mcp = FastMCP(name="bitext-dataset-analyst")

    @mcp.tool
    def list_categories() -> dict:
        """List every category present in the customer-service dataset.

        Use this as a first step when you need to filter by category but
        aren't sure of the exact name.
        """
        categories = sorted(get_categories())
        return {"categories": categories, "count": len(categories)}

    @mcp.tool
    def list_intents(category: str | None = None) -> dict:
        """List intents in the dataset, optionally scoped to one category.

        Intents are finer-grained than categories (e.g. category `REFUND`
        may contain intents like `track_refund`, `get_refund`).
        """
        if err := _validate_category(category):
            return err
        intents = sorted(get_intents(category=category))
        return {"intents": intents, "count": len(intents), "category": category}

    @mcp.tool
    def count_rows(category: str | None = None, intent: str | None = None) -> dict:
        """Count how many rows match the given category and/or intent filter.

        Use this to answer questions like "how many refund requests are
        there?" with a single call.
        """
        if err := _validate_category(category):
            return err
        if err := _validate_intent(intent, category=category):
            return err
        df = filter_df(category=category, intent=intent)
        return {"count": len(df), "category": category, "intent": intent}

    @mcp.tool
    def get_examples(
        limit: int,
        offset: int = 0,
        category: str | None = None,
        intent: str | None = None,
    ) -> dict:
        """Return up to `limit` example rows matching the filter.

        Each example includes `instruction` (customer message), `response`
        (agent reply), `category`, `intent`, and `flags` (stylistic
        annotations that may be ignored). Use `offset` to paginate.
        Allowed range for `limit`: 1-100.
        """
        if limit < 1 or limit > 100:
            return {"error": "limit must be between 1 and 100."}
        if offset < 0:
            return {"error": "offset must be >= 0."}
        if err := _validate_category(category):
            return err
        if err := _validate_intent(intent, category=category):
            return err
        df = filter_df(category=category, intent=intent)
        total = len(df)
        rows = df.iloc[offset : offset + limit].to_dict(orient="records")
        return {
            "examples": rows,
            "returned": len(rows),
            "total_matching": total,
            "offset": offset,
        }

    @mcp.tool
    def get_intent_distribution(category: str | None = None) -> dict:
        """Return a `{intent: count}` mapping for the given category (or the whole dataset).

        Useful for understanding the composition of a category before
        drilling into specific intents.
        """
        if err := _validate_category(category):
            return err
        df = filter_df(category=category)
        distribution = df["intent"].value_counts().to_dict()
        return {
            "distribution": {k: int(v) for k, v in distribution.items()},
            "total": len(df),
            "category": category,
        }

    @mcp.tool
    def search_by_keywords(keywords: str, limit: int = 10) -> dict:
        """Find rows whose `instruction` field contains ALL given keywords (case-insensitive).

        Use this for fuzzy semantic queries like "people wanting their
        money back" - pass the salient terms and the tool returns
        matching customer messages with their agent responses and intent
        labels. Allowed range for `limit`: 1-100.
        """
        if limit < 1 or limit > 100:
            return {"error": "limit must be between 1 and 100."}
        df = load_dataset()
        terms = [t for t in keywords.lower().split() if t]
        if not terms:
            return {"error": "Keywords must contain at least one non-whitespace term."}
        instructions_lower = df["instruction"].str.lower()
        mask = instructions_lower.apply(lambda s: all(t in s for t in terms))
        matched = df[mask]
        rows = matched.head(limit).to_dict(orient="records")
        return {
            "matches": rows,
            "returned": len(rows),
            "total_matching": len(matched),
            "keywords": terms,
        }

    @mcp.tool
    def get_dataset_stats() -> dict:
        """Return high-level dataset statistics: total rows, number of categories, number of intents.

        Use this for warm-up questions like "how big is the dataset?" or
        as a sanity check before deeper analysis.
        """
        df = load_dataset()
        return {
            "total_rows": len(df),
            "num_categories": int(df["category"].nunique()),
            "num_intents": int(df["intent"].nunique()),
        }

    return mcp
