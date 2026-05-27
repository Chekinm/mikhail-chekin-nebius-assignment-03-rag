"""Query router node.

Classifies the user's latest message into one of three buckets:
`structured`, `unstructured`, or `out_of_scope`. The classification
drives a conditional edge in the graph — `out_of_scope` routes to the
decline node, while the other two route to the agent node with role-
specific system prompts.

Uses LangChain's `with_structured_output` so the LLM returns a Pydantic
object guaranteed to hold one of the three enum values. If the call
fails for any reason, we fall back to `out_of_scope` as the safe default.
"""

import logging
from enum import StrEnum

from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field

from src.agent.llm import get_router_llm
from src.agent.prompts import ROUTER_SYSTEM_TEMPLATE
from src.agent.state import AgentState, QueryType
from src.common.dataset import get_categories

logger = logging.getLogger(__name__)


class _QueryTypeEnum(StrEnum):
    """Allowed router outputs. Values match the `QueryType` literals."""

    STRUCTURED = "structured"
    UNSTRUCTURED = "unstructured"
    OUT_OF_SCOPE = "out_of_scope"
    PERSONAL = "personal"


class _RouterDecision(BaseModel):
    """Structured output schema for the router LLM."""

    query_type: _QueryTypeEnum = Field(
        ...,
        description="Classification of the user's question.",
    )


def _build_system_prompt() -> str:
    """Insert the dataset's current category list into the router template."""
    categories = ", ".join(sorted(get_categories()))
    return ROUTER_SYSTEM_TEMPLATE.format(categories=categories)


def router_node(state: AgentState) -> dict:
    """Classify the most recent user message and return `{query_type: ...}`.

    On any classification failure (LLM error, validation error), returns
    `out_of_scope` so the graph routes to a graceful decline rather than
    crashing.
    """
    last_message = state["messages"][-1]
    user_text = last_message.content

    llm = get_router_llm().with_structured_output(_RouterDecision)
    prompt_messages = [
        SystemMessage(content=_build_system_prompt()),
        last_message,
    ]

    try:
        decision: _RouterDecision = llm.invoke(prompt_messages)
        query_type: QueryType = decision.query_type.value  # type: ignore[assignment]
        logger.debug("Router classified %r as %s", user_text, query_type)
        return {"query_type": query_type}
    except Exception:
        logger.exception("Router failed; defaulting to out_of_scope")
        return {"query_type": "out_of_scope"}
