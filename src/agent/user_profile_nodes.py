"""User-profile graph nodes.

Two nodes:

- `load_profile_node`: runs at the very start of a turn. Pulls the
  stored profile for `state["user_id"]` and writes it into
  `state["user_profile"]` so downstream nodes (agent) can include it
  in the system prompt.

- `update_profile_node`: runs at the end of every full turn (before END).
  Takes the latest user message and the turn's outcome, asks the LLM to
  produce an updated profile (merge of old facts + new), and persists
  it via the `ProfileStore`.

Outcomes are derived from state rather than message contents:
- `query_type == "out_of_scope"` -> "declined as off-topic"
- `iterations >= MAX_ITERATIONS` -> "iteration budget exhausted"
- otherwise -> "answered"

If the LLM returns an empty or whitespace-only profile, we keep the old
one — this guards against accidental wipes from a flaky extraction.
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.llm import get_agent_llm
from src.agent.persistence import get_profile_store
from src.agent.prompts import (
    PROFILE_EXTRACTION_SYSTEM,
    PROFILE_EXTRACTION_USER_TEMPLATE,
)
from src.agent.state import AgentState
from src.common.constants import MAX_ITERATIONS

logger = logging.getLogger(__name__)


def _derive_outcome(state: AgentState) -> str:
    """Map state signals to a short human-readable outcome label."""
    if state["query_type"] == "out_of_scope":
        return "declined as off-topic"
    if state["iterations"] >= MAX_ITERATIONS:
        return "iteration budget exhausted"
    return "answered"


def _latest_user_message(state: AgentState) -> str | None:
    """Return the text of the most recent HumanMessage, or None if absent."""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return None


def load_profile_node(state: AgentState) -> dict:
    """Read the user's stored profile and inject it into state."""
    store = get_profile_store()
    profile = store.get(state["user_id"])
    logger.debug(
        "load_profile_node user_id=%s profile_len=%d",
        state["user_id"],
        len(profile),
    )
    return {"user_profile": profile}


def update_profile_node(state: AgentState) -> dict:
    """Distill new facts from the latest turn and persist the updated profile.

    Always runs at the end of a turn, regardless of branch (answered,
    declined, or fallback). The extraction prompt is responsible for
    deciding what to keep — including behavioral patterns like
    "frequently asks off-topic questions".

    Returns an empty dict: this node's effect is in the side store, not
    in graph state. (The next turn's `load_profile_node` will pick up
    the new value.)
    """
    user_message = _latest_user_message(state)
    if user_message is None:
        # No user input in this turn (e.g. a degenerate state); nothing
        # meaningful to extract.
        logger.debug("update_profile_node: no user message in state, skipping")
        return {}

    old_profile = state["user_profile"]
    outcome = _derive_outcome(state)

    extraction_messages = [
        SystemMessage(content=PROFILE_EXTRACTION_SYSTEM),
        HumanMessage(
            content=PROFILE_EXTRACTION_USER_TEMPLATE.format(
                old_profile=old_profile if old_profile else "(empty — new user)",
                user_message=user_message,
                outcome=outcome,
            )
        ),
    ]

    try:
        response = get_agent_llm().invoke(extraction_messages)
        new_profile = response.content if isinstance(response.content, str) else str(response.content)
    except Exception:
        logger.exception("update_profile_node: extraction failed; keeping old profile")
        return {}

    new_profile = new_profile.strip()
    if not new_profile:
        logger.debug("update_profile_node: extraction returned empty; keeping old profile")
        return {}

    store = get_profile_store()
    store.upsert(state["user_id"], new_profile)
    logger.debug(
        "update_profile_node user_id=%s outcome=%s profile_len=%d",
        state["user_id"],
        outcome,
        len(new_profile),
    )
    return {}
