"""Graph nodes: agent, tool execution, decline, fallback, and routing helpers.

Holds the four nodes that participate in the agent loop, plus the
`should_continue` function used by the graph's conditional edge after
`agent_node`.

Layout rationale:
- `agent_node` is the ReAct decision step: calls the LLM with the
  appropriate system prompt and the full message history.
- `tool_node` is LangGraph's prebuilt `ToolNode` over the full tool set.
- `decline_node` and `fallback_node` are deterministic — they append a
  canned assistant message and return, without an LLM call.
- `should_continue` decides where to route after `agent_node`:
  fallback (limit reached), tool execution (LLM requested a tool), or
  end-of-turn.
"""

import logging
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langgraph.prebuilt import ToolNode

from src.agent.llm import get_agent_llm
from src.agent.prompts import (
    AGENT_INSTRUCTION_PERSONAL,
    AGENT_INSTRUCTION_STRUCTURED,
    AGENT_INSTRUCTION_UNSTRUCTURED,
    AGENT_SYSTEM_BASE,
    AGENT_USER_PROFILE_TEMPLATE,
    DECLINE_MESSAGE,
    FALLBACK_MESSAGE,
)
from src.agent.state import AgentState
from src.agent.tools import ALL_TOOLS
from src.common.constants import MAX_CONTEXT_TOKENS, MAX_ITERATIONS
from src.common.dataset import get_categories

logger = logging.getLogger(__name__)


# Prebuilt node that executes any tool calls produced by the agent and
# returns their results as ToolMessages. Created once at import time.
tool_node = ToolNode(ALL_TOOLS)


def _build_system_prompt(query_type: str, user_profile: str) -> str:
    """Compose the agent's system prompt from base, mode, and optional profile sections."""
    categories = ", ".join(sorted(get_categories()))
    base = AGENT_SYSTEM_BASE.format(categories=categories)

    # Default to structured for any unexpected value; router should
    # have routed out_of_scope away before reaching agent_node.
    match query_type:
        case "unstructured":
            mode_block = AGENT_INSTRUCTION_UNSTRUCTURED
        case "personal":
            mode_block = AGENT_INSTRUCTION_PERSONAL
        case _:
            mode_block = AGENT_INSTRUCTION_STRUCTURED

    parts = [base, mode_block]
    if user_profile.strip():
        parts.append(AGENT_USER_PROFILE_TEMPLATE.format(profile=user_profile.strip()))
    return "\n\n".join(parts)


def agent_node(state: AgentState) -> dict:
    """ReAct decision step: call the LLM with tools bound, return its reply.

    Increments `iterations` before the LLM call so the counter reflects
    "attempts made" even if the call itself raises. In `personal` mode,
    tools are NOT bound — the answer must come from the profile alone.

    Conversation history is trimmed to fit within MAX_CONTEXT_TOKENS
    before being sent to the LLM. The original messages remain intact in
    state and in the checkpointer; only the slice passed to the model
    is shortened.
    """
    next_iteration = state["iterations"] + 1
    query_type = state["query_type"]

    system_prompt = _build_system_prompt(
        query_type=query_type,
        user_profile=state["user_profile"],
    )

    # Personal questions are answered from the profile only; binding
    # tools would tempt the LLM to search the dataset for facts about
    # the user that don't exist there.
    llm = get_agent_llm()
    if query_type != "personal":
        llm = llm.bind_tools(ALL_TOOLS)

    trimmed_history = trim_messages(
        state["messages"],
        max_tokens=MAX_CONTEXT_TOKENS,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
        include_system=False,
        allow_partial=False,
    )
    messages = [SystemMessage(content=system_prompt), *trimmed_history]

    response = llm.invoke(messages)
    logger.debug(
        "agent_node iter=%d query_type=%s history_in=%d history_used=%d tool_calls=%s",
        next_iteration,
        query_type,
        len(state["messages"]),
        len(trimmed_history),
        getattr(response, "tool_calls", None),
    )
    return {
        "messages": [response],
        "iterations": next_iteration,
    }


def decline_node(state: AgentState) -> dict:
    """Append the canned out-of-scope decline message; no LLM call."""
    return {"messages": [AIMessage(content=DECLINE_MESSAGE)]}


def fallback_node(state: AgentState) -> dict:
    """Append the canned iteration-limit fallback message; no LLM call."""
    return {"messages": [AIMessage(content=FALLBACK_MESSAGE)]}


def should_continue(state: AgentState) -> Literal["tools", "fallback", "end"]:
    """Decide what to do after `agent_node`.

    Returns one of:
    - "fallback": iteration budget exhausted; route to `fallback_node`.
    - "tools": the LLM produced tool calls; route to `tool_node`.
    - "end": the LLM produced a final answer; route to END (via the
      profile-update node, wired in the graph).
    """
    if state["iterations"] >= MAX_ITERATIONS:
        logger.info("Iteration limit reached (%d); routing to fallback", MAX_ITERATIONS)
        return "fallback"

    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"

    return "end"
