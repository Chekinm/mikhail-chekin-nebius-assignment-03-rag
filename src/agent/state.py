from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

QueryType = Literal["structured", "unstructured", "out_of_scope", "personal"]


class AgentState(TypedDict):
    """Mutable state passed between graph nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    query_type: QueryType | Literal[""]
    iterations: int
    user_id: str
    user_profile: str


def make_initial_state(user_message: str, user_id: str) -> AgentState:
    """Build a fresh state dict for a new `app.invoke` call.

    This is a pure function: it does no I/O and does not consult the
    profile store or checkpointer. Profile loading is the job of
    `load_profile_node`; checkpoint restoration is handled by LangGraph
    itself when the configured thread already exists.

    Args:
        user_message: The user's latest input, wrapped as a HumanMessage.
        user_id: Identifier used downstream to load the user profile.

    Returns:
        An AgentState populated with the input message and placeholder
        defaults for fields that nodes will fill in.
    """
    return AgentState(
        messages=[HumanMessage(content=user_message)],
        query_type="",
        iterations=0,
        user_id=user_id,
        user_profile="",
    )
