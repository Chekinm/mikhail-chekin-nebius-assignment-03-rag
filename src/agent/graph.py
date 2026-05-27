"""Graph assembly.

Wires the agent's nodes and conditional edges into a compiled LangGraph
application. The caller supplies a checkpointer (typically a
`SqliteSaver` created in `main.py`), which gives the graph persistent
per-session memory.

Topology:

    START
      v
    load_profile
      v
    router  --- out_of_scope ---> decline ---> update_profile ---> END
      |
      | structured / unstructured
      v
    agent <----------------+
      |                    |
      | should_continue?   |
      +--- tools ----------+      (tool execution loops back to agent)
      |
      +--- fallback ---> fallback ---> update_profile ---> END
      |
      +--- end --------------------> update_profile ---> END

`update_profile` is the common terminal step for all branches that end
the turn (declined, fallback, or answered). The tool branch loops back
to `agent` without touching the profile.
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agent.nodes import (
    agent_node,
    decline_node,
    fallback_node,
    should_continue,
    tool_node,
)
from src.agent.router import router_node
from src.agent.state import AgentState
from src.agent.user_profile_nodes import load_profile_node, update_profile_node


def _route_after_router(state: AgentState) -> str:
    """Pick the next node based on the router's classification."""
    if state["query_type"] == "out_of_scope":
        return "out_of_scope"
    # Both `structured` and `unstructured` route to the same agent node;
    # the agent's system prompt diverges based on `query_type` internally.
    return "agent"


def build_graph(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    """Build and compile the agent graph.

    Args:
        checkpointer: A LangGraph checkpoint saver. The caller is
            responsible for its lifecycle (e.g. a `with SqliteSaver(...)`
            block in `main.py`).

    Returns:
        A compiled graph ready for `app.invoke(...)`.
    """
    graph = StateGraph(AgentState)

    # Nodes
    graph.add_node("load_profile", load_profile_node)
    graph.add_node("router", router_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("decline", decline_node)
    graph.add_node("fallback", fallback_node)
    graph.add_node("update_profile", update_profile_node)

    # Linear start: load profile, then route.
    graph.add_edge(START, "load_profile")
    graph.add_edge("load_profile", "router")

    # Router decides between out-of-scope (decline) and agent path.
    graph.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "agent": "agent",
            "out_of_scope": "decline",
        },
    )

    # Agent's three outcomes: more tools, fallback, or end-of-turn.
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "fallback": "fallback",
            "end": "update_profile",
        },
    )

    # Tool execution loops back to the agent for another ReAct step.
    graph.add_edge("tools", "agent")

    # All terminating branches converge on update_profile, then END.
    graph.add_edge("decline", "update_profile")
    graph.add_edge("fallback", "update_profile")
    graph.add_edge("update_profile", END)

    return graph.compile(checkpointer=checkpointer)


# this function needed to run agent in lagnngraph studio. This is jsut a wrapper
def make_studio_graph() -> CompiledStateGraph:
    """Factory for LangGraph dev server / Studio.

    The dev server provides its own checkpointer, so we pass a no-op
    placeholder here — LangGraph will replace it at runtime.
    """
    from langgraph.checkpoint.memory import MemorySaver
    return build_graph(checkpointer=MemorySaver())
