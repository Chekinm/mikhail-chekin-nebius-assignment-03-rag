"""LLM client factory for the agent.

Wraps `langchain-openai`'s `ChatOpenAI` with Nebius-specific defaults
(base URL, API key from settings). Exposes a generic `get_llm()` factory
plus thin wrappers for the two roles used in the graph: router and agent.

Design notes:
- Both router and agent run at `temperature=0` for reproducibility and to
  minimize fabrication in a data-analysis context. See README.
- Router uses `max_tokens=16` to enforce a one-word classification output;
  any longer response is a signal that the prompt or model is misbehaving,
  and the downstream parser falls back to `out_of_scope`.
- Agent uses `max_tokens=2048` to leave headroom for long summaries.
- Instances are cached with `functools.cache` so repeated calls in different
  graph nodes return the same `ChatOpenAI` object.
"""

from functools import cache

from langchain_openai import ChatOpenAI

from src.common.config import settings

# Default token limits per role. Exposed as module constants so they can
# be referenced (and overridden) from tests or experiments.
ROUTER_MAX_TOKENS = 32
AGENT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.0


@cache
def get_llm(
    model_name: str,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = AGENT_MAX_TOKENS,
) -> ChatOpenAI:
    """Build a `ChatOpenAI` client pointed at the Nebius endpoint.

    Args:
        model_name: Nebius model identifier (e.g. "Qwen/Qwen3-30B-A3B-Instruct-2507").
        temperature: Sampling temperature. Defaults to 0 for determinism.
        max_tokens: Maximum tokens in the completion.

    Returns:
        A configured `ChatOpenAI` instance. Results are cached per
        (model_name, temperature, max_tokens) tuple.
    """
    return ChatOpenAI(
        model=model_name,
        api_key=settings.nebius_api_key,
        base_url=settings.nebius_base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_router_llm() -> ChatOpenAI:
    """LLM instance for the router node: short, deterministic classification."""
    return get_llm(
        model_name=settings.router_model,
        temperature=DEFAULT_TEMPERATURE,
        max_tokens=ROUTER_MAX_TOKENS,
    )


def get_agent_llm() -> ChatOpenAI:
    """LLM instance for the agent node: tool-calling and longer responses."""
    return get_llm(
        model_name=settings.agent_model,
        temperature=DEFAULT_TEMPERATURE,
        max_tokens=AGENT_MAX_TOKENS,
    )
