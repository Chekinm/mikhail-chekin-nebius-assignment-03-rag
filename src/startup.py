"""Application startup.

Performs eager initialization that all entrypoints (CLI, MCP server,
Streamlit UI) must run before serving requests: validating configuration
and loading the dataset into memory.
"""

from src.common.config import settings
from src.common.dataset import load_dataset


def startup() -> None:
    """Initialize all resources required by the agent.

    Must be called once at process startup before any request handling.
    Idempotent: safe to call multiple times (subsequent calls are no-ops
    due to module-level caches).
    """
    # Fail fast on missing API key
    if not settings.nebius_api_key:
        raise RuntimeError("NEBIUS_API_KEY is not set. Copy .env.example to .env and fill it in.")

    # Eager-load the dataset into the module-level cache
    load_dataset()
