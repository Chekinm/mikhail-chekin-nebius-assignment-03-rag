"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# populate env variable directly so that langsmith variables can work
load_dotenv()


class Settings(BaseSettings):
    """Environment-driven configuration.

    All fields are loaded from environment variables or a .env file
    at the project root.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    nebius_api_key: str = Field(..., description="Nebius Token Factory API key")
    nebius_base_url: str = Field(
        default="https://api.tokenfactory.nebius.com/v1",
        description="Nebius Token Factory OpenAI-compatible base URL",
    )
    router_model: str = Field(
        default="Qwen/Qwen3-30B-A3B-Instruct-2507",
        description="Model used by the query router node",
    )
    agent_model: str = Field(
        default="Qwen/Qwen3-30B-A3B-Instruct-2507",
        description="Model used by the main ReAct agent node",
    )

    sqlite_db_path: Path = Field(
        default=Path("./database/agent_state.sqlite"),
        description="Path to the SQLite database for checkpoints and user profiles",
    )

    log_level: str = Field(default="INFO", description="Logging verbosity")

    mcp_server_host: str = Field(
        default="127.0.0.1",
        description="MCP server bind address",
        )

    mcp_server_port: int = Field(
        default=8765,
        description="MCP server TCP port",
    )

    langchain_tracing_v2: bool = Field(default=False, description="Enable LangSmith tracing")
    langchain_endpoint: str = Field(
        default="https://api.smith.langchain.com",
        description="LangSmith endpoint",
    )
    langchain_api_key: str | None = Field(default=None, description="LangSmith API key")
    langchain_project: str = Field(default="nebius-llm-course-assignment-03", description="LangSmith project name")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance (singleton)."""
    return Settings()


settings = get_settings()
