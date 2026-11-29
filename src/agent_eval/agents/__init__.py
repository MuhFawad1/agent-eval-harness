"""Agent adapters. Every adapter turns (user input, mock toolbox) into a Trajectory."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent_eval.models import Trajectory
from agent_eval.toolbox import Toolbox


class Agent(Protocol):
    name: str
    model: str

    def run(self, user_input: str, toolbox: Toolbox) -> Trajectory: ...


class AgentConfig(BaseModel):
    """Agent under test, loaded from YAML (see examples/support-agent/agents/)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    provider: Literal["anthropic", "openai", "python", "http"]
    model: str = ""
    system_prompt: str = ""
    system_prompt_file: str | None = None  # relative to the config file; read at load time
    max_steps: int = Field(default=10, ge=1)
    max_tokens: int = Field(default=16_000, ge=1)

    # provider: anthropic (Claude on the Claude API, Amazon Bedrock or Vertex AI)
    platform: Literal["anthropic", "bedrock", "vertex"] = "anthropic"
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = "high"
    refusal_fallback: bool = True
    aws_region: str | None = None
    gcp_project: str | None = None
    gcp_region: str = "global"

    # provider: openai (OpenAI, Azure OpenAI, Vertex AI and vLLM OpenAI-compatible APIs)
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"

    # provider: python ("path/to/file.py:ClassName", relative to the config file)
    entrypoint: str | None = None

    # provider: http (black-box agent service that returns its own trajectory)
    endpoint: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = Field(default=120.0, gt=0)

    source_dir: Path = Field(default=Path(), exclude=True)

    @field_validator("endpoint", "base_url")
    @classmethod
    def _http_only(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith(("https://", "http://")):
            raise ValueError("must be an http(s) URL")
        return value


def build_agent(config: AgentConfig) -> Agent:
    if config.provider == "anthropic":
        from agent_eval.agents.anthropic_agent import AnthropicAgent

        return AnthropicAgent(config)
    if config.provider == "openai":
        from agent_eval.agents.openai_agent import OpenAICompatibleAgent

        return OpenAICompatibleAgent(config)
    if config.provider == "http":
        from agent_eval.agents.http_agent import HttpAgent

        return HttpAgent(config)
    from agent_eval.agents.python_agent import load_python_agent

    return load_python_agent(config)
