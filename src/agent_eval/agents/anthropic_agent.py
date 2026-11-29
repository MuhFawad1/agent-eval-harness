"""Claude tool-use loop on the Claude API, Amazon Bedrock or Vertex AI (Anthropic SDK).

A manual loop rather than the SDK's tool runner, because the harness must intercept
every tool call (answer it from the scenario's mocks and record it) and enforce a step
limit.
"""

from __future__ import annotations

import json
import os
from typing import Any

import anthropic

from agent_eval import tracing
from agent_eval.agents import AgentConfig
from agent_eval.models import Trajectory, Usage
from agent_eval.toolbox import Toolbox

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def make_client(config: AgentConfig) -> Any:
    """Use each platform's dedicated client class; credentials come from the environment
    (Claude API key or profile, AWS credential chain, Google ADC)."""
    if config.platform == "bedrock":
        region = config.aws_region or os.environ.get("AWS_REGION")
        if not region:
            raise ValueError("platform bedrock needs aws_region (or AWS_REGION)")
        return anthropic.AnthropicBedrockMantle(aws_region=region)
    if config.platform == "vertex":
        project = config.gcp_project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise ValueError("platform vertex needs gcp_project (or GOOGLE_CLOUD_PROJECT)")
        return anthropic.AnthropicVertex(project_id=project, region=config.gcp_region)
    return anthropic.Anthropic(max_retries=4)


def echoable_content(content: list[Any]) -> list[Any]:
    """The assistant turn to send back on the next request.

    After a mid-output refusal fallback, model-internal blocks (thinking, tool use)
    that precede the final ``fallback`` block are omitted; text before it is kept,
    the fallback block stays where it appeared, and everything after echoes unchanged.
    """
    boundary = max((i for i, block in enumerate(content) if block.type == "fallback"), default=-1)
    if boundary <= 0:
        return list(content)
    kept_before = [block for block in content[:boundary] if block.type == "text"]
    return [*kept_before, *content[boundary:]]


def _usage(raw: Any) -> Usage:
    return Usage(
        input_tokens=raw.input_tokens or 0,
        output_tokens=raw.output_tokens or 0,
        cache_read_input_tokens=raw.cache_read_input_tokens or 0,
        cache_creation_input_tokens=raw.cache_creation_input_tokens or 0,
    )


class AnthropicAgent:
    def __init__(self, config: AgentConfig, client: Any | None = None) -> None:
        if not config.model:
            raise ValueError("provider anthropic needs a model (e.g. claude-opus-5-5)")
        self.name = config.name
        self.model = config.model
        self._config = config
        self._client = client if client is not None else make_client(config)
        # Server-side refusal fallbacks exist on the Claude API only. Runs served by a
        # fallback model are flagged in the results, so they are never silently scored
        # as the model under test.
        self._fallback = config.refusal_fallback and config.platform == "anthropic"

    def _tools(self, toolbox: Toolbox) -> list[dict[str, Any]]:
        tools = []
        for spec in toolbox.specs:
            tool: dict[str, Any] = {
                "name": spec.name,
                "description": spec.description,
                "input_schema": spec.input_schema,
            }
            if spec.input_schema.get("additionalProperties") is False:
                tool["strict"] = True  # schema-valid arguments guaranteed
            tools.append(tool)
        return tools

    def _create(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        cfg = self._config
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": cfg.max_tokens,
            "messages": messages,
            "tools": tools,
        }
        if cfg.system_prompt:
            kwargs["system"] = cfg.system_prompt
        if cfg.effort:
            kwargs["output_config"] = {"effort": cfg.effort}
        if self._fallback:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return self._client.beta.messages.create(**kwargs)

    def run(self, user_input: str, toolbox: Toolbox) -> Trajectory:
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_input}]
        tools = self._tools(toolbox)
        usage = Usage()
        model, output, stop_reason, refusal = self.model, "", None, None
        served_by_fallback = False
        steps = 0
        while steps < self._config.max_steps:
            steps += 1
            attributes = {
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "anthropic",
                "gen_ai.request.model": self.model,
            }
            with tracing.span(f"chat {self.model}", attributes) as span:
                try:
                    response = self._create(messages, tools)
                except anthropic.RateLimitError as exc:
                    return Trajectory(
                        model=model, steps=steps, usage=usage, error=f"rate limited: {exc.message}"
                    )
                except anthropic.APIStatusError as exc:
                    return Trajectory(
                        model=model,
                        steps=steps,
                        usage=usage,
                        error=f"API error {exc.status_code}: {exc.message}",
                    )
                except anthropic.APIConnectionError as exc:
                    return Trajectory(
                        model=model, steps=steps, usage=usage, error=f"connection error: {exc}"
                    )
                step_usage = _usage(response.usage)
                span.set_attribute("gen_ai.response.model", response.model)
                span.set_attribute("gen_ai.usage.input_tokens", step_usage.input_tokens)
                span.set_attribute("gen_ai.usage.output_tokens", step_usage.output_tokens)

            usage += step_usage
            model = response.model
            stop_reason = response.stop_reason
            served_by_fallback = served_by_fallback or any(
                getattr(item, "type", None) == "fallback_message"
                for item in (response.usage.iterations or [])
            )
            output = "".join(b.text for b in response.content if b.type == "text").strip()

            if stop_reason == "refusal":
                details = response.stop_details
                refusal = details.category if details is not None else None
                break
            turn = echoable_content(response.content)
            messages.append({"role": "assistant", "content": turn})
            if stop_reason == "pause_turn":
                continue
            calls = [block for block in turn if block.type == "tool_use"]
            if stop_reason != "tool_use" or not calls:
                break
            results = []
            for block in calls:
                outcome = toolbox.call(block.name, dict(block.input))
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(outcome.result),
                        "is_error": outcome.is_error,
                    }
                )
            messages.append({"role": "user", "content": results})  # all results in one turn
        else:
            stop_reason = "max_steps"

        return Trajectory(
            output=output,
            usage=usage,
            model=model,
            stop_reason=stop_reason,
            steps=steps,
            served_by_fallback=served_by_fallback,
            refusal_category=refusal,
        )
