"""Function-calling loop for OpenAI-compatible Chat Completions endpoints.

Covers OpenAI, Azure OpenAI (``https://<resource>.openai.azure.com/openai/v1/``),
Vertex AI's OpenAI-compatible endpoint and self-hosted vLLM, by setting ``base_url``.
"""

from __future__ import annotations

import json
import os
from typing import Any

import openai
from openai.types.chat import (
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
)

from agent_eval import tracing
from agent_eval.agents import AgentConfig
from agent_eval.models import Trajectory, Usage
from agent_eval.toolbox import Toolbox


class OpenAICompatibleAgent:
    def __init__(self, config: AgentConfig, client: Any | None = None) -> None:
        if not config.model:
            raise ValueError("provider openai needs a model (or Azure deployment name)")
        self.name = config.name
        self.model = config.model
        self._config = config
        self._client = (
            client
            if client is not None
            else openai.OpenAI(
                base_url=config.base_url,
                api_key=os.environ.get(config.api_key_env),
                max_retries=4,
            )
        )

    def run(self, user_input: str, toolbox: Toolbox) -> Trajectory:
        cfg = self._config
        messages: list[ChatCompletionMessageParam] = []
        if cfg.system_prompt:
            messages.append({"role": "system", "content": cfg.system_prompt})
        messages.append({"role": "user", "content": user_input})
        tools: list[ChatCompletionFunctionToolParam] = [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.input_schema,
                },
            }
            for spec in toolbox.specs
        ]
        usage = Usage()
        model, output, stop_reason, refusal = self.model, "", None, None
        steps = 0
        while steps < cfg.max_steps:
            steps += 1
            attributes = {"gen_ai.operation.name": "chat", "gen_ai.request.model": self.model}
            with tracing.span(f"chat {self.model}", attributes):
                try:
                    response = self._client.chat.completions.create(
                        model=self.model, messages=messages, tools=tools
                    )
                except openai.RateLimitError as exc:
                    return Trajectory(
                        model=model, steps=steps, usage=usage, error=f"rate limited: {exc.message}"
                    )
                except openai.APIStatusError as exc:
                    return Trajectory(
                        model=model,
                        steps=steps,
                        usage=usage,
                        error=f"API error {exc.status_code}: {exc.message}",
                    )
                except openai.APIConnectionError as exc:
                    return Trajectory(
                        model=model, steps=steps, usage=usage, error=f"connection error: {exc}"
                    )
            if response.usage is not None:
                usage += Usage(
                    input_tokens=response.usage.prompt_tokens,
                    output_tokens=response.usage.completion_tokens,
                )
            model = response.model or model
            choice = response.choices[0]
            message = choice.message
            stop_reason = choice.finish_reason
            if message.refusal:
                output, stop_reason, refusal = message.refusal, "refusal", "model_refusal"
                break
            output = (message.content or "").strip()
            calls = [
                c
                for c in (message.tool_calls or [])
                if isinstance(c, ChatCompletionMessageFunctionToolCall)
            ]
            assistant: dict[str, Any] = {"role": "assistant", "content": message.content}
            if calls:
                assistant["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.function.name, "arguments": c.function.arguments},
                    }
                    for c in calls
                ]
            messages.append(assistant)  # type: ignore[arg-type]  # dict built to the assistant-message shape
            if not calls:
                break
            for call in calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    outcome = toolbox.reject(call.function.name, "arguments are not valid JSON")
                else:
                    outcome = toolbox.call(call.function.name, args)
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": json.dumps(outcome.result)}
                )
        else:
            stop_reason = "max_steps"

        return Trajectory(
            output=output,
            usage=usage,
            model=model,
            stop_reason=stop_reason,
            steps=steps,
            refusal_category=refusal,
        )
