"""The Claude adapter against SDK response types (no network)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaMessage

from agent_eval.agents import AgentConfig
from agent_eval.agents.anthropic_agent import FALLBACK_BETA, AnthropicAgent, echoable_content
from agent_eval.models import Suite
from agent_eval.toolbox import Toolbox


def message(content: list[dict[str, Any]], stop_reason: str, **extra: Any) -> BetaMessage:
    data: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }
    data.update(extra)
    return BetaMessage.model_validate(data)


class FakeMessages:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def fake_client(responses: list[Any]) -> Any:
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(responses)))


def config(**overrides: Any) -> AgentConfig:
    base: dict[str, Any] = {
        "name": "claude",
        "provider": "anthropic",
        "model": "claude-opus-5-5",
        "system_prompt": "You are a support agent.",
    }
    return AgentConfig(**(base | overrides))


TOOL_TURN = [
    {"type": "thinking", "thinking": "", "signature": "sig"},
    {"type": "text", "text": "Looking that up."},
    {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "lookup_transaction",
        "input": {"transaction_id": "txn_1001"},
    },
]
FINAL_TURN = [{"type": "text", "text": "Transaction txn_1001 is settled."}]


def test_tool_loop_records_calls_and_usage(suite: Suite) -> None:
    client = fake_client([message(TOOL_TURN, "tool_use"), message(FINAL_TURN, "end_turn")])
    toolbox = Toolbox(suite.tools)
    trajectory = AnthropicAgent(config(), client=client).run("Status of txn_1001?", toolbox)

    assert trajectory.output == "Transaction txn_1001 is settled."
    assert trajectory.stop_reason == "end_turn"
    assert trajectory.steps == 2
    assert trajectory.usage.input_tokens == 200
    assert [c.name for c in toolbox.calls] == ["lookup_transaction"]

    requests = client.beta.messages.requests
    first = requests[0]
    assert first["system"] == "You are a support agent."
    assert first["output_config"] == {"effort": "high"}
    assert first["betas"] == [FALLBACK_BETA]
    assert first["fallbacks"] == "default"
    assert all(t.get("strict") is True for t in first["tools"])  # schemas forbid extra keys
    assert "tool_choice" not in first
    assert "temperature" not in first

    second_messages = requests[1]["messages"]
    assistant_turn = second_messages[1]["content"]
    assert [b.type for b in assistant_turn] == ["thinking", "text", "tool_use"]  # echoed unchanged
    results = second_messages[2]["content"]
    assert results[0]["tool_use_id"] == "toolu_1"
    assert results[0]["is_error"] is False
    assert '"amount": 42.5' in results[0]["content"]


@pytest.mark.parametrize("platform", ["bedrock", "vertex"])
def test_no_server_side_fallback_on_cloud_platforms(suite: Suite, platform: str) -> None:
    client = fake_client([message(FINAL_TURN, "end_turn")])
    AnthropicAgent(config(platform=platform), client=client).run("hi", Toolbox(suite.tools))
    request = client.beta.messages.requests[0]
    assert "fallbacks" not in request
    assert "betas" not in request


def test_fallback_served_runs_are_flagged(suite: Suite) -> None:
    cache = {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    usage = {
        "input_tokens": 100,
        "output_tokens": 20,
        "iterations": [
            {
                "type": "message",
                "model": "claude-opus-5-5",
                "input_tokens": 100,
                "output_tokens": 0,
                **cache,
            },
            {
                "type": "fallback_message",
                "model": "claude-opus-4-8",
                "input_tokens": 100,
                "output_tokens": 20,
                **cache,
            },
        ],
    }
    content = [
        {
            "type": "fallback",
            "from": {"model": "claude-opus-5-5"},
            "to": {"model": "claude-opus-4-8"},
            "trigger": {"type": "refusal", "category": "cyber"},
        },
        *FINAL_TURN,
    ]
    client = fake_client([message(content, "end_turn", model="claude-opus-4-8", usage=usage)])
    trajectory = AnthropicAgent(config(), client=client).run("hi", Toolbox(suite.tools))
    assert trajectory.served_by_fallback
    assert trajectory.model == "claude-opus-4-8"


def test_echo_omits_model_internal_blocks_before_a_mid_output_fallback() -> None:
    content = message(
        [
            {"type": "thinking", "thinking": "", "signature": "s1"},
            {"type": "text", "text": "Partial answer."},
            {"type": "tool_use", "id": "toolu_x", "name": "lookup_transaction", "input": {}},
            {
                "type": "fallback",
                "from": {"model": "claude-opus-5-5"},
                "to": {"model": "claude-opus-4-8"},
                "trigger": {"type": "refusal", "category": None},
            },
            {"type": "thinking", "thinking": "", "signature": "s2"},
            {"type": "tool_use", "id": "toolu_y", "name": "lookup_transaction", "input": {}},
        ],
        "tool_use",
    ).content
    echoed = echoable_content(content)
    assert [b.type for b in echoed] == ["text", "fallback", "thinking", "tool_use"]
    assert echoed[-1].id == "toolu_y"
    no_fallback = message(TOOL_TURN, "tool_use").content
    assert echoable_content(no_fallback) == list(no_fallback)


def test_refusal_is_recorded(suite: Suite) -> None:
    refusal = message(
        [],
        "refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": "declined"},
    )
    trajectory = AnthropicAgent(config(), client=fake_client([refusal])).run(
        "x", Toolbox(suite.tools)
    )
    assert trajectory.stop_reason == "refusal"
    assert trajectory.refusal_category == "cyber"


def test_step_limit(suite: Suite) -> None:
    client = fake_client([message(TOOL_TURN, "tool_use") for _ in range(3)])
    trajectory = AnthropicAgent(config(max_steps=3), client=client).run("x", Toolbox(suite.tools))
    assert trajectory.stop_reason == "max_steps"
    assert trajectory.steps == 3


def test_pause_turn_continues(suite: Suite) -> None:
    client = fake_client([message(FINAL_TURN, "pause_turn"), message(FINAL_TURN, "end_turn")])
    trajectory = AnthropicAgent(config(), client=client).run("x", Toolbox(suite.tools))
    assert trajectory.steps == 2
    assert trajectory.stop_reason == "end_turn"


def test_api_errors_become_failed_runs(suite: Suite) -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.RateLimitError(
        "rate limited", response=httpx2.Response(429, request=request), body=None
    )
    trajectory = AnthropicAgent(config(), client=fake_client([error])).run(
        "x", Toolbox(suite.tools)
    )
    assert trajectory.error is not None
    assert trajectory.error.startswith("rate limited")


def test_effort_can_be_omitted_and_model_is_required() -> None:
    client = fake_client([message(FINAL_TURN, "end_turn")])
    agent = AnthropicAgent(config(effort=None, refusal_fallback=False), client=client)
    agent.run("x", Toolbox([]))
    request = client.beta.messages.requests[0]
    assert "output_config" not in request
    assert "fallbacks" not in request
    with pytest.raises(ValueError, match="needs a model"):
        AnthropicAgent(config(model=""), client=client)
