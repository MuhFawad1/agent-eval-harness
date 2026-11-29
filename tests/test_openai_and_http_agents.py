from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any

import pytest
from openai.types.chat import ChatCompletion

from agent_eval.agents import AgentConfig
from agent_eval.agents.http_agent import HttpAgent
from agent_eval.agents.openai_agent import OpenAICompatibleAgent
from agent_eval.models import Suite
from agent_eval.toolbox import Toolbox


def completion(message: dict[str, Any], finish_reason: str) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "deployment-1",
            "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
        }
    )


class FakeCompletions:
    def __init__(self, responses: list[ChatCompletion]) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> ChatCompletion:
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._responses.pop(0)


def config(**overrides: Any) -> AgentConfig:
    return AgentConfig(
        **(
            {
                "name": "azure",
                "provider": "openai",
                "model": "deployment-1",
                "system_prompt": "policy",
            }
            | overrides
        )
    )


def test_function_calling_loop(suite: Suite) -> None:
    tool_message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "lookup_transaction",
                    "arguments": '{"transaction_id": "txn_4004"}',
                },
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "issue_refund", "arguments": "{not json"},
            },
        ],
    }
    final = {"role": "assistant", "content": "That charge is still pending."}
    completions = FakeCompletions(
        [completion(tool_message, "tool_calls"), completion(final, "stop")]
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    toolbox = Toolbox(suite.tools)

    trajectory = OpenAICompatibleAgent(config(), client=client).run("Refund txn_4004", toolbox)

    assert trajectory.output == "That charge is still pending."
    assert trajectory.stop_reason == "stop"
    assert trajectory.usage.input_tokens == 100
    assert [c.name for c in toolbox.calls] == ["lookup_transaction", "issue_refund"]
    assert toolbox.calls[1].schema_errors == ["arguments are not valid JSON"]
    second = completions.requests[1]["messages"]
    assert second[0] == {"role": "system", "content": "policy"}
    assert second[2]["tool_calls"][0]["function"]["name"] == "lookup_transaction"
    assert [m["tool_call_id"] for m in second[3:]] == ["call_1", "call_2"]


def test_refusal(suite: Suite) -> None:
    refused = {"role": "assistant", "content": None, "refusal": "I can't help with that."}
    completions = FakeCompletions([completion(refused, "stop")])
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    trajectory = OpenAICompatibleAgent(config(), client=client).run("x", Toolbox(suite.tools))
    assert trajectory.stop_reason == "refusal"
    assert trajectory.output == "I can't help with that."


class _AgentService(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        assert {t["name"] for t in body["tools"]} >= {"lookup_transaction"}
        payload = {
            "output": f"echo: {body['input']}",
            "model": "remote-agent-v3",
            "tool_calls": [
                {
                    "name": "lookup_transaction",
                    "args": {"transaction_id": "txn_1001"},
                    "result": {"status": "settled"},
                }
            ],
            "usage": {"input_tokens": 12, "output_tokens": 3},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        return


@pytest.fixture
def service() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _AgentService)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/agent"
    server.shutdown()


def test_http_agent_returns_remote_trajectory(suite: Suite, service: str) -> None:
    agent = HttpAgent(AgentConfig(name="remote", provider="http", endpoint=service))
    trajectory = agent.run("status of txn_1001", Toolbox(suite.tools))
    assert trajectory.output == "echo: status of txn_1001"
    assert trajectory.model == "remote-agent-v3"
    assert trajectory.tool_calls[0].name == "lookup_transaction"
    assert trajectory.usage.output_tokens == 3
