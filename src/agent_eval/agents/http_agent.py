"""Black-box agent service: POST the scenario input, receive the agent's own trajectory.

Use it to evaluate a deployed agent (any framework) in a staging environment. The
service executes its own tools, so mock responses do not apply; assertions run against
the tool calls it reports.

Request:  {"input": "...", "tools": [{"name", "description", "input_schema"}, ...]}
Response: {"output": "...", "tool_calls": [{"name", "args", "result"}], "model": "...",
           "usage": {"input_tokens", "output_tokens"}, "stop_reason": "..."}
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any

from agent_eval.agents import AgentConfig
from agent_eval.models import Trajectory
from agent_eval.toolbox import Toolbox

_FIELDS = ("output", "tool_calls", "usage", "stop_reason", "model", "refusal_category")


class HttpAgent:
    def __init__(self, config: AgentConfig) -> None:
        if not config.endpoint:
            raise ValueError("provider http needs an endpoint")
        self.name = config.name
        self.model = config.model or "remote"
        self._endpoint = config.endpoint
        self._headers = {"content-type": "application/json", **config.headers}
        self._timeout = config.timeout_s

    def run(self, user_input: str, toolbox: Toolbox) -> Trajectory:
        payload = {
            "input": user_input,
            "tools": [
                spec.model_dump(include={"name", "description", "input_schema"})
                for spec in toolbox.specs
            ],
        }
        request = urllib.request.Request(  # noqa: S310 - scheme validated as http(s) in AgentConfig
            self._endpoint,
            data=json.dumps(payload).encode(),
            headers=self._headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310
            body: dict[str, Any] = json.load(response)
        data = {key: body[key] for key in _FIELDS if key in body}
        data.setdefault("model", self.model)
        return Trajectory.model_validate(data)
