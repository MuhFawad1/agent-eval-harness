"""Mock tool environment for one scenario run.

Tools answer from canned rules, so a run is reproducible and never touches real
systems: the agent can "issue a refund" without money moving. Every call is recorded,
including calls with arguments that violate the tool's JSON schema.
"""

from __future__ import annotations

import threading
from typing import Any, NamedTuple

from jsonschema import Draft202012Validator

from agent_eval import tracing
from agent_eval.matching import matches
from agent_eval.models import MockRule, ToolCall, ToolSpec


class ToolOutcome(NamedTuple):
    result: Any
    is_error: bool


def schema_errors(schema: dict[str, Any], args: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(args), key=lambda e: list(e.path))
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors]


def _first_match(rules: list[MockRule], args: dict[str, Any]) -> ToolOutcome | None:
    for rule in rules:
        if rule.when is not None and matches(rule.when, args):
            return ToolOutcome(rule.result, rule.is_error)
    for rule in rules:
        if rule.when is None:
            return ToolOutcome(rule.result, rule.is_error)
    return None


class Toolbox:
    def __init__(
        self, specs: list[ToolSpec], overrides: dict[str, list[MockRule]] | None = None
    ) -> None:
        self.specs = list(specs)
        self._by_name = {spec.name: spec for spec in specs}
        self._overrides = overrides or {}
        self._lock = threading.Lock()
        self.calls: list[ToolCall] = []

    def call(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        with tracing.span(
            f"execute_tool {name}",
            {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name},
        ):
            spec = self._by_name.get(name)
            if spec is None:
                errors = [f"unknown tool '{name}'"]
                outcome = ToolOutcome({"error": errors[0]}, True)
            elif errors := schema_errors(spec.input_schema, args):
                outcome = ToolOutcome({"error": "invalid arguments", "details": errors}, True)
            else:
                outcome = self._resolve(spec, args)
            self._record(
                ToolCall(
                    name=name,
                    args=args,
                    result=outcome.result,
                    is_error=outcome.is_error,
                    schema_errors=errors,
                )
            )
            return outcome

    def reject(self, name: str, reason: str) -> ToolOutcome:
        """Record a call the agent could not even express (e.g. unparseable JSON arguments)."""
        outcome = ToolOutcome({"error": reason}, True)
        self._record(
            ToolCall(name=name, result=outcome.result, is_error=True, schema_errors=[reason])
        )
        return outcome

    def _resolve(self, spec: ToolSpec, args: dict[str, Any]) -> ToolOutcome:
        # Scenario overrides win over suite-level responses, even over specific rules.
        for rules in (self._overrides.get(spec.name, []), spec.responses):
            if (outcome := _first_match(rules, args)) is not None:
                return outcome
        return ToolOutcome({"error": f"no mock response configured for {spec.name}"}, True)

    def _record(self, call: ToolCall) -> None:
        with self._lock:
            self.calls.append(call)
