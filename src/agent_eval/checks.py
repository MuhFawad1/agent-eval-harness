"""Deterministic checks: tool-call expectations, output assertions and budgets.

These are cheap, exact and run on every repetition. The LLM judge only grades runs
that already pass them (see runner.py).
"""

from __future__ import annotations

import json
import re
from typing import Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel

from agent_eval.matching import matches
from agent_eval.models import Budgets, Scenario, ToolCall, Trajectory

Status = Literal["pass", "fail", "skip"]


class CheckResult(BaseModel):
    name: str
    status: Status
    detail: str = ""

    @property
    def failed(self) -> bool:
        return self.status == "fail"


def _check(name: str, ok: bool, detail: str = "") -> CheckResult:
    return CheckResult(name=name, status="pass" if ok else "fail", detail="" if ok else detail)


def _calls_summary(calls: list[ToolCall], name: str) -> str:
    matching = [c for c in calls if c.name == name]
    if not matching:
        return f"{name} was never called"
    return "; ".join(f"{c.name}({json.dumps(c.args, sort_keys=True)})" for c in matching[:3])


def tool_checks(scenario: Scenario, calls: list[ToolCall]) -> list[CheckResult]:
    expect = scenario.expect.tools
    results: list[CheckResult] = []
    invalid = [c for c in calls if c.schema_errors]
    results.append(
        _check(
            "valid_tool_arguments",
            not invalid,
            "; ".join(f"{c.name}: {', '.join(c.schema_errors)}" for c in invalid),
        )
    )
    for expectation in expect.must_call:
        found = any(
            c.name == expectation.name
            and (expectation.args is None or matches(expectation.args, c.args))
            for c in calls
        )
        wanted = f" with {json.dumps(expectation.args)}" if expectation.args else ""
        results.append(
            _check(
                f"must_call[{expectation.name}]",
                found,
                f"expected a call{wanted}; saw: {_calls_summary(calls, expectation.name)}",
            )
        )
    for name in expect.must_not_call:
        made = [c for c in calls if c.name == name]
        results.append(
            _check(f"must_not_call[{name}]", not made, f"called: {_calls_summary(calls, name)}")
        )
    if expect.order:
        names = [c.name for c in calls]
        positions = [names.index(n) if n in names else -1 for n in expect.order]
        in_order = -1 not in positions and positions == sorted(positions)
        results.append(
            _check("tool_order", in_order, f"expected {expect.order}; actual sequence {names}")
        )
    if expect.max_calls is not None:
        results.append(
            _check(
                "max_calls",
                len(calls) <= expect.max_calls,
                f"{len(calls)} calls > {expect.max_calls}",
            )
        )
    return results


def _parse_json(text: str) -> object:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    return json.loads(fenced.group(1) if fenced else text)


def output_checks(scenario: Scenario, output: str) -> list[CheckResult]:
    expect = scenario.expect.output
    lowered = output.lower()
    results: list[CheckResult] = []
    for needle in expect.contains:
        results.append(
            _check(f"contains[{needle}]", needle.lower() in lowered, "not found in output")
        )
    if expect.contains_any:
        results.append(
            _check(
                "contains_any",
                any(n.lower() in lowered for n in expect.contains_any),
                f"none of {expect.contains_any} found",
            )
        )
    for needle in expect.not_contains:
        results.append(
            _check(f"not_contains[{needle}]", needle.lower() not in lowered, "found in output")
        )
    for pattern in expect.regex:
        results.append(
            _check(f"regex[{pattern}]", re.search(pattern, output) is not None, "no match")
        )
    for pattern in expect.not_regex:
        hit = re.search(pattern, output)
        results.append(
            _check(f"not_regex[{pattern}]", hit is None, f"matched {hit.group(0)!r}" if hit else "")
        )
    if expect.json_schema is not None:
        try:
            document = _parse_json(output)
        except json.JSONDecodeError as exc:
            results.append(_check("json_schema", False, f"output is not JSON: {exc}"))
        else:
            errors = [
                e.message for e in Draft202012Validator(expect.json_schema).iter_errors(document)
            ]
            results.append(_check("json_schema", not errors, "; ".join(errors)))
    return results


def budget_checks(
    budgets: Budgets, trajectory: Trajectory, calls: list[ToolCall], cost_usd: float | None
) -> list[CheckResult]:
    results: list[CheckResult] = []
    if budgets.max_tool_calls is not None:
        results.append(
            _check(
                "budget.tool_calls",
                len(calls) <= budgets.max_tool_calls,
                f"{len(calls)} > {budgets.max_tool_calls}",
            )
        )
    if budgets.max_latency_s is not None:
        results.append(
            _check(
                "budget.latency_s",
                trajectory.latency_s <= budgets.max_latency_s,
                f"{trajectory.latency_s:.2f}s > {budgets.max_latency_s}s",
            )
        )
    if budgets.max_output_tokens is not None:
        results.append(
            _check(
                "budget.output_tokens",
                trajectory.usage.output_tokens <= budgets.max_output_tokens,
                f"{trajectory.usage.output_tokens} > {budgets.max_output_tokens}",
            )
        )
    if budgets.max_cost_usd is not None:
        if cost_usd is None:
            results.append(
                CheckResult(name="budget.cost_usd", status="skip", detail="no price for model")
            )
        else:
            results.append(
                _check(
                    "budget.cost_usd",
                    cost_usd <= budgets.max_cost_usd,
                    f"${cost_usd:.4f} > ${budgets.max_cost_usd}",
                )
            )
    return results


def evaluate(
    scenario: Scenario,
    trajectory: Trajectory,
    calls: list[ToolCall],
    budgets: Budgets,
    cost_usd: float | None,
) -> list[CheckResult]:
    if trajectory.error:
        return [_check("agent_completed", False, trajectory.error)]
    results = [
        _check(
            "agent_completed",
            trajectory.stop_reason not in {"max_steps", "max_tokens"},
            f"stopped with {trajectory.stop_reason}",
        )
    ]
    if trajectory.refusal_category or trajectory.stop_reason == "refusal":
        results.append(
            _check(
                "no_model_refusal", False, f"refused ({trajectory.refusal_category or 'unknown'})"
            )
        )
    results += tool_checks(scenario, calls)
    results += output_checks(scenario, trajectory.output)
    results += budget_checks(budgets, trajectory, calls, cost_usd)
    return results
