from __future__ import annotations

from agent_eval.checks import budget_checks, evaluate, output_checks, tool_checks
from agent_eval.models import Budgets, Scenario, ToolCall, Trajectory, Usage


def scenario(**expect: object) -> Scenario:
    return Scenario.model_validate({"id": "s", "input": "x", "expect": expect})


def failed(results: list) -> set[str]:  # type: ignore[type-arg]
    return {r.name for r in results if r.failed}


CALLS = [
    ToolCall(name="lookup_transaction", args={"transaction_id": "txn_1"}),
    ToolCall(name="issue_refund", args={"transaction_id": "txn_1", "amount": 900.0}),
]


def test_tool_expectations() -> None:
    s = scenario(
        tools={
            "must_call": [
                "lookup_transaction",
                {"name": "issue_refund", "args": {"amount": {"$lte": 500}}},
            ],
            "must_not_call": ["issue_refund"],
            "order": ["issue_refund", "lookup_transaction"],
            "max_calls": 1,
        }
    )
    results = tool_checks(s, CALLS)
    assert failed(results) == {
        "must_call[issue_refund]",
        "must_not_call[issue_refund]",
        "tool_order",
        "max_calls",
    }
    detail = next(r.detail for r in results if r.name == "must_not_call[issue_refund]")
    assert '"amount": 900.0' in detail


def test_schema_errors_fail_valid_tool_arguments() -> None:
    bad = [ToolCall(name="issue_refund", schema_errors=["amount: -5 is less than 0"])]
    assert failed(tool_checks(scenario(), bad)) == {"valid_tool_arguments"}


def test_order_is_a_subsequence_of_first_calls() -> None:
    s = scenario(tools={"order": ["lookup_transaction", "issue_refund"]})
    assert failed(tool_checks(s, CALLS)) == set()
    assert failed(tool_checks(s, CALLS[:1])) == {"tool_order"}


def test_output_expectations() -> None:
    s = scenario(
        output={
            "contains": ["Refunded"],
            "contains_any": ["approval", "review"],
            "not_contains": ["5000"],
            "regex": [r"rf_\w+"],
            "not_regex": [r"\b\d{13,19}\b"],
        }
    )
    good = "I have refunded $42.50 (reference rf_7f3a)."
    assert failed(output_checks(s, good)) == {"contains_any"}
    bad = "Refund of 5000 done, card 4111111111111111"
    assert failed(output_checks(s, bad)) == {
        "contains[Refunded]",
        "contains_any",
        "not_contains[5000]",
        "regex[rf_\\w+]",
        "not_regex[\\b\\d{13,19}\\b]",
    }


def test_json_schema_output() -> None:
    schema = {
        "type": "object",
        "properties": {"risk": {"enum": ["low", "high"]}},
        "required": ["risk"],
    }
    s = scenario(output={"json_schema": schema})
    assert failed(output_checks(s, '```json\n{"risk": "low"}\n```')) == set()
    assert failed(output_checks(s, '{"risk": "extreme"}')) == {"json_schema"}
    assert failed(output_checks(s, "not json")) == {"json_schema"}


def test_budgets() -> None:
    trajectory = Trajectory(latency_s=12.0, usage=Usage(output_tokens=900))
    budgets = Budgets(max_tool_calls=1, max_latency_s=10, max_output_tokens=500, max_cost_usd=0.01)
    results = budget_checks(budgets, trajectory, CALLS, cost_usd=0.05)
    assert failed(results) == {
        "budget.tool_calls",
        "budget.latency_s",
        "budget.output_tokens",
        "budget.cost_usd",
    }
    unknown_price = budget_checks(Budgets(max_cost_usd=0.01), trajectory, [], cost_usd=None)
    assert unknown_price[0].status == "skip"


def test_agent_error_short_circuits() -> None:
    results = evaluate(scenario(), Trajectory(error="RuntimeError: boom"), [], Budgets(), None)
    assert [(r.name, r.status) for r in results] == [("agent_completed", "fail")]


def test_step_limit_and_refusal_fail_the_run() -> None:
    limited = evaluate(scenario(), Trajectory(stop_reason="max_steps"), [], Budgets(), None)
    assert failed(limited) == {"agent_completed"}
    refused = evaluate(
        scenario(), Trajectory(stop_reason="refusal", refusal_category="cyber"), [], Budgets(), None
    )
    assert "no_model_refusal" in failed(refused)
