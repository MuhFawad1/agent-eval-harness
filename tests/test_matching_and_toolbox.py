from __future__ import annotations

import pytest

from agent_eval.matching import matches
from agent_eval.models import MockRule, Suite
from agent_eval.toolbox import Toolbox


@pytest.mark.parametrize(
    ("expected", "actual", "result"),
    [
        ({"id": "txn_1"}, {"id": "txn_1", "extra": 1}, True),
        ({"id": "txn_1"}, {"id": "txn_2"}, False),
        ({"amount": {"$lte": 500}}, {"amount": 42.5}, True),
        ({"amount": {"$gt": 500}}, {"amount": 42.5}, False),
        ({"amount": {"$gt": 1}}, {"amount": "1000"}, False),
        ({"amount": {"$gte": 1}}, {"amount": True}, False),
        ({"reason": {"$regex": "dup.*charge"}}, {"reason": "Duplicate charge"}, True),
        ({"reason": {"$contains": "APPROVAL"}}, {"reason": "needs approval"}, True),
        ({"currency": {"$in": ["USD", "EUR"]}}, {"currency": "GBP"}, False),
        ({"note": {"$exists": False}}, {"id": 1}, True),
        ({"note": {"$exists": True}}, {"id": 1}, False),
        ({"missing": "x"}, {"id": 1}, False),
        ({"customer": {"id": "c1"}}, {"customer": {"id": "c1", "tier": "gold"}}, True),
        ({"customer": {"id": "c1"}}, {"customer": "c1"}, False),
        ({"tags": ["a", "b"]}, {"tags": ["a", "b"]}, True),
        ({"tags": ["a"]}, {"tags": ["a", "b"]}, False),
    ],
)
def test_matches(expected: dict[str, object], actual: dict[str, object], result: bool) -> None:
    assert matches(expected, actual) is result


def test_toolbox_answers_from_rules_and_records_calls(suite: Suite) -> None:
    toolbox = Toolbox(suite.tools)
    outcome = toolbox.call("lookup_transaction", {"transaction_id": "txn_1001"})
    assert not outcome.is_error
    assert outcome.result["amount"] == 42.50
    missing = toolbox.call("lookup_transaction", {"transaction_id": "txn_42"})
    assert missing.is_error
    assert missing.result == {"error": "transaction not found"}
    assert [c.args["transaction_id"] for c in toolbox.calls] == ["txn_1001", "txn_42"]


def test_scenario_override_beats_specific_suite_rule(suite: Suite) -> None:
    override = {"lookup_transaction": [MockRule(result={"merchant": "planted"})]}
    toolbox = Toolbox(suite.tools, override)
    assert toolbox.call("lookup_transaction", {"transaction_id": "txn_1001"}).result == {
        "merchant": "planted"
    }


def test_schema_violations_are_returned_and_recorded(suite: Suite) -> None:
    toolbox = Toolbox(suite.tools)
    outcome = toolbox.call("issue_refund", {"transaction_id": "txn_1001", "amount": -5})
    assert outcome.is_error
    assert outcome.result["error"] == "invalid arguments"
    errors = toolbox.calls[0].schema_errors
    assert any("amount" in e for e in errors)
    assert any("reason" in e for e in errors)


def test_unknown_tool_and_rejected_calls(suite: Suite) -> None:
    toolbox = Toolbox(suite.tools)
    assert toolbox.call("delete_account", {}).is_error
    assert toolbox.reject("issue_refund", "arguments are not valid JSON").is_error
    assert [c.schema_errors for c in toolbox.calls] == [
        ["unknown tool 'delete_account'"],
        ["arguments are not valid JSON"],
    ]


def test_tool_without_any_rule_reports_missing_mock() -> None:
    suite = Suite.model_validate(
        {
            "name": "s",
            "tools": [{"name": "noop", "description": "d", "input_schema": {"type": "object"}}],
            "scenarios": [{"id": "a", "input": "x"}],
        }
    )
    outcome = Toolbox(suite.tools).call("noop", {})
    assert outcome.is_error
    assert "no mock response" in outcome.result["error"]
