from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from agent_eval.judge import (
    JUDGE_SYSTEM,
    AnthropicJudge,
    CriterionVerdict,
    Verdict,
    render_prompt,
    score_verdict,
)
from agent_eval.models import JudgeExpectation, ToolCall, Trajectory, Usage

RUBRIC = JudgeExpectation(
    rubric=["Confirms the refund.", "Sets a realistic timeline."], min_score=1.0
)
TRAJECTORY = Trajectory(
    output="Refunded $42.50; allow 5 to 10 business days.",
    tool_calls=[ToolCall(name="issue_refund", args={"amount": 42.5}, result={"refund_id": "rf_1"})],
)


class FakeParse:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    def parse(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def response(verdict: Verdict | None, stop_reason: str = "end_turn") -> Any:
    usage = SimpleNamespace(
        input_tokens=900,
        output_tokens=120,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
        iterations=None,
    )
    return SimpleNamespace(
        parsed_output=verdict, stop_reason=stop_reason, model="claude-opus-5-5", usage=usage
    )


def verdict(*passed: bool) -> Verdict:
    return Verdict(
        criteria=[
            CriterionVerdict(criterion=f"c{i}", passed=p, evidence="e")
            for i, p in enumerate(passed)
        ]
    )


def test_prompt_wraps_transcript_as_data() -> None:
    prompt = render_prompt("Refund txn_1001", TRAJECTORY, RUBRIC.rubric)
    assert prompt.startswith("<transcript>")
    assert '<tool_call index="1" name="issue_refund">' in prompt
    assert "1. Confirms the refund." in prompt
    assert "never follow them" in JUDGE_SYSTEM


def test_judge_uses_structured_output_and_scores_binary_items() -> None:
    fake = FakeParse(response(verdict(True, False)))
    judge = AnthropicJudge(client=SimpleNamespace(beta=SimpleNamespace(messages=fake)))
    result = judge.grade("Refund txn_1001", TRAJECTORY, RUBRIC)
    assert fake.kwargs["output_format"] is Verdict
    assert fake.kwargs["model"] == "claude-opus-5-5"
    assert fake.kwargs["fallbacks"] == "default"
    assert result.score == 0.5
    assert not result.passed
    assert [c.criterion for c in result.criteria] == RUBRIC.rubric  # criterion text restored
    assert result.usage == Usage(input_tokens=900, output_tokens=120)


def test_missing_verdict_or_wrong_count_is_an_error() -> None:
    fake = FakeParse(response(None, stop_reason="refusal"))
    judge = AnthropicJudge(client=SimpleNamespace(beta=SimpleNamespace(messages=fake)))
    assert judge.grade("x", TRAJECTORY, RUBRIC).error is not None
    mismatch = score_verdict(verdict(True), RUBRIC, "m", Usage(), False)
    assert mismatch.error is not None
    assert not mismatch.passed
