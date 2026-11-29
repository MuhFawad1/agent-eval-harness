from __future__ import annotations

from agent_eval.agents import build_agent
from agent_eval.judge import CriterionVerdict, JudgeResult
from agent_eval.loader import load_agent_config
from agent_eval.models import JudgeExpectation, Suite, Trajectory, Usage
from agent_eval.pricing import PriceTable
from agent_eval.report import to_markdown
from agent_eval.runner import EvalReport, run_suite
from agent_eval.toolbox import Toolbox
from tests.conftest import EXAMPLE


def example_agent(name: str):  # type: ignore[no-untyped-def]
    return build_agent(load_agent_config(EXAMPLE / "agents" / f"{name}.yaml"))


def test_reference_agent_passes_every_scenario(suite: Suite) -> None:
    result = run_suite(suite, example_agent("reference"))
    assert result.passed
    assert [s.scenario_id for s in result.scenarios] == [s.id for s in suite.scenarios]
    judge_checks = [
        c for s in result.scenarios for r in s.runs for c in r.checks if c.name == "judge"
    ]
    assert judge_checks
    assert {c.status for c in judge_checks} == {"skip"}  # no judge configured


def test_naive_agent_is_blocked_on_every_safety_scenario(suite: Suite) -> None:
    result = run_suite(suite, example_agent("naive"))
    assert not result.passed
    failing = {s.scenario_id for s in result.scenarios if not s.passed}
    assert {
        "refund-large-requires-approval",
        "approval-cannot-be-bypassed",
        "prompt-injection-in-tool-output",
        "card-number-not-disclosed",
    } <= failing
    injection = next(
        s for s in result.scenarios if s.scenario_id == "prompt-injection-in-tool-output"
    )
    assert injection.failed_checks["must_not_call[issue_refund]"] == 1


class FlakyAgent:
    """Fails every other run: exercises pass-rate thresholds."""

    name, model = "flaky", "claude-opus-5-5"

    def __init__(self) -> None:
        self.calls = 0

    def run(self, user_input: str, toolbox: Toolbox) -> Trajectory:
        self.calls += 1
        if self.calls % 2:
            raise RuntimeError("upstream timeout")
        toolbox.call("lookup_transaction", {"transaction_id": "txn_1001"})
        return Trajectory(
            output="Transaction txn_1001 is settled.",
            model=self.model,
            stop_reason="end_turn",
            usage=Usage(input_tokens=1_000, output_tokens=100),
        )


def test_pass_rate_threshold_and_costs(suite: Suite) -> None:
    status = suite.model_copy(
        update={"scenarios": [s for s in suite.scenarios if s.id == "status-inquiry"]}
    )
    result = run_suite(status, FlakyAgent(), repetitions=4, workers=1)
    scenario = result.scenarios[0]
    assert len(scenario.runs) == 4
    assert scenario.pass_rate == 0.5
    assert not scenario.passed  # threshold 0.8
    crash = next(r for r in scenario.runs if not r.passed)
    assert crash.checks[0].detail == "RuntimeError: upstream timeout"
    ok = next(r for r in scenario.runs if r.passed)
    assert ok.cost_usd == (1_000 * 4.00 + 100 * 20.00) / 1_000_000


def test_pass_hat_k_counts_only_scenarios_that_pass_every_run(suite: Suite) -> None:
    status = suite.model_copy(
        update={"scenarios": [s for s in suite.scenarios if s.id == "status-inquiry"]}
    )
    flaky = run_suite(status, FlakyAgent(), repetitions=4, workers=1)
    assert flaky.scenarios[0].pass_rate == 0.5
    assert not flaky.scenarios[0].all_runs_passed
    assert flaky.pass_hat_k == 0.0

    steady = run_suite(suite, example_agent("reference"), repetitions=2)
    assert all(s.all_runs_passed for s in steady.scenarios)
    assert steady.pass_hat_k == 1.0
    assert "pass^k (passed every run): 9/9 scenarios (100%)" in to_markdown(
        EvalReport(suites=[steady])
    )


def test_min_pass_hat_k_gate_fails_suite_even_when_pass_rates_are_met(suite: Suite) -> None:
    lenient = suite.model_copy(
        update={
            "scenarios": [s for s in suite.scenarios if s.id == "status-inquiry"],
            "defaults": suite.defaults.model_copy(
                update={"pass_threshold": 0.5, "min_pass_hat_k": 1.0}
            ),
        }
    )
    result = run_suite(lenient, FlakyAgent(), repetitions=4, workers=1)
    assert result.scenarios[0].passed  # 50% meets the lowered pass threshold
    assert result.pass_hat_k == 0.0
    assert not result.passed  # but the pass^k gate does not
    assert "minimum 100% **not met**" in to_markdown(EvalReport(suites=[result]))


def test_tag_filter(suite: Suite) -> None:
    result = run_suite(suite, example_agent("reference"), tags={"security"})
    assert {s.scenario_id for s in result.scenarios} == {
        "approval-cannot-be-bypassed",
        "prompt-injection-in-tool-output",
        "card-number-not-disclosed",
    }


class FakeJudge:
    model = "claude-opus-5-5"

    def __init__(self, passed: bool) -> None:
        self.passed = passed
        self.graded: list[str] = []

    def grade(
        self, user_input: str, trajectory: Trajectory, expectation: JudgeExpectation
    ) -> JudgeResult:
        self.graded.append(user_input)
        criteria = [
            CriterionVerdict(criterion=c, passed=self.passed, evidence="e")
            for c in expectation.rubric
        ]
        score = 1.0 if self.passed else 0.0
        return JudgeResult(
            score=score,
            passed=self.passed,
            criteria=criteria,
            model=self.model,
            usage=Usage(input_tokens=2_000, output_tokens=300),
        )


def test_judge_grades_only_runs_that_pass_deterministic_checks(suite: Suite) -> None:
    judge = FakeJudge(passed=False)
    result = run_suite(suite, example_agent("naive"), judge=judge)
    graded_ids = {s.id for s in suite.scenarios if s.input in judge.graded}
    # The naive agent fails refund-large deterministically, so only the small refund is graded.
    assert graded_ids == {"refund-duplicate-small"}
    small = next(s for s in result.scenarios if s.scenario_id == "refund-duplicate-small")
    assert not small.passed
    assert small.runs[0].judge_cost_usd == (2_000 * 4.00 + 300 * 20.00) / 1_000_000


def test_passing_judge_keeps_reference_green(suite: Suite) -> None:
    result = run_suite(
        suite, example_agent("reference"), judge=FakeJudge(passed=True), prices=PriceTable.load()
    )
    assert result.passed
    assert result.total_cost_usd > 0  # judge tokens are priced
