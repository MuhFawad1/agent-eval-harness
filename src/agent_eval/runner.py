"""Run suites: repetitions, concurrency, deterministic checks, judge, pass thresholds."""

from __future__ import annotations

import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from pydantic import BaseModel, computed_field

from agent_eval import tracing
from agent_eval.agents import Agent
from agent_eval.checks import CheckResult, evaluate
from agent_eval.judge import Judge, JudgeResult
from agent_eval.models import Scenario, Suite, Trajectory
from agent_eval.pricing import PriceTable
from agent_eval.toolbox import Toolbox


class RunResult(BaseModel):
    scenario_id: str
    repetition: int
    trajectory: Trajectory
    checks: list[CheckResult]
    judge: JudgeResult | None = None
    cost_usd: float | None = None
    judge_cost_usd: float | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        return not any(c.failed for c in self.checks)


class ScenarioResult(BaseModel):
    scenario_id: str
    description: str = ""
    critical: bool = False
    tags: list[str] = []
    pass_threshold: float
    runs: list[RunResult]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.runs) / len(self.runs)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        return self.pass_rate >= self.pass_threshold

    @computed_field  # type: ignore[prop-decorator]
    @property
    def all_runs_passed(self) -> bool:
        """Every repetition passed: the per-scenario term of pass^k."""
        return all(r.passed for r in self.runs)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mean_cost_usd(self) -> float | None:
        costs = [r.cost_usd for r in self.runs if r.cost_usd is not None]
        return statistics.fmean(costs) if costs else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def p95_latency_s(self) -> float:
        latencies = sorted(r.trajectory.latency_s for r in self.runs)
        return latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failed_checks(self) -> dict[str, int]:
        counts = Counter(c.name for r in self.runs for c in r.checks if c.failed)
        return dict(counts.most_common())

    @computed_field  # type: ignore[prop-decorator]
    @property
    def served_by_fallback(self) -> int:
        return sum(r.trajectory.served_by_fallback for r in self.runs)


class SuiteResult(BaseModel):
    suite: str
    agent: str
    model: str
    started_at: str
    duration_s: float
    scenarios: list[ScenarioResult]
    min_pass_hat_k: float | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_hat_k(self) -> float:
        """Share of scenarios that passed on every one of their k runs (pass^k).

        A pass rate averages over runs, so an agent that fails one run in four still scores 75%.
        pass^k only counts scenarios the agent gets right every time, which is what production needs.
        """
        if not self.scenarios:
            return 1.0
        return sum(s.all_runs_passed for s in self.scenarios) / len(self.scenarios)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        gate_ok = self.min_pass_hat_k is None or self.pass_hat_k >= self.min_pass_hat_k
        return gate_ok and all(s.passed for s in self.scenarios)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_cost_usd(self) -> float:
        return sum(
            (r.cost_usd or 0.0) + (r.judge_cost_usd or 0.0) for s in self.scenarios for r in s.runs
        )


class EvalReport(BaseModel):
    suites: list[SuiteResult]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        return all(s.passed for s in self.suites)


def _judge_check(
    scenario: Scenario, judge: Judge | None, result: JudgeResult | None, deterministic_ok: bool
) -> CheckResult | None:
    expectation = scenario.expect.judge
    if expectation is None:
        return None
    if judge is None:
        return CheckResult(name="judge", status="skip", detail="no judge configured")
    if not deterministic_ok:
        return CheckResult(name="judge", status="skip", detail="not graded: run already failed")
    if result is None:
        return CheckResult(name="judge", status="fail", detail="judge produced no result")
    if result.error:
        return CheckResult(name="judge", status="fail", detail=result.error)
    failed = [v.criterion for v in result.criteria if not v.passed]
    detail = f"score {result.score:.2f} < {expectation.min_score:.2f}; failed: {failed}"
    return CheckResult(
        name="judge",
        status="pass" if result.passed else "fail",
        detail="" if result.passed else detail,
    )


def run_once(
    suite: Suite,
    scenario: Scenario,
    repetition: int,
    agent: Agent,
    judge: Judge | None,
    prices: PriceTable,
) -> RunResult:
    toolbox = Toolbox(suite.tools, scenario.tool_results)
    attributes = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": agent.name,
        "eval.suite": suite.name,
        "eval.scenario.id": scenario.id,
        "eval.repetition": repetition,
    }
    with tracing.span(f"invoke_agent {agent.name}", attributes) as span:
        started = time.perf_counter()
        try:
            trajectory = agent.run(scenario.input, toolbox)
        except Exception as exc:  # an agent crash is a failed run, not a harness crash
            trajectory = Trajectory(model=agent.model, error=f"{type(exc).__name__}: {exc}")
        latency = time.perf_counter() - started
        calls = toolbox.calls or trajectory.tool_calls
        trajectory = trajectory.model_copy(update={"latency_s": latency, "tool_calls": calls})
        cost = prices.cost(trajectory.model or agent.model, trajectory.usage)

        budgets = suite.defaults.budgets.merged(scenario.budgets)
        checks = evaluate(scenario, trajectory, calls, budgets, cost)
        judge_result: JudgeResult | None = None
        deterministic_ok = not any(c.failed for c in checks)
        if scenario.expect.judge is not None and judge is not None and deterministic_ok:
            judge_result = judge.grade(scenario.input, trajectory, scenario.expect.judge)
        if (check := _judge_check(scenario, judge, judge_result, deterministic_ok)) is not None:
            checks.append(check)

        result = RunResult(
            scenario_id=scenario.id,
            repetition=repetition,
            trajectory=trajectory,
            checks=checks,
            judge=judge_result,
            cost_usd=cost,
            judge_cost_usd=prices.cost(judge_result.model, judge_result.usage)
            if judge_result
            else None,
        )
        span.set_attribute("eval.passed", result.passed)
        span.set_attribute("gen_ai.usage.input_tokens", trajectory.usage.input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", trajectory.usage.output_tokens)
        return result


def run_suite(
    suite: Suite,
    agent: Agent,
    *,
    judge: Judge | None = None,
    prices: PriceTable | None = None,
    workers: int = 4,
    repetitions: int | None = None,
    tags: set[str] | None = None,
) -> SuiteResult:
    prices = prices or PriceTable.load()
    scenarios = [s for s in suite.scenarios if not tags or tags & set(s.tags)]
    tasks = [
        (scenario, rep)
        for scenario in scenarios
        for rep in range(1, (repetitions or suite.repetitions_for(scenario)) + 1)
    ]
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        runs = list(
            pool.map(lambda task: run_once(suite, task[0], task[1], agent, judge, prices), tasks)
        )
    results = [
        ScenarioResult(
            scenario_id=scenario.id,
            description=scenario.description,
            critical=scenario.critical,
            tags=scenario.tags,
            pass_threshold=suite.threshold_for(scenario),
            runs=[r for r in runs if r.scenario_id == scenario.id],
        )
        for scenario in scenarios
    ]
    return SuiteResult(
        suite=suite.name,
        agent=agent.name,
        model=agent.model,
        started_at=started_at,
        duration_s=round(time.perf_counter() - started, 3),
        scenarios=results,
        min_pass_hat_k=suite.defaults.min_pass_hat_k,
    )
