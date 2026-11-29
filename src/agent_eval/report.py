"""Reports (Markdown for PR summaries, JUnit XML for CI test views) and baseline comparison."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from pydantic import BaseModel

from agent_eval.runner import EvalReport, ScenarioResult, SuiteResult


class Regression(BaseModel):
    suite: str
    scenario_id: str
    baseline_pass_rate: float
    current_pass_rate: float


class Comparison(BaseModel):
    regressions: list[Regression]
    improvements: list[Regression]
    cost_change_pct: float | None

    @property
    def has_regressions(self) -> bool:
        return bool(self.regressions)


def compare(current: EvalReport, baseline: EvalReport, *, tolerance: float = 0.0) -> Comparison:
    """A scenario regresses when its pass rate drops by more than ``tolerance``."""
    base = {(s.suite, sc.scenario_id): sc for s in baseline.suites for sc in s.scenarios}
    regressions, improvements = [], []
    for suite in current.suites:
        for scenario in suite.scenarios:
            previous = base.get((suite.suite, scenario.scenario_id))
            if previous is None:
                continue
            delta = scenario.pass_rate - previous.pass_rate
            entry = Regression(
                suite=suite.suite,
                scenario_id=scenario.scenario_id,
                baseline_pass_rate=previous.pass_rate,
                current_pass_rate=scenario.pass_rate,
            )
            if delta < -tolerance:
                regressions.append(entry)
            elif delta > 0:
                improvements.append(entry)
    base_cost = sum(s.total_cost_usd for s in baseline.suites)
    cost = sum(s.total_cost_usd for s in current.suites)
    change = (cost - base_cost) / base_cost * 100 if base_cost > 0 else None
    return Comparison(regressions=regressions, improvements=improvements, cost_change_pct=change)


def _cost(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _scenario_row(s: ScenarioResult) -> str:
    passed = sum(r.passed for r in s.runs)
    verdict = "pass" if s.passed else "**FAIL**"
    critical = " (critical)" if s.critical else ""
    failed = ", ".join(f"`{name}` x{count}" for name, count in s.failed_checks.items())
    return (
        f"| {s.scenario_id}{critical} | {passed}/{len(s.runs)} | {verdict} | "
        f"{_cost(s.mean_cost_usd)} | {s.p95_latency_s:.2f}s | {failed} |"
    )


def _failure_details(suite: SuiteResult) -> list[str]:
    lines: list[str] = []
    for scenario in suite.scenarios:
        failing = next((r for r in scenario.runs if not r.passed), None)
        if failing is None:
            continue
        calls = (
            "\n".join(f"  - `{c.name}` {c.args}" for c in failing.trajectory.tool_calls)
            or "  - (no tool calls)"
        )
        problems = "\n".join(f"  - `{c.name}`: {c.detail}" for c in failing.checks if c.failed)
        reply = failing.trajectory.output.replace("\n", " ")[:400]
        lines += [
            f"<details><summary>{scenario.scenario_id} (repetition {failing.repetition})</summary>",
            "",
            "- Failed checks:",
            problems,
            "- Tool calls:",
            calls,
            f"- Reply: {reply}",
            "",
            "</details>",
        ]
    return lines


def _pass_hat_k_line(suite: SuiteResult) -> str:
    every_run = sum(s.all_runs_passed for s in suite.scenarios)
    line = (
        f"pass^k (passed every run): {every_run}/{len(suite.scenarios)} scenarios "
        f"({suite.pass_hat_k:.0%})"
    )
    if suite.min_pass_hat_k is not None:
        status = "met" if suite.pass_hat_k >= suite.min_pass_hat_k else "**not met**"
        line += f" · minimum {suite.min_pass_hat_k:.0%} {status}"
    return line


def to_markdown(report: EvalReport, comparison: Comparison | None = None) -> str:
    lines: list[str] = []
    for suite in report.suites:
        passed = sum(s.passed for s in suite.scenarios)
        verdict = "PASSED" if suite.passed else "FAILED"
        fallback_runs = sum(s.served_by_fallback for s in suite.scenarios)
        lines += [
            f"## Agent eval {verdict}: {suite.suite} ({passed}/{len(suite.scenarios)} scenarios)",
            "",
            f"Agent `{suite.agent}` · model `{suite.model}` · "
            f"total cost {_cost(suite.total_cost_usd)} · {suite.duration_s:.1f}s",
            "",
            _pass_hat_k_line(suite),
            "",
            "| Scenario | Runs passed | Result | Mean cost | p95 latency | Failed checks |",
            "|---|---:|---|---:|---:|---|",
            *[_scenario_row(s) for s in suite.scenarios],
            "",
        ]
        if fallback_runs:
            lines += [
                f"> {fallback_runs} run(s) were answered by a fallback model after a refusal; "
                "their scores do not reflect the model under test.",
                "",
            ]
        if not suite.passed:
            lines += ["### Failures", "", *_failure_details(suite), ""]
    if comparison is not None:
        lines += ["### Compared with baseline", ""]
        if comparison.regressions:
            lines += [
                f"- **Regression** {r.suite}/{r.scenario_id}: "
                f"{r.baseline_pass_rate:.0%} -> {r.current_pass_rate:.0%}"
                for r in comparison.regressions
            ]
        else:
            lines.append("- No regressions.")
        lines += [
            f"- Improved {r.suite}/{r.scenario_id}: {r.baseline_pass_rate:.0%} -> {r.current_pass_rate:.0%}"
            for r in comparison.improvements
        ]
        if comparison.cost_change_pct is not None:
            lines.append(f"- Cost change: {comparison.cost_change_pct:+.1f}%")
        lines.append("")
    return "\n".join(lines)


def to_junit(report: EvalReport) -> str:
    root = ET.Element("testsuites", name="agent-eval")
    for suite in report.suites:
        failures = sum(not s.passed for s in suite.scenarios)
        node = ET.SubElement(
            root,
            "testsuite",
            name=suite.suite,
            tests=str(len(suite.scenarios)),
            failures=str(failures),
            time=f"{suite.duration_s:.3f}",
        )
        for scenario in suite.scenarios:
            case = ET.SubElement(
                node,
                "testcase",
                classname=suite.suite,
                name=scenario.scenario_id,
                time=f"{sum(r.trajectory.latency_s for r in scenario.runs):.3f}",
            )
            if not scenario.passed:
                message = f"pass rate {scenario.pass_rate:.0%} < {scenario.pass_threshold:.0%}"
                failure = ET.SubElement(case, "failure", message=message)
                failure.text = "\n".join(
                    f"{name}: failed in {count} run(s)"
                    for name, count in scenario.failed_checks.items()
                )
    ET.indent(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)
