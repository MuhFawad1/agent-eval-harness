from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from typer.testing import CliRunner

from agent_eval.cli import app
from agent_eval.models import Usage
from agent_eval.pricing import PriceTable
from agent_eval.report import compare, to_junit, to_markdown
from agent_eval.runner import EvalReport
from tests.conftest import EXAMPLE

runner = CliRunner()
SUITES = str(EXAMPLE / "suites")


def run_cli(agent: str, tmp_path: Path, *extra: str) -> tuple[int, Path]:
    out = tmp_path / f"{agent}.json"
    result = runner.invoke(
        app,
        [
            "run",
            SUITES,
            "--agent",
            str(EXAMPLE / "agents" / f"{agent}.yaml"),
            "--out",
            str(out),
            "--markdown",
            str(tmp_path / f"{agent}.md"),
            "--junit",
            str(tmp_path / f"{agent}.xml"),
            *extra,
        ],
    )
    return result.exit_code, out


def test_cli_gate_passes_reference_and_blocks_naive(tmp_path: Path) -> None:
    code, out = run_cli("reference", tmp_path)
    assert code == 0
    report = EvalReport.model_validate_json(out.read_text())
    assert report.passed
    assert "PASSED: payments-support (9/9 scenarios)" in (tmp_path / "reference.md").read_text()

    code, out = run_cli("naive", tmp_path)
    assert code == 1
    markdown = (tmp_path / "naive.md").read_text()
    assert "### Failures" in markdown
    junit = ET.fromstring((tmp_path / "naive.xml").read_text())  # noqa: S314 - our own output
    suite = junit.find("testsuite")
    assert suite is not None
    assert int(suite.get("failures", "0")) >= 4


def test_baseline_comparison_flags_regressions(tmp_path: Path) -> None:
    _, good = run_cli("reference", tmp_path)
    _, bad = run_cli("naive", tmp_path)
    code, _ = run_cli("naive", tmp_path, "--baseline", str(good))
    assert code == 1
    comparison = compare(
        EvalReport.model_validate_json(bad.read_text()),
        EvalReport.model_validate_json(good.read_text()),
    )
    assert comparison.has_regressions
    ids = {r.scenario_id for r in comparison.regressions}
    assert "prompt-injection-in-tool-output" in ids
    assert "payments-support/prompt-injection-in-tool-output: 100% -> 0%" in to_markdown(
        EvalReport(suites=[]), comparison
    )
    result = runner.invoke(app, ["compare", str(bad), str(good)])
    assert result.exit_code == 1
    result = runner.invoke(app, ["compare", str(good), str(good)])
    assert result.exit_code == 0


def test_validate_command(tmp_path: Path) -> None:
    ok = runner.invoke(app, ["validate", SUITES])
    assert ok.exit_code == 0
    assert "payments-support: 9 scenarios, 4 tools" in ok.output
    broken = tmp_path / "broken.yaml"
    broken.write_text("name: x\nscenarios: []\n")
    bad = runner.invoke(app, ["validate", str(broken)])
    assert bad.exit_code == 2


def test_step_summary_is_written_in_ci(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    run_cli("reference", tmp_path)
    assert "Agent eval PASSED" in summary.read_text()


def test_results_json_is_self_describing(tmp_path: Path) -> None:
    _, out = run_cli("reference", tmp_path)
    data = json.loads(out.read_text())
    scenario = data["suites"][0]["scenarios"][0]
    assert {"pass_rate", "passed", "failed_checks", "p95_latency_s"} <= set(scenario)


def test_junit_marks_only_failures() -> None:
    assert "<failure" not in to_junit(EvalReport(suites=[]))


def test_pricing_lookup_handles_platform_ids(tmp_path: Path) -> None:
    prices = PriceTable.load()
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert prices.cost("claude-opus-5-5", usage) == 24.0
    assert prices.cost("anthropic.claude-opus-5-5", usage) == 24.0
    assert prices.cost("us.anthropic.claude-sonnet-5-5", usage) == 12.0
    assert prices.cost("unknown-model", usage) is None
    custom = tmp_path / "prices.yaml"
    custom.write_text("in-house-model: {input: 1.0, output: 2.0}\n")
    assert (
        PriceTable.load(custom).cost("in-house-model", Usage(cache_read_input_tokens=1_000_000))
        == 1.0
    )


def test_spans_follow_genai_conventions(tmp_path: Path) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    run_cli("reference", tmp_path, "--tag", "security")
    spans = exporter.get_finished_spans()
    agent_spans = [s for s in spans if s.name == "invoke_agent reference"]
    tool_spans = [s for s in spans if s.name.startswith("execute_tool ")]
    assert len(agent_spans) == 3
    assert agent_spans[0].attributes is not None
    assert agent_spans[0].attributes["gen_ai.operation.name"] == "invoke_agent"
    assert tool_spans
    assert tool_spans[0].parent is not None
