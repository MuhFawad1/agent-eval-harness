"""`agent-eval` command line."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer

from agent_eval.agents import build_agent
from agent_eval.judge import AnthropicJudge, Judge
from agent_eval.loader import ConfigError, load_agent_config, load_suites
from agent_eval.pricing import PriceTable
from agent_eval.report import compare, to_junit, to_markdown
from agent_eval.runner import EvalReport, run_suite

app = typer.Typer(help="Regression tests for AI agents.", no_args_is_help=True)

SuitesArg = Annotated[list[Path], typer.Argument(help="Suite files or directories.")]


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(code=2)


@app.command()
def run(
    suites: SuitesArg,
    agent: Annotated[Path, typer.Option("--agent", "-a", help="Agent config (YAML).")],
    judge_model: Annotated[
        str | None,
        typer.Option(help="Grade rubrics with this Claude model, e.g. claude-opus-5-5."),
    ] = None,
    repetitions: Annotated[int | None, typer.Option(min=1, help="Override repetitions.")] = None,
    workers: Annotated[int, typer.Option(min=1, help="Concurrent runs.")] = 4,
    tag: Annotated[list[str] | None, typer.Option(help="Only scenarios with this tag.")] = None,
    out: Annotated[Path, typer.Option(help="JSON results.")] = Path("agent-eval-results.json"),
    markdown: Annotated[Path | None, typer.Option(help="Markdown summary.")] = None,
    junit: Annotated[Path | None, typer.Option(help="JUnit XML report.")] = None,
    baseline: Annotated[Path | None, typer.Option(help="Previous results to compare.")] = None,
    tolerance: Annotated[float, typer.Option(help="Allowed pass-rate drop.")] = 0.0,
    pricing: Annotated[Path | None, typer.Option(help="Price table (YAML).")] = None,
    otlp_endpoint: Annotated[
        str | None,
        typer.Option(envvar="AGENT_EVAL_OTLP_ENDPOINT", help="Export traces (OTLP/HTTP)."),
    ] = None,
) -> None:
    """Run suites against an agent. Exit 1 on failures or regressions."""
    try:
        loaded = load_suites(suites)
        config = load_agent_config(agent)
    except ConfigError as exc:
        raise _fail(str(exc)) from exc
    if otlp_endpoint:
        from agent_eval.tracing import configure_otlp

        configure_otlp(otlp_endpoint)

    agent_impl = build_agent(config)
    judge: Judge | None = AnthropicJudge(judge_model) if judge_model else None
    prices = PriceTable.load(pricing)
    report = EvalReport(
        suites=[
            run_suite(
                s,
                agent_impl,
                judge=judge,
                prices=prices,
                workers=workers,
                repetitions=repetitions,
                tags=set(tag) if tag else None,
            )
            for s in loaded
        ]
    )

    comparison = None
    if baseline is not None:
        comparison = compare(
            report, EvalReport.model_validate_json(baseline.read_text()), tolerance=tolerance
        )
    out.write_text(report.model_dump_json(indent=2))
    summary = to_markdown(report, comparison)
    if markdown is not None:
        markdown.write_text(summary)
    if junit is not None:
        junit.write_text(to_junit(report))
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(step_summary).open("a", encoding="utf-8") as fh:
            fh.write(summary)
    typer.echo(summary)
    failed = not report.passed or (comparison is not None and comparison.has_regressions)
    raise typer.Exit(code=1 if failed else 0)


@app.command()
def validate(suites: SuitesArg) -> None:
    """Check suite files against the schema."""
    try:
        loaded = load_suites(suites)
    except ConfigError as exc:
        raise _fail(str(exc)) from exc
    for suite in loaded:
        typer.echo(f"ok  {suite.name}: {len(suite.scenarios)} scenarios, {len(suite.tools)} tools")


@app.command("compare")
def compare_cmd(
    current: Annotated[Path, typer.Argument(help="Results JSON.")],
    baseline: Annotated[Path, typer.Argument(help="Baseline results JSON.")],
    tolerance: Annotated[float, typer.Option(help="Allowed pass-rate drop.")] = 0.0,
) -> None:
    """Compare two result files. Exit 1 on regressions."""
    now = EvalReport.model_validate_json(current.read_text())
    before = EvalReport.model_validate_json(baseline.read_text())
    comparison = compare(now, before, tolerance=tolerance)
    typer.echo(to_markdown(EvalReport(suites=[]), comparison))
    raise typer.Exit(code=1 if comparison.has_regressions else 0)
