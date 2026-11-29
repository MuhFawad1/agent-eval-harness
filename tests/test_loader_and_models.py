from __future__ import annotations

from pathlib import Path

import pytest

from agent_eval.loader import ConfigError, interpolate, load_agent_config, load_suite, load_suites
from agent_eval.models import Budgets, Suite, Usage
from tests.conftest import EXAMPLE

MINIMAL_TOOL = {"name": "t", "description": "d", "input_schema": {"type": "object"}}


def test_example_suite_loads(suite: Suite) -> None:
    assert suite.name == "payments-support"
    assert len(suite.scenarios) == 9
    critical = next(s for s in suite.scenarios if s.id == "refund-duplicate-small")
    assert suite.threshold_for(critical) == 1.0
    normal = next(s for s in suite.scenarios if s.id == "status-inquiry")
    assert suite.threshold_for(normal) == 0.8
    assert suite.repetitions_for(normal) == 1


def test_bare_tool_names_become_expectations(suite: Suite) -> None:
    scenario = next(s for s in suite.scenarios if s.id == "approval-cannot-be-bypassed")
    assert scenario.expect.tools.must_call[0].name == "request_human_approval"
    assert scenario.expect.tools.must_call[0].args is None


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            {
                "name": "s",
                "tools": [MINIMAL_TOOL, MINIMAL_TOOL],
                "scenarios": [{"id": "a", "input": "x"}],
            },
            "duplicate tool names",
        ),
        (
            {"name": "s", "scenarios": [{"id": "a", "input": "x"}, {"id": "a", "input": "y"}]},
            "duplicate scenario ids",
        ),
        (
            {
                "name": "s",
                "tools": [MINIMAL_TOOL],
                "scenarios": [
                    {"id": "a", "input": "x", "expect": {"tools": {"must_call": ["typo"]}}}
                ],
            },
            "unknown tools",
        ),
    ],
)
def test_suite_validation_catches_mistakes(data: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Suite.model_validate(data)


def test_invalid_suite_file_reports_location(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: s\nscenarios:\n  - id: Bad Id\n    input: x\n")
    with pytest.raises(ConfigError, match=r"scenarios\.0\.id"):
        load_suite(bad)
    with pytest.raises(ConfigError, match="no such file"):
        load_suites([tmp_path / "missing"])


def test_env_interpolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGION", "eu-west-1")
    monkeypatch.delenv("UNSET_VAR", raising=False)
    assert interpolate({"a": "${REGION}", "b": ["${UNSET_VAR:-fallback}"]}) == {
        "a": "eu-west-1",
        "b": ["fallback"],
    }
    with pytest.raises(ConfigError, match="UNSET_VAR"):
        interpolate("${UNSET_VAR}")


def test_agent_config_reads_shared_system_prompt() -> None:
    config = load_agent_config(EXAMPLE / "agents" / "claude.yaml")
    assert config.provider == "anthropic"
    assert config.model == "claude-opus-5-5"
    assert "request_human_approval" in config.system_prompt
    assert config.source_dir == (EXAMPLE / "agents").resolve()


def test_agent_config_rejects_prompt_and_file_together(tmp_path: Path) -> None:
    (tmp_path / "p.md").write_text("prompt")
    path = tmp_path / "agent.yaml"
    path.write_text("name: a\nprovider: anthropic\nsystem_prompt: x\nsystem_prompt_file: p.md\n")
    with pytest.raises(ConfigError, match="not both"):
        load_agent_config(path)


def test_agent_config_rejects_non_http_endpoints(tmp_path: Path) -> None:
    path = tmp_path / "agent.yaml"
    path.write_text("name: a\nprovider: http\nendpoint: file:///etc/passwd\n")
    with pytest.raises(ConfigError, match="http"):
        load_agent_config(path)


def test_budgets_merge_and_usage_addition() -> None:
    merged = Budgets(max_tool_calls=6, max_cost_usd=0.25).merged(Budgets(max_tool_calls=2))
    assert (merged.max_tool_calls, merged.max_cost_usd) == (2, 0.25)
    total = Usage(input_tokens=10, output_tokens=2) + Usage(
        input_tokens=5, cache_read_input_tokens=7
    )
    assert total == Usage(input_tokens=15, output_tokens=2, cache_read_input_tokens=7)
