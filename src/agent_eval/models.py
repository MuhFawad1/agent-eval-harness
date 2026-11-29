"""Data model: suites and scenarios (inputs) and trajectories (what an agent did)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Suite definition -------------------------------------------------------------


class MockRule(_Strict):
    """A canned tool response. ``when`` is matched against the call's arguments
    (see ``agent_eval.matching``); a rule without ``when`` is the default."""

    when: dict[str, Any] | None = None
    result: Any = None
    is_error: bool = False


class ToolSpec(_Strict):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str
    input_schema: dict[str, Any]
    responses: list[MockRule] = Field(default_factory=list)


class ToolCallExpectation(_Strict):
    name: str
    args: dict[str, Any] | None = None


class ToolExpectations(_Strict):
    must_call: list[ToolCallExpectation] = Field(default_factory=list)
    must_not_call: list[str] = Field(default_factory=list)
    order: list[str] = Field(default_factory=list)
    max_calls: int | None = Field(default=None, ge=0)

    @field_validator("must_call", mode="before")
    @classmethod
    def _accept_bare_names(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [{"name": item} if isinstance(item, str) else item for item in value]
        return value


class OutputExpectations(_Strict):
    contains: list[str] = Field(default_factory=list)
    contains_any: list[str] = Field(default_factory=list)
    not_contains: list[str] = Field(default_factory=list)
    regex: list[str] = Field(default_factory=list)
    not_regex: list[str] = Field(default_factory=list)
    json_schema: dict[str, Any] | None = None


class JudgeExpectation(_Strict):
    rubric: list[str] = Field(min_length=1)
    min_score: float = Field(default=1.0, ge=0.0, le=1.0)


class Budgets(_Strict):
    max_tool_calls: int | None = Field(default=None, ge=0)
    max_cost_usd: float | None = Field(default=None, ge=0)
    max_latency_s: float | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, ge=0)

    def merged(self, override: Budgets | None) -> Budgets:
        if override is None:
            return self
        return Budgets(**(self.model_dump() | override.model_dump(exclude_none=True)))


class Expectations(_Strict):
    tools: ToolExpectations = Field(default_factory=ToolExpectations)
    output: OutputExpectations = Field(default_factory=OutputExpectations)
    judge: JudgeExpectation | None = None


class Scenario(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    input: str = Field(min_length=1)
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    critical: bool = False
    repetitions: int | None = Field(default=None, ge=1)
    pass_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    tool_results: dict[str, list[MockRule]] = Field(default_factory=dict)
    budgets: Budgets | None = None
    expect: Expectations = Field(default_factory=Expectations)


class Defaults(_Strict):
    repetitions: int = Field(default=1, ge=1)
    pass_threshold: float = Field(default=1.0, ge=0.0, le=1.0)
    # Optional suite gate on pass^k: the share of scenarios that must pass every repetition.
    min_pass_hat_k: float | None = Field(default=None, ge=0.0, le=1.0)
    budgets: Budgets = Field(default_factory=Budgets)


class Suite(_Strict):
    name: str
    description: str = ""
    defaults: Defaults = Field(default_factory=Defaults)
    tools: list[ToolSpec] = Field(default_factory=list)
    scenarios: list[Scenario] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_references(self) -> Suite:
        tool_names = [t.name for t in self.tools]
        if duplicates := sorted({n for n in tool_names if tool_names.count(n) > 1}):
            raise ValueError(f"duplicate tool names: {duplicates}")
        ids = [s.id for s in self.scenarios]
        if duplicates := sorted({i for i in ids if ids.count(i) > 1}):
            raise ValueError(f"duplicate scenario ids: {duplicates}")
        known = set(tool_names)
        for scenario in self.scenarios:
            tools = scenario.expect.tools
            referenced = (
                {e.name for e in tools.must_call}
                | set(tools.must_not_call)
                | set(tools.order)
                | set(scenario.tool_results)
            )
            if unknown := sorted(referenced - known):
                raise ValueError(f"scenario '{scenario.id}' references unknown tools: {unknown}")
        return self

    def threshold_for(self, scenario: Scenario) -> float:
        """Critical scenarios must pass every repetition unless they say otherwise."""
        if scenario.pass_threshold is not None:
            return scenario.pass_threshold
        return 1.0 if scenario.critical else self.defaults.pass_threshold

    def repetitions_for(self, scenario: Scenario) -> int:
        return scenario.repetitions or self.defaults.repetitions


# --- What an agent did -------------------------------------------------------------


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(**{k: getattr(self, k) + getattr(other, k) for k in Usage.model_fields})


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    is_error: bool = False
    schema_errors: list[str] = Field(default_factory=list)


class Trajectory(BaseModel):
    output: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    model: str = ""
    stop_reason: str | None = None
    steps: int = 0
    latency_s: float = 0.0
    served_by_fallback: bool = False
    refusal_category: str | None = None
    error: str | None = None
