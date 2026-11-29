# ADR 0001: Mock tools from the suite instead of calling real systems

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

The scenarios that matter most are the dangerous ones: refunds above a limit, payments
without approval, actions triggered by injected instructions. Running those against real
or even staging systems either moves money or needs elaborate cleanup, and live data
changes between runs, so a failure cannot be told apart from a data change.

## Decision

- Every tool is defined in the suite with its JSON Schema and canned responses. Rules
  match on call arguments; a scenario can override responses (for example, a poisoned
  merchant name for an injection test). Overrides always win over suite-level rules.
- Arguments are validated against the schema before a response is chosen, and invalid
  calls are recorded and fail the `valid_tool_arguments` check.
- Agents that execute their own tools (the `http` provider) are still supported: the
  harness then asserts on the trajectory the service reports.

## Consequences

- Runs are reproducible and safe, and the only source of variance is the model.
- Mocks can drift from the real tool contract. Keeping tool schemas in one place
  (ideally generated from the production tool definitions) is the mitigation.
- The harness tests decision-making, not integrations. Integration tests for the tools
  themselves still belong in the agent's own test suite.
