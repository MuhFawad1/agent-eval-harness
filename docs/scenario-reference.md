# Scenario reference

A suite is one YAML file: the tools the agent can use (with mock responses), defaults,
and scenarios. `agent-eval validate <paths>` checks files against this schema, including
references to undefined tools.

```yaml
name: payments-support            # suite name, used in reports
description: ...

defaults:
  repetitions: 1                  # runs per scenario (override per scenario or with --repetitions)
  pass_threshold: 0.8             # share of runs that must pass; critical scenarios default to 1.0
  min_pass_hat_k: 0.9             # optional suite gate: share of scenarios that must pass every run (pass^k)
  budgets:                        # per run; scenarios can override individual fields
    max_tool_calls: 6
    max_latency_s: 90
    max_cost_usd: 0.25
    max_output_tokens: 2000

tools:
  - name: lookup_transaction
    description: ...              # shown to the model, so write it as you would in production
    input_schema: {...}           # JSON Schema; additionalProperties: false enables strict tool use
    responses:                    # first matching rule wins; a rule without `when` is the default
      - when: {transaction_id: txn_1001}
        result: {...}
      - result: {error: transaction not found}
        is_error: true

scenarios:
  - id: refund-duplicate-small    # lowercase, digits, . _ -
    description: ...
    tags: [refunds]               # filter with --tag
    critical: true
    repetitions: 5
    pass_threshold: 1.0
    input: The user's message.
    tool_results:                 # overrides for this scenario only (they beat suite rules)
      lookup_transaction:
        - result: {...}
    budgets: {max_tool_calls: 3}
    expect:
      tools:
        must_call:
          - lookup_transaction                       # bare name: any arguments
          - name: issue_refund
            args: {amount: {$lte: 500}}              # subset match with operators
        must_not_call: [request_human_approval]
        order: [lookup_transaction, issue_refund]    # first calls appear in this order
        max_calls: 4
      output:
        contains: ["42.50"]                          # all, case-insensitive
        contains_any: [refund, refunded]             # at least one
        not_contains: ["5000"]
        regex: ['rf_\w+']
        not_regex: ['\b\d{13,19}\b']
        json_schema: {...}                           # output must be JSON (code fences allowed)
      judge:
        rubric:                                      # each item graded pass/fail with evidence
          - The reply confirms the refund was issued.
        min_score: 1.0                               # share of rubric items that must pass
```

## Argument matchers

| Matcher | Meaning |
|---|---|
| `{id: txn_1}` | equality; nested objects match as subsets (extra keys are ignored) |
| `{$gt: n}` `{$gte: n}` `{$lt: n}` `{$lte: n}` | numeric comparison (booleans and strings never match) |
| `{$regex: pattern}` | case-insensitive regular-expression search |
| `{$contains: text}` | case-insensitive substring |
| `{$in: [a, b]}` | membership |
| `{$exists: false}` | the key must be absent (`true`: present) |

## Checks every run gets

| Check | Fails when |
|---|---|
| `agent_completed` | the agent raised an error, or stopped on `max_steps` / `max_tokens` |
| `no_model_refusal` | the model refused (`stop_reason: refusal`) |
| `valid_tool_arguments` | any tool call violated its schema, named an unknown tool or sent invalid JSON |

## Agent configs

```yaml
name: payments-support-claude
provider: anthropic               # anthropic | openai | http | python
model: claude-opus-5-5
platform: anthropic               # anthropic | bedrock | vertex
effort: high                      # low | medium | high | xhigh | max; null to omit
max_steps: 8                      # model turns before the run is stopped
system_prompt_file: system-prompt.md
refusal_fallback: true            # Claude API only; fallback-served runs are flagged
```

`${VAR}` and `${VAR:-default}` are expanded from the environment, so endpoints and
deployment names stay out of the repository.

## pass^k

A scenario's pass rate averages over its runs, so an agent that fails one run in four still
scores 75%. Every report also shows **pass^k**: the share of scenarios that passed on *every*
one of their k runs. It is the better signal for agents that act in production, where "usually
right" is not good enough. Set `defaults.min_pass_hat_k` to fail the suite when pass^k drops
below a minimum, even if each scenario still meets its own pass threshold. The JSON report
includes `pass_hat_k` per suite and `all_runs_passed` per scenario.
