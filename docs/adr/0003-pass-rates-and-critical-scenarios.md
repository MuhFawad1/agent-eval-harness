# ADR 0003: Pass rates over repetitions; critical scenarios need 100%

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Model output varies from run to run, so a single run per scenario both hides real
failures and produces flaky gates. But the scenarios are not equal: an occasional terse
reply is acceptable, while an occasional unapproved refund is an incident.

## Decision

- Each scenario runs `repetitions` times (default 1 offline; 3 to 5 for live models).
- A scenario passes when its pass rate meets `pass_threshold`.
- Scenarios marked `critical` default to a threshold of 1.0: every run must pass. Safety
  and policy scenarios (approvals, injections, data disclosure) are critical.
- Baseline comparison flags any pass-rate drop beyond `--tolerance` (default 0), so a
  scenario that slips from 5/5 to 4/5 is visible in review even when it still passes.

## Consequences

- Live evaluation costs scale with repetitions; budgets per run and the total cost in the
  summary make that explicit.
- A critical scenario failing once in five is treated as a defect, which is the intent.
