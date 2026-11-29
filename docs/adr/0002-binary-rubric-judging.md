# ADR 0002: Binary rubric items with evidence instead of 1-10 scores

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Some expectations cannot be checked with string or tool assertions ("sets a realistic
expectation for when the refund appears"). LLM judges help, but scalar scores (1-10)
drift between runs and between judge models, and a 7 does not tell a developer what to
fix.

## Decision

- Rubrics are lists of independent, specific statements. The judge grades each one
  pass/fail with a sentence of evidence, through structured output (a Pydantic schema),
  so responses always parse.
- The score is the share of items passed; `min_score` defaults to 1.0.
- The transcript goes to the judge inside delimiters, with an instruction to treat it
  as data. Tool output can carry injections aimed at the grader as well as the agent.
- The judge runs only for runs that already pass every deterministic check, which saves
  tokens and keeps the judge's attention on qualitative criteria.

## Consequences

- Failures read as a list of unmet criteria, with evidence.
- Writing good rubric items takes practice: each must be checkable from the transcript
  alone. Vague items ("is helpful") are rejected in review.
- Judge agreement with human labels should be measured before a judge gates releases
  (roadmap: judge calibration).
