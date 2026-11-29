# ADR 0004: Enable refusal fallbacks, but flag every fallback-served run

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

On the Claude API, a request can declare server-side fallbacks: if the requested model
declines, the same request is re-run on a fallback model within the same call. That
keeps production agents answering, but in an evaluation it would score one model's
behaviour under another model's name.

## Decision

- Agents and the judge send `fallbacks: "default"` on the Claude API, matching how
  production traffic is usually configured. Bedrock and Vertex AI do not offer
  server-side fallbacks, so none is sent there.
- Every response is inspected for `fallback_message` usage iterations; runs served by a
  fallback model carry `served_by_fallback: true`, and the Markdown summary states how
  many runs were affected.
- When a fallback happens mid-response, the next request follows the documented echo
  rule: model-internal blocks before the final `fallback` block are omitted, the block
  stays in place, and everything after it is sent back unchanged.
- Set `refusal_fallback: false` to evaluate refusal behaviour itself (for example,
  over-refusal regressions).

## Consequences

- Results stay attributable to the model that produced them.
- Teams can measure how often production traffic would rely on fallbacks.
