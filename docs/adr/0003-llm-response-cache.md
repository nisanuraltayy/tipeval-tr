# ADR-0003: Cache LLM responses by request digest

## Status

Accepted (2026-11-27)

## Context

The total API budget is 100 USD (PRD §9) and one eval of 300 questions must cost at most 5 USD (M9). Re-running an unchanged configuration, or re-scoring after a metric fix, must not pay again.

## Decision

`llm/cache.py` stores every chat and embedding response in a local SQLite file keyed by the SHA-256 of the canonical request (provider, model, messages, max tokens, temperature). A cache hit returns the stored completion with `cached=True` and its original usage, so cost reports still show what the run would have cost.

## Consequences

- A second identical eval run costs close to zero and returns identical answers.
- The cache is local state (`.cache/`, gitignored); deleting it forces fresh calls.
- Changing any request field (prompt version, model, passages) is a cache miss by construction.
