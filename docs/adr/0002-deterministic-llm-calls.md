# ADR-0002: Temperature 0 and versioned prompts

## Status

Accepted (2026-11-27)

## Context

Two eval runs of the same configuration must produce the same table (PRD §9, reproducibility). Prompt edits are one of the changes the harness must attribute a quality change to.

## Decision

Every LLM call (generation and judge) runs at temperature 0, enforced by `GenerationSpec` validation. Prompts live in versioned files under `prompts/` (`answer.v1.md`, `judge_correctness.v1.md`, …); a changed prompt gets a new version file. Each run records the prompt version (file stem + content hash), the config hash, the index version and the dataset file hash.

## Consequences

- Runs are comparable; a diff report can name the one thing that changed.
- Temperature 0 does not make every provider fully deterministic; the response cache (ADR-0003) makes repeated runs byte-identical.
- Prompt history stays readable in git instead of being buried in code.

## Amendment (2026-12-03, ADR-0005)

Some current models ignore or reject `temperature`: Gemini 3.6 and later ignore it and will return HTTP 400 for it in a future release, and current Claude models already reject it. "Temperature 0" therefore applies to models that accept it.

For the other models, the chat model spec sets `send_temperature: false`. The adapter then sends no sampling parameters, and the model's reasoning level is pinned with `reasoning_effort` instead.

Repeated runs stay byte-identical through the pinned model id, the versioned prompts and the response cache (ADR-0003). The cache key includes the sampling and reasoning settings.
