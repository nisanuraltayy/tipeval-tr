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
