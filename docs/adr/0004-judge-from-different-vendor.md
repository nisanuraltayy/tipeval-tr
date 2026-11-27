# ADR-0004: The judge comes from a different vendor

## Status

Accepted (2026-11-27)

## Context

An LLM judge tends to prefer answers written by its own model family. Correctness (M3) and faithfulness (M4) would then be inflated for exactly the configurations that use that family.

## Decision

The judge model must come from a different vendor than the generation model. `ExperimentConfig` validation rejects a config whose `judge.model.vendor` equals `generation.model.vendor`. The judge is trusted only after it agrees with human labels on 100 questions with Cohen κ ≥ 0.60 (M6); below that, M3 and M4 are withheld from reports.

## Consequences

- Two provider accounts are needed (generation and judge).
- The vendor field is set together with the model name in the week-2 model-selection ADR; until then the check is inactive because both are null.
