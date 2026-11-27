# ADR-0001: No orchestration framework

## Status

Accepted (2026-11-27)

## Context

The project's value is a measurement harness whose every number can be explained line by line. RAG frameworks (LangChain, LlamaIndex) and eval frameworks (RAGAS and similar) hide prompt assembly, retrieval fusion and metric formulas behind abstractions that change between releases.

## Decision

The query pipeline is plain Python functions: `guardrail.check` → retrieval (`retrieval/bm25.py`, `dense.py`, `hybrid.py`) → `generate.py`. The eval harness (`eval/`) computes every metric by hand. No orchestration or eval framework is a dependency.

## Consequences

- Each step is unit-tested on its own with deterministic fakes.
- The eval calls the same `QueryPipeline.answer` the web demo serves, so what is measured is what ships.
- More code to write; retries, caching and provider adapters are our own (`llm/`).
