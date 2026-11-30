# ADR-0005: Models for embedding, reranking, generation and judging

## Status

Proposed (2026-11-30). Becomes Accepted when the week-2 pilot below has run and its numbers are filled in. Amends ADR-0002 for the judge (see Decision 5).

## Context

The PRD (§6) leaves every model name empty on purpose: "this area moves fast; the choice is made in week 2 by trying current options and recorded in an ADR". The configs in `configs/` therefore carry `model: null` and `vendor: null`, and any command that needs a model stops with an error pointing here.

The choice is bounded by:
- **PRD §6:** one open multilingual embedding model and one API embedding model, a multilingual cross-encoder reranker, and at least two LLM providers, one of them small and cheap.
- **ADR-0002:** temperature 0 and versioned prompts.
- **ADR-0004:** the judge's vendor differs from the generation vendor.
- **PRD §4 targets:** M7 p95 ≤ 3 s, M8 ≤ 0.01 USD per question, M9 one 300-question run ≤ 15 min and ≤ 5 USD including the judge.
- **PRD §9:** a 100 USD API budget for the whole project.
- **Hardware:** local models run on an Apple M4 Pro with 24 GB.

The evidence, with sources and prices as of 2026-11-30, is in [docs/research/week2-model-selection.md](../research/week2-model-selection.md). Its main points:
- **Embedding:** a Turkish embedding benchmark (TR-TEB, LREC 2026) now exists and ranks open embedding models on Turkish retrieval.
- **API models:** no benchmark covers API embedding or generation models in Turkish.
- **Two code conflicts:**
  - Current Claude models reject `temperature` with HTTP 400, and the judge adapter sends it on every call.
  - Current OpenAI models default to a reasoning effort at which `temperature` may be rejected.

## Decision

### 1. Embedding: two index versions

| Role | Model | Why |
|---|---|---|
| Open | `BAAI/bge-m3` (`kind: sentence_transformers`, 1024 dims, MIT) | TR-TEB retrieval 59.30, a tie with Qwen3-Embedding-8B (59.62) at 1/13 of the size; 8,192-token context; no query prefix |
| API | `text-embedding-3-large` (`kind: openai_compatible`, OpenAI, 0.13 USD/M tokens) | Native to the existing `/embeddings` adapter; no prefix; embedding the corpus once costs about 0.03 USD |

The API pick has no Turkish evidence behind it. It is provisional until the pilot compares it with `gemini-embedding-001` (also OpenAI-compatible, 0.15 USD/M). Rows B–G use whichever of the two embedding models wins the pilot. The loser stays as one extra row in the experiment report, because PRD §6 asks which one is better in Turkish.

Runner-up for the open slot: `Qwen/Qwen3-Embedding-4B`.

### 2. Reranker

`BAAI/bge-reranker-v2-m3` (Apache-2.0, 0.6B) through sentence-transformers `CrossEncoder` with `max_length=512`. It is a true multilingual cross-encoder, needs no custom code, and is the standard open baseline.

Runner-up: `Qwen/Qwen3-Reranker-0.6B`. It reports better multilingual scores, but it is a causal LM whose scores need a sigmoid and a model-specific prompt template, so it is easier to use wrongly. The Turkish-only `ytu-ce-cosmos/modernbert-tr-reranker` (~150M) goes into the pilot as a latency fallback. It is not multilingual, so it would replace bge only if bge misses M7.

### 3. Generation

| Rows | Model | Vendor | Price (input / output per M) | Est. USD per question |
|---|---|---|---|---|
| A–F (main) | `gpt-6.1-terra` | openai | 1.00 / 5.00 | 0.0045 |
| G (small, cheap) | `gpt-6-luna` | openai | 0.10 / 0.50 | 0.00045 |

Both models are called through the existing `openai_compatible` adapter, directly at OpenAI, never through a router, with `reasoning_effort: "none"` and `temperature: 0`. Using one vendor and one API for both means row G changes exactly one thing from row F, the model, as PRD §8 requires.

Rejected:
- **Gemini 3.x Flash and Flash-Lite:** thinking cannot be turned off, and Google recommends temperature 1.0, which conflicts with ADR-0002.
- **`gpt-5-mini` and `gpt-5-nano`:** they accept only temperature 1.
- **Local 9–12B models:** probably over the 3 s p95 target on this laptop (unmeasured). They can be added later as an extra, zero-cost row.

Fallback if the GPT-6 pair rejects `temperature` at `none`: `gpt-4.1-mini` (main) and `gpt-4o-mini` (small). Neither is a reasoning model, so temperature 0 is plainly supported.

### 4. Judge

`claude-haiku-5-5` (Anthropic, 0.10 / 0.50 USD per M tokens), with thinking disabled.

The judge makes two calls per question, about 600 calls per run, which comes to about 0.30 USD. A full row-D run (terra plus judge) is therefore about 1.65 USD, within M9. `claude-sonnet-5-5` would cost about 6 USD per run for the judge alone and break M9. It is kept only as the fallback if Haiku fails the M6 agreement check (κ ≥ 0.60 on 100 human-labelled questions). Switching to it would require revising M9's cost bound, with the reason written down.

ADR-0004 holds: generation is `openai`, the judge is `anthropic`.

### 5. Temperature rule for the judge (amends ADR-0002)

Current Claude models do not accept `temperature`, `top_p` or `top_k`; a non-default value returns HTTP 400. For `kind: anthropic` calls, the adapter therefore sends no sampling parameters and disables thinking. Reproducibility of judge scores comes from three things:
- the pinned model id;
- the versioned judge prompts;
- the response cache (ADR-0003), which makes a repeated run byte-identical.

Generation keeps temperature 0. ADR-0002 is updated to say that "temperature 0" applies to providers that accept it.

### 6. Pilot that turns this ADR into Accepted (week 2, ≤ 1 USD)

The gold dataset is built in weeks 4–5, so the pilot uses a separate throw-away set. It is never merged into the gold set, to avoid leaking questions into dev or test.

1. **Pilot questions.** Write 40 caregiver-style questions, each tied to one gold chunk id, and store them in `data/pilot/questions.jsonl`. Draw them from different sources and sections.
2. **Retrieval.** Build an index per embedding candidate: bge-m3, text-embedding-3-large, gemini-embedding-001, plus Qwen3-Embedding-4B as the open-weight check. Report recall@5 and MRR with bootstrap confidence intervals.
   - API slot: take the higher MRR. If the confidence intervals overlap, take the cheaper model.
   - Open slot: bge-m3 stays unless Qwen3-4B beats it with non-overlapping intervals.
3. **Reranker.** Rerank the 30 candidates for each pilot question and report p50/p95 latency on MPS and on CPU after warm-up, plus recall@5 with and without reranking. bge-reranker-v2-m3 stays if its p95 is ≤ 1 s. Otherwise use modernbert-tr-reranker, or reduce `candidate_k`.
4. **Smoke calls (one request each).**
   - `gpt-6.1-terra` and `gpt-6-luna` with `temperature: 0` and `reasoning_effort: "none"`. Expect HTTP 200. Check whether `max_tokens` is accepted or `max_completion_tokens` is required.
   - `claude-haiku-5-5` without sampling parameters and with thinking disabled. Expect HTTP 200 and valid JSON from the judge prompt.
   - Record the TTFT and total time of each call.
5. **Record the result.** Fill in the "Pilot result" section of this ADR, set the model names and vendors in `configs/*.yaml`, and change the status to Accepted.

## Consequences

**Code changes, done after the pilot, each with tests:**
- `ChatModelSpec` gets an optional `reasoning_effort`, and the OpenAI-compatible adapter sends it when it is set. Depending on the smoke call, the adapter may also need to send `max_completion_tokens` instead of `max_tokens`.
- The Anthropic adapter stops sending `temperature` and sends `thinking: {"type": "disabled"}`. The ADR-0002 check in `config.py` becomes per provider kind.
- `RerankSpec` gets `max_length`, set to 512.
- Only if Qwen3-Embedding wins: the embedder interface separates queries from documents, because Qwen3 needs an instruction prefix on queries. The chosen pair (bge-m3, text-embedding-3-large) needs no prefix, so this change is not needed now.

**Accounts and budget:**
- Two paid API accounts are needed: OpenAI (generation and embedding) and Anthropic (judge). Gemini is needed only for the pilot comparison.
- Projected spend: about 1.65 USD per full 300-question run of a main row, and about 0.45 USD for row G. Seven rows, each run twice, come to roughly 20 USD, well inside the 100 USD budget. The cache keeps repeated runs near zero.

**Risks:**
- **Turkish answer quality is unknown for every API model.** That is a finding the experiment report will state, not an assumption this ADR can remove.
- **API behaviour changes.** Model ids and parameter rules change often (both conflicts above appeared within a year). Configs pin exact ids, and each run records the model id the API returned.
- **Licence of the open models.** bge-m3 (MIT) and bge-reranker-v2-m3 (Apache-2.0) allow publishing results; no model with a non-commercial licence is in the main rows.

## Pilot result

_To be filled in after step 6: per-candidate recall@5 and MRR with confidence intervals, reranker latency, smoke-call outcomes, and the final model ids._
