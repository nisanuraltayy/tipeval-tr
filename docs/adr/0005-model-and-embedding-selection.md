# ADR-0005: Models for embedding, reranking, generation and judging

## Status

Proposed (2026-11-30). Revised the same day for a zero-cost budget (see "Revision history"). Becomes Accepted when the week-2 pilot below has run and its numbers are filled in. Amends ADR-0002 for providers that ignore or reject `temperature` (Decision 5).

## Context

The PRD (§6) leaves every model name empty on purpose: "this area moves fast; the choice is made in week 2 by trying current options and recorded in an ADR". The configs in `configs/` therefore carry `model: null` and `vendor: null`, and any command that needs a model stops with an error pointing here.

The choice is bounded by:
- **PRD §6:** one open multilingual embedding model and one API embedding model, a multilingual cross-encoder reranker, and at least two LLMs, one of them small and cheap.
- **ADR-0002:** temperature 0 and versioned prompts.
- **ADR-0004:** the judge's vendor differs from the generation vendor.
- **PRD §4 targets:** M7 p95 ≤ 3 s, M8 ≤ 0.01 USD per question, M9 one 300-question run ≤ 15 min and ≤ 5 USD including the judge.
- **Budget, revised:** the owner decided on 2026-11-30 that the project pays for **no** API usage. This replaces the 100 USD budget of PRD §9.
- **Hardware and network:** local models run on an Apple M4 Pro with 24 GB. The connection measured about 140 KB/s on 2026-11-30, so each GB of model weights takes about two hours to download.

The evidence, with sources, prices and free-tier terms as of 2026-11-30, is in [docs/research/week2-model-selection.md](../research/week2-model-selection.md). Facts that shape the zero-cost plan:
- **Google Gemini API:** has a free tier without a card, covering current Flash models and `gemini-embedding-001`. Its per-project limits are shown only in AI Studio after sign-in.
- **Mistral:** its free mode no longer includes API access. Creating an API key requires billing.
- **Groq:** has a free tier serving `openai/gpt-oss-120b` and `openai/gpt-oss-20b`. Third-party sources put its limits at about 1,000 requests and 200,000 tokens per day; Groq's own page with these numbers was not reachable.
- **OpenRouter:** free models are capped at 50 requests per day.

## Decision

### 1. Embedding: two index versions

| Role | Model | Why |
|---|---|---|
| Open | `BAAI/bge-m3` (`kind: sentence_transformers`, 1024 dims, MIT) | TR-TEB retrieval 59.30, a tie with Qwen3-Embedding-8B (59.62) at 1/13 of the size; 8,192-token context; no query prefix |
| API | `gemini-embedding-001` (`kind: openai_compatible`, Gemini API free tier, text-only) | Free; reachable through Gemini's OpenAI-compatible `/embeddings` endpoint; shutdown announced for 2028-05-14, well after this project |

No Turkish benchmark covers any API embedding model, so the API slot is compared with bge-m3 in the pilot. Rows B–G use whichever embedding model wins. The loser stays as one extra row in the experiment report, because PRD §6 asks which one is better in Turkish.

Runner-up for the open slot: `Qwen/Qwen3-Embedding-4B`.

### 2. Reranker

`BAAI/bge-reranker-v2-m3` (Apache-2.0, 0.6B), local, through sentence-transformers `CrossEncoder` with `max_length=512`. It is a true multilingual cross-encoder and needs no custom code.

Runner-up: `Qwen/Qwen3-Reranker-0.6B`. Latency fallback: the Turkish-only `ytu-ce-cosmos/modernbert-tr-reranker` (~150M).

### 3. Generation: free, one of two routes

The free tiers' real limits are visible only after sign-in, so this ADR fixes both routes and the rule that picks one of them.

| Route | Rows A–F (main) | Row G (small) | Vendor | Strengths | Weaknesses |
|---|---|---|---|---|---|
| **API: Groq free tier** | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` | openai | No download. gpt-oss-120b ranked first of 27 open models in TurkBench. Fast hardware, so M7 is in reach | If the third-party limits hold (~200K tokens/day), one day covers only ~55 questions |
| **Local: Ollama** | `qwen3.5:9b` | `qwen3.5:4b` (3.4 GB) | alibaba | No limits, and no data leaves the machine | About 10 GB to download; slower, so M7/M9 are probably missed; Turkish quality unmeasured |

**Choice: the Groq route (decided 2026-12-03 from the smoke calls).**

The first draft of this rule asked for a daily token limit of at least 1 million tokens. Groq's API does not report a daily token limit, and the console figure was not available. The rule is therefore restated with what was measured:
- **Speed:** both models answered in 0.5–1.2 s, so M7 (p95 ≤ 3 s) is within reach. A local 9B model on this laptop would not reach it.
- **Limits in the response headers:** 1,000 requests per day and 8,000 tokens per minute.
- **Throughput:** a question uses about 2,240 tokens, so generation runs at about 3.5 questions per minute and a 300-question pass takes about 90 minutes.
- **Daily tokens:** if the daily limit is the 200,000 tokens third-party sources report, a 300-question run spreads over about four days. The response cache (ADR-0003) makes that safe, because a run resumes without repeating finished calls. The 60-question dev split (about 135,000 tokens) fits in one day.
- **When to switch:** move to the local route if Groq's daily limit cannot finish the dev split within one day, or if Groq stops answering on the free plan.

A route counts as broken only if a smoke call shows it: no answer, or the API rejects the agreed parameters.

Both routes use the existing `openai_compatible` adapter. Groq is at `https://api.groq.com/openai/v1`; Ollama is at `http://localhost:11434/v1`. Rows F and G use the same vendor and the same API, so row G changes exactly one thing, the model size, as PRD §8 requires.

Request settings:
- **gpt-oss:** `reasoning_effort: "low"`, because these models have no "none" level, and `temperature: 0`.
- **Qwen3.5:** thinking turned off, and `temperature: 0`.

Rejected:
- **OpenAI and Anthropic paid models:** they cost money.
- **Mistral:** no free API access.
- **Gemma 4 and Gemini as generator:** same vendor as the judge (ADR-0004).
- **OpenRouter free models:** 50 requests per day.

### 4. Judge

`gemini-3.8-flash` on the Gemini API free tier, called through the OpenAI-compatible endpoint with `reasoning_effort: "low"` and no sampling parameters. It is the strongest Flash model on the free tier. Google is a different vendor from both generation routes (openai, alibaba), so ADR-0004 holds.

Fallback: `gemini-3.5-flash-lite` with `reasoning_effort: "minimal"` and no sampling parameters (for Gemini 3 models before 3.6, Google says to leave them at their defaults). Use it if `gemini-3.8-flash` fails the M6 agreement check (κ ≥ 0.60 on 100 human-labelled questions), is unavailable, or its daily limit cannot cover the about 600 judge calls of a run. If the limit is short, a run can also spread over several days, because the response cache (ADR-0003) never repeats a finished judge call.

`gemini-2.5-flash-lite`, the fallback in the earlier draft, cannot be used: on 2026-12-03 the API answered "no longer available to new users", although Google's deprecation page announces no shutdown date. During the pilot, `gemini-3.8-flash` and `gemini-3.6-flash` returned HTTP 503 "high demand" on every try, so until one of them answers, the judge runs on `gemini-3.5-flash-lite` (see Pilot result).

### 5. Temperature rule (amends ADR-0002)

Gemini 3.6+ and Gemini 4 models ignore `temperature`, and Google says these models will return HTTP 400 for it in a future release. Current Claude models already reject it. For such models the adapter sends no sampling parameters. Reproducibility then comes from three things:
- the pinned model id and the fixed reasoning level;
- the versioned prompts;
- the response cache (ADR-0003), which makes a repeated run byte-identical.

Every other model keeps temperature 0. ADR-0002 is updated to say that "temperature 0" applies to models that accept it.

### 6. Data use on free tiers (accepted by the owner, 2026-11-30)

- **Google's free tier:** Google may use submitted content and responses to improve its products, and human reviewers may read them. Its terms say not to submit sensitive, confidential or personal information.
- **What is sent:** only openly licensed source text, the project's own questions and the model answers. Never patient data. The demo page does not send visitors' questions to a free-tier model.
- **Consequence:** the test questions may end up in a future model's training data. This risk exists anyway once the dataset is published on Hugging Face.
- **Groq:** says it does not retain inference data by default. Zero Data Retention is switched on in the console's Data Controls.

### 7. Cost and time metrics

- **M8 (cost per question):** still reported, as notional cost at the list price of the equivalent paid tier (Groq's and Google's paid prices; local models count as 0 USD). The PRD's cost-quality comparison keeps its meaning.
- **M9 (time):** a 300-question run will likely take longer than 15 minutes under free-tier limits or on local hardware. The measured time is reported. The threshold is revised with justification after the week-3 baseline, as PRD §4 allows.

### 8. Pilot that turns this ADR into Accepted (week 2, 0 USD)

The gold dataset is built in weeks 4–5, so the pilot uses its own throw-away set: 40 caregiver-style questions in [data/pilot/questions.jsonl](../../data/pilot/questions.jsonl). These are never merged into the gold set.

1. **Retrieval (local, done in part).** BM25 baseline over the 365 fixed-size chunks: recall@5 0.375, MRR 0.199. Still to run: bge-m3, Qwen3-Embedding-4B and `gemini-embedding-001`, each with recall@5 and MRR and bootstrap confidence intervals.
   - API slot: `gemini-embedding-001` is used if its MRR is not worse than bge-m3's beyond the confidence intervals. Otherwise bge-m3 alone carries rows B–G and Gemini is reported as one extra row.
   - Open slot: bge-m3 stays unless Qwen3-4B beats it with non-overlapping intervals.
2. **Reranker (local).** Rerank 30 candidates per question and report p50/p95 latency on MPS and on CPU, plus recall@5 with and without reranking. bge-reranker-v2-m3 stays if its p95 is ≤ 1 s.
3. **Account limits.** Write down the daily request and token limits shown in AI Studio (for `gemini-3.8-flash`, `gemini-2.5-flash-lite` and `gemini-embedding-001`) and in the Groq console (for `openai/gpt-oss-120b`). Pick the generation route with the rule in Decision 3.
4. **Smoke calls (one request each).**
   - The chosen generation models with their settings from Decision 3. Expect HTTP 200 and a plain-text answer.
   - `gemini-3.8-flash` without sampling parameters. Expect HTTP 200 and valid JSON from the judge prompt.
   - Record the time of each call.
5. **Record the result.** Fill in "Pilot result", set the model names and vendors in `configs/*.yaml`, and change the status to Accepted.

`scripts/pilot_local.py` runs steps 1–2 without any key. The model weights must be downloaded once; at the measured bandwidth this takes about 10 hours for bge-m3 and bge-reranker-v2-m3, so doing it on a faster connection or overnight is recommended.

## Consequences

**Code changes, done after the pilot, each with tests:**
- `ChatModelSpec` gets two optional fields: `reasoning_effort`, and a flag to omit sampling parameters. The OpenAI-compatible adapter sends them as configured.
- The ADR-0002 check in `config.py` becomes per model.
- The judge config changes from `kind: anthropic` to `kind: openai_compatible` with Gemini's base URL. The Anthropic adapter stays in the code but is unused.
- `RerankSpec` gets `max_length`, set to 512.
- Generation calls to Groq get client-side pacing to its tokens-per-minute limit, and `eval.concurrency` is 1 for Groq runs.
- Only if Qwen3-Embedding wins the open slot: the embedder interface separates queries from documents, because Qwen3 needs an instruction prefix on queries.

**Accounts:** a Google AI Studio account (judge and API embedding) and, for the API route, a Groq account. Both are free and need no card. The `.env` file names each key.

**Budget:** 0 USD for API usage.

**Risks:**
- **Free tiers change without notice.** Mistral removed free API access during 2026. Configs pin exact model ids, each run records the model id the API returned, and the cache keeps every finished call.
- **Smaller generation models.** The local route's generation models are much smaller than the paid models first proposed, so M3/M4 may fall short of the PRD targets. That is a result the experiment report states, not a reason to pay.
- **Turkish answer quality is unknown for every model.** Measuring it is the project's job.
- **Licences:** bge-m3 (MIT), bge-reranker-v2-m3 (Apache-2.0) and the gpt-oss models (Apache-2.0, UNVERIFIED) allow publishing results. The Qwen3.5 licence must be checked before the local route is used.

## Revision history

- 2026-11-30, first draft: paid OpenAI generation and embedding plus an Anthropic judge, about 1.65 USD per run.
- 2026-11-30, revised: the owner set the API budget to 0 USD and accepted free-tier data use.
  - **Judge:** moved to the Gemini free tier.
  - **API embedding:** moved to `gemini-embedding-001`.
  - **Generation:** moved to Groq's free tier or a local Ollama model.

## Pilot result

Partial. 40 pilot questions, 365 fixed-size chunks (220 words, 40 overlap), 30 candidates per retriever, RRF k = 60, 95 % bootstrap CIs over questions. Scripts: `scripts/pilot_local.py` and `scripts/pilot_api.py`.

**Retrieval (step 1).**

| Arm | recall@5 [95 % CI] | MRR [95 % CI] | gold in top 30 |
|---|---|---|---|
| BM25 | 0.375 [0.225, 0.525] | 0.199 [0.130, 0.290] | 0.625 |
| dense: `gemini-embedding-001` (3072 dims) | 0.575 [0.425, 0.725] | 0.367 [0.260, 0.477] | 0.825 |
| hybrid: BM25 + `gemini-embedding-001` | 0.500 [0.350, 0.650] | 0.377 [0.260, 0.505] | 0.800 |
| dense / hybrid: `bge-m3` | pending: model download | | |

Readings so far:
- **Dense vs BM25:** dense retrieval beats BM25 on these paraphrased caregiver questions; the MRR intervals barely touch.
- **Hybrid:** fusing BM25 into Gemini did not raise recall@5 here; it gave the same MRR.
- **Sample size:** with 40 questions the intervals are wide. No arm is chosen until bge-m3 has run.

**Reranker (step 2).** Pending: model download.

**Account limits (step 3).**

| Service | Limit | How it was observed |
|---|---|---|
| Gemini embeddings, free tier | 100 texts per minute (each text in a batch counts) | HTTP 429 messages |
| Gemini embeddings, free tier | 30,000 tokens per minute | HTTP 429 messages |
| Gemini chat models | not reported | no rate-limit headers in responses |
| Groq, `openai/gpt-oss-120b` and `openai/gpt-oss-20b` | 1,000 requests per day, 8,000 tokens per minute; the daily token limit is not reported | `x-ratelimit-*` response headers |

Embedding the corpus at 40 texts per minute took 9 minutes.

**Smoke calls (step 4), 2026-12-03.**

| Model | Result |
|---|---|
| `gemini-3.8-flash` (judge) | HTTP 503 "high demand", 3 tries over about 30 minutes |
| `gemini-3.6-flash` | HTTP 503 "high demand" |
| `gemini-2.5-flash-lite` | HTTP 404 "no longer available to new users" |
| `gemini-3.5-flash-lite`, `reasoning_effort: minimal`, no temperature | HTTP 200 in 1.4 s, 939 input / 80 output tokens. Valid JSON from `judge_faithfulness.v1`, with the supported claim marked `true` and the planted unsupported claim marked `false` |
| `openai/gpt-oss-120b`, `answer.v1`, `reasoning_effort: low`, temperature 0 | HTTP 200 in 1.15 s, 2,032 input / 208 output tokens (28 reasoning). Correct answer ("en fazla 2 saat aralıklarla"), but it cites with full-width brackets `【1】` |
| `openai/gpt-oss-20b`, same settings | HTTP 200 in 0.54 s, 2,032 input / 52 output tokens. Correct short answer, cites `[1, 2]` |

**Findings that change the plan.**
- **Embedding adapter bug, fixed:** the OpenAI-compatible embedder required an `index` field on every item. Gemini omits it when it is 0, which is a proto3 default. A missing index now means 0 (`src/tipeval/llm/openai_compat.py`, with a regression test).
- **No token counts from Gemini:** its embedding responses carry no `usage`. M8 must estimate embedding tokens locally.
- **Judge:** the judge runs on `gemini-3.5-flash-lite` until `gemini-3.8-flash` answers. The M6 agreement check decides whether its quality is enough.
- **Citation parser bug, fixed:** the parser did not recognise gpt-oss's full-width `【n】` citations, so every main-model answer would have counted as citing nothing. Both bracket forms now normalise to `[n]` (`src/tipeval/generate.py`, with test cases).
- **Pacing needed:** Groq's 8,000 tokens per minute allows about 3.5 questions per minute. Eval runs need concurrency 1 plus client-side pacing, instead of the configured 4, or they will run into HTTP 429. This change is listed with the other post-pilot code changes.
