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

**Choosing the route.** Use the Groq route if the Groq console shows a daily token limit of at least 1 million tokens for `openai/gpt-oss-120b`. That is enough for one 300-question run of about 3,300 tokens per question. Otherwise use the local route. A route counts as broken only if it shows up in a smoke call: no answer, or the API rejects the agreed parameters.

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

Fallback: `gemini-2.5-flash-lite`. It is the only free model that still accepts temperature 0 and turned-off thinking, and no shutdown date is announced for it. Use it if `gemini-3.8-flash` fails the M6 agreement check (κ ≥ 0.60 on 100 human-labelled questions) or its daily limit cannot cover the about 600 judge calls of a run. If the limit is short, a run can also spread over several days, because the response cache (ADR-0003) never repeats a finished judge call.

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

_To be filled in after step 8: per-candidate recall@5 and MRR with confidence intervals, reranker latency, account limits, smoke-call outcomes, and the final model ids._
