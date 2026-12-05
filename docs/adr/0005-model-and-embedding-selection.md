# ADR-0005: Models for embedding, reranking, generation and judging

## Status

Accepted (2026-12-03), after the week-2 pilot (see "Pilot result"). Drafted 2026-11-30 and revised the same day for a zero-cost budget (see "Revision history"). Amends ADR-0002 for providers that ignore or reject `temperature` (Decision 5).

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

### 1. Embedding: bge-m3 for rows B–G, Gemini as an extra row

| Role | Model | Where it is used |
|---|---|---|
| Open | `BAAI/bge-m3` (`kind: sentence_transformers`, 1024 dims, MIT) | Rows B and D–G, and the demo |
| API | `gemini-embedding-001` (`kind: openai_compatible`, Gemini API free tier, 3072 dims) | One extra row, `B-gemini` (`configs/b-dense-gemini.yaml`), so the report answers PRD §6's "which one is better in Turkish" |

**Open slot.** bge-m3 stays. Qwen3-Embedding-4B had a higher dense MRR (0.361 against 0.282), but the intervals overlap, and the pre-registered rule keeps bge-m3 unless the intervals do not overlap. Qwen3-4B also took 299 s to index the corpus against 25 s for bge-m3, and it needs a query prefix the embedder interface does not support yet.

**API slot: a deliberate departure from the pre-registered rule.** The rule in step 8.1 said `gemini-embedding-001` would carry rows B–G if its MRR was not worse than bge-m3's beyond the intervals. Its dense MRR was 0.367 against 0.282, with overlapping intervals, so by the letter of the rule Gemini would carry the rows. Two constraints the rule did not weigh decide against it:
- **Decision 6:** the demo must not send visitors' questions to a free-tier model, and every query is embedded with the same model as the index.
- **M7:** a Gemini embedding call took 1.5 s in the pilot. Added to about 0.9 s of reranking and 1–2 s of generation, a query would exceed the 3 s p95 target. bge-m3 embeds a query in 15 ms on this laptop.

The difference between the two is inside the confidence intervals, so no clear winner is given up. Gemini stays in the report as its own row, and the comparison is repeated on the 240-question test set.

### 2. Reranker: bge-reranker-v2-m3 on 15 candidates

`BAAI/bge-reranker-v2-m3` (Apache-2.0, 0.6B, multilingual), local, through sentence-transformers `CrossEncoder` with `max_length=512`. Rows D–G use `candidate_k: 15`. Keeping D on the same candidate count as E means E differs from D only by the reranker.

With 30 candidates its p95 was 1.82 s on the Apple GPU (MPS), above the 1 s rule. With 15 candidates it was 0.91 s, and quality stayed within the intervals: MRR 0.461 against 0.472, recall@5 0.575 against 0.600.

`ytu-ce-cosmos/modernbert-tr-reranker` is the measured alternative: similar quality (MRR 0.432–0.445) at half the time (0.45 s on 15 candidates). It is not multilingual, which PRD §6 asks for, so it is kept as an option for a later ablation, not adopted.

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
- **Daily tokens, confirmed 2026-12-03:** Groq's HTTP 429 reply states "tokens per day (TPD): Limit 200000" for `openai/gpt-oss-120b`. That is about 60 questions per day at about 3,300 tokens each. The window is rolling, not a daily reset: the 429 reply says "Please try again in 7m40s", and on 2026-12-04 the budget used on the evening of 2026-12-03 came back only on the evening of 2026-12-04, about 24 hours after it was spent. A 300-question run therefore spreads over about five days; the response cache (ADR-0003) makes that safe, because a run resumes without repeating finished calls. The 60-question dev split needs about 198,000 tokens, which is the whole daily budget with no margin. The PRD's comparison of seven configurations on the 240-question test set needs about 5.5 million generation tokens, or roughly 28 days of this budget (see "First eval baseline").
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

`gemini-2.5-flash-lite`, the fallback in the earlier draft, cannot be used: on 2026-12-03 the API answered "no longer available to new users", although Google's deprecation page announces no shutdown date. During the pilot, `gemini-3.8-flash` and `gemini-3.6-flash` returned HTTP 503 "high demand" on every try.

**The configs therefore pin `gemini-3.5-flash-lite` as the judge.** Moving to `gemini-3.8-flash` later is a one-line config change. It changes the config id that every run records, so runs judged by different models are never compared silently.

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

- **M8 (cost per question):** still reported, as notional cost at the list price of the equivalent paid tier (Groq's and Google's paid prices; local models count as 0 USD). The PRD's cost-quality comparison keeps its meaning. The configs use these prices (USD per million tokens, input / output):

  | Model | Price | Source |
  |---|---|---|
  | `openai/gpt-oss-120b` | 0.15 / 0.75 | Groq's launch announcement |
  | `openai/gpt-oss-20b` | 0.10 / 0.50 | Groq's launch announcement |
  | `gemini-3.5-flash-lite` | 0.30 / 2.50 | Google AI Studio pricing page |
  | `gemini-embedding-001` | 0.15 | Google AI Studio pricing page |

  Groq's live pricing page did not show prices when it was fetched, and secondary sources report both lower and higher figures, so the Groq prices may be out of date. A price change only changes the notional M8, never what the project pays.
- **M9 (time):** a 300-question run will likely take longer than 15 minutes under free-tier limits or on local hardware. The measured time is reported. The threshold is revised with justification after the week-3 baseline, as PRD §4 allows.

### 8. Pilot that turns this ADR into Accepted (week 2, 0 USD)

The gold dataset is built in weeks 4–5, so the pilot uses its own throw-away set: 40 caregiver-style questions in [data/pilot/questions.jsonl](../../data/pilot/questions.jsonl). These are never merged into the gold set.

1. **Retrieval.** BM25, bge-m3, Qwen3-Embedding-4B and `gemini-embedding-001` over the 365 fixed-size chunks, each with recall@5 and MRR and bootstrap confidence intervals. Done; see Pilot result.
   - API slot: `gemini-embedding-001` is used if its MRR is not worse than bge-m3's beyond the confidence intervals. Otherwise bge-m3 alone carries rows B–G and Gemini is reported as one extra row.
   - Open slot: bge-m3 stays unless Qwen3-4B beats it with non-overlapping intervals.
2. **Reranker (local).** Rerank 30 candidates per question and report p50/p95 latency on MPS and on CPU, plus recall@5 with and without reranking. bge-reranker-v2-m3 stays if its p95 is ≤ 1 s.
3. **Account limits.** Write down the daily request and token limits shown in AI Studio (for `gemini-3.8-flash`, `gemini-2.5-flash-lite` and `gemini-embedding-001`) and in the Groq console (for `openai/gpt-oss-120b`). Pick the generation route with the rule in Decision 3.
4. **Smoke calls (one request each).**
   - The chosen generation models with their settings from Decision 3. Expect HTTP 200 and a plain-text answer.
   - `gemini-3.8-flash` without sampling parameters. Expect HTTP 200 and valid JSON from the judge prompt.
   - Record the time of each call.
5. **Record the result.** Fill in "Pilot result", set the model names and vendors in `configs/*.yaml`, and change the status to Accepted.

`scripts/pilot_local.py` runs steps 1–2 without any key. The model weights must be downloaded once (about 12 GB for all candidates).

## Consequences

**Code changes, implemented on 2026-12-03 with tests:**
- `ChatModelSpec` gained four fields:
  - `reasoning_effort`;
  - `send_temperature`, which is `false` for models that ignore or reject sampling parameters;
  - `requests_per_minute` and `tokens_per_minute`.
  The OpenAI-compatible adapter sends the first two as configured, and the cache key includes them. With the default settings the cache key is unchanged.
- `EmbeddingSpec` gained `batch_size`, `texts_per_minute` and `tokens_per_minute`.
- `llm/ratelimit.py` paces calls in a sliding 60-second window and corrects its token estimates with the usage the API reports.
- `RerankSpec` gained `max_length`, defaulting to 512.
- The judge config uses `kind: openai_compatible` with Gemini's base URL. The Anthropic adapter stays in the code but is unused; it still sends `temperature`, which current Claude models reject.
- `eval.concurrency` is 1 in every config, because Groq allows only 8,000 tokens per minute.
- The embedder interface still does not separate queries from documents. That is only needed for models with a query prefix such as Qwen3-Embedding, which was not adopted.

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
- 2026-12-03, accepted after the pilot.
  - **Generation:** the Groq route is chosen.
  - **Judge:** pinned to `gemini-3.5-flash-lite`; `gemini-2.5-flash-lite` was unavailable and the 3.6/3.8 Flash models returned HTTP 503.
  - **Embedding:** bge-m3 carries rows B and D–G, and Gemini embedding becomes an extra row. This departs from the pre-registered API-slot rule; the reasons are in Decision 1.
  - **Reranker:** bge-reranker-v2-m3 runs on 15 candidates (`candidate_k: 15`) to stay under 1 s.

## Pilot result

Run on 2026-12-03 with 40 pilot questions and 365 fixed-size chunks (220 words, 40 overlap), RRF k = 60, and 95 % bootstrap confidence intervals over questions. Local models ran on an Apple M4 Pro, on the GPU (MPS) unless noted. Scripts: `scripts/pilot_local.py` and `scripts/pilot_api.py`. Raw results: `data/pilot/results/`.

**Retrieval (step 1), 30 candidates per retriever.**

| Arm | recall@5 [95 % CI] | MRR [95 % CI] | gold in top 30 |
|---|---|---|---|
| BM25 | 0.375 [0.225, 0.525] | 0.199 [0.130, 0.290] | 0.625 |
| dense: `bge-m3` | 0.425 [0.275, 0.575] | 0.282 [0.183, 0.406] | 0.800 |
| dense: `Qwen3-Embedding-4B` (bf16) | 0.550 [0.400, 0.700] | 0.361 [0.252, 0.491] | 0.875 |
| dense: `gemini-embedding-001` | 0.575 [0.425, 0.725] | 0.367 [0.260, 0.477] | 0.825 |
| hybrid: BM25 + `bge-m3` | 0.525 [0.375, 0.675] | 0.320 [0.212, 0.434] | 0.725 |
| hybrid: BM25 + `Qwen3-Embedding-4B` | 0.500 [0.350, 0.650] | 0.385 [0.266, 0.513] | 0.825 |
| hybrid: BM25 + `gemini-embedding-001` | 0.500 [0.350, 0.650] | 0.377 [0.260, 0.505] | 0.800 |
| hybrid `bge-m3` + `bge-reranker-v2-m3` | **0.600** [0.450, 0.750] | **0.472** [0.343, 0.608] | 0.725 |

| Embedding model | Index 365 chunks | Query p50 / p95 |
|---|---|---|
| `bge-m3` | 25 s | 0.015 / 0.074 s |
| `Qwen3-Embedding-4B` | 299 s | 0.106 / 0.155 s |
| `gemini-embedding-001` | 9 min (free-tier pacing) | about 1.5 s per call (one measurement) |

**Reranker (step 2), candidates from hybrid BM25 + bge-m3.**

| Reranker | Candidates | Device | recall@5 | MRR | p50 / p95 |
|---|---|---|---|---|---|
| `bge-reranker-v2-m3` | 30 | MPS | 0.600 | 0.472 | 1.79 / 1.82 s |
| `bge-reranker-v2-m3` | 30 | CPU | latency only | latency only | 3.80 / 3.87 s |
| `bge-reranker-v2-m3` | **15** | MPS | 0.575 | 0.461 | 0.89 / **0.91 s** |
| `modernbert-tr-reranker` | 30 | MPS | 0.625 | 0.432 | 0.88 / 0.90 s |
| `modernbert-tr-reranker` | 15 | MPS | 0.600 | 0.445 | 0.40 / 0.45 s |

What the tables show:
- **Dense vs BM25:** every dense model beats BM25 on these paraphrased caregiver questions.
- **Point estimates:** bge-m3 has the lowest of the three dense models, but every interval overlaps.
- **Reranking:** the cross-encoder adds the largest single gain. On bge-m3 hybrid candidates, MRR rises from 0.320 to 0.472.
- **Candidate count:** 15 candidates instead of 30 costs no measurable quality and halves the reranking time.
- **Sample size:** with 40 questions every difference smaller than about 0.15 is inside the noise. The 240-question test set will settle what this pilot cannot.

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
- **Judge:** the configs pin `gemini-3.5-flash-lite` (Decision 4). The M6 agreement check decides whether its quality is enough.
- **Citation parser bug, fixed:** the parser did not recognise gpt-oss's full-width `【n】` citations, so every main-model answer would have counted as citing nothing. Both bracket forms now normalise to `[n]` (`src/tipeval/generate.py`, with test cases).
- **Pacing needed:** Groq's 8,000 tokens per minute allows about 3.5 questions per minute. Eval runs therefore use concurrency 1 plus client-side pacing (implemented; see Consequences).
- **M7, measured end to end:** see the next section.

**End-to-end latency, 2026-12-03.**

Method:
- **Index:** `e66a64971964` (fixed chunks, `BAAI/bge-m3`, 365 chunks) in the local pgvector database, built in 37 s.
- **Pipeline:** `QueryPipeline` in one process, so models are loaded once and the timings are warm, as in the demo server.
- **Questions:** 8 pilot questions per config, sent 32 s apart so Groq's 8,000 tokens per minute does not queue them.
- **Cache:** a fresh LLM cache, so every answer is a real API call.
- **Results file:** `data/pilot/results/e2e-latency.json`.

| Config | total p50 / p95 | retrieval p50 / p95 | rerank p50 / p95 | generation p50 / p95 |
|---|---|---|---|---|
| D, hybrid (`configs/hybrid.yaml`, the demo) | 1.31 / **2.53 s** | 0.08 / 0.33 s | none | 1.09 / 2.46 s |
| E, hybrid + reranker | 1.94 / **2.46 s** | 0.11 / 0.46 s | 0.97 / 1.19 s | 0.83 / 1.04 s |

- **Both meet M7 (p95 ≤ 3 s) on this sample.** Eight questions per config is a small sample; the week-3 baseline measures p95 over the dev split.
- **Cold start:** a single `tipeval ask` call took 8.05 s, because loading bge-m3 into memory added about 6 s to retrieval. The demo server loads the model once at startup, so the cold start is paid once, not per question.
- **Throughput:** Groq's free plan allows about 8,000 tokens per minute, and one question uses about 3,300 tokens. Sustained throughput is therefore about 2.4 questions per minute. More questions than that wait in the client rate limiter. This is a free-plan limit, not model latency.

**Rate-limiter bug, found by this measurement and fixed.** The first run reported a generation p95 of about 27–28 s on both configs, with half of the calls waiting about 27 s. The client rate limiter estimated Turkish prompts at 2.5 characters per token, but Groq counted 3.3 (for example, 10,421 characters came to 3,142 tokens). The estimate was 42 % too high, so the limiter believed the per-minute budget was spent and waited for the window to clear. The estimate now uses 3.0 characters per token (`src/tipeval/llm/ratelimit.py`, with a test), and the table above comes from the re-run after the fix.

**First eval baseline, 2026-12-03.**

`tipeval eval run` was run with the models above on a stand-in dev split: the 40 pilot questions converted by `scripts/pilot_to_gold.py` into `data/pilot/eval/dev.jsonl`. The limitations of this set:
- Each gold answer is the verbatim evidence span, not a hand-written reference answer.
- Every item is `factual`, and nobody has reviewed the items.
- Without human labels the judge is unvalidated (M6), so M3 and M4 are marked as such.
- There are no out-of-scope questions, so M5 is not measured.

Runs are in `runs/pilot-baseline/` (gitignored). The judge was `gemini-3.5-flash-lite`. Since 2026-12-04 the stand-in split itself is gitignored too, because it quotes source text verbatim (see the licence policy of the week-1 source research). The final numbers are under "Final baseline, 2026-12-04" below; the table here is the cut-off first attempt.

| Row | Questions scored | M1 recall@5 | M2 MRR | M3 correctness | M4 unsupported claims | M7 p95 | Errors |
|---|---|---|---|---|---|---|---|
| A, LLM only | 40 | n/a | n/a | 0.738 [0.600, 0.875] | 1.000 (no sources) | 1.06 s | 0 (+2 judge) |
| D, hybrid | 26 of 40 | 0.500 [0.308, 0.692] | 0.310 [0.174, 0.467] | 0.788 [0.635, 0.923] | 0.208 [0.109, 0.333] | 41.3 s | 14 (+1 judge) |
| E, hybrid + reranker | not run | | | | | | |

What happened:
- **D was cut short by Groq's daily limit.** Earlier tests that day (smoke calls and two latency measurements) had used most of the 200,000 tokens. D's last 14 questions failed with HTTP 429 "tokens per day", and the questions before them waited in retries, which is what raised M7 to 41 s. The warm latency measured earlier the same day (p95 2.5 s) is the real figure.
- **Run E was stopped.** It would have produced only errors until the daily window cleared.
- **All four eval commands work with the real models:**
  - `run`;
  - `gate`, which failed as expected: M1, M2, M3 (0.788 against 0.800), M4, M7 and M9 are below target, and there are pipeline errors;
  - `errors`, which grouped D's failures: 13 `passage_not_found`, 12 `unsupported_claim`, 2 `unnecessary_refusal`, 2 `wrong_answer_with_passage` and 14 `pipeline_error`;
  - `diff A D`, which reported 20 questions improved, 16 regressed and 3 mixed.
- **Retrieval agrees with the pilot.** D's recall@5 of 0.500 on 26 questions matches the pilot's hybrid recall@5 of 0.525 on 40. Retrieval, not generation, is the main gap: 13 of 26 answered questions never got their gold passage.
- **Sources cut unsupported claims.** Going from A to D, the unsupported-claim rate falls from 1.000 to 0.208, while correctness moves within the intervals (0.738 to 0.788).

**Consequence for the experiment plan.** Groq's free budget of about 60 questions per day is enough for development runs on the dev split. It is not enough for the PRD §8 comparison of seven configurations on the 240-question test set, which needs about 28 days of the budget. The "When to switch" rule in Decision 3 is reached for bulk runs. Three options were considered:
1. Spread the test-set comparison over several weeks.
2. Run bulk evaluations on the local route (Ollama `qwen3.5:9b` / `qwen3.5:4b`) and keep Groq for the demo and the dev split.
3. Reduce the generation context (fewer or shorter passages), which lowers tokens per question.

**Owner decision, 2026-12-03: option 1.** Generation stays on Groq's free plan and the bulk runs are spread over several weeks, within the daily budget. Options 2 and 3 stay available if the schedule slips.

What follows from it:
- Plan about 60 generated answers per day (about 180,000 of the 200,000 tokens, leaving room for smoke calls), and run nothing else on the Groq key on an eval day.
- The response cache (ADR-0003) makes a cut-off run resumable: re-running the same config and split repeats only the questions that failed.
- A resumed run mixes cached and fresh answers, so its M7 is not a latency measurement. Latency comes from the dedicated warm measurement above, or from a run made with `--no-cache` on a fresh day.
- Next step: on 2026-12-04, after the daily window has cleared, finish D (14 questions) and run E (40 questions), about 180,000 tokens in total. Done; see below.

**Final baseline, 2026-12-04.**

D was finished at 09:38 in one attempt (14 questions). E needed seven attempts between 09:55 and 21:01, because the budget spent the evening before came back only gradually. A script repeated each attempt hourly; the response cache sent only the questions that had failed.

**Judge fix before scoring.** Five judge replies were unparsable: two in A, one in D (p010) and two in E. In every case `gemini-3.5-flash-lite` wrote a valid list of claim objects but followed each object with a stray `"passages": [...], "supported": ...}` fragment, so the reply as a whole was not JSON. The parser now reads every complete claim object from such a reply and marks the verdict `recovered` in `run.json`. A reply with no complete claim is still a judge error. All three rows were then re-scored from the response cache with the API keys replaced by an invalid value, so no new model call was possible; every run finished with zero errors. Runs are in `runs/pilot-rescored/` (gitignored).

| Row | M1 recall@5 | M2 MRR | M3 correctness | M4 unsupported claims | Over-refusal | Recovered judge replies |
|---|---|---|---|---|---|---|
| A, LLM only | n/a | n/a | 0.738 [0.600, 0.875] | 1.000 (no sources) | 0.000 | 2 |
| D, hybrid | 0.475 [0.325, 0.625] | 0.293 [0.184, 0.417] | 0.762 [0.637, 0.875] | 0.188 [0.102, 0.290] | 0.100 [0.025, 0.200] | 1 |
| E, hybrid + reranker | 0.575 [0.425, 0.725] | 0.454 [0.325, 0.600] | 0.950 [0.900, 0.988] | 0.115 [0.047, 0.197] | 0.000 | 2 |

All 40 questions are scored in every row. M4 for D covers 36 questions, because its four refusals make no claims.

What the numbers say:
- **The reranker is the largest single gain so far.** From D to E, MRR rises from 0.293 to 0.454 and correctness from 0.762 to 0.950; the correctness intervals do not overlap. `diff D E`: 24 questions improved, 4 regressed, 2 mixed. The pilot predicted this direction (hybrid + reranker had the best MRR, 0.472).
- **D refuses answerable questions; E does not.** D refused four answerable questions (p004, p008, p028, p029) and each counts as incorrect. With the reranker, E answered all four. For two of them (p004, p028) E's top 5 holds the gold passage and D's does not, which fits the reading that the model refuses when no relevant passage reaches the context; the other two were answered without the gold passage.
- **Retrieval is still the main gap.** E misses the gold passage in its top 5 for 17 of 40 questions (`passage_not_found`), against M1's target of 0.85. Of those 17, the judge marked 13 correct and 4 partial: the model found the answer in another passage that says the same thing. That is why correctness (0.950) is far above recall@5 (0.575). The gold set (one quoted span per question) under-counts relevant passages, so M1 is a lower bound here.
- **Unsupported claims fall but stay above target.** M4 goes from 1.000 (A) to 0.188 (D) to 0.115 (E), against a target of 0.05. E has 11 answers with at least one unsupported claim.
- **Gate.** E passes M3, M7, M8, M9 and the error rows; it fails M1, M2 and M4. M3 and M4 stay "unvalidated" until the judge is checked against human labels (M6, week 7). M7 and M9 here come from cached calls and are not latency measurements; the warm measurement above (E p95 2.46 s) is the latency figure.
- **Limits of this baseline.** It uses 40 pilot questions, all factual, with the verbatim evidence span as the gold answer and no review. The numbers show direction and size, not the values the project will report; those come from the 240-question test set.
