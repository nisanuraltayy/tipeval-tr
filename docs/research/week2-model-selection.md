# Week 2: Model and embedding options

Question: which embedding model, reranker, generation models and judge model should TıpEval-TR use? The PRD (§6) leaves the names empty on purpose and asks for the choice to be made in week 2 from current options and recorded in an ADR. This note collects the evidence; the decision is in [ADR-0005](../adr/0005-model-and-embedding-selection.md).

Date: 2026-11-30. Prices and model ids change quickly; every number below was read on the cited page on this date unless marked otherwise.

## Summary

> **Revised the same day:** the API budget became 0 USD. The paid generation, API-embedding and judge picks below are replaced by free ones; see [Zero-cost revision](#zero-cost-revision-2026-11-30) and ADR-0005. The open embedding and reranker picks are unchanged.

- **Embedding (open): `BAAI/bge-m3`.** On the Turkish embedding benchmark TR-TEB (LREC 2026) its retrieval score is 59.30, against 59.62 for Qwen3-Embedding-8B, a model 13× its size [1]. MIT license, 8,192-token context, no query prefix [3]. *(high confidence)*
- **Embedding (API): `text-embedding-3-large`, to be confirmed by a pilot against `gemini-embedding-001`.** No Turkish benchmark covers any API embedding model, so the API pick rests on price and access, not on Turkish evidence [9][11]. *(low confidence on quality; high on cost)*
- **Reranker: `BAAI/bge-reranker-v2-m3`.** Apache-2.0, loads in `CrossEncoder` without custom code [13]. `Qwen/Qwen3-Reranker-0.6B` reports better multilingual numbers but is a causal LM wrapped as a reranker [17]. No reranker has published Turkish medical results. *(medium confidence)*
- **Generation: `gpt-6.1-terra` (rows A–F) and `gpt-6-luna` (row G), both OpenAI, both with `reasoning_effort: "none"`.** About 0.0045 and 0.00045 USD per question [20]. Turkish quality is not published for either model; it will be measured by this project's own eval. *(medium confidence)*
- **Judge: `claude-haiku-5-5` (Anthropic).** 0.10 / 0.50 USD per million input/output tokens, about 0.30 USD per 300-question run [27]. It satisfies ADR-0004 (a different vendor from generation). The stronger `claude-sonnet-5-5` would cost about 6 USD per run, which on its own breaks M9 (≤ 5 USD per run). *(high confidence on cost; quality is gated by M6)*
- **Two code conflicts found:**
  - **The judge adapter would fail on every call.** It sends `temperature: 0.0`, and current Claude models reject any non-default sampling value with HTTP 400 [27].
  - **The generation adapter sends no `reasoning_effort`.** On GPT-6 models the default effort is `medium`, and third-party sources say temperature is accepted only at `none` [21][22].

  The ADR records how both are resolved.

## Constraints that shape the choice

| Constraint | Source | Effect |
|---|---|---|
| One open multilingual embedding model and one API model, chosen by experiment | PRD §6 | Two embedding candidates, both indexed |
| Reranker is a multilingual cross-encoder | PRD §6 | Rules out API rerankers for the main rows |
| At least two LLM providers, one small and cheap | PRD §6, FR-10 | Main and small generation model |
| Judge vendor ≠ generation vendor | ADR-0004 | Generation must not be Anthropic if the judge is |
| Temperature 0, versioned prompts | ADR-0002 | Rules out models that force temperature 1 |
| ≤ 0.01 USD per question (M8); one 300-question run ≤ 15 min and ≤ 5 USD including the judge (M9); p95 ≤ 3 s (M7) | PRD §4 | Prices and latency matter per call |
| 100 USD for the whole project | PRD §9 | Re-runs must stay cheap; the cache (ADR-0003) helps |
| Local hardware: Apple M4 Pro, 24 GB | this machine | Open models up to ~4B parameters run comfortably |
| pgvector with exact search and no fixed dimension | `migrations/0001_init.sql` | Any embedding dimension works; no 2,000-dim HNSW limit applies |

**Measured corpus size** (the 15 indexable week-1 sources, parsed and chunked with the project's own code): 365 fixed-size chunks, 79,103 words, 612,358 characters. Heading-based chunking gives 357 chunks of 192 words on average. At roughly 2–2.5 tokens per Turkish word (an estimate), the corpus is about 0.2 million tokens.

## Embedding models

### Turkish evidence

TR-TEB [1] compares 45 open models on Turkish across five task types. Its retrieval task mixes native Turkish sets with machine-translated BEIR sets, some of them biomedical (TREC-COVID, NFCorpus, SciFact). Retrieval scores from Table 4:

| Model | Parameters | TR-TEB retrieval | TR-TEB mean (task type) |
|---|---|---|---|
| Qwen3-Embedding-8B | 7.6B | 59.62 | 64.58 |
| **bge-m3** | 568M | **59.30** | 63.76 |
| multilingual-e5-large | 560M | 58.57 | 62.61 |
| jina-embeddings-v3 | 572M | 57.90 | 64.18 |
| Qwen3-Embedding-4B | 4.0B | 57.88 | 63.72 |
| snowflake-arctic-embed-l-v2.0 | 568M | 56.78 | 61.06 |
| gte-multilingual-base | 305M | 55.44 | 62.87 |
| embeddinggemma-300m | 303M | 51.53 | 48.48 |
| Qwen3-Embedding-0.6B | 596M | 50.81 | 59.13 |

Caveats: the authors capped Qwen3-4B/8B at 4,096 tokens of context. TR-TEB covers open models only. `multilingual-e5-large-instruct` was not tested. No benchmark of native Turkish medical or nursing retrieval was found.

Other Turkish work exists but gives no head-to-head comparison usable here. TR-MTEB (Findings of EMNLP 2025) could not be read (its PDF returned 404) [2]. TurkColBERT reports two Turkish fine-tunes only (turkish-e5-large, TurkEmbed4Retrieval), with no comparison to bge-m3 or Qwen3 [8].

### Candidates

| Model | License | Dimension | Max tokens | Query/document prefix | Notes | Sources |
|---|---|---|---|---|---|---|
| `BAAI/bge-m3` | MIT | 1024 | 8,192 | none | best size/quality trade-off in TR-TEB | [1][3] |
| `Qwen/Qwen3-Embedding-4B` | Apache-2.0 | 2560 (MRL) | 32K | query: `Instruct: {task}\nQuery:{query}`; documents: none | about 8 GB in bf16 (estimate) | [1][4] |
| `intfloat/multilingual-e5-large` | MIT (UNVERIFIED) | 1024 | 512 | `query: ` / `passage: ` (UNVERIFIED) | 220-word chunks may come close to the 512-token limit | [1] |
| `google/embeddinggemma-300m` | Gemma Terms of Use | 768 (MRL) | 2,048 | `task: search result \| query: …` / `title: … \| text: …` | 8 points below bge-m3 on TR-TEB retrieval; no float16 | [1][5] |
| `jinaai/jina-embeddings-v3` | CC BY-NC 4.0 | 1024 | 8,194 | task adapters | non-commercial; below bge-m3 | [1][7] |
| OpenAI `text-embedding-3-small` | API | 1536 (UNVERIFIED) | 8,191 (UNVERIFIED) | none | 0.02 USD/M tokens; native `/embeddings` | [9][10] |
| OpenAI `text-embedding-3-large` | API | 3072, `dimensions` parameter (UNVERIFIED) | 8,191 (UNVERIFIED) | none | 0.13 USD/M; OpenAI's "most capable embedding model" | [9][10] |
| Google `gemini-embedding-001` | API | UNVERIFIED | UNVERIFIED | UNVERIFIED | 0.15 USD/M (batch 0.075); OpenAI-compatible endpoint documented | [11][12] |
| Voyage `voyage-4` / `voyage-4-large` | API | UNVERIFIED | UNVERIFIED | UNVERIFIED | 0.06 / 0.12 USD/M, 200M free tokens; no native OpenAI-compatible endpoint (UNVERIFIED) | [6] |

**Cost of embedding the corpus once** (0.2M tokens): text-embedding-3-small 0.004 USD, text-embedding-3-large 0.026 USD, gemini-embedding-001 0.03 USD. Even a hundred re-indexes stay under 3 USD, so price does not decide the embedding choice.

**Privacy note:** Google's free tier may use submitted data under its terms (UNVERIFIED). The corpus is published journal text, not patient data, but the paid tier is the safer default.

## Rerankers

| Model | License | Parameters | Loads in `CrossEncoder` | Multilingual evidence | Sources |
|---|---|---|---|---|---|
| `BAAI/bge-reranker-v2-m3` | Apache-2.0 | 0.6B | yes, no custom code | MMTEB-R 58.36, MLDR 59.51 (as reported on the Qwen3 card) | [13][17] |
| `Qwen/Qwen3-Reranker-0.6B` | Apache-2.0 | 0.6B | the card says yes; it is a causal LM, scores need a sigmoid, and the prompt template must match the card | MMTEB-R 66.36, MLDR 67.28 (Qwen's own table) | [17][18] |
| `Alibaba-NLP/gte-multilingual-reranker-base` | Apache-2.0 | ~306M | yes; older transformers need a revision pin + `trust_remote_code` | MMTEB-R 59.44, MLDR 66.33 (Qwen card) | [15][17] |
| `ytu-ce-cosmos/modernbert-tr-reranker` | Apache-2.0 | ~150M | yes | Turkish only: +9.20 NDCG@10 over a first-stage retriever on Turkish MTEB reranking; no head-to-head with other rerankers | [19] |
| `jinaai/jina-reranker-v2-base-multilingual` | CC BY-NC 4.0 | 278M | needs `trust_remote_code`; flash attention by default | MMTEB-R 63.73 (Qwen card) | [14] |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Apache-2.0 | 0.1B | yes | trained on mMARCO, which has no Turkish | [16] |

API rerankers (Cohere, Voyage, Jina) cost from 0.02 USD per million tokens (Voyage rerank-2.5-lite) to about 2 USD per thousand searches (Cohere, third-party figure) [6]. The PRD asks for a cross-encoder, so they are reference points only.

Two practical points:
- No latency for reranking 30 Turkish passages on Apple silicon was found. It must be measured.
- A 220-word Turkish chunk is probably 350–500 tokens (estimate), so `max_length` should be set to 512 explicitly rather than left to the library default.

## Generation models

Assumption: 3,000 input tokens (5 passages plus the prompt; the measured corpus gives about 1,085 words for 5 chunks) and 300 output tokens per question. Standard prices, no cache, no batch.

| Model (vendor) | Input / output USD per M | USD per question | USD per 300-question run | Temperature 0 | Sources |
|---|---|---|---|---|---|
| `gpt-6.1-terra` (OpenAI) | 1.00 / 5.00 | 0.0045 | 1.35 | reported to work only with `reasoning_effort: "none"` (third-party) | [20][21][22] |
| `gpt-6-luna` (OpenAI) | 0.10 / 0.50 | 0.00045 | 0.135 | same as terra (third-party) | [20][21][22] |
| `gpt-4.1-mini` (OpenAI) | 0.40 / 1.60 | 0.00168 | 0.50 | yes, not a reasoning model | [20] |
| `gpt-4o-mini` (OpenAI) | 0.15 / 0.60 | 0.00063 | 0.19 | yes, not a reasoning model | [20] |
| `gpt-5-mini` / `gpt-5-nano` (OpenAI) | 0.25 / 2.00, 0.05 / 0.40 | 0.00135 / 0.00027 | 0.41 / 0.08 | **no, only temperature 1** | [20][23] |
| `gemini-3.8-flash` (Google) | 0.75 / 3.75 (doubles on 2027-01-01) | 0.0034 + thinking tokens | 1.01 | **no: thinking cannot be turned off; Google recommends temperature 1.0** | [11][24] |
| `gemini-3.1-flash-lite` (Google) | 0.25 / 1.50 | 0.0012 + thinking tokens | 0.36 | **no**, same as above | [11][24] |
| `gemini-2.5-flash-lite` (Google) | 0.10 / 0.40 | 0.00042 | 0.13 | yes, thinking can be disabled; its sibling `gemini-2.5-flash` is retired on 2026-12-01 | [11] |
| `mistral-small-2603` (Mistral) | 0.15 / 0.60 | 0.00063 | 0.19 | reasoning-off switch UNVERIFIED | [25] |
| `gemma4:12b`, `qwen3.5:9b` (local, Ollama) | 0 | 0 | 0 | yes for Gemma (UNVERIFIED); Qwen3.5 thinking must be disabled | [26] |

**Turkish quality evidence:** none for any API model. TurkBench and Cetvel evaluate open models only and have no medical QA subtask; Cetvel finds that Turkish-tuned models generally underperform general multilingual ones [28][29]. Turkish answer quality therefore has to come from this project's own eval, which is the point of the project.

**Latency:** no vendor publishes TTFT for these models. M7 (p95 ≤ 3 s) is plausible for the API models with reasoning off and about 300 output tokens. It is probably out of reach for a local 9–12B model that must prefill 3,000 tokens on a laptop GPU. Both are UNVERIFIED and must be measured.

**Determinism:** temperature 0 does not make any of these APIs fully deterministic, and none of the fetched pages document a `seed`. Repeated runs are made identical by the response cache (ADR-0003), not by the provider. Run-to-run agreement on fresh calls should be reported once.

## Judge model

The judge must come from a different vendor than generation (ADR-0004). With OpenAI generation, the judge is Anthropic, which the code already assumes (`kind: anthropic`).

Two judge calls per question (correctness and faithfulness), about 3,500 input tokens and 300 output tokens each, so 600 calls per 300-question run:

| Model | Input / output USD per M | USD per run | Fits M9 (≤ 5 USD with generation)? |
|---|---|---|---|
| `claude-haiku-5-5` | 0.10 / 0.50 (prompts up to 100K tokens) | 0.30 | yes: 1.65 USD with terra |
| `claude-sonnet-5-5` | 2.00 / 10.00 | 6.00 | **no**, the judge alone exceeds 5 USD |
| `claude-opus-5-5` | 4.00 / 20.00 | 12.00 | **no** |

Source: Anthropic's model and pricing table, as cached in Anthropic's own API skill on 2026-11-03 [27].

**Sampling parameters:** on current Claude models, sampling parameters (`temperature`, `top_p`, `top_k`) are removed or reject non-default values with HTTP 400 [27]. The project's Anthropic adapter (`src/tipeval/llm/anthropic.py`) sends `temperature: 0.0` and `ExperimentConfig` requires it, so every judge call would fail today. On Haiku 5.5, thinking can be disabled (allowed at effort `high` or below), which keeps judge output short and its cost predictable [27].

## Zero-cost revision (2026-11-30)

The owner set the API budget to 0 USD, so the paid picks above were replaced (ADR-0005, revision history). The free options as of 2026-11-30:

| Service | Free offer | Limits | Data use | Sources |
|---|---|---|---|---|
| Google Gemini API, free tier | No card. Free text models include `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` and `gemini-2.5-flash-lite`; also `gemini-embedding-001` and `gemini-embedding-2` | Per project, shown only in AI Studio after sign-in; no public numbers | "Google uses the content you submit … and any generated responses to provide, improve, and develop Google products"; human reviewers may read it | [30][31][32] |
| Groq, free plan | `openai/gpt-oss-120b`, `openai/gpt-oss-20b` and others; OpenAI-compatible at `https://api.groq.com/openai/v1` | About 30 requests/min, 1,000 requests/day, 8,000 tokens/min and 200,000 tokens/day per model (third-party figures, UNVERIFIED) | "By default, Groq does not retain customer data for inference requests"; Zero Data Retention can be switched on | [33][34][35] |
| Mistral | Free mode "doesn't include API access. Creating API keys and using the API require billing activation" | none | none | [36] |
| OpenRouter, free models | `:free` model variants | 20 requests/min; 50 requests/day (1,000 after buying 10 credits) | none | [37] |
| Ollama (local) | `qwen3.5:9b`; `qwen3.5:4b` (3.4 GB, Q4_K_M) | none, but limited by local hardware | nothing leaves the machine | [38] |

What these facts mean for the models:
- **Gemini 3.6+ and 4 ignore `temperature`**, and Google says they will return HTTP 400 for it in a future release.
- **Gemini 3 and 4 cannot turn reasoning off.** Only Gemini 2.5 models accept `reasoning_effort: "none"`. For `gemini-3.8-flash`, `low` is the lowest documented level [31].
- **Gemini model lifetimes:** `gemini-2.5-flash` shuts down on 2026-12-01. No shutdown date is announced for `gemini-2.5-flash-lite`. `gemini-embedding-001` shuts down on 2028-05-14 [31].
- **Observed on 2026-12-03, contradicting the docs:** a new account's call to `gemini-2.5-flash-lite` returned HTTP 404 "no longer available to new users". `gemini-3.8-flash` and `gemini-3.6-flash` returned HTTP 503 "high demand" on every try. `gemini-3.5-flash-lite` answered. Free-tier embedding limits seen in HTTP 429 replies: 100 texts per minute and 30,000 tokens per minute. Details in ADR-0005, "Pilot result".
- **Groq daily budget:** at about 3,300 tokens per question, 200,000 tokens/day would cover only about 55 questions per day. A 300-question run would then take about six days. This is why ADR-0005 keeps a local route.

## UNVERIFIED

- That `gpt-6.1-terra` and `gpt-6-luna` accept `temperature: 0` with `reasoning_effort: "none"` (third-party sources only), and whether they accept the `max_tokens` field the adapter sends or need `max_completion_tokens`.
- Turkish answer quality of every API generation model.
- Latency of every model, local and API.
- The OpenAI embedding dimensions and token limits; the Gemini embedding dimensions and limits; free-tier data use at Google.
- TR-MTEB per-model scores (PDF unavailable); per-dataset TR-TEB medical retrieval scores (only the averages were extracted).
- Reranker latency for 30 pairs on an M4 Pro; bge-reranker-v2-m3's exact maximum length.
- The Turkish tokens-per-word ratio, and every memory and speed estimate above.
- The Claude sampling-parameter behaviour comes from Anthropic's documentation snapshot of 2026-11-03, not from a live call.

## Sources

[1] Arslan et al., "TR-TEB: Turkish Text Embedding Benchmark", LREC 2026. https://aclanthology.org/2026.lrec-1.862/ and https://aclanthology.org/2026.lrec-1.862.pdf
[2] Baysan & Güngör, "TR-MTEB", Findings of EMNLP 2025 (PDF not reachable). https://preview.aclanthology.org/author-page-yu-wang-polytechnic/2025.findings-emnlp.471.pdf
[3] https://huggingface.co/BAAI/bge-m3
[4] https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
[5] https://huggingface.co/google/embeddinggemma-300m
[6] https://docs.voyageai.com/docs/pricing ; https://cohere.com/pricing ; https://docs.cohere.com/docs/rerank ; https://jina.ai/reranker/
[7] https://huggingface.co/jinaai/jina-embeddings-v3
[8] TurkColBERT, arXiv 2511.16528. https://arxiv.org/html/2511.16528v1
[9] https://developers.openai.com/api/docs/models/text-embedding-3-large
[10] https://developers.openai.com/api/docs/pricing
[11] https://aistudio.google.com/docs/pricing
[12] https://aistudio.google.com/docs/openai
[13] https://huggingface.co/BAAI/bge-reranker-v2-m3
[14] https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual
[15] https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base
[16] https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 ; https://huggingface.co/datasets/unicamp-dl/mmarco
[17] https://huggingface.co/Qwen/Qwen3-Reranker-0.6B
[18] https://huggingface.co/cross-encoder-testing/Qwen3-Reranker-0.6B-seq-cls-STv54
[19] https://huggingface.co/ytu-ce-cosmos/modernbert-tr-reranker
[20] https://developers.openai.com/api/docs/pricing ; https://developers.openai.com/api/docs/models
[21] https://developers.openai.com/api/docs/models/gpt-6.1-terra ; https://developers.openai.com/api/docs/models/gpt-6-luna ; https://developers.openai.com/api/docs/guides/latest-model ; https://developers.openai.com/api/docs/guides/reasoning
[22] https://openrouter.ai/docs/cookbook/evaluate-and-optimize/model-migrations/gpt-6 ; https://docs.litellm.ai/blog/gpt_6_sol_luna (secondary)
[23] https://community.openai.com/t/temperature-in-gpt-5-models/1337133
[24] https://ai.google.dev/gemini-api/docs/gemini-3
[25] https://mistral.ai/pricing ; https://docs.mistral.ai/models/model-cards/mistral-small-4-0-26-03
[26] https://ollama.com/library/gemma4 ; https://ollama.com/library/qwen3.5
[27] Anthropic, Claude models, pricing and sampling-parameter rules (Claude API documentation, snapshot of 2026-11-03). https://platform.claude.com/docs/en/about-claude/models/overview ; https://platform.claude.com/docs/en/about-claude/pricing
[28] TurkBench, arXiv 2601.07020. https://arxiv.org/html/2601.07020v2
[29] Cetvel, EACL 2026. https://aclanthology.org/2026.eacl-long.46
[30] https://aistudio.google.com/docs/pricing ; https://aistudio.google.com/docs/rate-limits ; https://aistudio.google.com/docs/api-key
[31] https://aistudio.google.com/docs/openai ; https://aistudio.google.com/docs/thinking ; https://aistudio.google.com/docs/troubleshooting.md.txt ; https://aistudio.google.com/docs/deprecations
[32] https://aistudio.google.com/docs/terms
[33] https://console.groq.com/docs/openai ; https://console.groq.com/docs/model/openai/gpt-oss-120b
[34] https://console.groq.com/docs/your-data
[35] https://console.groq.com/docs/rate-limits (official page; the per-model free numbers come from third-party summaries such as https://fireplexity.org/groq-free-tier/)
[36] https://docs.mistral.ai/admin/billing-usage/usage-limits
[37] https://openrouter.ai/docs/limits
[38] https://ollama.com/library/qwen3.5:4b ; https://ollama.com/library/qwen3.5:9b
