# TıpEval-TR

A Turkish retrieval-augmented question-answering system for **pressure injury (bası yarası) prevention and care**, and the open, hand-written **evaluation harness** that measures it.

The harness and the dataset are the product. The chatbot is the thing being measured. Every change to the system (model, prompt, chunking, retrieval) gets a number: did quality go up or down, and at what latency and cost?

> **Not a medical device. Not medical advice.** The system does not diagnose, does not give medication doses, and directs emergency signs to a health facility. It is a research and engineering demo built only from publicly licensed sources. No patient data is used.

## Architecture

Three pipelines, one shared query path:

```
data pipeline    sources.yaml → parse (PDF/HTML) → chunk (fixed | heading) → versioned index (Postgres + pgvector)
query pipeline   question → guardrail → retrieval (dense | BM25 | hybrid RRF [+ rerank]) → cited answer
eval pipeline    gold set → query pipeline (same function the demo serves) → metrics → run.json → report / CI gate
```

- No orchestration or eval framework ([ADR-0001](docs/adr/0001-no-orchestration-framework.md)). Every metric is computed in `src/tipeval/eval/metrics.py`.
- Every LLM call that accepts it runs at temperature 0, uses versioned prompt files ([ADR-0002](docs/adr/0002-deterministic-llm-calls.md)), and is cached by request digest ([ADR-0003](docs/adr/0003-llm-response-cache.md)).
- Models are chosen in [ADR-0005](docs/adr/0005-model-and-embedding-selection.md), and every API runs on a free tier:
  - generation: `gpt-oss-120b` and `gpt-oss-20b` on Groq;
  - judge: `gemini-3.5-flash-lite`;
  - embedding: `bge-m3`, local;
  - reranker: `bge-reranker-v2-m3`, local.
- The judge model comes from a different vendor than the generation model ([ADR-0004](docs/adr/0004-judge-from-different-vendor.md)).

## Quick start

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker.

```bash
uv sync
cp .env.example .env              # add a free Groq key and a free Google AI Studio key
docker compose up -d db           # Postgres 16 + pgvector
uv run tipeval db migrate
uv run tipeval sources validate   # checks data/sources/sources.yaml against data/raw/
uv run tipeval index build --config configs/hybrid.yaml
uv run tipeval ask --config configs/hybrid.yaml "Yatan hastada pozisyon ne sıklıkla değiştirilmeli?"
uv run tipeval serve --config configs/hybrid.yaml   # web demo on http://localhost:8000
```

`docker compose up` starts the database and the API together.

Hosted database: set `DATABASE_URL` to a Supabase direct connection string; `tipeval db migrate` enables pgvector and creates the schema.

## Evaluation

```bash
uv run tipeval eval run --config configs/hybrid.yaml --split dev     # writes runs/<timestamp>-<config_id>/run.json
uv run tipeval eval diff runs/<A> runs/<B> --out report.html          # metric deltas with 95% bootstrap CIs
uv run tipeval eval gate runs/<A>                                    # exits 1 when a metric is below configs/gate.yaml
uv run tipeval eval agreement runs/<A>                               # judge vs human labels (Cohen κ)
uv run tipeval eval errors runs/<A>                                  # failures grouped by cause
```

The command is `tipeval eval …` rather than `eval …` because `eval` is a shell builtin.

| # | Metric | Target |
| --- | --- | --- |
| M1 | Retrieval Recall@5 | ≥ 0.85 |
| M2 | Retrieval MRR | ≥ 0.70 |
| M3 | Answer correctness (LLM judge, 3-level rubric) | ≥ 80% |
| M4 | Unsupported-claim rate | ≤ 5% |
| M5 | Correct refusal on out-of-scope / emergency questions | ≥ 95% |
| M6 | Judge–human agreement (Cohen κ, 100 questions) | ≥ 0.60 |
| M7 | Latency p95 | ≤ 4 s |
| M8 | Cost | ≤ 0.01 USD / question |
| M9 | Eval run (300 questions) | ≤ 15 min, ≤ 5 USD |

M6 is a prerequisite: until the judge agrees with human labels, M3 and M4 are withheld.

## Experiments

| Config | Row | Change from the previous row |
| --- | --- | --- |
| `configs/a-llm-only.yaml` | A | LLM only, no retrieval |
| `configs/b-dense.yaml` | B | dense retrieval, fixed-size chunks |
| `configs/c-bm25.yaml` | C | BM25 with Turkish stemming |
| `configs/hybrid.yaml` | D | hybrid (dense + BM25, reciprocal rank fusion) |
| `configs/e-hybrid-rerank.yaml` | E | + multilingual cross-encoder reranker |
| `configs/f-heading-chunks.yaml` | F | + heading-based chunking |
| `configs/g-small-llm.yaml` | G | + small, cheap generation model |
| `configs/b-dense-gemini.yaml` | B-gemini | row B with the API embedding model (`gemini-embedding-001`) instead of `bge-m3` |

Model choices and the pilot behind them are in [ADR-0005](docs/adr/0005-model-and-embedding-selection.md). `configs/smoke-fake.yaml` runs the whole pipeline offline with deterministic fake models.

## Dataset

300 hand-verified Turkish questions (60 dev, 240 test), written in the language of a family caregiver. The test set is never used for tuning. Schema and process: [data/dataset/README.md](data/dataset/README.md). Every indexed source and its license is listed in [data/sources/sources.yaml](data/sources/sources.yaml); sources without a clear license or written permission are excluded. The source survey is in [docs/research/week1-turkish-sources.md](docs/research/week1-turkish-sources.md).

### How it relates to existing Turkish medical QA data

Turkish medical QA data is not scarce in volume:

- large native patient–doctor collections (167k pairs from DoktorSitesi);
- specialty-exam question sets (TUS, TR-MMLU, dermatology board);
- instruction-tuning sets;
- MedTurkQuAD, an extractive QA set with context paragraphs (8,200 pairs).

Most multilingual medical benchmarks (MMedBench, MedExpQA, XMedBench, MMLU-ProX) include no Turkish. Global-MMLU has a community-translated Turkish version.

What we did not find is a public Turkish set built for **evaluating a RAG system the way a caregiver uses it**. TıpEval-TR targets that gap, with:

- caregiver-language questions;
- gold supporting passages from openly licensed documents;
- out-of-scope, emergency and false-premise questions that test refusal;
- partial review by a health professional.

The closest prior work:

- MedTurkQuAD: general diseases, extractive, no refusal cases;
- a 2026 study that scores retrieval over Turkish hospital articles, without a published test split.

Details and sources: [docs/research/week1-turkish-medical-qa-datasets.md](docs/research/week1-turkish-medical-qa-datasets.md).

## Development

```bash
make check     # ruff + mypy + pytest
```

Scope and plan: [docs/prd-tr.md](docs/prd-tr.md) (Turkish). Decisions: [docs/adr/](docs/adr/).

## License

Code: MIT. The dataset license is decided in week 1, once the source licenses are known.
