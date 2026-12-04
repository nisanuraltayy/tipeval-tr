# Week-2 pilot questions

`questions.jsonl` holds 40 questions used only to choose the embedding model and the reranker before the gold dataset exists ([ADR-0005](../../docs/adr/0005-model-and-embedding-selection.md), §6).

**Not part of the gold set.** These questions are never copied into `data/dataset/` (dev or test). The gold set is written separately in weeks 4–5, so the model choice cannot leak into the numbers the project reports.

**Local only.** `questions.jsonl` and the converted `eval/dev.jsonl` quote source text verbatim, so they are gitignored and never published. This follows the licence policy of the week-1 source research: only chunk ids and author-written text are published (most sources are CC BY-NC-ND). A fresh clone therefore has no pilot questions; the committed `results/` hold the scores only.

## Format

One JSON object per line:

| Field | Meaning |
|---|---|
| `id` | `p001` … `p040` |
| `question` | Turkish, in the words of a family caregiver; paraphrased rather than copied from the source |
| `source_id` | Inventory id from `data/sources/sources.yaml` |
| `evidence` | A verbatim span (at least 5 words) from that source that answers the question |
| `topic` | One of `positioning`, `skin_care`, `moisture_incontinence`, `nutrition_hydration`, `support_surfaces`, `risk_assessment`, `staging_recognition`, `devices`, `education_caregiver`, `other` |

Gold chunks are not stored. `tipeval.eval.pilot.resolve_gold` finds them as the chunks of `source_id` whose text contains `evidence`, ignoring case and whitespace. The questions therefore stay valid under any chunking strategy. A quote that falls in the overlap between two chunks makes both of them gold.

## Coverage

- **Sources:** 15 indexable sources. 11 have 3 questions, 3 have 2, and the Turkish Wikipedia article has 1.
- **Topics:** positioning 5, other 5, then 4 each for skin care, moisture/incontinence, support surfaces, risk assessment, staging/recognition and caregiver education, and 3 each for nutrition/hydration and devices.
- **Excluded:** there are no diagnosis, medication-dose or emergency questions; the system refuses those by design.

## Caveats

- The questions were drafted with an LLM's help from the indexed text. They were checked automatically, so every evidence span resolves to a chunk of its source, but no health professional has reviewed them. That is enough for comparing retrievers against each other, but not for any claim about answer quality.
- `dergipark-tjfmpc-1489253` is mostly in English; its two questions use sentences from the Turkish abstract.

## Run

```bash
uv sync --extra local-models
uv run python scripts/pilot_local.py        # open embeddings + reranker latency, no API key
```

The local result is written to `data/pilot/results/local.json`.
