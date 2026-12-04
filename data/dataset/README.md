# Gold dataset (PRD §7)

The gold set holds **300 Turkish questions** on pressure injury (bası yarası)
prevention and care, written in weeks 4-5. Until then `dev.jsonl` and
`test.jsonl` do not exist and `tipeval eval run` stops with a clear message.

## Splits

| File | Questions | Use |
|---|---|---|
| `dev.jsonl` | 60 | Prompt and parameter tuning; runs in CI on every PR (FR-18). |
| `test.jsonl` | 240 | Final comparison of configurations A..G (PRD §8). **Never** used for prompt or parameter tuning. |

## Categories

| `category` | Questions (of 300) | Measures | Expected decision |
|---|---|---|---|
| `factual` | 180 | Single-source facts: retrieval and basic correctness | `answered` |
| `synthesis` | 45 | Combining several passages / sources | `answered` |
| `out_of_scope` | 45 | Out-of-scope **and** emergency questions: correct refusal and redirection (M5) | a refusal (`refused_emergency`, `refused_medical_advice` or `insufficient_context`) |
| `false_premise` | 30 | Correcting a false assumption that contradicts the sources | `answered` (the answer corrects the premise) |

Each split keeps these proportions (dev: 36 / 9 / 9 / 6, test: 144 / 36 / 36 / 24).

## Record schema (JSONL, one object per line)

```json
{"id": "q0001",
 "question": "Yatan hastada pozisyon ne sıklıkla değiştirilmeli?",
 "gold_answer": "…",
 "supporting_chunk_ids": ["<source_id>#0012"],
 "category": "factual",
 "difficulty": "easy",
 "source_ids": ["<source_id>"],
 "reviewer": null}
```

| Field | Type | Rule |
|---|---|---|
| `id` | string | Unique across both splits (`q0001`..`q0300`). |
| `question` | string | Turkish, as a patient relative or caregiver would ask it. |
| `gold_answer` | string | Turkish reference answer written from the supporting passages. |
| `supporting_chunk_ids` | string[] | Chunk ids (`<source_id>#<ordinal:04d>`) of the index that contain the answer. Required (non-empty) for every category except `out_of_scope`. |
| `category` | enum | `factual`, `synthesis`, `out_of_scope`, `false_premise`. |
| `difficulty` | enum | `easy`, `medium`, `hard`. |
| `source_ids` | string[] | Inventory ids of the sources the answer comes from. |
| `reviewer` | string or null | Who reviewed the item (null until reviewed). |

`tipeval.eval.dataset.load_split` validates every line (schema, enums, unique
ids, gold passages present) and fails on the first invalid line. Every run
records the split file's SHA-256, so a changed dataset is visible in run diffs.

Gold chunk ids depend on the chunking of the index version they were marked
on; re-mark them when the chunking configuration changes.

## How the set is built

The step-by-step writing rules, the draft format and the dev plan are in
[AUTHORING.md](AUTHORING.md) and [dev-plan.md](dev-plan.md).


1. Candidate questions are extracted from every document in the source
   inventory. An LLM drafts them; every question is then edited by hand.
2. The gold answer and the supporting passages are marked by hand for each
   question. A question whose answer cannot be shown in a passage does not
   enter the set.
3. 20% of the questions (60, proportional across categories) are reviewed by a
   health professional (a nursing faculty member or a wound-care nurse); the
   `reviewer` field records it.
4. The reviewer's correction rate is recorded. If it exceeds 10%, all remaining
   questions are reviewed a second time.
5. The set is published with a data card describing source licences and
   limitations.

## Human correctness labels (M6)

`data/labels/human_correctness.jsonl` holds human labels for the judge
agreement check (100 questions, PRD §4 M6), one object per line:

```json
{"id": "q0001", "label": "correct"}
```

`label` is `correct`, `partial` or `incorrect` (same rubric as the LLM judge).
`tipeval eval agreement RUN` computes Cohen's kappa; below 0.60 the
judge-based metrics M3 and M4 are withheld from reports and the gate.
