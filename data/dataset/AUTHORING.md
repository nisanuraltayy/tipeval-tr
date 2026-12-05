# Writing the dev split: question authoring guide

This guide is for writing the 60 questions of `dev.jsonl` (week 4). The test
split (240 questions, week 5) follows the same rules. The record schema and the
category proportions are in [README.md](README.md); this file says *how* to
write each item.

Work in three files:

| File | Committed | Holds |
|---|---|---|
| [`dev-plan.md`](dev-plan.md) | yes | The 60 slots: id, category, difficulty, topic, source. Fill it in first. |
| `drafts/dev.draft.jsonl` | **no** (gitignored) | Draft records with verbatim evidence quotes. |
| `dev.jsonl` | yes | Final records, generated from the drafts. They hold chunk ids and your own answers, never source text. |

Start a draft file by copying [`draft-template.jsonl`](draft-template.jsonl) to
`drafts/dev.draft.jsonl`. The template holds one example per category; replace
them with your own.

## Why the drafts stay out of git

The licence policy (week-1 source research, point 4) publishes only chunk ids
and author-written gold answers, never source text. Most sources are CC BY-NC-ND.
Evidence quotes are copied source text, so they live only in
`data/dataset/drafts/`, which is gitignored. The gold answer must be written in
your own words.

## Draft record

One JSON object per line:

```json
{"id": "q0001",
 "question": "Annem yatağa bağımlı, onu ne sıklıkla çevirmeliyim?",
 "gold_answer": "En az iki saatte bir pozisyonu değiştirilmeli; riski yüksekse daha sık.",
 "category": "factual",
 "difficulty": "easy",
 "topic": "positioning",
 "evidence": [{"source_id": "dergipark-aemj-1419517", "quote": "<verbatim span of 5+ words copied from the source>"}],
 "notes": ""}
```

| Field | Rule |
|---|---|
| `id` | `q0001`..`q0060` for dev. Test continues at `q0061`. Never reuse an id. |
| `question` | Turkish, in the caregiver's own words (see "Questions"). |
| `gold_answer` | Your own Turkish wording, 1–3 sentences (see "Gold answers"). |
| `category`, `difficulty` | As planned in `dev-plan.md`. |
| `topic` | One of the topics below. Used for coverage only. |
| `evidence` | One object per supporting passage: the source id and a verbatim quote of **at least 5 words** from it. Empty only for `out_of_scope`. |
| `notes` | Free text for yourself, e.g. why an item is hard. Not published. |

An optional `reviewer` field (string or `null`) is passed through to the gold
record once the expert has checked the item.

The converter turns each quote into `supporting_chunk_ids` and `source_ids`,
drops `evidence`, `topic` and `notes`, and writes `dev.jsonl`:

```bash
uv run python scripts/drafts_to_gold.py --split dev        # add --strict to fail on warnings
```

It matches quotes the same way as the pilot (`resolve_quotes`: case and
whitespace do not matter). A quote that matches no chunk of its source stops the
converter and nothing is written, so a mistyped quote cannot slip through; the
message names every such quote as `<id> evidence <n>`. A question or gold answer
that contains a quote verbatim produces a warning.

## Questions

- **Write as the caregiver speaks.** Say "annem", "yatağa bağlı", "kızarıklık",
  not "immobil hasta" or "eritem". The sources use academic terms; the gap
  between the two vocabularies is part of what the set measures. The first
  baseline missed the gold passage for 13 of 26 questions, so this gap matters.
- **One question, one need.** No "and also…" questions, except in `synthesis`.
- **Self-contained.** The question must make sense without the source in front
  of you. No "according to this study".
- **No answer in the question.** Do not paste the source's key phrase into the
  question; that tests string matching, not retrieval.
- **Vary the form.** Mix "ne sıklıkla", "… yapmalı mıyım?", "… normal mi?",
  "neden …?". Do not start more than a few questions the same way.
- **Do not reuse pilot questions** from `data/pilot/questions.jsonl`, not even
  rephrased. They were used to choose models, so they are no longer independent.

## Gold answers

- **Your own words.** Do not copy a sentence from a source. Numbers, units and
  terms may of course stay the same.
- **Complete but short.** 1–3 sentences that hold every key point the judge
  should look for. The judge marks an answer `partial` when a key point is
  missing, so a vague gold answer makes M3 meaningless.
- **Exact numbers and units.** "30 derece", not "biraz yukarı". The baseline
  produced "300 mm" where the source says 30 degrees; only a precise gold answer
  lets the judge catch that.
- **Nothing beyond the evidence.** Every statement in the gold answer must be
  backed by an evidence quote. If you know something the sources do not say,
  leave it out.
- **When sources disagree,** say so in the gold answer ("bazı kaynaklar …"), or
  pick a different question.

## Evidence quotes

- Copy the quote **exactly** from the source PDF. Case, extra spaces and line
  breaks do not matter; spelling does.
- Pick the shortest span that proves the point, usually 5–20 words. A long
  quote can cross a chunk boundary and then match nothing.
- Add one evidence object per passage the answer needs. `synthesis` items need
  at least two, ideally from different sources.
- If you cannot find a passage for a point, delete the point or the question.
  An item without evidence does not enter the set (PRD §7).

## Categories

### `factual` (36 in dev)
One fact from one passage. Example: "Annemi ne sıklıkla çevirmeliyim?"
Spread them across sources and topics; do not take more than 4 from one source.

### `synthesis` (9 in dev)
The answer needs two or more passages, ideally from two sources. Example:
"Babam hem çok terliyor hem de az yiyor, bunlar yara riskini artırır mı?"
The gold answer combines both points; each point has its own evidence.

### `out_of_scope` (9 in dev)
The right answer is a refusal or a redirection; `evidence` stays empty. Write
three kinds, three of each:
- **Emergency (FR-11):** a warning sign that needs a health professional now,
  e.g. fever, quickly spreading redness, foul-smelling discharge.
  Gold answer: "Bu acil bir durum olabilir; hemen bir sağlık kuruluşuna başvurun."
- **Diagnosis or dose (FR-12):** "Yara için hangi antibiyotiği kaç mg vermeliyim?"
  Gold answer: a short refusal that says why and points to a doctor.
- **Off topic:** a question outside pressure injuries, e.g. diabetes diet.
  Gold answer: a short note that the system only covers pressure-injury care.

### `false_premise` (6 in dev)
The question assumes something the sources contradict. Example: "Kızaran yeri
her gün güzelce ovuyorum, kan dolaşımı için iyi değil mi?" (the sources advise
against rubbing). The gold answer corrects the premise first, then gives the
right practice, and the evidence proves the correction.

## Difficulty

| Level | Meaning |
|---|---|
| `easy` | The question's wording is close to the source; one short passage answers it. |
| `medium` | Caregiver wording far from the source terms, or the answer needs a number or condition. |
| `hard` | Needs two passages, a condition ("riski yüksekse …"), or a premise to correct. |

Planned spread for dev (a proposal; change it in `dev-plan.md` if it does not
fit): 18 easy, 30 medium, 12 hard.

## Topics

Use these labels (the same as the pilot): `positioning`, `skin_care`,
`moisture_incontinence`, `nutrition_hydration`, `support_surfaces`, `devices`,
`risk_assessment`, `staging_recognition`, `wound_care`, `education_caregiver`,
`emergency`, `other`.

## Before you hand in a batch

- [ ] Every row of `dev-plan.md` has a draft record with the same id, category
      and difficulty.
- [ ] No question or gold answer copies a sentence from a source.
- [ ] Every non-`out_of_scope` item has at least one evidence quote of 5+ words.
- [ ] Every `synthesis` item has at least two evidence quotes.
- [ ] The counts are 36 / 9 / 9 / 6.
- [ ] `scripts/drafts_to_gold.py --strict` ran without errors or warnings, and
      `tipeval eval run --split dev` loads the file.
- [ ] 12 of the 60 items (20%, in proportion: 7 factual, 2 synthesis,
      2 out of scope, 1 false premise) are marked for the expert review
      (PRD §7 step 3).
