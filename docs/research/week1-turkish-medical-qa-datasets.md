# Week 1: Existing Turkish medical QA datasets

Question: what open Turkish medical question-answering and medical-LLM evaluation datasets already exist, and does TıpEval-TR fill a real gap? This checks the PRD assumption that "open evaluation datasets for Turkish medical question answering appear limited".

Date: 2026-11-27

## Summary

- **The PRD assumption is only partly right.** Turkish medical QA data is not scarce in volume. There are large native-Turkish patient–doctor QA collections [3][4], national exam question sets [7][8][9][10], a native extractive QA dataset with context paragraphs [1], instruction-tuning sets [5][6] and a translated medical NLI set [11]. *(high confidence)*
- **The narrower gap is real.** No dataset found combines all of the following [1]–[16]:
  - questions written the way a family caregiver asks them;
  - gold supporting passages taken from openly licensed documents, so that retrieval can be scored;
  - refusal, emergency and false-premise questions;
  - review by a health professional;
  - a public test split meant for RAG evaluation.

  *(medium confidence: absence of evidence after a search of dataset hubs, papers and multilingual benchmarks)*
- **The closest prior work:**
  - **MedTurkQuAD** [1]: native extractive QA with passages, but about general diseases. Its sources are Wikipedia and theses, it has no refusal categories, and it is CC BY-NC-ND.
  - **The 2026 TurkishMedLLM study** [12]: evaluates RAG retrieval (Hit Rate@k) over Turkish hospital articles, but no public benchmark split was found.
- **Multilingual medical benchmarks mostly leave Turkish out.** MMedBench, MedExpQA, XMedBench, MMLU-ProX, WorldMedQA-V and KorMedMCQA have no Turkish [13][14][15][16]. Global-MMLU has a community-translated Turkish version of the MMLU medical subjects [17].

## Turkish medical datasets

| Dataset | Size | Format | Origin | Passages for RAG | License | Notes | Sources |
|---|---|---|---|---|---|---|---|
| MedTurkQuAD (İncidelen, Aydoğan, 2024) | 8,200 QA pairs, 875 paragraphs, 618 articles; train 6,560 / val 820 / test 820 | extractive QA | native Turkish (Wikipedia + medical theses) | yes, context paragraphs | CC BY-NC-ND 4.0 | general diseases; closest to a RAG reading benchmark | [1][2] |
| Doktorsitesi Turkish medical QA (Bayram, 2024) | 167,732 pairs | patient question → doctor answer | native Turkish (scraped from DoktorSitesi.com) | no | CC BY 4.0 on the dataset card | consumer health; answers are not reviewed | [3] |
| patient-doctor-qa-tr (Bulut, 2024) | 167,732 train + 20,000 test | open-ended QA | Doktorsitesi data cleaned with GPT-3.5 | no | MIT on the card | derivative of [3] | [4] |
| TUSGPT-TR-Medical-Dataset-v1 | 55,465; train 47,169 / val 4,148 / test 4,148 | instruction → output (training data) | Turkish | no | Apache-2.0 | clinical branches; for fine-tuning, not a benchmark | [5] |
| Turkish Medical Reasoning (ITU Perceptron) | 7,208 | question + reasoning + answer (training data) | machine-translated with GPT-4o-mini | no | not confirmed | translated from English | [6] |
| TUS 2021 exam benchmark (Aygül et al., 2024) | 240 MCQs (120 clinical, 120 basic) | 5-option MCQ | native Turkish (ÖSYM exam) | no | paper CC BY-NC-ND 4.0; exam material license not confirmed | specialty-exam knowledge | [7] |
| TR-MMLU (Bayram et al., 2025) | 293,468-question collection; 6,200-question benchmark | MCQ with explanations | native Turkish | no | non-commercial research use | includes TUS sections (pharmacology, pathology, microbiology) | [8] |
| Turkish Dermatology Board exam (Atılan, Çetin, 2025) | 200 MCQs | MCQ | native Turkish | no | article CC BY-NC 4.0 | dermatology specialty | [9] |
| TurkishMMLU (Yüksel et al., 2024) | 10,000+ | MCQ | native Turkish | no | not confirmed | high-school curriculum; **no medical subjects** | [10] |
| TurkMedNLI (Oğul et al., 2025) | based on MedNLI (11,232 / 1,395 / 1,422) | NLI | machine-translated (Llama-3.1 + NLLB), reviewed | no | PhysioNet credentialed data use agreement | clinical sentence pairs | [11] |
| PMR-Q&A / physiotherapy-evidence-qa (2025–2026) | 143,711–143,712 pairs | bilingual explanatory QA | mixed Turkish/English, generated from ~3,000 sources | source file and page per pair | CC BY 4.0 on the card | physical medicine and rehabilitation | [18][19] |
| Turkish hospital medical articles (Ertuğrul) | ~25,000 articles | text corpus, no QA | native Turkish (14 hospital websites) | a corpus, not gold passages | CC BY 4.0 on the card | possible retrieval corpus | [20] |
| TurkishMedLLM RAG study (Jamil et al., 2026) | 210,791 QA pairs + 22,135 hospital articles; 206,166 chunks | RAG evaluation (Hit Rate@1/3/5, RAGAS, DeepEval) | built from [3], [5] and hospital articles | yes, articles are chunked and indexed | article CC BY 4.0; component licenses vary | closest RAG evaluation; no public test split found | [12] |

The Doktorsitesi card states CC BY 4.0 [3]. Whether the website's own terms allow that redistribution was not checked.

## Multilingual medical benchmarks

| Benchmark | Turkish? | Evidence | Sources |
|---|---|---|---|
| MMedBench | no | languages: en, zh, ja, fr, ru, es | [13] |
| MedExpQA | no | English, French, Italian, Spanish | [14] |
| XMedBench | no | fr, en, es, zh, ar, hi | [15] |
| MMLU-ProX | no | no `tr` configuration among 29 languages | [16] |
| WorldMedQA-V, KorMedMCQA | no | Brazil/Israel/Japan/Spain; Korean exams only | [16] |
| Global-MMLU | yes | Turkish is "community translated" (machine translation plus native-speaker edits); 350 annotated medical items per language | [17] |

## What this means for TıpEval-TR

These points follow from the tables above. They are design positions, not claims about the literature.

1. **The dataset is not "the first Turkish medical QA dataset".** The README must not claim that. Its specific contribution is a caregiver-language, passage-grounded RAG evaluation set with refusal and false-premise categories and professional review, in one narrow domain.
2. **MedTurkQuAD [1] is the natural baseline to cite and compare with.** It has passages and native questions. It differs in domain (general diseases), question style (extractive), source licensing (Wikipedia and theses) and the absence of refusal questions.
3. **The hospital-article RAG study [12] is the closest evaluation work.** It reports retrieval hit rates on a large consumer-health corpus. TıpEval-TR differs by publishing its gold set, scoring answer faithfulness and refusals, and validating its LLM judge against human labels (M6).
4. **Patient–doctor QA collections [3][4] are a possible source of realistic question phrasing.** Their answers are not reviewed, so they cannot serve as gold answers. Reuse of any question text depends on the license of [3].

## Unverified / needs checking

- TUSGPT-TR-Medical-Dataset-v1 [5]: the release year differs between searches (2025 vs. 2026).
- Turkish Medical Reasoning [6]: license not stated.
- TR-MMLU [8]: two Zenodo record numbers were reported (13378001 and 13378019). The paper [8] is used as the reference.
- TurkishMMLU [10]: dataset license not stated; access is by email.
- TurkMedNLI [11]: exact release counts not confirmed.
- Exam question sets [7][9]: the reuse terms of the underlying ÖSYM and board-exam material were not confirmed.
- A 2025 ACM paper on a Turkish healthcare LLM trained on the Doktorsitesi data could not be opened [21].
- No Turkish release of MedQA, MedMCQA, PubMedQA, HealthSearchQA, LiveQA or MedQuAD was found. This is an absence of evidence, not proof that none exists.

## Sources

1. https://huggingface.co/datasets/incidelen/MedTurkQuAD — MedTurkQuAD card: 8,200 QA pairs, 875 paragraphs, 618 source articles, CC BY-NC-ND 4.0, context paragraphs derived from medical texts (card checked on 2026-11-27).
2. https://ieeexplore.ieee.org/abstract/document/10711128 — MedTurkQuAD paper.
3. https://huggingface.co/datasets/alibayram/doktorsitesi — Doktorsitesi Turkish medical QA, 167,732 pairs, CC BY 4.0 on the card; also https://zenodo.org/records/12770916.
4. https://huggingface.co/datasets/kayrab/patient-doctor-qa-tr-167732 — cleaned Doktorsitesi derivative, 167,732 train + 20,000 test, MIT.
5. https://huggingface.co/datasets/turkerberkdonmez/TUSGPT-TR-Medical-Dataset-v1 — Turkish medical SFT dataset, 55,465 items, Apache-2.0.
6. https://huggingface.co/datasets/ituperceptron/turkish_medical_reasoning — 7,208 rows translated with GPT-4o-mini.
7. https://arxiv.org/abs/2408.12305 — LLM evaluation on 240 TUS 2021 questions (native Turkish exam).
8. https://arxiv.org/abs/2501.00593 — TR-MMLU: 293,468 native Turkish questions, 6,200-question benchmark, includes TUS sections; non-commercial research use.
9. https://turkjdermatol.com/article/10.4274/tjd.galenos.2025.85856 — 200 Turkish dermatology board exam questions evaluated with six LLMs.
10. https://aclanthology.org/2024.findings-emnlp.413/ — TurkishMMLU: native Turkish high-school curriculum MCQs; dataset at https://huggingface.co/datasets/AYueksel/TurkishMMLU.
11. https://pmc.ncbi.nlm.nih.gov/articles/PMC11888880 — TurkMedNLI, "the first Turkish medical NLI dataset", LLM-based translation of MedNLI; data at https://physionet.org/content/turkmednli/1.0.0/.
12. https://pmc.ncbi.nlm.nih.gov/articles/PMC13664060/ — TurkishMedLLM: 22,135 hospital articles chunked into a RAG index; Hit Rate@1/3/5 of 94.67/98.67/100.00%.
13. https://huggingface.co/datasets/Henrychur/MMedBench — MMedBench languages en, zh, ja, fr, ru, es.
14. https://huggingface.co/datasets/HiTZ/MedExpQA — MedExpQA in English, French, Italian and Spanish.
15. https://huggingface.co/datasets/FreedomIntelligence/XMedbench — XMedBench languages fr, en, es, zh, ar, hi.
16. https://huggingface.co/datasets/li-lab/MMLU-ProX ; https://github.com/WorldMedQA/V ; https://huggingface.co/datasets/sean0042/KorMedMCQA — no Turkish configuration or items.
17. https://arxiv.org/abs/2412.03304 ; https://huggingface.co/datasets/CohereLabs/Global-MMLU — Turkish is community-translated; 350 annotated medical items per language.
18. https://huggingface.co/datasets/serhanayberkkilic/physiotherapy-evidence-qa — bilingual physiotherapy QA, source file and page per pair, CC BY 4.0.
19. https://pmc.ncbi.nlm.nih.gov/articles/PMC12837407/ — PMR-Q&A paper: 143,712 bilingual pairs with citation-grounding checks.
20. https://huggingface.co/datasets/umutertugrul/turkish-hospital-medical-articles — ~25,000 Turkish hospital-website articles, CC BY 4.0 on the card.
21. https://dl.acm.org/doi/10.1145/3772000 — Turkish healthcare LLM paper (not opened).
