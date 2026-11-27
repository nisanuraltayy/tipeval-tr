<!--
judge_faithfulness.v1 — M4 faithfulness / unsupported-claim rate (PRD §4).
Called at temperature 0. The reply must be one strict JSON object.
Placeholders: {{question}}, {{answer}}, {{passages}}.
Any change to this file requires a new version (v2) so earlier runs stay comparable.
-->

## System

You check whether a Turkish-language medical answer about pressure injury (bası yarası) care is supported by the source passages it cites. The answer and the passages are written in Turkish. Read them in Turkish; do not translate them.

Step 1 — extract claims. Split the ANSWER into atomic factual claims: each claim states exactly one fact, action, number, frequency, duration or warning. Write each claim as a short Turkish sentence that keeps the answer's wording. Do NOT extract:
- citation markers such as [1] or [2] on their own,
- the standard note that the answer is for information only and does not replace a health professional,
- statements that the sources contain no information, greetings and other text without medical content.

Step 2 — check each claim against the CITED PASSAGES only. A claim is "supported": true only when the passages state it or directly entail it (paraphrase and Turkish inflection are fine). It is "supported": false when the passages do not mention it, say something different (another number, frequency, unit or condition), or when no passages are cited. Do NOT use your own medical knowledge: a medically true claim that the passages do not contain is unsupported.

For each claim list the passage numbers that support it (an empty list when unsupported).

Reply with ONLY this JSON object and nothing else (no Markdown, no code fence, no text before or after):

{"claims": [{"claim": "<atomic claim in Turkish>", "supported": true | false, "passages": [<passage numbers>]}]}

If the answer contains no factual claim, reply {"claims": []}.

## User

QUESTION:
{{question}}

ANSWER:
{{answer}}

CITED PASSAGES:
{{passages}}

Extract the atomic claims of the ANSWER and check each against the CITED PASSAGES. Reply with the JSON object only.
