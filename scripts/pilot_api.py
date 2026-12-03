"""Week-2 API pilot (ADR-0005 §8, steps 1, 3 and 4): free-tier Gemini and Groq calls.

Subcommands:

* ``smoke``: one test call per configured chat model (judge, judge fallback,
  generation, small generation). Prints HTTP status, time, reply shape, usage
  and rate-limit headers. Models whose API key is empty are skipped.
* ``embed``: the ``gemini-embedding-001`` retrieval arm on the pilot questions
  (dense and hybrid recall@5 / MRR with bootstrap CIs).

Keys come from the environment, falling back to ``./.env``. Keys are never
printed or written to the result files.

Usage::

    uv run python scripts/pilot_api.py smoke
    uv run python scripts/pilot_api.py embed
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from pilot_local import CANDIDATE_K, RRF_K, load_corpus

from tipeval.config import EmbeddingSpec
from tipeval.eval import judge as judge_prompts
from tipeval.eval.pilot import (
    DEFAULT_PILOT_PATH,
    VectorIndex,
    chat_reply_text,
    load_questions,
    parse_env_text,
    rate_limit_headers,
    resolve_gold,
    score_arm,
)
from tipeval.generate import clean_citations
from tipeval.generate import load_prompt as load_answer_prompt
from tipeval.llm.openai_compat import OpenAICompatibleEmbedder
from tipeval.retrieval.bm25 import BM25Index
from tipeval.retrieval.dense import dense_search
from tipeval.retrieval.hybrid import reciprocal_rank_fusion
from tipeval.types import Chunk, RetrievedPassage

RESULTS_DIR = Path("data/pilot/results")
SMOKE_QUESTION_ID = "p006"
# One claim the gold passage supports, one it does not (and that is bad advice).
SMOKE_JUDGE_ANSWER = (
    "Yatağa bağımlı hastanın pozisyonu 2 saati aşmayan aralıklarla değiştirilmelidir [1]. "
    "Her pozisyon değişikliğinde kızaran bölgeler zeytinyağıyla kuvvetlice ovulmalıdır [1]."
)


@dataclass(frozen=True)
class Smoke:
    """One chat model to test once."""

    role: str
    model: str
    base_url_env: str
    api_key_env: str
    extra: dict[str, Any] = field(default_factory=dict)
    max_tokens: int = 2048


SMOKES = [
    Smoke(
        "judge",
        "gemini-3.8-flash",
        "JUDGE_BASE_URL",
        "JUDGE_API_KEY",
        {"reasoning_effort": "low"},
        max_tokens=4096,
    ),
    Smoke(
        "judge-alt",
        "gemini-3.6-flash",
        "JUDGE_BASE_URL",
        "JUDGE_API_KEY",
        {"reasoning_effort": "low"},
        max_tokens=4096,
    ),
    Smoke(
        "judge-fallback",
        "gemini-3.5-flash-lite",
        "JUDGE_BASE_URL",
        "JUDGE_API_KEY",
        {"reasoning_effort": "minimal"},
    ),
    Smoke(
        "generation",
        "openai/gpt-oss-120b",
        "GEN_BASE_URL",
        "GEN_API_KEY",
        {"reasoning_effort": "low", "temperature": 0},
    ),
    Smoke(
        "generation-small",
        "openai/gpt-oss-20b",
        "GEN_SMALL_BASE_URL",
        "GEN_SMALL_API_KEY",
        {"reasoning_effort": "low", "temperature": 0},
    ),
]


def load_env(path: Path = Path(".env")) -> None:
    """Fill missing environment variables from a ``.env`` file (values never printed)."""
    if not path.exists():
        return
    for key, value in parse_env_text(path.read_text("utf-8")).items():
        os.environ.setdefault(key, value)


def _passages(chunks: Sequence[Chunk], ids: Sequence[str]) -> list[RetrievedPassage]:
    by_id = {c.chunk_id: c for c in chunks}
    return [
        RetrievedPassage(chunk=by_id[cid], score=0.0, rank=rank, retriever="pilot")
        for rank, cid in enumerate(ids, start=1)
    ]


def _messages(role: str, question: str, passages: list[RetrievedPassage]) -> tuple[str, str]:
    if role.startswith("judge"):
        prompt = judge_prompts.load_prompt("prompts/judge_faithfulness.v1.md")
        judge_messages: tuple[str, str] = prompt.render(
            question=question,
            answer=SMOKE_JUDGE_ANSWER,
            passages=judge_prompts.format_cited_passages(passages, [1]),
        )
        return judge_messages
    answer_messages: tuple[str, str] = load_answer_prompt("prompts/answer.v1.md").render(
        question, passages
    )
    return answer_messages


def _check(role: str, text: str) -> dict[str, Any]:
    """Role-specific check of the reply content."""
    if role.startswith("judge"):
        verdict = judge_prompts.parse_faithfulness(text)
        flags = [c.supported for c in verdict.claims]
        return {
            "judge_status": verdict.status,
            "claims": len(flags),
            "supported_flags": flags,
            "expected_mix": True in flags and False in flags,
            "error": verdict.error,
        }
    _, cited = clean_citations(text, 3)
    return {"citations": list(cited), "chars": len(text)}


def run_smoke(smoke: Smoke, system: str, user: str, client: httpx.Client) -> dict[str, Any]:
    """Send one chat completion and summarise it (never includes the key)."""
    key = os.environ.get(smoke.api_key_env, "").strip()
    base = os.environ.get(smoke.base_url_env, "").strip().rstrip("/")
    row: dict[str, Any] = {"role": smoke.role, "model": smoke.model, "params": smoke.extra}
    if not key or not base:
        row["skipped"] = f"{smoke.api_key_env} or {smoke.base_url_env} is empty"
        return row
    payload = {
        "model": smoke.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": smoke.max_tokens,
        **smoke.extra,
    }
    start = time.perf_counter()
    try:
        response = client.post(
            f"{base}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
    except httpx.HTTPError as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    row["seconds"] = round(time.perf_counter() - start, 2)
    row["status"] = response.status_code
    row["rate_limits"] = rate_limit_headers(dict(response.headers))
    try:
        body = response.json()
    except ValueError:
        row["error"] = response.text[:300]
        return row
    if response.status_code != 200:
        row["error"] = json.dumps(body, ensure_ascii=False)[:400]
        return row
    text, shape = chat_reply_text(body)
    choice = (body.get("choices") or [{}])[0]
    row.update(
        {
            "reply_shape": shape,
            "finish_reason": choice.get("finish_reason"),
            "usage": body.get("usage"),
            "reply_preview": text[:240],
            "check": _check(smoke.role, text),
        }
    )
    return row


def cmd_smoke(args: argparse.Namespace) -> int:
    """Run every configured smoke call once."""
    chunks = load_corpus(args.inventory, args.raw_dir)
    pilot = {q.id: q for q in load_questions(args.questions)}
    gold = resolve_gold(list(pilot.values()), chunks)
    question = pilot[SMOKE_QUESTION_ID]
    bm25 = BM25Index(chunks)
    extra_ids = [p.chunk.chunk_id for p in bm25.search(question.question, 3)]
    ids = [min(gold[question.id]), *[i for i in extra_ids if i not in gold[question.id]][:2]]
    passages = _passages(chunks, ids)
    rows = []
    with httpx.Client(timeout=httpx.Timeout(180.0, connect=15.0)) as client:
        for smoke in SMOKES:
            if args.only and smoke.role not in args.only.split(","):
                continue
            system, user = _messages(smoke.role, question.question, passages)
            row = run_smoke(smoke, system, user, client)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    out = RESULTS_DIR / "api-smoke.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return 0 if all(r.get("status") == 200 or "skipped" in r for r in rows) else 1


def _embed_paced(
    embedder: OpenAICompatibleEmbedder, texts: Sequence[str], per_minute: int, batch: int
) -> tuple[list[list[float]], int]:
    """Embed in small batches, waiting so at most ``per_minute`` texts go out per minute.

    The Gemini free tier counts every text of a batch as one request (limit 100/min)
    and allows 30,000 tokens per minute; a 220-word Turkish chunk is about 600 tokens,
    so the default of 40 texts per minute stays under both limits.
    """
    vectors: list[list[float]] = []
    tokens = 0
    for start in range(0, len(texts), batch):
        part = list(texts[start : start + batch])
        began = time.perf_counter()
        part_vectors, usage = embedder.embed(part)
        vectors.extend(part_vectors)
        tokens += usage.input_tokens
        if start + batch < len(texts):
            wait = 60.0 * len(part) / per_minute - (time.perf_counter() - began)
            if wait > 0:
                time.sleep(wait)
        print(f"embedded {len(vectors)}/{len(texts)}", flush=True)
    return vectors, tokens


def _normalise(vectors: list[list[float]]) -> list[list[float]]:
    out = []
    for vec in vectors:
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        out.append([x / norm for x in vec])
    return out


def _fmt(value: dict[str, Any]) -> str:
    return f"{value['value']:.3f} [{value['ci_low']:.3f}, {value['ci_high']:.3f}]"


def cmd_embed(args: argparse.Namespace) -> int:
    """Score the gemini-embedding-001 dense and hybrid arms."""
    chunks = load_corpus(args.inventory, args.raw_dir)
    pilot = load_questions(args.questions)
    gold = resolve_gold(pilot, chunks)
    questions = {q.id: q.question for q in pilot}
    spec = EmbeddingSpec(
        kind="openai_compatible",
        model=args.embed_model,
        base_url_env="EMBED_BASE_URL",
        api_key_env="EMBED_API_KEY",
    )
    embedder = OpenAICompatibleEmbedder(spec, batch_size=args.batch_size)
    start = time.perf_counter()
    doc_vectors, doc_tokens = _embed_paced(
        embedder, [c.text for c in chunks], args.per_minute, args.batch_size
    )
    index_s = time.perf_counter() - start
    query_ids = list(questions)
    start = time.perf_counter()
    query_vectors, query_tokens = _embed_paced(
        embedder, [questions[q] for q in query_ids], args.per_minute, args.batch_size
    )
    query_s = time.perf_counter() - start
    index = VectorIndex(chunks, _normalise(doc_vectors))
    qvecs = dict(zip(query_ids, _normalise(query_vectors), strict=True))

    bm25 = BM25Index(chunks)
    sparse = {q: bm25.search(text, CANDIDATE_K) for q, text in questions.items()}
    dense = {q: dense_search(index, "pilot", qvecs[q], CANDIDATE_K) for q in questions}
    hybrid = {
        q: reciprocal_rank_fusion([sparse[q], dense[q]], rrf_k=RRF_K, limit=CANDIDATE_K)
        for q in questions
    }
    scores = [
        score_arm(name, {q: [p.chunk.chunk_id for p in ps] for q, ps in ranking.items()}, gold)
        for name, ranking in (
            ("bm25", sparse),
            (f"dense:{args.embed_model}", dense),
            (f"hybrid:{args.embed_model}", hybrid),
        )
    ]
    result = {
        "pilot": "week-2 API embedding (ADR-0005 §8 step 1)",
        "model": args.embed_model,
        "n_questions": len(pilot),
        "n_chunks": len(chunks),
        "dimension": index.dimension,
        "index_s": round(index_s, 2),
        "queries_s": round(query_s, 2),
        "input_tokens": doc_tokens + query_tokens,
        "scores": [
            {
                "arm": s.arm,
                "recall_at_5": s.recall_at_5.to_dict(),
                "mrr": s.mrr.to_dict(),
                "recall_at_candidates": s.recall_at_candidates,
            }
            for s in scores
        ],
    }
    out = RESULTS_DIR / "api-embed.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(
        f"{args.embed_model}: {index.dimension} dims, corpus {index_s:.1f} s, "
        f"40 queries {query_s:.1f} s, {result['input_tokens']} input tokens"
    )
    print("| Arm | recall@5 [95% CI] | MRR [95% CI] | recall@30 |\n|---|---|---|---|")
    for row in result["scores"]:
        print(
            f"| {row['arm']} | {_fmt(row['recall_at_5'])} | {_fmt(row['mrr'])} | "
            f"{row['recall_at_candidates']:.3f} |"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run a subcommand."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--questions", type=Path, default=DEFAULT_PILOT_PATH)
    parser.add_argument("--inventory", type=Path, default=Path("data/sources/sources.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke", help="one test call per chat model")
    smoke.add_argument("--only", default="", help="comma-separated roles to run")
    embed = sub.add_parser("embed", help="gemini-embedding-001 retrieval arm")
    embed.add_argument("--embed-model", default="gemini-embedding-001")
    embed.add_argument("--batch-size", type=int, default=10)
    embed.add_argument("--per-minute", type=int, default=40, help="texts per minute")
    args = parser.parse_args(argv)
    load_env(args.env_file)
    return cmd_smoke(args) if args.command == "smoke" else cmd_embed(args)


if __name__ == "__main__":
    raise SystemExit(main())
