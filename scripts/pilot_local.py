"""Week-2 local pilot (ADR-0005 §6, steps 2–3): open embeddings and reranker latency.

Runs without any API key. It compares open embedding models on the pilot
questions (recall@5, MRR, bootstrap CIs) and measures reranker quality and
latency on this machine. Results go to ``data/pilot/results/local.json`` and a
Markdown summary is printed.

Usage::

    uv sync --extra local-models
    uv run python scripts/pilot_local.py [--embedders bge-m3,qwen3-4b] [--rerankers ...]
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tipeval.config import ChunkingSpec
from tipeval.eval.metrics import latency_p50, latency_p95
from tipeval.eval.pilot import (
    DEFAULT_PILOT_PATH,
    ArmScore,
    VectorIndex,
    load_questions,
    resolve_gold,
    score_arm,
)
from tipeval.ingest.chunk import chunk_documents
from tipeval.ingest.parse import parse_source
from tipeval.retrieval.bm25 import BM25Index
from tipeval.retrieval.dense import dense_search
from tipeval.retrieval.hybrid import reciprocal_rank_fusion
from tipeval.sources.inventory import indexable, load_inventory
from tipeval.types import Chunk, RetrievedPassage

CANDIDATE_K = 30
RRF_K = 60
MAX_RERANK_LENGTH = 512
QWEN_TASK = "Given a question from a family caregiver, retrieve passages that answer it"


@dataclass(frozen=True)
class EmbedderArm:
    """One open embedding model and how to call it."""

    name: str
    model_id: str
    query_prefix: str = ""
    dtype: str | None = None  # torch dtype name; None keeps the model default
    batch_size: int = 16


@dataclass(frozen=True)
class RerankerArm:
    """One cross-encoder reranker."""

    name: str
    model_id: str


EMBEDDERS = {
    "bge-m3": EmbedderArm("bge-m3", "BAAI/bge-m3"),
    "qwen3-4b": EmbedderArm(
        "qwen3-4b",
        "Qwen/Qwen3-Embedding-4B",
        query_prefix=f"Instruct: {QWEN_TASK}\nQuery:",
        dtype="bfloat16",
        batch_size=4,
    ),
}
RERANKERS = {
    "bge-reranker-v2-m3": RerankerArm("bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3"),
    "modernbert-tr-reranker": RerankerArm(
        "modernbert-tr-reranker", "ytu-ce-cosmos/modernbert-tr-reranker"
    ),
}


def load_corpus(inventory: Path, raw_dir: Path) -> list[Chunk]:
    """Parse and chunk every indexable source with the default fixed chunking."""
    docs = [parse_source(e, raw_dir) for e in indexable(load_inventory(inventory))]
    chunks: list[Chunk] = chunk_documents(docs, ChunkingSpec(strategy="fixed"))
    return chunks


def _device() -> str:
    try:
        import torch
    except ImportError:  # BM25-only runs do not need torch
        return "cpu"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _free() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _latency(seconds: Sequence[float]) -> dict[str, float]:
    return {
        "p50_s": round(latency_p50(seconds), 4),
        "p95_s": round(latency_p95(seconds), 4),
        "max_s": round(max(seconds), 4),
    }


def _ids(passages: Sequence[RetrievedPassage]) -> list[str]:
    return [p.chunk.chunk_id for p in passages]


def run_embedder(
    arm: EmbedderArm, chunks: Sequence[Chunk], questions: dict[str, str], device: str
) -> tuple[VectorIndex, dict[str, list[float]], dict[str, Any]]:
    """Embed the corpus and every question; return the index, query vectors and timings."""
    import torch
    from sentence_transformers import SentenceTransformer

    kwargs: dict[str, Any] = {}
    if arm.dtype:
        kwargs["model_kwargs"] = {"torch_dtype": getattr(torch, arm.dtype)}
    start = time.perf_counter()
    model = SentenceTransformer(arm.model_id, device=device, **kwargs)
    load_s = time.perf_counter() - start

    def encode(texts: list[str]) -> list[list[float]]:
        array = model.encode(
            texts, batch_size=arm.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return [[float(x) for x in row] for row in array]

    start = time.perf_counter()
    doc_vectors = encode([c.text for c in chunks])
    index_s = time.perf_counter() - start
    encode([arm.query_prefix + "ısınma"])  # warm-up, not timed
    query_vectors: dict[str, list[float]] = {}
    query_s: list[float] = []
    for qid, text in questions.items():
        start = time.perf_counter()
        query_vectors[qid] = encode([arm.query_prefix + text])[0]
        query_s.append(time.perf_counter() - start)
    meta = {
        "model_id": arm.model_id,
        "dtype": arm.dtype or "default",
        "dimension": len(doc_vectors[0]),
        "max_seq_length": model.max_seq_length,
        "load_s": round(load_s, 2),
        "index_s": round(index_s, 2),
        "query_latency": _latency(query_s),
    }
    return VectorIndex(chunks, doc_vectors), query_vectors, meta


def run_reranker(
    arm: RerankerArm,
    candidates: dict[str, list[RetrievedPassage]],
    questions: dict[str, str],
    device: str,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Rerank each question's candidates; return the new rankings and latencies."""
    from sentence_transformers import CrossEncoder

    start = time.perf_counter()
    model = CrossEncoder(arm.model_id, device=device, max_length=MAX_RERANK_LENGTH)
    load_s = time.perf_counter() - start
    first = next(iter(questions))
    model.predict([(questions[first], p.chunk.text) for p in candidates[first]])  # warm-up
    rankings: dict[str, list[str]] = {}
    seconds: list[float] = []
    for qid, text in questions.items():
        pairs = [(text, p.chunk.text) for p in candidates[qid]]
        start = time.perf_counter()
        scores = model.predict(pairs, show_progress_bar=False)
        seconds.append(time.perf_counter() - start)
        order = sorted(
            zip((float(s) for s in scores), candidates[qid], strict=True),
            key=lambda item: (-item[0], item[1].rank),
        )
        rankings[qid] = [p.chunk.chunk_id for _, p in order]
    meta = {
        "model_id": arm.model_id,
        "device": device,
        "max_length": MAX_RERANK_LENGTH,
        "pairs_per_query": len(next(iter(candidates.values()))),
        "load_s": round(load_s, 2),
        "latency": _latency(seconds),
    }
    return rankings, meta


def _score_row(score: ArmScore) -> dict[str, Any]:
    return {
        "arm": score.arm,
        "n": score.n,
        "recall_at_5": score.recall_at_5.to_dict(),
        "mrr": score.mrr.to_dict(),
        "recall_at_candidates": score.recall_at_candidates,
    }


def _fmt(value: dict[str, Any]) -> str:
    return f"{value['value']:.3f} [{value['ci_low']:.3f}, {value['ci_high']:.3f}]"


def render(result: dict[str, Any]) -> str:
    """Markdown summary of a pilot result."""
    lines = [
        f"Pilot: {result['n_questions']} questions, {result['n_chunks']} chunks, "
        f"device {result['device']}",
        "",
        f"| Arm | recall@5 [95% CI] | MRR [95% CI] | recall@{result['candidate_k']} |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {r['arm']} | {_fmt(r['recall_at_5'])} | {_fmt(r['mrr'])} | "
        f"{r['recall_at_candidates']:.3f} |"
        for r in result["scores"]
    ]
    lines += ["", "| Model | load s | index s | query p50 / p95 s |", "|---|---|---|---|"]
    for name, meta in result["embedders"].items():
        lat = meta["query_latency"]
        lines.append(
            f"| {name} ({meta['dimension']}d, {meta['dtype']}) | {meta['load_s']} | "
            f"{meta['index_s']} | {lat['p50_s']} / {lat['p95_s']} |"
        )
    lines += [
        "",
        f"| Reranker | device | rerank {result['candidate_k']} pairs p50 / p95 / max s |",
        "|---|---|---|",
    ]
    for meta in result["rerankers"]:
        lat = meta["latency"]
        lines.append(
            f"| {meta['name']} | {meta['device']} | {lat['p50_s']} / {lat['p95_s']} / "
            f"{lat['max_s']} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the local pilot and write its result file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--questions", type=Path, default=DEFAULT_PILOT_PATH)
    parser.add_argument("--inventory", type=Path, default=Path("data/sources/sources.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--embedders", default=",".join(EMBEDDERS))
    parser.add_argument("--rerankers", default=",".join(RERANKERS))
    parser.add_argument("--rerank-devices", default="mps,cpu")
    parser.add_argument("--hybrid-base", default="bge-m3")
    parser.add_argument("--candidate-k", type=int, default=CANDIDATE_K)
    parser.add_argument("--out", type=Path, default=Path("data/pilot/results/local.json"))
    args = parser.parse_args(argv)

    chunks = load_corpus(args.inventory, args.raw_dir)
    pilot = load_questions(args.questions)
    gold = resolve_gold(pilot, chunks)
    questions = {q.id: q.question for q in pilot}
    device = _device()
    scores: list[ArmScore] = []

    bm25 = BM25Index(chunks)
    k = args.candidate_k
    sparse = {qid: bm25.search(text, k) for qid, text in questions.items()}
    scores.append(score_arm("bm25", {q: _ids(p) for q, p in sparse.items()}, gold))

    embedders: dict[str, Any] = {}
    hybrid_candidates: dict[str, list[RetrievedPassage]] = {}
    for name in [n for n in args.embedders.split(",") if n]:
        arm = EMBEDDERS[name]
        index, qvecs, meta = run_embedder(arm, chunks, questions, device)
        _free()
        embedders[name] = meta
        dense = {qid: dense_search(index, "pilot", qvecs[qid], k) for qid in questions}
        hybrid = {
            qid: reciprocal_rank_fusion([sparse[qid], dense[qid]], rrf_k=RRF_K, limit=k)
            for qid in questions
        }
        scores.append(score_arm(f"dense:{name}", {q: _ids(p) for q, p in dense.items()}, gold))
        scores.append(score_arm(f"hybrid:{name}", {q: _ids(p) for q, p in hybrid.items()}, gold))
        if name == args.hybrid_base:
            hybrid_candidates = hybrid
        print(f"done: {name} {meta}", flush=True)

    rerankers: list[dict[str, Any]] = []
    if hybrid_candidates:
        for name in [n for n in args.rerankers.split(",") if n]:
            for dev in [d for d in args.rerank_devices.split(",") if d]:
                rankings, meta = run_reranker(RERANKERS[name], hybrid_candidates, questions, dev)
                _free()
                rerankers.append({"name": name, **meta})
                if dev == args.rerank_devices.split(",")[0]:
                    arm_name = f"hybrid:{args.hybrid_base}+rerank:{name}"
                    scores.append(score_arm(arm_name, rankings, gold))
                print(f"done: {name} on {dev} {meta['latency']}", flush=True)

    result = {
        "pilot": "week-2 local (ADR-0005 §6)",
        "questions_file": str(args.questions),
        "n_questions": len(pilot),
        "n_chunks": len(chunks),
        "chunking": "fixed 220/40",
        "candidate_k": k,
        "rrf_k": RRF_K,
        "device": device,
        "machine": f"{platform.machine()} {platform.platform()}",
        "scores": [_score_row(s) for s in scores],
        "embedders": embedders,
        "rerankers": rerankers,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
