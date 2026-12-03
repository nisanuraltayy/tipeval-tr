"""Experiment configuration (``configs/*.yaml``).

One YAML file describes one experiment row (A..G in the PRD). Model names are
left ``null`` until the week-2 model-selection ADR; commands that need a model
fail with a clear error instead of guessing one.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelKind = Literal["openai_compatible", "anthropic", "fake"]
EmbeddingKind = Literal["openai_compatible", "sentence_transformers", "fake"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChatModelSpec(_Strict):
    """A chat model behind a provider.

    ``vendor`` names the company that trained the model; ADR-0004 requires the
    judge vendor to differ from the generation vendor.
    """

    kind: ModelKind
    vendor: str | None = None
    model: str | None = None
    base_url_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    input_usd_per_mtok: float = 0.0
    output_usd_per_mtok: float = 0.0
    max_output_tokens: int = 512
    # ADR-0005: reasoning models take an effort level ("none", "minimal", "low", ...).
    reasoning_effort: str | None = None
    # ADR-0002 as amended by ADR-0005: models that ignore or reject sampling
    # parameters (Gemini 3.6+, current Claude) get no temperature at all.
    send_temperature: bool = True
    # Free-tier limits (ADR-0005); the adapter paces its calls to stay under them.
    requests_per_minute: int | None = Field(default=None, gt=0)
    tokens_per_minute: int | None = Field(default=None, gt=0)


class EmbeddingSpec(_Strict):
    """An embedding model; ``model`` stays null until the week-2 ADR."""

    kind: EmbeddingKind
    model: str | None = None
    base_url_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    input_usd_per_mtok: float = 0.0
    batch_size: int = Field(default=128, gt=0)
    # Free-tier limits (ADR-0005). Gemini counts every text of a batch as one
    # request, so the limit is in texts, not HTTP requests.
    texts_per_minute: int | None = Field(default=None, gt=0)
    tokens_per_minute: int | None = Field(default=None, gt=0)


class ChunkingSpec(_Strict):
    """FR-3: fixed-size or heading-based chunking (sizes in words)."""

    strategy: Literal["fixed", "heading"] = "fixed"
    size_words: int = Field(default=220, gt=0)
    overlap_words: int = Field(default=40, ge=0)
    max_words: int = Field(default=400, gt=0)

    @model_validator(mode="after")
    def _overlap_below_size(self) -> ChunkingSpec:
        if self.overlap_words >= self.size_words:
            raise ValueError("overlap_words must be smaller than size_words")
        return self


class IndexSpec(_Strict):
    """What goes into an index version (FR-4)."""

    chunking: ChunkingSpec = ChunkingSpec()
    embedding: EmbeddingSpec | None = None


class RerankSpec(_Strict):
    """Optional cross-encoder reranker (FR-7)."""

    enabled: bool = False
    kind: Literal["sentence_transformers", "fake"] = "sentence_transformers"
    model: str | None = None
    # A 220-word Turkish chunk is about 350-600 tokens; the library default may cut it.
    max_length: int = Field(default=512, gt=0)


class RetrievalSpec(_Strict):
    """FR-5..FR-7. ``mode: none`` is configuration A (LLM only)."""

    mode: Literal["none", "dense", "bm25", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, gt=0)
    candidate_k: int = Field(default=30, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    rerank: RerankSpec = RerankSpec()

    @model_validator(mode="after")
    def _candidates_cover_top_k(self) -> RetrievalSpec:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be >= top_k")
        return self


class GenerationSpec(_Strict):
    """Answer generation (FR-8..FR-10). Temperature is fixed at 0 (ADR-0002)."""

    model: ChatModelSpec
    prompt: str = "prompts/answer.v1.md"
    temperature: float = 0.0

    @model_validator(mode="after")
    def _deterministic(self) -> GenerationSpec:
        if self.temperature != 0.0:
            raise ValueError("ADR-0002: every LLM call runs at temperature 0")
        return self


class JudgeSpec(_Strict):
    """LLM judge for correctness (M3) and faithfulness (M4)."""

    model: ChatModelSpec
    correctness_prompt: str = "prompts/judge_correctness.v1.md"
    faithfulness_prompt: str = "prompts/judge_faithfulness.v1.md"


class EvalSpec(_Strict):
    """How the eval harness runs this experiment."""

    split: Literal["dev", "test"] = "dev"
    seed: int = 1234
    bootstrap_samples: int = Field(default=1000, gt=0)
    concurrency: int = Field(default=4, gt=0)


class ExperimentConfig(_Strict):
    """One experiment row of the PRD (A..G)."""

    experiment_id: str
    name: str
    description: str = ""
    index: IndexSpec = IndexSpec()
    retrieval: RetrievalSpec = RetrievalSpec()
    generation: GenerationSpec
    judge: JudgeSpec | None = None
    eval: EvalSpec = EvalSpec()

    @model_validator(mode="after")
    def _cross_field_rules(self) -> ExperimentConfig:
        if self.retrieval.mode in ("dense", "hybrid") and self.index.embedding is None:
            raise ValueError(f"retrieval.mode={self.retrieval.mode} needs index.embedding")
        if self.retrieval.mode == "none" and self.retrieval.rerank.enabled:
            raise ValueError("rerank needs retrieval")
        gen_vendor = self.generation.model.vendor
        judge_vendor = self.judge.model.vendor if self.judge else None
        if gen_vendor and judge_vendor and gen_vendor == judge_vendor:
            raise ValueError("ADR-0004: the judge must come from a different vendor")
        return self

    @property
    def config_id(self) -> str:
        """Content hash of the config; recorded with every run."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return f"{self.experiment_id}-{hashlib.sha256(payload).hexdigest()[:12]}"


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate one experiment config file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(data)


def require_model(name: str | None, what: str) -> str:
    """Return a configured model name or fail with the week-2 ADR pointer."""
    if not name:
        raise ValueError(
            f"{what} model is not chosen yet (null in config). "
            "Pick it in the week-2 model-selection ADR and set it in configs/."
        )
    return name
