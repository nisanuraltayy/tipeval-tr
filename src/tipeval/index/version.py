"""Content-addressed index versions (FR-4).

An index version is a short sha256 over everything that changes the index
contents: the indexed sources (ids + file content hashes), the chunking spec,
the embedding model and the parser version. Same inputs, same version; any
change yields a new version that coexists with the old one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tipeval.config import IndexSpec
from tipeval.ingest.parse import PARSER_VERSION
from tipeval.sources.inventory import SourceEntry

VERSION_LENGTH = 12
_READ_BLOCK = 1 << 20


def file_sha256(path: Path) -> str:
    """Return the hex sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_READ_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def source_manifest(entries: Sequence[SourceEntry], raw_dir: Path) -> list[dict[str, str]]:
    """Describe the indexed sources, sorted by id.

    Args:
        entries: Indexable inventory rows.
        raw_dir: Directory the ``file`` fields are relative to.

    Returns:
        ``[{"id", "file", "sha256"}]`` rows sorted by source id.
    """
    return [
        {"id": entry.id, "file": entry.file, "sha256": file_sha256(entry.path(raw_dir))}
        for entry in sorted(entries, key=lambda entry: entry.id)
    ]


def version_payload(manifest: Sequence[dict[str, str]], spec: IndexSpec) -> dict[str, Any]:
    """Return the canonical inputs the index version is hashed from."""
    embedding = spec.embedding
    return {
        "sources": sorted((row["id"], row["sha256"]) for row in manifest),
        "chunking": spec.chunking.model_dump(mode="json"),
        "embedding": None
        if embedding is None
        else {"kind": embedding.kind, "model": embedding.model},
        "parser_version": PARSER_VERSION,
    }


def index_version(manifest: Sequence[dict[str, str]], spec: IndexSpec) -> str:
    """Compute the index version for a source manifest and an index spec.

    Args:
        manifest: Output of ``source_manifest`` (order does not matter).
        spec: Chunking + embedding spec of the experiment.

    Returns:
        The first ``VERSION_LENGTH`` hex characters of the payload sha256.
    """
    payload = json.dumps(version_payload(manifest, spec), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:VERSION_LENGTH]
