"""Turkish text normalisation, tokenisation and stemming.

Shared by BM25 (FR-6), the fake embedder and reranker, and the guardrail. The
analysis chain is: Turkish casefold -> drop apostrophe suffixes -> punctuation to
spaces -> split -> stopword removal -> Snowball Turkish stemmer, applied until it
reaches a fixed point (see :func:`stem`).
"""

from __future__ import annotations

import re
import threading
from functools import lru_cache

import snowballstemmer

# Small, conservative stopword list: function words only. Question words that
# carry intent ("hangi", "kaç", "nasıl") are kept on purpose.
TURKISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "acaba",
        "ama",
        "ancak",
        "bazı",
        "bir",
        "biri",
        "birkaç",
        "bu",
        "da",
        "daha",
        "de",
        "diye",
        "en",
        "gibi",
        "hem",
        "her",
        "için",
        "ile",
        "ise",
        "ki",
        "mi",
        "mı",
        "mu",
        "mü",
        "midir",
        "mıdır",
        "mudur",
        "müdür",
        "ne",
        "o",
        "olan",
        "olarak",
        "veya",
        "ve",
        "ya",
        "yani",
        "şu",
        "çok",
    }
)

_APOSTROPHE_SUFFIX = re.compile(r"(?<=\w)['’‘`´]\w*")
_NON_WORD = re.compile(r"[^\w\s]|_")
_WHITESPACE = re.compile(r"\s+")
_COMBINING_DOT = "\u0307"
_VOWELS = frozenset("aeıioöuü")
_HIGH_VOWELS = frozenset("ıiuü")
# Stems shorter than this are treated as over-stemming ("nem" -> "ne") and rejected.
MIN_STEM_CHARS = 3

_local = threading.local()


def turkish_casefold(text: str) -> str:
    """Lower-case text with Turkish dotted/dotless i rules.

    ``İ`` becomes ``i`` and ``I`` becomes ``ı`` before the generic lower-casing,
    so ``İLAÇ`` -> ``ilaç`` and ``ISI`` -> ``ısı``.

    Args:
        text: Any text.

    Returns:
        The lower-cased text.
    """
    lowered = text.replace("İ", "i").replace("I", "ı").lower()
    return lowered.replace(_COMBINING_DOT, "")


def normalize(text: str) -> str:
    """Casefold, drop apostrophe suffixes and punctuation, collapse whitespace.

    ``"Ateş'i 38°C, kızarıklık!"`` -> ``"ateş 38 c kızarıklık"``.

    Args:
        text: Raw text.

    Returns:
        Normalised text: lower-case words separated by single spaces.
    """
    folded = turkish_casefold(text)
    folded = _APOSTROPHE_SUFFIX.sub("", folded)
    folded = _NON_WORD.sub(" ", folded)
    return _WHITESPACE.sub(" ", folded).strip()


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Split normalised text into word tokens.

    Args:
        text: Raw text.
        drop_stopwords: Remove :data:`TURKISH_STOPWORDS`.

    Returns:
        Unstemmed tokens in text order.
    """
    tokens = normalize(text).split()
    if drop_stopwords:
        tokens = [t for t in tokens if t not in TURKISH_STOPWORDS]
    return tokens


def _stemmer() -> snowballstemmer.stemmer:
    # Snowball stemmer objects keep internal state, so each thread gets its own.
    stemmer = getattr(_local, "stemmer", None)
    if stemmer is None:
        stemmer = snowballstemmer.stemmer("turkish")
        _local.stemmer = stemmer
    return stemmer


def _snowball_step(word: str) -> str:
    """One Snowball pass plus the possessive buffer-consonant repair.

    Snowball Turkish strips the possessive vowel of ``-sI`` but keeps its buffer
    ``s`` (``"yarası"`` -> ``"yaras"``, ``"iyileşmesi"`` -> ``"iyileşmes"``). When the
    stem ends in vowel + ``s`` and the word went on with a high vowel, the ``s``
    belongs to the suffix and is dropped.
    """
    result: str = _stemmer().stemWord(word)
    if (
        len(result) > MIN_STEM_CHARS
        and result[-1] == "s"
        and result[-2] in _VOWELS
        and len(word) > len(result)
        and word.startswith(result)
        and word[len(result)] in _HIGH_VOWELS
    ):
        result = result[:-1]
    return result


@lru_cache(maxsize=65536)
def stem(word: str) -> str:
    """Stem one normalised Turkish word.

    A single Snowball Turkish pass is not idempotent: it strips one suffix group
    from an inflected form (``"yaraların"`` -> ``"yara"``) but strips the final
    vowel of the bare root as if it were a case suffix (``"yara"`` -> ``"yar"``),
    so the inflected and the bare form never meet. The pass is therefore repeated
    until the stem stops changing, which makes ``stem(stem(w)) == stem(w)`` and maps
    every inflected form onto the stem of its root. A pass that would leave fewer
    than :data:`MIN_STEM_CHARS` characters is rejected.

    Args:
        word: A lower-case token.

    Returns:
        The stem (``"antibiyotiği"`` -> ``"antibiyotik"``; ``"yaraların"``,
        ``"yarası"`` and ``"yara"`` share one stem).
    """
    current = word
    while True:
        nxt = _snowball_step(current)
        if nxt == current or len(nxt) < MIN_STEM_CHARS:
            return current
        current = nxt


def analyze(text: str) -> list[str]:
    """Full analysis chain used for indexing and querying.

    Args:
        text: Raw text.

    Returns:
        Stemmed, stopword-free tokens in text order (duplicates kept).
    """
    return [stem(t) for t in tokenize(text)]
