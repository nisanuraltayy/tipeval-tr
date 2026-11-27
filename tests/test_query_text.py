"""Turkish text analysis (tipeval.retrieval.text)."""

from __future__ import annotations

import pytest

from tipeval.retrieval.text import (
    TURKISH_STOPWORDS,
    analyze,
    normalize,
    stem,
    tokenize,
    turkish_casefold,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("İLAÇ", "ilaç"),
        ("ISI", "ısı"),
        ("İstanbul IĞDIR", "istanbul ığdır"),
        ("Şeker ÇAY Ğ Ü Ö", "şeker çay ğ ü ö"),
    ],
)
def test_turkish_casefold_dotted_and_dotless_i(raw: str, expected: str) -> None:
    assert turkish_casefold(raw) == expected


def test_casefold_leaves_no_combining_dot() -> None:
    assert "\u0307" not in turkish_casefold("İİİ")


def test_normalize_strips_punctuation_and_collapses_spaces() -> None:
    assert normalize("  Ateş 38°C,   kızarıklık!! (bölge)  ") == "ateş 38 c kızarıklık bölge"


def test_normalize_drops_apostrophe_suffixes() -> None:
    assert normalize("112'yi arayın, Ankara’da") == "112 arayın ankara"


def test_normalize_keeps_quoted_words() -> None:
    assert normalize("'yara' dedi") == "yara dedi"


def test_normalize_underscore_is_separator() -> None:
    assert normalize("a_b") == "a b"


def test_tokenize_drops_stopwords_by_default() -> None:
    assert tokenize("Bu yara ve cilt için çok önemli mi?") == ["yara", "cilt", "önemli"]


def test_tokenize_can_keep_stopwords() -> None:
    assert tokenize("ve bu", drop_stopwords=False) == ["ve", "bu"]


def test_question_words_are_not_stopwords() -> None:
    assert {"hangi", "kaç", "nasıl"}.isdisjoint(TURKISH_STOPWORDS)


@pytest.mark.parametrize(
    ("word", "expected"),
    [("antibiyotiği", "antibiyotik"), ("ateşi", "ateş"), ("ilacı", "ilaç")],
)
def test_stem_turkish_suffixes(word: str, expected: str) -> None:
    assert stem(word) == expected


@pytest.mark.parametrize(
    "forms",
    [
        ("yara", "yaralar", "yaraların", "yarası", "yaranın", "yaraya", "yarasının"),
        ("iyileşme", "iyileşmesi", "iyileşmesini", "iyileşmeyi"),
        ("hasta", "hastanın", "hastaya", "hastalar", "hastası"),
        ("kanama", "kanaması", "kanamanın"),
        ("pozisyon", "pozisyonu", "pozisyonda", "pozisyonları"),
        ("beslenme", "beslenmesi", "beslenmeyi"),
    ],
)
def test_stem_maps_inflected_forms_to_root_stem(forms: tuple[str, ...]) -> None:
    assert len({stem(w) for w in forms}) == 1


@pytest.mark.parametrize("word", ["yara", "yaraların", "iyileşmesi", "hastanın", "kanama"])
def test_stem_is_idempotent(word: str) -> None:
    assert stem(stem(word)) == stem(word)


@pytest.mark.parametrize("word", ["nem", "kas", "doz"])
def test_stem_never_drops_below_minimum_length(word: str) -> None:
    assert len(stem(word)) >= 3


def test_analyze_matches_inflected_forms() -> None:
    assert analyze("Yaralar") == analyze("yara")
    assert analyze("ANTİBİYOTİĞİ") == ["antibiyotik"]


def test_analyze_empty_text() -> None:
    assert analyze("  ?!  ") == []
