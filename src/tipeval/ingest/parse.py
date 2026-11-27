"""Parse HTML and PDF sources into heading-aware text blocks (FR-2).

The output keeps the heading hierarchy above every paragraph so chunks can
carry their location, and drops layout noise: page numbers, running headers and
footers, footnote markers, navigation, scripts, empty tables, line-end
hyphenation and redundant whitespace. Upper/lower-casing is Turkish-aware
(``i``/``İ`` and ``ı``/``I`` are distinct letter pairs).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from bs4.element import NavigableString, PreformattedString, Tag

from tipeval.sources.inventory import SourceEntry

# Bump whenever parsing output can change; it is part of the index version.
PARSER_VERSION = "1"


@dataclass(frozen=True, slots=True)
class Block:
    """A paragraph-like unit of text under a heading path (outermost heading first)."""

    heading_path: tuple[str, ...]
    text: str


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Clean text of one source, in reading order."""

    source_id: str
    blocks: list[Block]


# --------------------------------------------------------------------------- text helpers

_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))
_SUPERSCRIPTS = re.compile(r"[\u00b9\u00b2\u00b3\u2070-\u209f]+")
_BRACKET_REFS = re.compile(r"\s?\[\d+(?:\s*[,\u2013-]\s*\d+)*\]")
# "ülseri12 " -> "ülseri " (needs three lowercase letters before, so "cm2" survives).
_WORD_FOOTNOTE = re.compile(r"(?<=[a-zçğıöşü]{3})\d{1,2}(?=[\s.,;:)]|$)")
# "yarası.12 Bu" -> "yarası. Bu" (letter + punctuation before, so "1.5 cm" survives).
_PUNCT_FOOTNOTE = re.compile(r"(?<=[a-zçğıöşü][.,;:)])\d{1,2}(?=\s|$)")
_WHITESPACE = re.compile(r"\s+")
_TRAILING_CELL_SEPARATORS = re.compile(r"^(?:\s*\|\s*)+|(?:\s*\|\s*)+$")
_REPEATED_CELL_SEPARATORS = re.compile(r"\|(?:\s*\|)+")


def turkish_upper(text: str) -> str:
    """Upper-case ``text`` with Turkish dotted/dotless i rules."""
    return text.replace("i", "İ").replace("ı", "I").upper()


def turkish_lower(text: str) -> str:
    """Lower-case ``text`` with Turkish dotted/dotless i rules."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def normalize_text(text: str) -> str:
    """NFC-normalise, drop invisible characters and collapse whitespace."""
    text = unicodedata.normalize("NFC", text).translate(_INVISIBLE)
    return _WHITESPACE.sub(" ", text.replace("\u00a0", " ")).strip()


def strip_footnote_markers(text: str) -> str:
    """Remove footnote/citation markers such as ``[3]``, ``¹`` or ``ülseri12``."""
    text = _SUPERSCRIPTS.sub("", text)
    text = _BRACKET_REFS.sub("", text)
    text = _WORD_FOOTNOTE.sub("", text)
    return _PUNCT_FOOTNOTE.sub("", text)


def _clean(text: str) -> str:
    return normalize_text(strip_footnote_markers(normalize_text(text)))


# --------------------------------------------------------------------------- HTML

_HEADING_LEVELS = {f"h{level}": level for level in range(1, 7)}
_NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "template",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "button",
    "iframe",
    "svg",
    "canvas",
    "select",
    "input",
)
_NOISE_ROLES = frozenset({"navigation", "banner", "contentinfo", "search", "menu", "menubar"})
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "li",
        "ul",
        "ol",
        "dl",
        "dt",
        "dd",
        "blockquote",
        "pre",
        "figure",
        "figcaption",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "caption",
        "address",
        "details",
        "summary",
        "hr",
    }
)
_CELL_TAGS = frozenset({"td", "th"})
_FOOTNOTE_SUP = re.compile(r"^\s*[\[(]?(?:\d{1,3}|[*†‡§]+)[\])]?\s*$")


def _live_tags(soup: BeautifulSoup, name: Any) -> list[Tag]:
    return [tag for tag in soup.find_all(name) if isinstance(tag, Tag) and not tag.decomposed]


def _drop_noise(soup: BeautifulSoup) -> None:
    for tag in _live_tags(soup, list(_NOISE_TAGS)):
        if not tag.decomposed:  # skip tags already removed with a noise ancestor
            tag.decompose()
    for tag in _live_tags(soup, True):
        if tag.decomposed:  # a removed ancestor took it along
            continue
        role = str(tag.get("role") or "").lower()
        hidden = tag.has_attr("hidden") or str(tag.get("aria-hidden") or "").lower() == "true"
        if role in _NOISE_ROLES or hidden:
            tag.decompose()
    for sup in _live_tags(soup, "sup"):
        if _FOOTNOTE_SUP.match(sup.get_text()):
            sup.decompose()
    for table in _live_tags(soup, "table"):
        if not table.decomposed and not table.get_text(strip=True):
            table.decompose()


class _HtmlWalker:
    """Depth-first walk that emits one block per paragraph-level element."""

    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self._headings: list[tuple[int, str]] = []
        self._buffer: list[str] = []

    def _flush(self) -> None:
        text = _clean("".join(self._buffer))
        self._buffer.clear()
        if "|" in text:
            text = _REPEATED_CELL_SEPARATORS.sub("|", text)
            text = _TRAILING_CELL_SEPARATORS.sub("", text).strip()
        if text:
            path = tuple(title for _, title in self._headings)
            self.blocks.append(Block(heading_path=path, text=text))

    def _heading(self, level: int, tag: Tag) -> None:
        self._flush()
        title = _clean(tag.get_text(" "))
        if not title:
            return
        self._headings = [(lvl, t) for lvl, t in self._headings if lvl < level]
        self._headings.append((level, title))

    def walk(self, node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                if not isinstance(child, PreformattedString):  # comments, doctype, CDATA
                    self._buffer.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name.lower()
            if name in _HEADING_LEVELS:
                self._heading(_HEADING_LEVELS[name], child)
            elif name == "br":
                self._buffer.append(" ")
            elif name in _CELL_TAGS:
                self.walk(child)
                self._buffer.append(" | ")
            elif name in _BLOCK_TAGS:
                self._flush()
                self.walk(child)
                self._flush()
            else:
                self.walk(child)

    def finish(self) -> list[Block]:
        self._flush()
        return self.blocks


def parse_html(source_id: str, html: str) -> ParsedDocument:
    """Parse an HTML page into heading-aware blocks.

    Args:
        source_id: Inventory id of the page.
        html: Raw HTML markup.

    Returns:
        The parsed document; headings ``h1``-``h6`` form the heading paths.
    """
    soup = BeautifulSoup(html, "html.parser")
    _drop_noise(soup)
    root = soup.body if soup.body is not None else soup
    walker = _HtmlWalker()
    walker.walk(root)
    return ParsedDocument(source_id=source_id, blocks=walker.finish())


# --------------------------------------------------------------------------- PDF

_PAGE_NUMBER = re.compile(
    r"^(?:(?:sayfa|page|s\.|p\.)\s*)?[-–—]?\s*\d{1,4}\s*[-–—]?(?:\s*(?:/|of)\s*\d{1,4})?$",
    re.IGNORECASE,
)
_ROMAN_PAGE = re.compile(r"^[ivxlc]{1,6}$")
# Table-of-contents rows: "2.1 Risk Değerlendirmesi ........ 5".
_TOC_LINE = re.compile(r"(?:\.\s?){4,}\s*\d{1,4}$|…\s*\d{1,4}$")
_NUMBERED_HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,4})\.?\s+(\S.*)$")
_SENTENCE_END = (".", ":", "!", "?", ";")
_NON_HEADING_END = (".", ",", ";", ":")
_HEADING_MAX_WORDS = 12
_TITLE_CASE_MAX_WORDS = 8
_EDGE_LINES = 3
_REPEAT_RATIO = 0.6
_MIN_PAGES_FOR_REPEATS = 3
_TITLE_CASE_SMALL_WORDS = frozenset(
    {"ve", "ile", "veya", "ya", "da", "de", "ki", "için", "gibi", "bir", "olan", "en", "mi"}
)


def _is_page_noise(line: str) -> bool:
    return bool(_PAGE_NUMBER.match(line) or _ROMAN_PAGE.match(line) or _TOC_LINE.search(line))


def _line_signature(line: str) -> str:
    """Comparison key for running headers/footers: digits masked, Turkish casefold."""
    return re.sub(r"\d+", "#", turkish_lower(line))


def remove_running_lines(pages: Sequence[list[str]]) -> list[list[str]]:
    """Drop headers/footers that repeat at the top or bottom of most pages.

    Args:
        pages: Non-empty, normalised lines per page.

    Returns:
        Pages without repeated edge lines; unchanged for documents under 3 pages.
    """
    if len(pages) < _MIN_PAGES_FOR_REPEATS:
        return [list(lines) for lines in pages]
    counts: Counter[str] = Counter()
    for lines in pages:
        edges = lines[:_EDGE_LINES] + lines[-_EDGE_LINES:]
        counts.update({_line_signature(line) for line in edges})
    threshold = max(2, math.ceil(_REPEAT_RATIO * len(pages)))
    running = {signature for signature, count in counts.items() if count >= threshold}
    cleaned: list[list[str]] = []
    for lines in pages:
        last = len(lines) - 1
        cleaned.append(
            [
                line
                for index, line in enumerate(lines)
                if not (
                    (index < _EDGE_LINES or last - index < _EDGE_LINES)
                    and _line_signature(line) in running
                )
            ]
        )
    return cleaned


def _starts_upper(word: str) -> bool:
    first = word[0]
    return first.isalpha() and first == turkish_upper(first)


def _heading_kind(line: str) -> tuple[str, int] | None:
    """Classify a PDF line as a heading, or return None for body text.

    Returns:
        ``("numbered", depth)`` for ``2.1 Başlık`` (depth from the numbering),
        ``("caps", 1)`` for all-caps lines, ``("title", 2)`` for short
        title-case lines; the second value is the offset below the enclosing
        numbered heading.
    """
    if line.endswith(_NON_HEADING_END) or len(line) > 120:
        return None
    numbered = _NUMBERED_HEADING.match(line)
    if numbered:
        title = numbered.group(2)
        words = title.split()
        if len(words) <= _HEADING_MAX_WORDS and _starts_upper(words[0]):
            return ("numbered", numbered.group(1).count(".") + 1)
        return None
    words = line.split()
    letters = [char for char in line if char.isalpha()]
    if len(letters) < 3 or len(words) > _HEADING_MAX_WORDS:
        return None
    if all(char.isupper() for char in letters):
        return ("caps", 1)
    if len(words) <= _TITLE_CASE_MAX_WORDS and _starts_upper(words[0]):
        significant = [
            word
            for word in words[1:]
            if turkish_lower(word) not in _TITLE_CASE_SMALL_WORDS and word[0].isalpha()
        ]
        if all(_starts_upper(word) for word in significant) and len(letters) >= 4:
            return ("title", 2)
    return None


def _join_lines(previous: str, line: str) -> str:
    """Append a wrapped line, undoing end-of-line hyphenation ("bası-\\nnç" -> "basınç")."""
    if not previous:
        return line
    if len(previous) > 1 and previous.endswith("-") and previous[-2].isalpha() and line:
        first = line[0]
        if first.isalpha() and first == turkish_lower(first):
            return previous[:-1] + line
    return f"{previous} {line}"


def parse_pdf_pages(source_id: str, pages: Sequence[str]) -> ParsedDocument:
    """Turn extracted PDF page texts into heading-aware blocks.

    Args:
        source_id: Inventory id of the document.
        pages: Raw text of every page, in order (as returned by ``extract_text``).

    Returns:
        The parsed document. Headings are detected heuristically, only at a
        sentence boundary: numbered headings take their depth from the
        numbering; all-caps lines nest one level and short title-case lines two
        levels below the last numbered heading (levels 1 and 2 without numbering).
    """
    page_lines = [
        [line for line in (normalize_text(raw) for raw in page.splitlines()) if line]
        for page in pages
    ]
    page_lines = [
        [line for line in lines if not _is_page_noise(line)]
        for lines in remove_running_lines(page_lines)
    ]
    blocks: list[Block] = []
    headings: list[tuple[int, str]] = []
    paragraph = ""
    previous_line: str | None = None
    previous_was_heading = False
    numbered_level = 0

    def flush() -> None:
        nonlocal paragraph
        text = _clean(paragraph)
        paragraph = ""
        if text:
            blocks.append(Block(heading_path=tuple(title for _, title in headings), text=text))

    for line in (line for lines in page_lines for line in lines):
        at_boundary = (
            previous_line is None or previous_was_heading or previous_line.endswith(_SENTENCE_END)
        )
        kind = _heading_kind(line) if at_boundary else None
        if kind is not None:
            flush()
            name, depth = kind
            if name == "numbered":
                numbered_level = level = depth
            else:
                level = numbered_level + depth
            headings = [(lvl, title) for lvl, title in headings if lvl < level]
            headings.append((level, _clean(line)))
            previous_was_heading = True
        else:
            paragraph = _join_lines(paragraph, line)
            previous_was_heading = False
        previous_line = strip_footnote_markers(line)
    flush()
    return ParsedDocument(source_id=source_id, blocks=blocks)


def parse_pdf(source_id: str, path: Path) -> ParsedDocument:
    """Extract text from a PDF file with pypdf and parse it.

    Args:
        source_id: Inventory id of the document.
        path: PDF file location.

    Returns:
        The parsed document.
    """
    from pypdf import PdfReader

    reader = PdfReader(path)
    return parse_pdf_pages(source_id, [page.extract_text() or "" for page in reader.pages])


def parse_source(entry: SourceEntry, raw_dir: Path) -> ParsedDocument:
    """Parse one inventory source from ``raw_dir`` according to its format.

    Args:
        entry: Inventory row.
        raw_dir: Directory holding the downloaded files.

    Returns:
        The parsed document.
    """
    path = entry.path(raw_dir)
    if entry.format == "html":
        raw = path.read_bytes()
        try:
            html = raw.decode("utf-8")
        except UnicodeDecodeError:
            html = raw.decode("windows-1254")  # Turkish legacy code page
        return parse_html(entry.id, html)
    return parse_pdf(entry.id, path)
