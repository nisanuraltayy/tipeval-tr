"""Tests for HTML/PDF parsing and cleanup (FR-2)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from tipeval.ingest.parse import (
    Block,
    normalize_text,
    parse_html,
    parse_pdf_pages,
    parse_source,
    remove_running_lines,
    strip_footnote_markers,
    turkish_lower,
    turkish_upper,
)
from tipeval.sources.inventory import SourceEntry

HTML = """<!DOCTYPE html>
<html><head><title>Rehber</title><style>p { color: red }</style>
<script>var x = "gizli";</script></head>
<body>
<nav><a href="/">Ana Sayfa</a> | <a href="/iletisim">İletişim</a></nav>
<header>Site başlığı</header>
<main>
<h1>Bası Yarası Bakımı</h1>
<p>Bası yarası, cilt ve alttaki dokuların&nbsp;uzun süreli
   basınç nedeniyle hasar görmesidir.<sup>1</sup></p>
<!-- yorum satırı -->
<h2>Risk Değerlendirmesi</h2>
<p>Riskli hastalar <b>Braden ölçeği</b> ile değerlendirilir [2].</p>
<ul><li>Hareket kısıtlılığı</li><li>Beslenme <i>yetersizliği</i></li></ul>
<h3>İzlem Sıklığı</h3>
<p>Değerlendirme her vardiyada yinelenir.</p>
<table><tr><td> </td></tr></table>
<table><tr><th>Evre</th><th>Tanım</th></tr><tr><td>1</td><td>Solmayan kızarıklık</td></tr></table>
<h2>Önleme</h2>
<p>Hasta iki saatte bir pozisyon değiştirir.</p>
<div hidden>gizli metin</div>
</main>
<footer>© 2026 Örnek Kurum</footer>
</body></html>
"""


def test_html_headings_and_noise() -> None:
    doc = parse_html("rehber", HTML)
    assert doc.source_id == "rehber"
    assert doc.blocks == [
        Block(
            ("Bası Yarası Bakımı",),
            "Bası yarası, cilt ve alttaki dokuların uzun süreli basınç nedeniyle hasar görmesidir.",
        ),
        Block(
            ("Bası Yarası Bakımı", "Risk Değerlendirmesi"),
            "Riskli hastalar Braden ölçeği ile değerlendirilir.",
        ),
        Block(("Bası Yarası Bakımı", "Risk Değerlendirmesi"), "Hareket kısıtlılığı"),
        Block(("Bası Yarası Bakımı", "Risk Değerlendirmesi"), "Beslenme yetersizliği"),
        Block(
            ("Bası Yarası Bakımı", "Risk Değerlendirmesi", "İzlem Sıklığı"),
            "Değerlendirme her vardiyada yinelenir.",
        ),
        Block(
            ("Bası Yarası Bakımı", "Risk Değerlendirmesi", "İzlem Sıklığı"),
            "Evre | Tanım",
        ),
        Block(
            ("Bası Yarası Bakımı", "Risk Değerlendirmesi", "İzlem Sıklığı"),
            "1 | Solmayan kızarıklık",
        ),
        Block(("Bası Yarası Bakımı", "Önleme"), "Hasta iki saatte bir pozisyon değiştirir."),
    ]
    text = " ".join(block.text for block in doc.blocks)
    for noise in ("gizli", "Ana Sayfa", "Site başlığı", "Örnek Kurum", "yorum", "color"):
        assert noise not in text


def test_html_without_body_or_headings() -> None:
    doc = parse_html("x", "<p>Sadece   bir\n paragraf.</p>")
    assert doc.blocks == [Block((), "Sadece bir paragraf.")]


def test_turkish_casing() -> None:
    assert turkish_upper("ılık iğne") == "ILIK İĞNE"
    assert turkish_lower("ILIK İĞNE") == "ılık iğne"
    assert turkish_lower("İZLEM") == "izlem"


def test_normalize_and_footnotes() -> None:
    assert normalize_text("a\u00a0 b\u00ad\u200bc\n d") == "a bc d"
    assert normalize_text("i\u0307") == "i\u0307"  # NFC keeps a combining dot on i
    assert (
        strip_footnote_markers("ülseri¹ ve yarası.12 Bu [3, 4] alan") == "ülseri ve yarası. Bu alan"
    )
    assert strip_footnote_markers("basıncı12 azaltır") == "basıncı azaltır"
    # Measurements and decimals are not footnotes.
    assert strip_footnote_markers("1.5 cm2 alan, Evre 2.") == "1.5 cm2 alan, Evre 2."


def test_remove_running_lines() -> None:
    bodies = ["Birinci içerik.", "İkinci içerik.", "Üçüncü içerik.", "Dördüncü içerik."]
    pages = [["Bası Yarası Rehberi 2024", body, f"Sayfa {n}"] for n, body in enumerate(bodies, 1)]
    assert remove_running_lines(pages) == [[body] for body in bodies]
    # Too few pages to tell running lines from content.
    assert remove_running_lines(pages[:2]) == pages[:2]


PDF_PAGES = [
    "ULUSAL BASI YARASI REHBERİ\n"
    "1 Giriş\n"
    "Bası yarası önlenebilir bir sağlık sorunu-\n"
    "dur ve hasta güvenliğinin göstergesidir.\n"
    "1\n",
    "ULUSAL BASI YARASI REHBERİ\n"
    "1.1 Tanımlar\n"
    "Bası yarası, kemik çıkıntıları üzerinde gelişen lokal doku hasarıdır.3\n"
    "Risk Faktörleri ve Değerlendirme\n"
    "Hareketsizlik ve nem en sık görülen risk\n"
    "Faktörleri Arasındadır.\n"
    "- 2 -\n",
    "ULUSAL BASI YARASI REHBERİ\n2 Önleme\nPozisyon iki saatte bir değiştirilir.\nSayfa 3 / 3\n",
]


def test_pdf_pages_headings_and_cleanup() -> None:
    doc = parse_pdf_pages("ulusal", PDF_PAGES)
    assert doc.blocks == [
        Block(
            ("1 Giriş",),
            "Bası yarası önlenebilir bir sağlık sorunudur ve hasta güvenliğinin göstergesidir.",
        ),
        Block(
            ("1 Giriş", "1.1 Tanımlar"),
            "Bası yarası, kemik çıkıntıları üzerinde gelişen lokal doku hasarıdır.",
        ),
        Block(
            ("1 Giriş", "1.1 Tanımlar", "Risk Faktörleri ve Değerlendirme"),
            # A title-case line in the middle of a sentence is not a heading.
            "Hareketsizlik ve nem en sık görülen risk Faktörleri Arasındadır.",
        ),
        Block(("2 Önleme",), "Pozisyon iki saatte bir değiştirilir."),
    ]


def test_pdf_all_caps_heading_and_toc() -> None:
    pages = [
        "İÇİNDEKİLER\n1 Giriş ........ 3\n2 Önleme ....... 5\n",
        "GENEL BİLGİ\nCilt her gün kontrol edilir.\n",
    ]
    doc = parse_pdf_pages("x", pages)
    assert doc.blocks == [Block(("GENEL BİLGİ",), "Cilt her gün kontrol edilir.")]


def test_parse_source_dispatches_html(tmp_path: Path) -> None:
    (tmp_path / "page.html").write_text("<h1>Başlık</h1><p>İçerik metni.</p>", encoding="utf-8")
    entry = SourceEntry(
        id="page",
        title="Sayfa",
        publisher="Yayıncı",
        url="https://example.org",
        accessed=date(2026, 11, 20),
        license="CC-BY-4.0",
        permission="open_license",
        language="tr",
        format="html",
        file="page.html",
    )
    assert parse_source(entry, tmp_path).blocks == [Block(("Başlık",), "İçerik metni.")]


def test_parse_source_legacy_turkish_encoding(tmp_path: Path) -> None:
    (tmp_path / "eski.html").write_bytes("<p>Şişli ağrı</p>".encode("windows-1254"))
    entry = SourceEntry(
        id="eski",
        title="Eski",
        publisher="Yayıncı",
        url="https://example.org",
        accessed=date(2026, 11, 20),
        license="unknown",
        permission="written_permission",
        language="tr",
        format="html",
        file="eski.html",
    )
    assert parse_source(entry, tmp_path).blocks == [Block((), "Şişli ağrı")]
