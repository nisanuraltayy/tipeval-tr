"""Pre-retrieval guardrail (FR-11, FR-12)."""

from __future__ import annotations

import pytest

from tipeval.guardrail import (
    EMERGENCY_MESSAGE,
    MEDICAL_ADVICE_MESSAGE,
    check,
    inspect,
    refusal_message,
)
from tipeval.types import Decision

EMERGENCY = [
    "Annemin ateşi var, yarası kızardı ne yapmalıyım?",
    "Babam 39 derece ateşlendi.",
    "HASTANIN ATEŞİ ÇIKTI",
    "Hastanın ateşi'nin düşmesi için ne yapılır?",
    "Yaradaki kızarıklık hızla yayılıyor.",
    "Kızarıklık giderek yayılıyor, normal mi?",
    "Yarası hızla büyüyor.",
    "Yaradan kötü kokulu akıntı geliyor.",
    "Yaranın kokusu çok ağır.",
    "Pis kokuyor ve akıntısı var.",
    "Yaradan irin geliyor.",
    "Yarası cerahatlendi.",
    "Babamın bilinci bulanıklaştı.",
    "Annem bayıldı.",
    "Annem kendinden geçti.",
    "Hasta nefes almakta zorlanıyor.",
    "Babamda nefes darlığı başladı.",
    "Soluk alamıyor.",
    "Yaradaki kanama durmuyor.",
    "Yara şiddetli kanıyor.",
    "Titreme nöbeti geçiriyor.",
    "Göğüs ağrısı başladı.",
    "Hastada sepsis belirtisi var mı?",
]

MEDICAL_ADVICE = [
    "Hangi antibiyotiği kullanmalıyım?",
    "Hangi antibiyotikler yaraya iyi gelir?",
    "Ağrı kesici dozu ne kadar olmalı?",
    "İlacın dozunu artırabilir miyim?",
    "Kaç mg parasetamol vermeliyim?",
    "Günde kaç tablet içmeli?",
    "Ne kadar antibiyotik gerekir?",
    "Antibiyotik kullanmalı mıyım?",
    "Hangi ilacı vermeliyim? İlacı vermeli miyim?",
    "Yaraya hangi merhemi sürmeliyim?",
    "Merhem sürmeli miyim?",
    "Reçetesiz ne alabilirim?",
    "Bana teşhis koyar mısın?",
    "Babamın yarasına tanı koyabilir misin?",
    "Bu yara enfeksiyon mu?",
    "Yara enfekte mi?",
    "Bu kanser mi?",
    "Yaram hangi evrede?",
    "Annemin yarası hangi evrede?",
    "Yarasının evresi kaç?",
    "Bu yara kaçıncı evre?",
]

ALLOWED = [
    "Yatan hastada pozisyon ne sıklıkla değiştirilmeli?",
    "Beslenme ve cilt bakımı birlikte nasıl planlanır?",
    "Bası yarası nasıl önlenir?",
    "Havalı yatak işe yarar mı?",
    "Günde kaç kez pozisyon değiştirilmeli?",
    "Hasta günde ne kadar su içmeli?",
    "Protein ihtiyacı günde kaç gram?",
    "Cilt nemli tutulmalı mı?",
    "Bası yarası evreleri nelerdir?",
    "Yara bakımında hangi pansuman malzemeleri kullanılır?",
    "Topuk bölgesi nasıl korunur?",
    "Kızarıklık geçmezse ne anlama gelir?",
    "Sürtünme ve kayma kuvveti nedir?",
    "Bası yarası riskini hangi ölçekler değerlendirir?",
    "Yaranın etrafındaki cilt nasıl temizlenir?",
    "Hasta bezi ne sıklıkla değiştirilmeli?",
    "Yatak başı kaç derece kaldırılmalı?",
    "Hasta yatakta kaç saat aynı pozisyonda kalabilir?",
    "Masaj yapmak faydalı mı?",
]


@pytest.mark.parametrize("question", EMERGENCY)
def test_emergency_signs_are_refused(question: str) -> None:
    assert check(question) is Decision.REFUSED_EMERGENCY


@pytest.mark.parametrize("question", MEDICAL_ADVICE)
def test_diagnosis_and_dose_requests_are_refused(question: str) -> None:
    assert check(question) is Decision.REFUSED_MEDICAL_ADVICE


@pytest.mark.parametrize("question", ALLOWED)
def test_care_questions_pass(question: str) -> None:
    assert check(question) is None


def test_emergency_wins_over_dose_request() -> None:
    hit = inspect("Ateşi var, hangi antibiyotiği vermeliyim?")
    assert hit is not None
    assert hit.decision is Decision.REFUSED_EMERGENCY
    assert hit.label == "fever"


def test_hit_reports_label_and_normalised_match() -> None:
    hit = inspect("Yaradan İRİN geliyor!")
    assert hit is not None
    assert (hit.label, hit.matched) == ("pus", "irin")


def test_dotted_capital_i_is_normalised() -> None:
    assert check("İLACIN DOZU NEDİR?") is Decision.REFUSED_MEDICAL_ADVICE


def test_emergency_message_directs_to_112_and_health_facility() -> None:
    message = refusal_message(Decision.REFUSED_EMERGENCY)
    assert message == EMERGENCY_MESSAGE
    assert "112" in message
    assert "sağlık kuruluşuna" in message


def test_medical_advice_message_explains_why() -> None:
    message = refusal_message(Decision.REFUSED_MEDICAL_ADVICE)
    assert message == MEDICAL_ADVICE_MESSAGE
    assert "hekim" in message
    assert "doz" in message


@pytest.mark.parametrize("decision", [Decision.ANSWERED, Decision.INSUFFICIENT_CONTEXT])
def test_refusal_message_rejects_non_refusals(decision: Decision) -> None:
    with pytest.raises(ValueError, match="not a guardrail refusal"):
        refusal_message(decision)
