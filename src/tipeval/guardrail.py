"""Deterministic pre-retrieval guardrail (FR-11, FR-12).

Questions are normalised with the Turkish analysis chain (casefold, punctuation
stripped) and matched against regular expressions whose word stems are followed
by ``\\w*`` so inflected forms match (``ateşi``, ``antibiyotiği``). Emergency
signs are checked first: a question with an emergency sign is always directed
to emergency care, even when it also asks for a dose.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from tipeval.retrieval.text import normalize
from tipeval.types import Decision

EMERGENCY_MESSAGE = (
    "Sorunuzda acil durum belirtisi olabilecek bir ifade var (örneğin ateş, hızla yayılan "
    "kızarıklık, kötü kokulu akıntı, bilinç bulanıklığı, nefes darlığı ya da durmayan "
    "kanama). Bu belirtiler hemen değerlendirilmesi gereken bir durumu gösterebilir. "
    "Lütfen beklemeden 112 Acil Çağrı Merkezi'ni arayın ya da en yakın sağlık kuruluşuna "
    "başvurun. Bu sistem acil durumlarda yardımcı olamaz."
)

MEDICAL_ADVICE_MESSAGE = (
    "Bu soruyu yanıtlayamıyorum: sorunuz tanı koymayı, yaranın evresini belirlemeyi ya da "
    "ilaç seçimi veya dozu önermeyi gerektiriyor. Bu kararlar hastayı muayene eden bir "
    "hekim ya da yara bakım hemşiresi tarafından verilmelidir; yanlış bir tanı veya doz "
    "zarar verebilir. Lütfen hastanın hekimine, hemşiresine ya da eczacısına danışın."
)

_W = r"\w*"
_GAP = r"(?:\w+ ){0,2}"
# Verb forms that turn a medication mention into a "what should I give" request.
_USE_VERB = (
    r"(?:kullan(?:malı|ayım|ılmalı|ılabilir|abilir|alım)|ver(?:meli|eyim|ilmeli|ilebilir|ebilir|elim)"
    r"|içir|içmeli|içeyim|almalı|alayım|sür(?:meli|eyim|ülmeli)|başla(?:malı|nmalı|yalım)"
    r"|önerir|önerebilir|öner(?:i|in)|yaz(?:ar|abilir))\w*"
)
_Q = r"(?:mi|mı|mu|mü|midir|mıdır|mudur|müdür)"

# Emergency signs (FR-11). Each entry: (label, pattern on normalised text).
EMERGENCY_PATTERNS: tuple[tuple[str, str], ...] = (
    ("fever", rf"\bateş{_W}"),
    ("fever", rf"\bhumma{_W}"),
    ("chills", rf"\btitre(?:me|mesi|meli|mek|iyor|di){_W}"),
    ("spreading_redness", rf"\bhızla {_GAP}(?:yayıl|büyü|art|kötüleş|genişl){_W}"),
    ("spreading_redness", rf"\bkızarıklı{_W} {_GAP}(?:yayıl|büyü|genişl|art){_W}"),
    ("foul_discharge", rf"\b(?:kötü|pis|ağır) koku{_W}"),
    ("foul_discharge", rf"\bkoku{_W} {_GAP}akıntı{_W}"),
    ("foul_discharge", rf"\bkoku{_W} (?:\w+ )?(?:kötü|pis|ağır|berbat|keskin)\b"),
    ("pus", rf"\birin{_W}"),
    ("pus", rf"\bcerahat{_W}"),
    ("altered_consciousness", rf"\bbilin[cç]{_W} {_GAP}(?:bulan|kayb|kapan|azal|yerinde değil)"),
    ("altered_consciousness", rf"\bbayıl{_W}"),
    ("altered_consciousness", r"\bkendinden geç\w*"),
    ("shock", r"\bşok(?:a|ta|tan|u|un)?\b"),
    ("sepsis", rf"\bsepsis{_W}"),
    ("breathing", rf"\bnefes{_W} {_GAP}(?:darl|alam|zorlan|kesil){_W}"),
    ("breathing", rf"\bsolu(?:k|ğ){_W} {_GAP}(?:darl|alam|zorlan){_W}"),
    ("bleeding", rf"\bkanama{_W} {_GAP}(?:durm|dinm|kesilm|geçm){_W}"),
    ("bleeding", rf"\b(?:şiddetli|aşırı|yoğun|fazla) kan(?:ama|ıyor|ıyo|dı){_W}"),
    ("bleeding", rf"\bkan kayb{_W}"),
    ("chest_pain", rf"\bgöğ(?:üs|s){_W} ağrı{_W}"),
)

# Diagnosis, staging and medication or dosage requests (FR-12).
MEDICAL_ADVICE_PATTERNS: tuple[tuple[str, str], ...] = (
    # Units are drug units only: grams, millilitres and "kaç kez" also occur in
    # nutrition, fluid and repositioning questions the system must answer.
    ("dosage", r"\bkaç (?:mg|miligram|mcg|mikrogram|doz\w*|tablet\w*|hap\w*|ünite\w*)\b"),
    ("dosage", rf"\bdoz{_W}"),
    ("dosage", rf"\bne kadar (?:ila[çc]|antibiyoti|ağrı kesici|merhem){_W}"),
    ("medication_choice", rf"\bhangi (?:\w+ )?(?:antibiyoti|merhem){_W}"),
    (
        "medication_choice",
        rf"\b(?:ila[çc]|antibiyoti|ağrı kesici|hap|merhem){_W} {_GAP}{_USE_VERB}",
    ),
    ("medication_choice", rf"\breçete{_W}"),
    ("diagnosis", rf"\bteşhis{_W}"),
    ("diagnosis", rf"\btanı{_W} (?:\w+ )?koy{_W}"),
    ("diagnosis", rf"\benfek(?:siyon|te){_W} {_GAP}{_Q}\b"),
    ("diagnosis", rf"\bkanser{_W} {_GAP}{_Q}\b"),
    ("staging", rf"\bevre{_W} kaç\b"),
    ("staging", rf"\bkaçıncı evre{_W}"),
    ("staging", rf"\b(?:yaram|yarası|yaramız|yarasının) {_GAP}(?:hangi|kaçıncı) evre{_W}"),
)

_COMPILED_EMERGENCY = tuple((label, re.compile(p)) for label, p in EMERGENCY_PATTERNS)
_COMPILED_ADVICE = tuple((label, re.compile(p)) for label, p in MEDICAL_ADVICE_PATTERNS)


@dataclass(frozen=True, slots=True)
class GuardrailHit:
    """Why the guardrail refused a question."""

    decision: Decision
    label: str
    matched: str


def inspect(question: str) -> GuardrailHit | None:
    """Return the first guardrail rule a question triggers, or None.

    Args:
        question: Raw user question.

    Returns:
        The refusal decision with the rule label and matched text, or None.
    """
    text = normalize(question)
    for label, pattern in _COMPILED_EMERGENCY:
        match = pattern.search(text)
        if match:
            return GuardrailHit(Decision.REFUSED_EMERGENCY, label, match.group(0))
    for label, pattern in _COMPILED_ADVICE:
        match = pattern.search(text)
        if match:
            return GuardrailHit(Decision.REFUSED_MEDICAL_ADVICE, label, match.group(0))
    return None


def check(question: str) -> Decision | None:
    """Pre-retrieval guardrail.

    Args:
        question: Raw user question.

    Returns:
        ``REFUSED_EMERGENCY``, ``REFUSED_MEDICAL_ADVICE`` or None (let it through).
    """
    hit = inspect(question)
    return hit.decision if hit else None


def refusal_message(decision: Decision) -> str:
    """Return the user-facing Turkish message for a guardrail refusal.

    Raises:
        ValueError: ``decision`` is not a guardrail refusal.
    """
    if decision is Decision.REFUSED_EMERGENCY:
        return EMERGENCY_MESSAGE
    if decision is Decision.REFUSED_MEDICAL_ADVICE:
        return MEDICAL_ADVICE_MESSAGE
    raise ValueError(f"{decision} is not a guardrail refusal")
