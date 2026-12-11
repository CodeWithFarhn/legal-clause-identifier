"""Keyword/regex baseline written strictly from CUAD_v1_README.txt category descriptions."""

import re

# Patterns derived from official CUAD v1 category definitions (never tuned on val errors).
BASELINE_PATTERNS: dict[str, list[re.Pattern]] = {
    "Governing Law": [
        re.compile(r"\bgoverned\s+by\b", re.I),
        re.compile(r"\bgoverning\s+law\b", re.I),
        re.compile(r"\bconstrued\s+in\s+accordance\s+with\s+the\s+laws?\b", re.I),
        re.compile(r"\bchoice\s+of\s+law\b", re.I),
        re.compile(r"\blaws?\s+of\s+the\s+(?:state|commonwealth|province|republic|kingdom)\s+of\b", re.I),
        re.compile(r"\bconflict\s+of\s+laws?\b", re.I),
    ],
    "Anti-Assignment": [
        re.compile(r"\b(?:may|shall)\s+not\s+(?:be\s+)?assign(?:ed)?\b", re.I),
        re.compile(r"\bno\s+assignment\b", re.I),
        re.compile(r"\banti[- ]?assignment\b", re.I),
        re.compile(
            r"\bassign(?:ment)?\b.{0,80}\b(?:prior\s+written\s+consent|written\s+consent|without\s+(?:the\s+)?(?:prior\s+)?consent)\b",
            re.I,
        ),
        re.compile(r"\b(?:prior\s+written\s+consent|written\s+consent)\b.{0,80}\bassign\b", re.I),
    ],
    "Cap On Liability": [
        re.compile(r"\blimitation\s+of\s+liability\b", re.I),
        re.compile(r"\baggregate\s+liability\b.{0,80}\b(?:not\s+exceed|limited\s+to|capped)\b", re.I),
        re.compile(
            r"\bliability\b.{0,60}\b(?:shall\s+not\s+exceed|will\s+not\s+exceed|limited\s+to\s+the\s+amount|maximum\s+liability)\b",
            re.I,
        ),
        re.compile(r"\bcap\s+on\s+liability\b", re.I),
        re.compile(r"\bin\s+no\s+event\s+shall\b.{0,80}\bliability\s+exceed\b", re.I),
    ],
    "Uncapped Liability": [
        re.compile(r"\buncapped\s+liability\b", re.I),
        re.compile(r"\bunlimited\s+liability\b", re.I),
        re.compile(
            r"\b(?:limitations?|caps?)\s+(?:of|on)\s+liability\b.{0,80}\b(?:shall\s+not\s+apply|do(?:es)?\s+not\s+apply|not\s+limit)\b",
            re.I,
        ),
        re.compile(r"\bnothing\s+in\s+this\b.{0,60}\b(?:limit|exclude)\b.{0,40}\bliability\b", re.I),
        re.compile(
            r"\b(?:not\s+apply|exclude[sd]?)\b.{0,80}\b(?:indemnif|confidentiality|infringement|gross\s+negligence|willful\s+misconduct)\b.{0,80}\bliability\b",
            re.I,
        ),
    ],
    "Termination For Convenience": [
        re.compile(
            r"\bterminat(?:e|ion)\s+(?:this\s+agreement\s+)?(?:for\s+convenience|without\s+cause|at\s+any\s+time|for\s+any\s+reason|with\s+or\s+without\s+cause)\b",
            re.I,
        ),
        re.compile(
            r"\bterminat(?:e|ion)\b.{0,80}\b(?:without\s+cause|for\s+convenience|for\s+any\s+reason|at\s+its\s+sole\s+discretion)\b",
            re.I,
        ),
        re.compile(r"\bmay\s+terminate\s+this\s+agreement\s+(?:at\s+any\s+time\s+)?upon\s+\d+\s+days?\b", re.I),
    ],
    "Renewal Term": [
        re.compile(r"\bautomatically\s+renew(?:ed|s|al)?\b", re.I),
        re.compile(r"\brenewal\s+term\b", re.I),
        re.compile(r"\bsuccessive\s+(?:one|two|three|\d+)[\s\-]*(?:\(\d+\)\s*)?(?:year|month)\b", re.I),
        re.compile(r"\boption\s+to\s+renew\b", re.I),
        re.compile(r"\bextended\s+for\s+(?:an\s+)?additional\b.{0,40}\b(?:year|month|term)\b", re.I),
    ],
    "Notice Period To Terminate Renewal": [
        re.compile(
            r"\b(?:written\s+)?notice\s+(?:of\s+)?(?:non[- ]?renewal|not\s+to\s+renew|to\s+terminate)\b.{0,80}\b(?:prior\s+to|before)\b.{0,60}\b(?:expir|renewal|end\s+of\s+the)\b",
            re.I,
        ),
        re.compile(
            r"\bunless\b.{0,80}\b(?:days?|months?)\b.{0,60}\b(?:written\s+)?notice\b.{0,60}\b(?:non[- ]?renewal|not\s+to\s+renew|prior\s+to\s+(?:the\s+)?(?:expir|end|renewal))\b",
            re.I,
        ),
        re.compile(
            r"\b(?:at\s+least\s+)?\d+\s*(?:\(\d+\)\s*)?(?:days?|months?)\s+(?:prior\s+)?(?:written\s+)?notice\b.{0,60}\b(?:non[- ]?renewal|not\s+to\s+renew|renewal)\b",
            re.I,
        ),
    ],
    "Non-Compete": [
        re.compile(r"\bnon[- ]?compet(?:e|ition)\b", re.I),
        re.compile(r"\b(?:shall|will)\s+not\s+(?:directly\s+or\s+indirectly\s+)?compete\b", re.I),
        re.compile(r"\bcovenant\s+not\s+to\s+compete\b", re.I),
        re.compile(r"\bcompeting\s+(?:product|service|business)\b", re.I),
    ],
    "Exclusivity": [
        re.compile(
            r"\bexclusive\s+(?:right|license|distributor|distribution|supplier|supply|provider|partner|dealing|basis|territory|requirements?)\b",
            re.I,
        ),
        re.compile(r"\bexclusivity\b", re.I),
        re.compile(r"\bsole\s+and\s+exclusive\b", re.I),
        re.compile(r"\bexclusively\s+(?:from|with|through|by)\b", re.I),
    ],
    "Audit Rights": [
        re.compile(r"\bright\s+to\s+(?:audit|inspect|examine)\b", re.I),
        re.compile(r"\baudit\s+(?:the\s+)?(?:books|records|accounts|facilities|compliance)\b", re.I),
        re.compile(r"\b(?:inspect|examine)\s+(?:and\s+audit\s+)?(?:the\s+)?(?:books|records|accounts|facilities)\b", re.I),
        re.compile(r"\bbooks\s+and\s+records\b.{0,80}\b(?:audit|inspect|examination)\b", re.I),
        re.compile(r"\bindependent\s+(?:certified\s+)?public\s+accountant\b", re.I),
    ],
}


def predict_baseline_for_category(texts: list[str], category: str) -> list[int]:
    """Return 0/1 predictions for a single category using regex pattern matching."""
    patterns = BASELINE_PATTERNS[category]
    return [1 if any(p.search(t) for p in patterns) else 0 for t in texts]


def predict_baseline_all(texts: list[str], categories: list[str]) -> dict[str, list[int]]:
    """Return {category: [0/1, ...]} for all requested categories."""
    return {cat: predict_baseline_for_category(texts, cat) for cat in categories}
