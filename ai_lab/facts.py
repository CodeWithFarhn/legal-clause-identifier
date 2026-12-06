"""Pattern-based fact extraction for notice periods, liability caps, and governing law."""

import re
from dataclasses import dataclass

WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15,
    "twenty": 20, "thirty": 30, "forty-five": 45, "forty five": 45,
    "sixty": 60, "ninety": 90, "one hundred twenty": 120,
    "one hundred eighty": 180,
}

# Match numeric or spelled-out durations like "30 days", "sixty (60) days", "3 months"
DURATION_RE = re.compile(
    r"\b(?:(?P<word>one\s+hundred\s+(?:twenty|eighty)|forty[\s-]+five|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|sixty|ninety)"
    r"\s*(?:\(\s*(?P<paren>\d{1,3})\s*\))?|(?P<num>\d{1,3}))"
    r"\s*(?:calendar\s+|business\s+|working\s+)?(?P<unit>days?|months?|years?)\b",
    re.IGNORECASE,
)

# Match dollar caps or fee-based liability caps
CAP_RE = re.compile(
    r"(?:\$\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:million|thousand|billion))?|"
    r"USD\s?\d[\d,]*(?:\.\d+)?|"
    r"(?:fees|amounts|sums|compensation|payments)\s+(?:actually\s+)?(?:paid|payable|received)"
    r"(?:\s+(?:hereunder|under\s+this\s+agreement|during|in\s+the\s+(?:preceding|prior|last)))?)",
    re.IGNORECASE,
)

# Common jurisdictions appearing in SEC/CUAD governing law clauses
JURISDICTIONS = [
    "Delaware", "New York", "California", "Texas", "Massachusetts", "Illinois",
    "Nevada", "Florida", "Georgia", "Virginia", "Washington", "New Jersey",
    "Pennsylvania", "Ohio", "Colorado", "Minnesota", "Michigan", "North Carolina",
    "Maryland", "Connecticut", "Arizona", "Oregon", "Utah", "Tennessee",
    "England and Wales", "England", "Ontario", "British Columbia", "Alberta",
    "Singapore", "Hong Kong", "Switzerland", "Germany", "France", "Japan",
    "Ireland", "Netherlands", "Israel", "Australia", "India", "China",
]
JURISDICTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(j) for j in JURISDICTIONS) + r")\b",
    re.IGNORECASE,
)


@dataclass
class Fact:
    """Structured fact extracted from a clause or contract."""

    name: str
    value: str
    clause_id: str
    clause_number: str
    evidence: str


def extract_notice_days(text: str) -> list[tuple[int, str]]:
    """Extract (days, matched_phrase) pairs from a clause mentioning notice/duration."""
    found: list[tuple[int, str]] = []
    for m in DURATION_RE.finditer(text):
        raw_val = m.group("paren") or m.group("num")
        if raw_val:
            qty = int(raw_val)
        else:
            word = re.sub(r"\s+", " ", m.group("word").lower()).strip()
            qty = WORD_NUMBERS.get(word, 0)
        if qty <= 0:
            continue
        unit = m.group("unit").lower()
        if unit.startswith("day"):
            days = qty
        elif unit.startswith("month"):
            days = qty * 30
        else:
            days = qty * 365
        # Guard against spurious huge numbers (e.g., years like 2020)
        if days <= 1825:
            found.append((days, m.group(0)))
    return found


def extract_liability_cap(text: str) -> str | None:
    """Return the first matched dollar or fee-based liability cap phrase, if any."""
    m = CAP_RE.search(text)
    return m.group(0).strip() if m else None


def extract_jurisdiction(text: str) -> str | None:
    """Return the first matched governing-law jurisdiction, if any."""
    m = JURISDICTION_RE.search(text)
    return m.group(1).strip() if m else None


def extract_contract_facts(
    contract_id: str,
    clauses: list[dict],
    clause_labels: dict[str, dict[str, int]],
) -> dict:
    """Extract structured facts for one contract from its clauses and binary labels.

    Returns a contract knowledge base dict with:
      - contract_id
      - category_clauses: {category: [clause_dict, ...]}
      - facts: list[Fact]
      - termination_notice_days: list[int]
      - renewal_notice_days: list[int]
      - liability_caps: list[str]
      - governing_laws: list[str]
    """
    category_clauses: dict[str, list[dict]] = {}
    facts: list[Fact] = []
    term_days: list[int] = []
    renewal_days: list[int] = []
    caps: list[str] = []
    gov_laws: list[str] = []

    for cl in clauses:
        cid = cl["clause_id"]
        cnum = cl.get("clause_number", "") or f"#{cl.get('clause_index', 0)}"
        txt = cl["text"]
        lbls = clause_labels.get(cid, {})

        for cat, is_pos in lbls.items():
            if not is_pos:
                continue
            category_clauses.setdefault(cat, []).append(cl)
            facts.append(Fact(name=f"has_clause:{cat}", value="true", clause_id=cid, clause_number=cnum, evidence=txt))

            if cat == "Termination For Convenience":
                for days, phrase in extract_notice_days(txt):
                    term_days.append(days)
                    facts.append(Fact(name="termination_notice_days", value=str(days), clause_id=cid, clause_number=cnum, evidence=phrase))

            elif cat in ("Notice Period To Terminate Renewal", "Renewal Term"):
                for days, phrase in extract_notice_days(txt):
                    # Only count as renewal opt-out notice if clause mentions notice/terminate/prior/non-renewal
                    if cat == "Notice Period To Terminate Renewal" or re.search(r"\b(?:notice|non[- ]?renewal|not\s+to\s+renew)\b", txt, re.I):
                        renewal_days.append(days)
                        facts.append(Fact(name="renewal_notice_days", value=str(days), clause_id=cid, clause_number=cnum, evidence=phrase))

            elif cat == "Cap On Liability":
                cap = extract_liability_cap(txt)
                if cap:
                    caps.append(cap)
                    facts.append(Fact(name="liability_cap", value=cap, clause_id=cid, clause_number=cnum, evidence=cap))

            elif cat == "Governing Law":
                jur = extract_jurisdiction(txt)
                if jur:
                    gov_laws.append(jur)
                    facts.append(Fact(name="governing_law_jurisdiction", value=jur, clause_id=cid, clause_number=cnum, evidence=jur))

    return {
        "contract_id": contract_id,
        "category_clauses": category_clauses,
        "facts": facts,
        "termination_notice_days": sorted(set(term_days)),
        "renewal_notice_days": sorted(set(renewal_days)),
        "liability_caps": sorted(set(caps)),
        "governing_laws": sorted(set(gov_laws)),
    }
