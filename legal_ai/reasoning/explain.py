"""Generate traceable, human-readable explanations for every fired rule."""

from dataclasses import dataclass
from legal_ai.reasoning.engine import FiringTrace

DISCLAIMER = "Informational flag only — not legal advice."


@dataclass
class Explanation:
    """Complete audit trace for one fired informational flag."""

    rule_id: str
    flag_name: str
    message: str
    contract_id: str
    iteration: int
    clause_numbers: list[str]
    supporting_texts: list[str]
    facts_used: list[str]
    disclaimer: str = DISCLAIMER

    def is_complete(self) -> bool:
        """Check that rule ID, supporting text/evidence, facts used, and disclaimer are present."""
        return bool(
            self.rule_id
            and self.flag_name
            and self.facts_used
            and self.supporting_texts
            and all(bool(t.strip()) for t in self.supporting_texts)
            and self.disclaimer == DISCLAIMER
        )

    def format_text(self) -> str:
        cnums = ", ".join(self.clause_numbers) if self.clause_numbers else "N/A (absence rule)"
        facts_str = "; ".join(self.facts_used)
        snippets = " | ".join(f'"{t[:240]}{"..." if len(t) > 240 else ""}"' for t in self.supporting_texts[:2])
        return (
            f"[{self.rule_id}] Flag: {self.flag_name} ({self.message})\n"
            f"  Contract: {self.contract_id} | Forward-chain pass: {self.iteration} | Clause(s): {cnums}\n"
            f"  Facts used: {facts_str}\n"
            f"  Supporting text: {snippets}\n"
            f"  Notice: {self.disclaimer}"
        )


def build_explanations(kb: dict, traces: list[FiringTrace]) -> list[Explanation]:
    """Turn fired rule traces + contract KB into complete Explanation objects."""
    explanations: list[Explanation] = []
    cid = kb["contract_id"]

    for tr in traces:
        rule = tr.rule
        clause_nums: list[str] = []
        texts: list[str] = []

        for cat in rule.supporting_categories:
            for cl in kb["category_clauses"].get(cat, []):
                cnum = cl.get("clause_number", "") or f"#{cl.get('clause_index', 0)}"
                clause_nums.append(cnum)
                texts.append(cl["text"])

        # Absence rules (e.g., R2 missing governing law) have no positive clause text; state explicitly
        if not texts:
            texts = ["[No matching clause found in contract — absence rule triggered]"]

        facts_used = list(tr.matched_true) + list(tr.matched_false)
        # Attach extracted numeric/entity details when relevant
        if rule.rule_id in ("R1", "R9") and kb.get("termination_notice_days"):
            facts_used.append(f"termination_notice_days={kb['termination_notice_days']}")
        if rule.rule_id == "R4" and kb.get("renewal_notice_days"):
            facts_used.append(f"renewal_notice_days={kb['renewal_notice_days']}")

        explanations.append(
            Explanation(
                rule_id=rule.rule_id,
                flag_name=rule.flag_name,
                message=rule.description,
                contract_id=cid,
                iteration=tr.iteration,
                clause_numbers=clause_nums,
                supporting_texts=texts,
                facts_used=facts_used,
            )
        )
    return explanations
