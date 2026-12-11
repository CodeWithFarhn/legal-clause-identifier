"""Forward-chaining inference engine with firing trace for every derived flag."""

from dataclasses import dataclass
from legal_ai.reasoning.rules import RULES, Rule


@dataclass
class FiringTrace:
    """Record of one rule firing during forward chaining."""

    rule: Rule
    iteration: int
    matched_true: list[str]
    matched_false: list[str]
    derived_fact: str


def build_working_memory(kb: dict) -> set[str]:
    """Convert extracted contract KB into a set of atomic propositional facts."""
    wm: set[str] = set()
    for cat, cl_list in kb["category_clauses"].items():
        if cl_list:
            wm.add(f"has_clause:{cat}")

    term_days = kb.get("termination_notice_days", [])
    if term_days:
        wm.add("has_fact:termination_notice_period")
        if min(term_days) < 30:
            wm.add("has_fact:short_termination_notice")

    if kb.get("renewal_notice_days"):
        wm.add("has_fact:renewal_notice_period")

    if kb.get("liability_caps"):
        wm.add("has_fact:liability_cap_extracted")

    if kb.get("governing_laws"):
        wm.add("has_fact:governing_law_jurisdiction")

    return wm


def run_forward_chaining(
    kb: dict,
    rules: list[Rule] | None = None,
) -> tuple[set[str], list[FiringTrace]]:
    """Iteratively fire matching rules until fixpoint, returning (working_memory, traces)."""
    active_rules = rules if rules is not None else RULES
    wm = build_working_memory(kb)
    traces: list[FiringTrace] = []
    fired_ids: set[str] = set()

    iteration = 0
    changed = True
    while changed:
        changed = False
        iteration += 1
        for rule in active_rules:
            if rule.rule_id in fired_ids:
                continue
            true_ok = all(cond in wm for cond in rule.required_true)
            false_ok = all(cond not in wm for cond in rule.required_false)
            if true_ok and false_ok:
                derived = f"flag:{rule.flag_name}"
                wm.add(derived)
                fired_ids.add(rule.rule_id)
                traces.append(
                    FiringTrace(
                        rule=rule,
                        iteration=iteration,
                        matched_true=list(rule.required_true),
                        matched_false=[f"NOT({c})" for c in rule.required_false],
                        derived_fact=derived,
                    )
                )
                changed = True

    return wm, traces
