"""Predefined transparent rule base (R1-R10) for informational contract review flags."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rule:
    """Declarative IF-THEN rule over contract-level boolean facts and derived flags."""

    rule_id: str
    flag_name: str
    description: str
    required_true: tuple[str, ...] = field(default_factory=tuple)
    required_false: tuple[str, ...] = field(default_factory=tuple)
    supporting_categories: tuple[str, ...] = field(default_factory=tuple)


RULES: list[Rule] = [
    Rule(
        rule_id="R1",
        flag_name="termination_without_notice",
        description="Termination for convenience present without an extracted notice period - review recommended",
        required_true=("has_clause:Termination For Convenience",),
        required_false=("has_fact:termination_notice_period",),
        supporting_categories=("Termination For Convenience",),
    ),
    Rule(
        rule_id="R2",
        flag_name="missing_governing_law",
        description="Governing law clause not identified in contract",
        required_true=(),
        required_false=("has_clause:Governing Law",),
        supporting_categories=(),
    ),
    Rule(
        rule_id="R3",
        flag_name="uncapped_liability_risk",
        description="Uncapped liability clause present with no visible Cap On Liability - review recommended",
        required_true=("has_clause:Uncapped Liability",),
        required_false=("has_clause:Cap On Liability",),
        supporting_categories=("Uncapped Liability",),
    ),
    Rule(
        rule_id="R4",
        flag_name="auto_renewal_without_opt_out",
        description="Renewal term present without a visible opt-out notice period",
        required_true=("has_clause:Renewal Term",),
        required_false=(
            "has_clause:Notice Period To Terminate Renewal",
            "has_fact:renewal_notice_period",
        ),
        supporting_categories=("Renewal Term",),
    ),
    Rule(
        rule_id="R5",
        flag_name="non_compete_present",
        description="Non-compete restriction present - review scope and duration",
        required_true=("has_clause:Non-Compete",),
        required_false=(),
        supporting_categories=("Non-Compete",),
    ),
    Rule(
        rule_id="R6",
        flag_name="anti_assignment_present",
        description="Transfer or assignment of the contract is restricted",
        required_true=("has_clause:Anti-Assignment",),
        required_false=(),
        supporting_categories=("Anti-Assignment",),
    ),
    Rule(
        rule_id="R7",
        flag_name="exclusivity_present",
        description="Exclusivity commitment present - review commercial lock-in",
        required_true=("has_clause:Exclusivity",),
        required_false=(),
        supporting_categories=("Exclusivity",),
    ),
    Rule(
        rule_id="R8",
        flag_name="audit_rights_present",
        description="Audit rights obligation present - review compliance scope",
        required_true=("has_clause:Audit Rights",),
        required_false=(),
        supporting_categories=("Audit Rights",),
    ),
    Rule(
        rule_id="R9",
        flag_name="short_termination_notice",
        description="Termination-for-convenience notice period under 30 days - review recommended",
        required_true=(
            "has_clause:Termination For Convenience",
            "has_fact:short_termination_notice",
        ),
        required_false=(),
        supporting_categories=("Termination For Convenience",),
    ),
    Rule(
        rule_id="R10",
        flag_name="combined_commercial_restriction",
        description="Both Non-Compete and Exclusivity flags fired - elevated commercial restriction review",
        required_true=(
            "flag:non_compete_present",
            "flag:exclusivity_present",
        ),
        required_false=(),
        supporting_categories=("Non-Compete", "Exclusivity"),
    ),
]
