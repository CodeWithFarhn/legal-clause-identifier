% Mirror of ai_lab/rules.py (R1-R10) in SWI-Prolog for cross-checking.
% Dynamic predicates are asserted per contract by ai_lab/check_prolog.py.

:- dynamic has_clause/1.
:- dynamic has_fact/1.

% R1: Termination for convenience without extracted notice period
fired_rule('R1', termination_without_notice) :-
    has_clause('Termination For Convenience'),
    \+ has_fact(termination_notice_period).

% R2: Missing governing law clause
fired_rule('R2', missing_governing_law) :-
    \+ has_clause('Governing Law').

% R3: Uncapped liability without Cap On Liability
fired_rule('R3', uncapped_liability_risk) :-
    has_clause('Uncapped Liability'),
    \+ has_clause('Cap On Liability').

% R4: Renewal term without visible opt-out notice period
fired_rule('R4', auto_renewal_without_opt_out) :-
    has_clause('Renewal Term'),
    \+ has_clause('Notice Period To Terminate Renewal'),
    \+ has_fact(renewal_notice_period).

% R5: Non-compete restriction present
fired_rule('R5', non_compete_present) :-
    has_clause('Non-Compete').

% R6: Anti-assignment restriction present
fired_rule('R6', anti_assignment_present) :-
    has_clause('Anti-Assignment').

% R7: Exclusivity commitment present
fired_rule('R7', exclusivity_present) :-
    has_clause('Exclusivity').

% R8: Audit rights obligation present
fired_rule('R8', audit_rights_present) :-
    has_clause('Audit Rights').

% R9: Short termination-for-convenience notice period (<30 days)
fired_rule('R9', short_termination_notice) :-
    has_clause('Termination For Convenience'),
    has_fact(short_termination_notice).

% R10: Derived multi-step rule (Non-Compete AND Exclusivity)
fired_rule('R10', combined_commercial_restriction) :-
    fired_rule('R5', non_compete_present),
    fired_rule('R7', exclusivity_present).
