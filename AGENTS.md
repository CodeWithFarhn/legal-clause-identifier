# Project: Explainable Legal Document Reasoning System (AI Lab CSL-441)

Read docs/ first. Build exactly what docs/proposal_ai.md promises. docs/proposal_ids.md
is context only: do not write IDS code, and do not reuse its models.

## Hard rules: data integrity
1. Download CUAD (github.com/The-Atticus-Project/cuad) and LEDGAR (HF `coastalcph/lex_glue`, config `ledgar`) into data/raw/. Record source, date and licence in docs/data_dictionary.md.
2. Choose the final categories using label COUNTS only. Then create data/splits/split.json:
   split by CONTRACT (never by clause), ~70/15/15, fixed seed, rare categories
   represented in every split where possible. Save a SHA256 of the file.
3. The test split is locked. Never use it for EDA, feature fitting, threshold choice,
   tuning or model selection. EDA uses train (and validation) only.
4. Fit all vectorisers, scalers and class weights on TRAIN only. Balance classes
   on train only, never on validation or test.
5. Tune only with validation or grouped cross-validation on train. Test is evaluated
   by ONE function (ai_lab/evaluate_test.py) that appends every call to
   reports/test_access_log.csv. Run it once per final model at the end.
6. LEDGAR is training-only. Remove near-duplicates of CUAD val/test clauses from it.
   Report every model with and without LEDGAR.
7. Check heading leakage: if clause headings contain the label (e.g. "Governing Law"),
   report results with and without headings.
8. Never invent ground truth. Gold flags for the rule engine come from CUAD annotations.
   Create reports/manual_check_template.csv for humans to verify ~10 contracts. Do not fill it.

## Allowed libraries
Only: Python standard library (re, json, csv, collections, math, random, hashlib),
pandas, numpy, and scikit-learn for DecisionTreeClassifier / MLPClassifier /
metrics only. Build text features (tokenising, counts, TF-IDF) by hand. Use CSV,
not Parquet. No NLTK, Streamlit or Hugging Face libraries. If another library
seems necessary, stop and ask first.

## Where code goes
- Main dirs (shared/, ai_lab/, notebooks/) contain only code the project needs.
- Anything exploratory or one-off goes in scratch/. Never import from scratch/.
- Keep code simple and readable (plain functions, small classes Clause/Fact/Rule/Explanation).
  Three students must be able to explain every line in a viva. Write short comments
  that say WHY, not WHAT.

## Pipeline (build in this order; each stage testable alone)
1. shared/loader.py, shared/segmenter.py -> data/processed/clauses.parquet
2. notebooks/01_eda.ipynb: headings plus necessary comments only. Cover class
   imbalance, clause lengths, top terms per category, and label problems.
3. shared/features.py (TF-IDF) and shared/baseline.py (keyword/regex baseline)
4. ai_lab/classifiers/: decision tree (print its rules), MLP, then compare with the baseline
5. ai_lab/facts.py: extract notice periods, liability caps, governing law
6. ai_lab/rules.py + engine.py: 8-12 rules, forward chaining, with a trace for every firing
7. ai_lab/rules.pl: the same rules in Prolog; ai_lab/check_prolog.py compares outputs
   (use swipl via subprocess; if swipl is missing, say so, do not fake it)
8. ai_lab/explain.py: rule ID, clause number, exact text, facts used, "not legal advice" notice
9. Evaluate: per-category precision/recall/F1 (macro too), rules run on GOLD labels and on
   PREDICTED labels (to show error propagation), Python-vs-Prolog agreement,
   share of flags with complete explanations

## Improvement loop (budgeted)
Max 5 iterations per model family. Change one thing at a time (features, n-grams,
depth, class weights, extra data). Log each attempt in reports/experiments.csv:
what changed, validation macro-F1, decision. Stop when gains are under 1 point.
Prefer the interpretable model unless a black box beats it by a clear margin.
Do not chase test scores.

## Documentation
Decisions and findings go in docs/analysis_log.md under dated headings. No long prose.

## Final response format (always use this exact structure)
1. Summary (5 lines max)
2. Data: sources, sizes, categories, per-category counts per split
3. Split and leakage checks (hash, contract overlap check result, dedup count)
4. Classifier table: baseline / tree / MLP, per-category and macro P/R/F1, with and without LEDGAR
5. Rule engine: rules list, gold-vs-predicted flag results, Prolog agreement %
6. Explainability: % flags with rule ID and exact text, 3 sample traces
7. Improvement log (from experiments.csv)
8. Limitations and risks, honestly stated (rare classes, label mismatch, simple rules)
9. Items needing humans (manual check set, anything unverified)
10. How to reproduce (exact commands)

## Out of scope
No legal advice, no legality judgements, no LLMs, no OCR, no non-English text.
Every output states it is informational only.