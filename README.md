# Explainable Legal Document Reasoning System (AI Lab — CSL-441)

An end-to-end, explainable NLP and symbolic reasoning pipeline for identifying key commercial contract clauses, extracting structured facts, firing forward-chaining risk/audit rules (cross-checked against SWI-Prolog), and generating traceable explanations.

> **Disclaimer:** All outputs produced by this system are **informational flags only — not legal advice**. This system does not make enforceability or legality judgements and is intended solely as an academic prototype.

---

## 1. Project Overview

Reviewing long commercial contracts manually is slow and error-prone. This project combines:
1. **Multi-Label Clause Classification** across 10 high-impact contract clause categories using hand-built sparse text features (tokenization, n-grams, binary presence, and TF-IDF — no NLTK, Hugging Face, or LLM libraries).
2. **Structured Fact Extraction** for termination notice periods, renewal opt-out notice periods, and liability cap expressions.
3. **Symbolic Forward-Chaining Rule Engine (`R1`–`R10`)** implemented in Python and mirrored in **SWI-Prolog (`legal_ai/reasoning/rules.pl`)** with 100% cross-verified agreement.
4. **Traceable Explainability** attaching the exact rule ID, inference pass, supporting clause numbers, exact clause text, facts used, and a non-legal-advice notice to every flag.
5. **Direct Verification & Interactive Testing** inside [AI_Lab_Project.ipynb](notebooks/AI_Lab_Project.ipynb) so reviewers can inspect real test-split predictions side-by-side against ground truth or classify custom clauses on demand.

---

## 2. Dataset & Data Integrity

- **Source:** [CUAD (Contract Understanding Atticus Dataset)](https://github.com/The-Atticus-Project/cuad) — 510 English commercial contracts segmented into **55,559 multi-label clauses** (optional LEDGAR augmentation was tested on train only and rejected due to label mismatch).
- **Target Categories (10):**
  `Governing Law`, `Anti-Assignment`, `Cap On Liability`, `Uncapped Liability`, `Termination For Convenience`, `Renewal Term`, `Notice Period To Terminate Renewal`, `Non-Compete`, `Exclusivity`, `Audit Rights`.
- **Contract-Level Split (`data/splits/split.json`):**
  - **Train:** 357 contracts (39,968 clauses) — used for feature fitting, train-only oversampling, and model training.
  - **Validation:** 76 contracts (7,948 clauses) — used for EDA (train+val), threshold selection, and hyperparameter tuning.
  - **Test (Locked):** 77 contracts (7,643 clauses) — strictly isolated and evaluated once per final model.
  - **Contract overlap:** `0` across all splits.
- **Heading Leakage Check:** All classifiers are evaluated both **with headings** and **without headings** (`text_no_heading`), with the heading-stripped pipeline used as the primary model.

---

## 3. Summary of Locked-Test Results

Evaluated on the locked test split (**77 contracts / 7,643 clauses**; full metrics in [reports/test_evaluation.json](reports/test_evaluation.json)):

### Classifier Comparison (Macro Average across 10 Categories)

| Model | Headings | Clause Precision | Clause Recall | Clause F1 | Contract F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regex / Keyword Baseline | With | 0.4771 | 0.3444 | 0.3442 | 0.5585 |
| Regex / Keyword Baseline | Without | 0.4688 | 0.3188 | 0.3216 | 0.5282 |
| Decision Tree (2k binary, depth=10) | With | 0.5858 | 0.5019 | 0.5349 | 0.7171 |
| Decision Tree (2k binary, depth=10) | Without | 0.6134 | 0.5090 | 0.5501 | 0.7224 |
| **MLP (10k TF-IDF, primary)** | With | 0.7089 | 0.6502 | **0.6718** | **0.8035** |
| **MLP (10k TF-IDF, primary)** | **Without** | **0.6894** | **0.6632** | **0.6637** | **0.7978** |

- The **MLP (`no_headings`)** outperforms the interpretable Decision Tree by **+11.36 macro Clause F1** and **+7.54 macro Contract F1** on the locked test split, while readable Decision Tree rules are preserved in `models/frozen/tree_rules_*.txt` and Section 7 of the notebook for transparency.

### Forward-Chaining Rule Engine (`R1`–`R10`), Prolog Verification & Explainability

| Metric (Locked Test Split) | Result |
| :--- | :--- |
| Rule Propagation Macro-F1 (Gold vs MLP `no_headings`) | **0.6685** (P: 0.8194, R: 0.6595) |
| Rule Propagation Macro-F1 (Gold vs Decision Tree `no_headings`) | **0.6001** (P: 0.5973, R: 0.6457) |
| Python vs SWI-Prolog Agreement (Gold labels) | **100.0%** (77 / 77 contracts) |
| Python vs SWI-Prolog Agreement (MLP predictions) | **100.0%** (77 / 77 contracts) |
| Complete Traceable Explanations (Rule ID + Clause Text + Facts + Disclaimer) | **100.0%** (145 / 145 flags) |

**Rules Implemented (`legal_ai/reasoning/rules.py` & `legal_ai/reasoning/rules.pl`):**
- `R1` `termination_without_notice` — Termination For Convenience present without an extracted notice period.
- `R2` `missing_governing_law` — No Governing Law clause identified in the contract.
- `R3` `uncapped_liability_risk` — Uncapped Liability present with no Cap On Liability.
- `R4` `auto_renewal_without_opt_out` — Renewal Term present with no opt-out notice clause or extracted renewal notice period.
- `R5` `non_compete_present` — Non-Compete restriction present.
- `R6` `anti_assignment_present` — Anti-Assignment transfer restriction present.
- `R7` `exclusivity_present` — Exclusivity commitment present.
- `R8` `audit_rights_present` — Audit Rights obligation present.
- `R9` `short_termination_notice` — Termination For Convenience with extracted notice period `< 30` days.
- `R10` `combined_commercial_restriction` — Multi-step chained rule firing when both `R5` (`non_compete_present`) and `R7` (`exclusivity_present`) fire.

---

## 4. Repository Structure

```text
legal-clause-identifier/
├── legal_ai/
│   ├── data/
│   │   ├── download_data.py        # CUAD & LEDGAR downloader
│   │   ├── loader.py               # CSV and YAML config loader
│   │   ├── segmenter.py            # Contract clause segmenter & heading stripper
│   │   ├── split.py                # Deterministic contract-level 70/15/15 splitter + SHA256
│   │   └── leakage_checks.py       # Contract overlap, heading leakage, and LEDGAR dedup checks
│   ├── models/
│   │   ├── features.py             # Hand-built tokenizer, n-grams, binary & TF-IDF sparse vectorizer
│   │   ├── baseline.py             # Keyword/regex baseline classifier
│   │   ├── decision_tree.py        # Interpretable binary Decision Tree + readable rule export
│   │   ├── mlp.py                  # Primary binary MLP with train-only oversampling
│   │   ├── metrics.py              # Clause-level and contract-level P/R/F1 & threshold selection
│   │   ├── run_phase2.py           # Full Phase 2 training & validation pipeline
│   │   ├── tune_tree.py            # Decision Tree depth/leaf tuning script
│   │   └── train_frozen.py         # Regenerates frozen .pkl & vocab JSONs from manifest.json configs
│   ├── reasoning/
│   │   ├── facts.py                # Regex fact extraction (notice periods, liability caps, governing law)
│   │   ├── rules.py                # Rule definitions (R1–R10)
│   │   ├── rules.pl                # SWI-Prolog mirror of R1–R10
│   │   ├── engine.py               # Forward-chaining inference engine with firing trace
│   │   ├── explain.py              # Traceable explanation builder with disclaimer
│   │   └── check_prolog.py         # Python vs SWI-Prolog agreement verifier
│   ├── evaluation/
│   │   ├── run_val_rules.py        # Validation rule engine evaluation
│   │   └── evaluate_test.py        # Locked single-pass test evaluator (logs to reports/test_access_log.csv)
│   └── service.py                  # Hash-verified inference facade used by the demo app
├── app/
│   ├── api/                        # FastAPI backend (main.py, schemas.py)
│   └── frontend/                   # React + Vite + Tailwind v1 UI
├── notebooks/
│   ├── AI_Lab_Project.ipynb        # Standalone submission notebook (EDA, models, rules, interactive tester)
│   └── 01_eda.ipynb                # Exploratory data analysis notebook (train + val only)
├── tests/                          # Automated integration and safety tests
├── configs/
│   └── config.yaml                 # Project paths, categories, and hyperparameters
├── data/
│   └── splits/
│       ├── split.json              # Locked contract-level split assignments
│       └── split.json.sha256       # Integrity hash of split.json
├── models/frozen/                  # Frozen manifest, thresholds, Phase 2 summary, readable tree rules
├── reports/                        # Experiment log, test evaluation JSON, access log, manual check template
├── docs/                           # Project proposal, data dictionary, analysis log
├── requirements.txt                # Core ML & reasoning dependencies
├── requirements-app.txt            # Optional demo app & test dependencies
└── README.md
```

---

## 5. Setup & How to Reproduce

### Prerequisites
- **Python 3.10+**
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- *(Optional)* Install [SWI-Prolog (`swipl`)](https://www.swi-prolog.org/) and ensure `swipl` is on your `PATH` to run the Prolog cross-verification (the code gracefully reports if `swipl` is unavailable).

### Option A — Run the Standalone Submission Notebook (Recommended)
1. Ensure the split datasets exist at:
   - `data/processed/train/clauses.csv`
   - `data/processed/val/clauses.csv`
   - `data/processed/test/clauses.csv`
   *(If not already present locally, generate them via `python -m legal_ai.data.download_data` and `python -m legal_ai.data.segmenter`.)*
2. Launch Jupyter and open `notebooks/AI_Lab_Project.ipynb`:
   ```bash
   jupyter notebook notebooks/AI_Lab_Project.ipynb
   ```
3. Run all cells from top to bottom.
4. **Verify predictions yourself in Section 12:**
   - Review the side-by-side **Test Split Verification Table** (Gold vs MLP + probabilities vs DT vs Baseline).
   - Call `inspect_contract(idx, split="test")` (or `split="val"`) for any contract index `0..76` to inspect every flagged clause, extracted fact, and fired rule.
   - Edit `CUSTOM_CLAUSE` / `CUSTOM_CONTRACT` (or set `INTERACTIVE_MODE = True`) in the interactive cell to test any legal clause of your own.

### Option B — Run the Modular CLI Pipeline
```bash
# 1. Download data, segment clauses, and verify contract-level split
python -m legal_ai.data.download_data
python -m legal_ai.data.segmenter
python -m legal_ai.data.leakage_checks

# 2. Train & validate classifiers (Baseline, Decision Tree, MLP)
python -m legal_ai.models.run_phase2
python -m legal_ai.models.tune_tree

# 3. Validate rule engine & SWI-Prolog agreement on validation split
python -m legal_ai.evaluation.run_val_rules

# 4. Run single-pass locked test evaluation (appends to reports/test_access_log.csv)
python -m legal_ai.evaluation.evaluate_test
```

---

## 6. Limitations & Manual Verification

- **Error Propagation:** Classifier false negatives propagate into composite and negation rules (for example, lower recall on `Non-Compete` reduces `R5` and chained `R10`; missed `Termination For Convenience` reduces `R1`).
- **Rare Categories:** `Uncapped Liability` (24 test positives) and `Notice Period To Terminate Renewal` (18 test positives) have small sample sizes and higher variance. `R3` had `0` gold firings in validation and test, and `R9` had `2` gold test cases.
- **Fact Extraction Scope:** Regex-based duration extraction can miss cross-clause or non-standard phrasings of notice periods and liability caps.
- **Human Verification Checklist:** An unfilled template for 10 test contracts is provided in [reports/manual_check_template.csv](reports/manual_check_template.csv) for manual team review.

---

## 7. Demo app (extra, beyond proposal)

An optional web UI (FastAPI + React/Tailwind under `app/`) exposes the frozen classifiers and forward-chaining rule engine without running the monolithic notebook:

- **Contract Analyzer:** Paste a contract, upload a plain-text `.txt` file, or load a sample contract to view annotated clauses, extracted facts, fired rules (`R1`–`R10` with Pass 1/Pass 2 chaining), clickable clause-to-rule highlighting, optional SWI-Prolog cross-checking, and JSON/Markdown audit export.
- **Single-Clause Playground:** Test any clause across all 10 categories with MLP probabilities vs. tuned thresholds, side-by-side MLP / Decision Tree / Regex Baseline predictions, and an interactive Decision Tree root-to-leaf path inspector.
- **Safety & Privacy Controls:** SHA-256 verification of every frozen artifact before unpickling; strict input caps (250 KB contract / 10 KB clause); uploaded text is processed strictly in memory and never stored or logged; prominent non-legal-advice and CUAD segmentation notices.
- **Frozen Model Note:** Binary `.pkl` models and `vocab_*.json` files are gitignored. On a fresh clone, `python -m legal_ai.models.train_frozen` regenerates them from the exact frozen hyperparameters in `models/frozen/manifest.json` (no CV or tuning). Decision Trees (`decision_tree_*.pkl`), vocabularies (`vocab_*.json`), and thresholds match `manifest.json` bit-for-bit; the regenerated MLP binaries (`mlp_no_headings.pkl`, `mlp_with_headings.pkl`) differ in SHA-256 from `manifest.json` due to BLAS floating-point variance across runs, so `train_frozen.py` records their verified local checksums in `models/frozen/local_hashes.json` (while preserving `manifest.json` untouched).

### Fresh-Clone Setup (Demo App)
```bash
# 1. Install core + demo app Python dependencies
pip install -r requirements.txt -r requirements-app.txt

# 2. Prepare dataset (if data/processed/clauses.csv is not already present)
python -m legal_ai.data.download_data
python -m legal_ai.data.segmenter

# 3. Regenerate frozen models & vocabularies from manifest.json configs
python -m legal_ai.models.train_frozen

# 4. Build the React frontend bundle into app/frontend/dist/
npm --prefix app/frontend install
npm --prefix app/frontend run build
```

### One-Command Startup (after setup)
```bash
python -m app.api.main
```
Then open **http://127.0.0.1:8000** in your browser.

---

*Built for AI Lab (CSL-441). Informational prototype only — not legal advice.*
