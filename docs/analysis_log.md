# Analysis Log

## 2026-12-07 — Phase 1 (Steps 1–3): Setup, Raw Data Download & CUAD Category Counts

### Environment & Config
- Populated `requirements.txt` with core project dependencies (`numpy`, `pandas`, `pyarrow`, `scikit-learn`, `nltk`, `pyyaml`, `datasets`, `requests`, `matplotlib`, `jupyter`).
- Created `configs/config.yaml` with `seed: 42`, `70/15/15` split ratios, data paths, and placeholder category list from `docs/proposal_ai.md`.

### Raw Data Acquisition
- Downloaded CUAD v1 (`CUAD_v1.zip`, 105.9 MB, CC BY 4.0) from Zenodo (`10.5281/zenodo.4595826`) and extracted plain-text contracts (510 `.txt`), `CUAD_v1.json`, `master_clauses.csv`, and `label_group_xlsx/` (skipped PDFs since OCR is out of scope).
- Downloaded LEDGAR (`coastalcph/lex_glue`, config `ledgar`, CC BY 4.0) parquet splits (60k train / 10k val / 10k test) and `ledgar_info.json` (100 labels).
- Documented sources, licences, download date, file inventory, and schemas in `docs/data_dictionary.md`.

### CUAD Label Counts (Labels Only, No Text Exploration)
- Counted contracts and annotated spans per category across all 510 contracts in `CUAD_v1.json` (41 categories total).
- Proposal's 8 categories range from 437 contracts (`Governing Law`) down to 111 contracts (`Uncapped Liability`: 167 spans; `Notice Period To Terminate Renewal`: 122 spans).
- Highest-count substantive non-metadata candidates outside the 8 proposal categories: `License Grant` (255), `Audit Rights` (214), `Post-Termination Services` (182), `Exclusivity` (180), `Insurance` (166).
- **Status:** Paused at Phase 1 Step 4, awaiting user approval of the final 8–10 category list before generating `data/splits/split.json` and `data/processed/clauses.parquet`.

## 2026-12-07 — Phase 1 (Steps 4–6): Final Categories, Multi-Label Schema, Split & Leakage Checks

### Approved Decisions
- **Final 10 categories:** `Governing Law`, `Anti-Assignment`, `Cap On Liability`, `Uncapped Liability`, `Termination For Convenience`, `Renewal Term`, `Notice Period To Terminate Renewal`, `Non-Compete`, `Exclusivity`, `Audit Rights`.
- **Multi-label formulation:** A single clause can carry multiple category labels (385 multi-label rows in `clauses.csv`, e.g., `Renewal Term` + `Notice Period To Terminate Renewal`). `data/processed/clauses.csv` uses one `0`/`1` column per category; all-zero rows represent "no key clause" (52,485 / 55,559 rows = 94.5%). Downstream classifiers will be trained as one binary classifier per category.
- **Format & libraries:** Standardized on CSV (`data/processed/clauses.csv`) and removed `nltk`, `datasets`, and `pyarrow` from `requirements.txt`. Used `pyarrow` strictly once via `scratch/convert_ledgar_to_csv.py` to convert raw LEDGAR parquet files into CSV.
- **LEDGAR policy:** Optional and not yet merged into `clauses.csv`. When evaluated later, only clean-mapping LEDGAR labels (`Governing Laws` -> `Governing Law`, `Assignments` -> `Anti-Assignment`) will be added as training positives; other LEDGAR labels will never be treated as negatives.

### Rare-Count Verification
- Independently cross-checked `CUAD_v1.json` and `master_clauses.csv`: both confirm **111 positive contracts** for `Uncapped Liability` (167 JSON spans / 151 CSV list items) and **111 positive contracts** for `Notice Period To Terminate Renewal` (122 JSON spans / 117 CSV list items).

### Contract Split & Leakage Audit
- Created `data/splits/split.json` (`seed=42`, 357 train / 76 val / 77 test contracts) via iterative multi-label stratification (`legal_ai/data/split.py`). SHA256: `084f723f785d4b92252d4e53a8ba6dd5f95455028a092eec70443babcbb2ee40`.
- All 10 categories have positives in train, val, and test (smallest span counts: `Notice Period To Terminate Renewal` with 16 val / 19 test spans; `Uncapped Liability` with 23 val / 25 test spans).
- **Contract overlap:** 0 contracts shared across splits in both `split.json` and `clauses.csv`; SHA256 verified.
- **LEDGAR near-duplicates vs CUAD val+test (15,031 clauses):** 0 exact and 0 near-duplicates (5-gram Jaccard >= 0.80) across the 4,494 clean-mapping LEDGAR train rows (`Governing Laws`: 3,167; `Assignments`: 1,327).
- **Heading leakage (train+val only, 47,916 clauses; test excluded):** 4.4% (`Non-Compete`) to 43.0% (`Notice Period To Terminate Renewal`) of positive clauses have headings containing label keywords (`Governing Law`: 37.6%, `Renewal Term`: 38.9%, `Uncapped Liability`: 32.4%). Both `text` and `text_no_heading` are saved in `clauses.csv` so Phase 2 models can be reported with and without headings.

## 2026-12-07 — Phase 2 (Item 0): Pre-Modelling Diagnostics (Train+Val Only)

- **Segmentation coverage (train+val only, 3,253 annotated spans):**
  - **96.0%** (3,124/3,253) fully covered by a single labelled clause (range: 90.9% `Non-Compete` to 99.0% `Governing Law`); **3.9%** (128) split across >=2 adjacent clauses; **0.03%** (1 `Anti-Assignment` span) uncovered.
  - Overlap decision rule (`legal_ai/data/segmenter.py:assign_multilabels`): a clause receives label `1` for category `c` if an annotated span overlaps it by `>= 10` characters OR `overlap / span_len >= 0.50`.
- **Boilerplate overlap (val positives with exact/near duplicate in train, 5-word shingle Jaccard >= 0.80; report only, nothing removed):**
  - `Anti-Assignment`: 3.7% (1 exact, 2 near / 81); `Termination For Convenience`: 2.9% (0 exact, 1 near / 34); `Governing Law`: 1.4% (0 exact, 1 near / 69); all other 7 categories: 0.0%.
- **Audit note:** The Phase 1 LEDGAR near-duplicate check read CUAD `val` and `test` clause text to build the 5-gram dedup index (counts only reported; no test text inspected or used for tuning).

## 2026-12-07 — Phase 2 (Items 1–7): EDA, Classifiers, Rare-Class Grouped CV & Freeze (Validation Only)

- **EDA (`notebooks/01_eda.ipynb`, train+val only):** Executed and saved with outputs covering class imbalance (94.5% all-zero), clause word-length distributions, top train TF-IDF terms per category, 10x10 multi-label co-occurrence, and contract-type balance across train vs val.
- **Validation macro results (never touched test split; accuracy never reported):**
  - **Baseline (CUAD description regexes):** clause macro-F1 `0.3878` (with headings) / `0.3758` (no headings); contract macro-F1 `0.5743` / `0.5596`.
  - **Decision Tree (`max_depth=8`, `min_samples_leaf=10`, `class_weight="balanced"`, TF-IDF 10k 1-2g):** clause macro-F1 `0.3597` (with headings) / `0.3554` (no headings); contract macro-F1 `0.6540` / `0.6653`. Adding clean-mapping LEDGAR (`Governing Laws`, `Assignments`) dropped macro-F1 to `0.3482` (`Governing Law` +0.128, `Anti-Assignment` -0.243 due to label-scope mismatch) -> rejected.
  - **MLP (`hidden=(32,)`, `alpha=0.01`, `oversample=0.10`, `max_iter=15`, TF-IDF 10k 1-2g):** clause macro-F1 `0.7072` (with headings) / `0.7095` (no headings); contract macro-F1 `0.8185` / `0.8289`. Adding clean-mapping LEDGAR dropped macro-F1 to `0.6949` (`Anti-Assignment` -0.110) -> rejected.
- **5-fold contract-grouped CV on train+val (rare categories, fixed 0.50 threshold):**
  - `Uncapped Liability`: Baseline `0.042 ± 0.058`, DT `0.190 ± 0.040`, MLP `0.547 ± 0.107` (MLP vs DT `+0.358`, outside noise; DT vs Baseline `+0.148`, outside noise).
  - `Notice Period To Terminate Renewal`: Baseline `0.140 ± 0.075`, DT `0.187 ± 0.083`, MLP `0.700 ± 0.065` (MLP vs DT `+0.514`, outside noise; DT vs Baseline `+0.047`, **within noise**).
- **Frozen artifacts (`models/frozen/`):** Saved `decision_tree_{with,no}_headings.pkl`, `mlp_{with,no}_headings.pkl`, `vocab_{dt,mlp}_{with,no}_headings.json`, `thresholds.json`, `tree_rules_{with,no}_headings.txt`, `phase2_summary.json`, and `manifest.json`.
  - `manifest.json` SHA256: `4347c0d6b044a496f0bd3e7d7afe8edb1e43a67e91af5fb8eaf18bc180510599`.
  - Test split remains strictly untouched (`evaluate_test.py` not run).

## 2026-12-07 — Step A (Decision Tree Re-Tuning), Phase 3 (Rule Engine & Prolog) & Final Locked Test Evaluation

### Step A — Decision Tree Quick Iterations (Validation Only; MLP Untouched)
- **Threshold objective:** Clause-level F1 on validation (grid `0.05..0.95` step `0.01`).
- `DT_A1` (binary presence, vocab=1500/min_df=5, depth=8, leaf=20, balanced): val clause macro-F1 `0.3798` (+0.0245 -> keep).
- `DT_A2` (vocab=600/min_df=10, depth=8, leaf=25, balanced): `0.3420` (-0.0379 -> reject).
- `DT_A3` (binary presence, vocab=2000/min_df=5, depth=10, leaf=15, unweighted): val clause macro-F1 **`0.5758`** (+0.1960 -> keep; `0.5896` with headings; contract macro-F1 `0.7165`).
- Re-froze DT artifacts in `models/frozen/` (MLP untouched); new `manifest.json` SHA256: `857915b3299f67c7e5afb01a5f20f1b3952b45a5858e284fc1ee49f1ae01a6dc`.

### Phase 3 — Fact Extraction, Rules (`R1`–`R10`), Prolog & Explainability
- Implemented `legal_ai/reasoning/facts.py`, `legal_ai/reasoning/rules.py` (10 rules `R1`–`R10`, with `R10` demonstrating multi-step forward chaining over derived flags `R5` + `R7`), `legal_ai/reasoning/engine.py`, `legal_ai/reasoning/rules.pl`, `legal_ai/reasoning/check_prolog.py`, and `legal_ai/reasoning/explain.py`.
- **Validation (76 contracts):** Rule propagation vs gold macro-F1 = `0.7201` (MLP `no_headings`) vs `0.5266` (DT `no_headings`); SWI-Prolog agreement = **100.0% (76/76)** on both gold and MLP; explanation completeness = **100.0% (172/172 flags)**.

### One-Time Locked Test Evaluation (`legal_ai/evaluation/evaluate_test.py` -> `reports/test_access_log.csv`)
- **Test set (77 contracts / 7,643 clauses):**
  - Baseline (`with` / `no_headings`): clause macro-F1 `0.3442` / `0.3216`; contract macro-F1 `0.5585` / `0.5282`.
  - Decision Tree `DT_A3` (`with` / `no_headings`): clause macro-F1 `0.5349` / `0.5501`; contract macro-F1 `0.7171` / `0.7224`.
  - MLP (`with` / `no_headings`, primary): clause macro-F1 **`0.6718`** / **`0.6637`**; contract macro-F1 **`0.8035`** / **`0.7978`**.
- **Test rule propagation vs gold:** MLP (`no_headings`) macro-F1 = **`0.6685`**; DT (`no_headings`) macro-F1 = **`0.6001`**.
- **Test SWI-Prolog agreement:** **100.0% (77/77)** on both gold and MLP.
- **Test explanation completeness:** **100.0% (145/145 flags)**.
- Created unfilled `reports/manual_check_template.csv` (26 flags across 10 test contracts) for human verification.
