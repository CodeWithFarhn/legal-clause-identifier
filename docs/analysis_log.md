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
- Created `data/splits/split.json` (`seed=42`, 357 train / 76 val / 77 test contracts) via iterative multi-label stratification (`shared/split.py`). SHA256: `084f723f785d4b92252d4e53a8ba6dd5f95455028a092eec70443babcbb2ee40`.
- All 10 categories have positives in train, val, and test (smallest span counts: `Notice Period To Terminate Renewal` with 16 val / 19 test spans; `Uncapped Liability` with 23 val / 25 test spans).
- **Contract overlap:** 0 contracts shared across splits in both `split.json` and `clauses.csv`; SHA256 verified.
- **LEDGAR near-duplicates vs CUAD val+test (15,031 clauses):** 0 exact and 0 near-duplicates (5-gram Jaccard >= 0.80) across the 4,494 clean-mapping LEDGAR train rows (`Governing Laws`: 3,167; `Assignments`: 1,327).
- **Heading leakage (train+val only, 47,916 clauses; test excluded):** 4.4% (`Non-Compete`) to 43.0% (`Notice Period To Terminate Renewal`) of positive clauses have headings containing label keywords (`Governing Law`: 37.6%, `Renewal Term`: 38.9%, `Uncapped Liability`: 32.4%). Both `text` and `text_no_heading` are saved in `clauses.csv` so Phase 2 models can be reported with and without headings.
