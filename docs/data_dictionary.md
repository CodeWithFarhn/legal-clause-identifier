# Data Dictionary

This document records the raw data sources, licences, download date, file inventory, and schema for the Explainable Legal Document Reasoning System (AI Lab CSL-441).

## 1. Datasets Overview

| Dataset | Role | Source | Licence | Download Date | Records |
| --- | --- | --- | --- | --- | --- |
| **CUAD v1** (Contract Understanding Atticus Dataset) | Primary dataset (train / validation / test) | The Atticus Project (`github.com/The-Atticus-Project/cuad`); official archive via Zenodo DOI `10.5281/zenodo.4595826` (`https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1`) | CC BY 4.0 | 2026-12-07 | 510 commercial contracts, 41 clause categories |
| **LEDGAR** (via LexGLUE) | Training-only supplement (near-duplicates of CUAD val/test removed) | Hugging Face `coastalcph/lex_glue`, config `ledgar` (`https://huggingface.co/datasets/coastalcph/lex_glue`) | CC BY 4.0 | 2026-12-07 | 80,000 contract provisions (60,000 train / 10,000 val / 10,000 test), 100 labels |

> **Scope note:** Only plain-text files and structured annotations from CUAD were extracted; the 510 PDF files (`full_contract_pdf/`) were skipped during extraction because OCR is out of scope.

---

## 2. Raw File Inventory (`data/raw/`)

### CUAD v1 (`data/raw/cuad/`)

| Path (relative to `data/raw/`) | Count | Size (bytes) | Size (approx.) | Description |
| --- | ---: | ---: | ---: | --- |
| `cuad/CUAD_v1.zip` | 1 | 105,883,672 | 100.98 MB | Original Zenodo release archive |
| `cuad/CUAD_v1/CUAD_v1.json` | 1 | 40,128,638 | 38.27 MB | SQuAD 2.0-style JSON with full contract contexts and span-level annotations for all 41 categories |
| `cuad/CUAD_v1/master_clauses.csv` | 1 | 3,955,428 | 3.77 MB | 510-row x 83-column table of contracts, clause contexts, and normalized human answers |
| `cuad/CUAD_v1/CUAD_v1_README.txt` | 1 | 26,712 | 26.1 KB | Official CUAD v1 documentation and category definitions |
| `cuad/CUAD_v1/full_contract_txt/` | 510 | 26,820,468 | 25.58 MB | Plain-text files of all 510 contracts |
| `cuad/CUAD_v1/label_group_xlsx/` | 28 | 1,594,481 | 1.52 MB | Per-group Excel annotation reports |

### LEDGAR (`data/raw/ledgar/`)

| Path (relative to `data/raw/`) | Count | Size (bytes) | Size (approx.) | Description |
| --- | ---: | ---: | ---: | --- |
| `ledgar/ledgar_train.parquet` | 1 | 20,897,973 | 19.93 MB | Original Hugging Face parquet (60,000 rows) |
| `ledgar/ledgar_validation.parquet` | 1 | 3,439,104 | 3.28 MB | Original Hugging Face parquet (10,000 rows) |
| `ledgar/ledgar_test.parquet` | 1 | 3,313,508 | 3.16 MB | Original Hugging Face parquet (10,000 rows) |
| `ledgar/ledgar_train.csv` | 1 | 43,798,093 | 41.77 MB | One-time CSV conversion with `label_name` column (60,000 rows; optional training-only supplement for clean-mapping labels) |
| `ledgar/ledgar_validation.csv` | 1 | 7,216,933 | 6.88 MB | One-time CSV conversion (10,000 rows) |
| `ledgar/ledgar_test.csv` | 1 | 6,918,216 | 6.60 MB | One-time CSV conversion (10,000 rows) |
| `ledgar/ledgar_info.json` | 1 | 3,720 | 3.6 KB | Hugging Face dataset metadata including the 100 integer-to-label class names |

---

## 3. Raw Data Schemas

### CUAD v1 (`CUAD_v1.json`)
- Top-level key `data`: list of 510 contract entries.
- Each contract entry has:
  - `title` (`str`): unique contract identifier / filename stem.
  - `paragraphs` (`list`): contains `context` (full contract plain text) and `qas` (list of 41 question objects, one per CUAD category).
- Each QA object has:
  - `id` (`str`): unique QA ID.
  - `question` (`str`): prompt containing the exact category name in quotes (`related to "<Category>"`).
  - `answers` (`list[dict]`): list of `{text: str, answer_start: int}` character-offset spans in `context`. Empty when the contract has no clause for that category.
  - `is_impossible` (`bool`): `True` when `answers` is empty.

### LEDGAR (`ledgar_*.parquet`)
- `text` (`str`): single contract provision paragraph.
- `label` (`int`): integer index (0–99) mapping to the 100 provision types listed in `ledgar_info.json`.
- Relevant LEDGAR labels that align with candidate CUAD categories include `Governing Laws`, `Assignments`, `Terminations`, `Insurances`, `Change In Control`, `Warranties`, and `Non-Disparagement` (exact mapping finalized once the CUAD category list is approved).

---

## 4. Processed Dataset
- `data/splits/split.json` (+ `data/splits/split.json.sha256`): locked contract-level 70/15/15 split (`seed=42`, SHA256 `084f723f785d4b92252d4e53a8ba6dd5f95455028a092eec70443babcbb2ee40`).
- `data/processed/clauses.csv` (62,245,276 bytes, 55,559 rows): multi-label clause table produced by `legal_ai/data/segmenter.py` with columns:
  - `clause_id`, `contract_id`, `split`, `clause_index`, `clause_number`, `heading`, `text`, `text_no_heading`, `char_start`, `char_end`
  - 10 binary (`0`/`1`) label columns: `Governing Law`, `Anti-Assignment`, `Cap On Liability`, `Uncapped Liability`, `Termination For Convenience`, `Renewal Term`, `Notice Period To Terminate Renewal`, `Non-Compete`, `Exclusivity`, `Audit Rights` (all-zero rows = "no key clause").

## 5. Attribution & Citations
- **CUAD:** Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review*. NeurIPS 2021 Datasets and Benchmarks Track. (CC BY 4.0)
- **LexGLUE / LEDGAR:** Chalkidis, I., Jana, A., Hartung, D., Bommarito, M., Androutsopoulos, I., Katz, D. M., & Aletras, N. (2022). *LexGLUE: A Benchmark Dataset for Legal Language Understanding in English*. ACL 2022; originally Tuggener et al. (2020), *LEDGAR: A Large-Scale Multi-label Corpus for Text Classification of Legal Provisions in Contracts*, LREC 2020. (CC BY 4.0)
