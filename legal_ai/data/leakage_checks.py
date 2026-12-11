"""Phase 1 leakage checks: contract overlap, LEDGAR near-duplicates, and heading leakage."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
import pandas as pd

from legal_ai.data.loader import load_config

# Keywords closely matching each CUAD category name (used to measure heading leakage on train+val)
HEADING_KEYWORDS = {
    "Governing Law": ["governing law", "applicable law", "choice of law", "jurisdiction"],
    "Anti-Assignment": ["assignment", "assignability", "anti-assignment", "successors and assigns"],
    "Cap On Liability": ["liability", "limitation of liability", "damages"],
    "Uncapped Liability": ["liability", "limitation of liability", "indemnif", "damages"],
    "Termination For Convenience": ["termination", "terminate"],
    "Renewal Term": ["renewal", "term", "extension"],
    "Notice Period To Terminate Renewal": ["renewal", "term", "notice", "termination"],
    "Non-Compete": ["non-compete", "noncompete", "non-competition", "competition", "restrictive covenant"],
    "Exclusivity": ["exclusiv"],
    "Audit Rights": ["audit", "inspection", "books and records", "records"],
}


def _norm_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _word_shingles(norm: str, k: int = 5) -> set[str]:
    words = norm.split()
    if len(words) < k:
        return {norm} if norm else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def check_contract_overlap(cfg: dict, clauses_df: pd.DataFrame) -> dict:
    split_path = Path(cfg["paths"]["splits_file"])
    sha_path = Path(cfg["paths"]["splits_sha256"])

    raw_bytes = split_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    sha_ok = actual_sha == expected_sha

    split_data = json.loads(raw_bytes.decode("utf-8"))
    s_train = set(split_data["splits"]["train"])
    s_val = set(split_data["splits"]["val"])
    s_test = set(split_data["splits"]["test"])

    json_overlap = len(s_train & s_val) + len(s_train & s_test) + len(s_val & s_test)

    c_train = set(clauses_df.loc[clauses_df["split"] == "train", "contract_id"])
    c_val = set(clauses_df.loc[clauses_df["split"] == "val", "contract_id"])
    c_test = set(clauses_df.loc[clauses_df["split"] == "test", "contract_id"])
    csv_overlap = len(c_train & c_val) + len(c_train & c_test) + len(c_val & c_test)
    matches_json = (c_train == s_train) and (c_val == s_val) and (c_test == s_test)

    print("=== 1. CONTRACT OVERLAP & SPLIT HASH CHECK ===")
    print(f"split.json SHA256: {actual_sha}")
    print(f"SHA256 matches split.json.sha256: {sha_ok}")
    print(f"split.json contract overlap: {json_overlap}")
    print(f"clauses.csv contract overlap: {csv_overlap}")
    print(f"clauses.csv contracts match split.json exactly: {matches_json}")
    assert sha_ok and json_overlap == 0 and csv_overlap == 0 and matches_json
    return {
        "sha256": actual_sha,
        "sha_ok": sha_ok,
        "json_overlap": json_overlap,
        "csv_overlap": csv_overlap,
        "matches_json": matches_json,
    }


def check_ledgar_near_duplicates(cfg: dict, clauses_df: pd.DataFrame) -> dict:
    """Check clean-mapping LEDGAR train rows against CUAD val/test clauses (counts only, no test text printed)."""
    ledgar_csv = Path(cfg["paths"]["ledgar_dir"]) / "ledgar_train.csv"
    clean_labels = list(cfg.get("ledgar_clean_mapping", {}).keys())

    # Build normalized set and 5-gram inverted index over CUAD val+test clauses
    heldout_df = clauses_df[clauses_df["split"].isin(["val", "test"])]
    heldout_norms = [_norm_text(t) for t in heldout_df["text"]]
    heldout_exact = set(heldout_norms)
    heldout_shingles = [_word_shingles(n, k=5) for n in heldout_norms]

    inv_index: dict[str, list[int]] = defaultdict(list)
    for idx, sh in enumerate(heldout_shingles):
        for gram in sh:
            inv_index[gram].append(idx)

    ledgar_df = pd.read_csv(ledgar_csv, keep_default_na=False)
    subset = ledgar_df[ledgar_df["label_name"].isin(clean_labels)].reset_index(drop=True)

    exact_dups = 0
    near_dups = 0
    per_label = defaultdict(lambda: {"total": 0, "exact": 0, "near": 0})

    for row in subset.itertuples(index=False):
        lbl = row.label_name
        per_label[lbl]["total"] += 1
        norm = _norm_text(row.text)
        if not norm:
            continue
        if norm in heldout_exact:
            exact_dups += 1
            per_label[lbl]["exact"] += 1
            continue

        sh = _word_shingles(norm, k=5)
        if not sh:
            continue
        # Count shared 5-grams with held-out CUAD clauses; check Jaccard >= 0.80
        cand_counts: dict[int, int] = defaultdict(int)
        for gram in sh:
            if gram in inv_index:
                for h_idx in inv_index[gram]:
                    cand_counts[h_idx] += 1

        is_near = False
        sh_len = len(sh)
        for h_idx, inter in cand_counts.items():
            # Fast upper bound before computing exact Jaccard
            if inter / sh_len < 0.5:
                continue
            union = sh_len + len(heldout_shingles[h_idx]) - inter
            if union > 0 and (inter / union) >= 0.80:
                is_near = True
                break
        if is_near:
            near_dups += 1
            per_label[lbl]["near"] += 1

    print("\n=== 2. LEDGAR NEAR-DUPLICATE CHECK (vs CUAD val+test) ===")
    print(f"CUAD held-out (val+test) clauses indexed: {len(heldout_df):,}")
    print(f"LEDGAR train clean-mapping rows checked ({', '.join(clean_labels)}): {len(subset):,}")
    print(f"Exact normalized duplicates: {exact_dups}")
    print(f"Near-duplicates (5-gram Jaccard >= 0.80, excluding exact): {near_dups}")
    print(f"Total flagged for removal before any LEDGAR training: {exact_dups + near_dups}")
    for lbl in clean_labels:
        d = per_label[lbl]
        print(f"  - {lbl}: {d['total']:,} rows | exact={d['exact']}, near={d['near']}")
    return {
        "checked_rows": len(subset),
        "exact_dups": exact_dups,
        "near_dups": near_dups,
        "total_flagged": exact_dups + near_dups,
        "per_label": dict(per_label),
    }


def check_heading_leakage(cfg: dict, clauses_df: pd.DataFrame) -> None:
    """Measure heading leakage on TRAIN + VAL ONLY (test split is strictly excluded)."""
    categories = cfg["categories"]
    tv = clauses_df[clauses_df["split"].isin(["train", "val"])]

    print("\n=== 3. HEADING LEAKAGE CHECK (TRAIN + VAL ONLY; TEST EXCLUDED) ===")
    print(f"Clauses inspected (train+val): {len(tv):,}")
    print(f"{'Category':<36} | {'Pos':>4} | {'HasHead':>8} | {'LeakHead':>9} | {'Leak %':>6}")
    print("-" * 76)
    for cat in categories:
        pos = tv[tv[cat] == 1]
        n_pos = len(pos)
        has_head = (pos["heading"].str.strip() != "").sum()
        kws = HEADING_KEYWORDS.get(cat, [cat.lower()])
        leak_count = 0
        for h in pos["heading"]:
            hl = h.lower()
            if hl and any(kw in hl for kw in kws):
                leak_count += 1
        pct = (100.0 * leak_count / n_pos) if n_pos else 0.0
        print(f"{cat:<36} | {n_pos:>4} | {has_head:>8} | {leak_count:>9} | {pct:>5.1f}%")


def main() -> None:
    cfg = load_config()
    clauses_df = pd.read_csv(cfg["paths"]["processed_clauses"], keep_default_na=False)
    check_contract_overlap(cfg, clauses_df)
    check_ledgar_near_duplicates(cfg, clauses_df)
    check_heading_leakage(cfg, clauses_df)


if __name__ == "__main__":
    main()
