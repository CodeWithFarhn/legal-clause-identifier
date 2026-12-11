"""Train ONLY the final frozen models from manifest.json configs (no CV, no tuning)
and compare regenerated artifact SHA-256 hashes against models/frozen/manifest.json.
"""

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from scipy import sparse

from legal_ai.models.decision_tree import train_binary_tree
from legal_ai.models.mlp import train_binary_mlp
from legal_ai.models.features import TextVectorizer
from legal_ai.data.loader import load_clauses_csv, load_config


def _to_binary(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    """Convert raw term counts to 0/1 binary presence features."""
    b = mat.copy()
    b.data = np.ones_like(b.data, dtype=np.float32)
    return b


def _sha256_file(path: Path, normalize_lf: bool = False) -> str:
    data = path.read_bytes()
    if normalize_lf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    cfg = load_config()
    frozen_dir = Path("models/frozen")
    manifest = json.loads((frozen_dir / "manifest.json").read_text(encoding="utf-8"))

    seed = int(manifest["seed"])
    categories = list(manifest["categories"])
    dt_cfg = manifest["dt_best_config"]
    mlp_cfg = manifest["mlp_best_config"]

    # Load TRAIN split only (strictly excludes val and test)
    train_df = load_clauses_csv(cfg["paths"]["processed_clauses"], splits=["train"]).reset_index(drop=True)
    assert set(train_df["split"].unique()) == {"train"}
    print(f"Loaded TRAIN split: {len(train_df):,} clauses across {train_df['contract_id'].nunique()} contracts.")

    for mode, col in [("with_headings", "text"), ("no_headings", "text_no_heading")]:
        texts = train_df[col].tolist()

        # 1. Decision Tree (binary presence, exact frozen config)
        print(f"[DT  | {mode}] Fitting vectorizer and 10 binary trees...")
        vec_dt = TextVectorizer(
            min_df=int(dt_cfg["min_df"]),
            max_features=int(dt_cfg["max_features"]),
            ngram_range=tuple(dt_cfg["ngram_range"]),
            sublinear_tf=False,
        ).fit(texts)
        X_dt = _to_binary(vec_dt.transform_counts(texts))
        dt_models = {
            cat: train_binary_tree(
                X_dt,
                train_df[cat].values.astype(int),
                max_depth=int(dt_cfg["max_depth"]),
                min_samples_leaf=int(dt_cfg["min_samples_leaf"]),
                class_weight=dt_cfg["class_weight"],
                seed=seed,
            )
            for cat in categories
        }
        (frozen_dir / f"vocab_dt_{mode}.json").write_bytes((json.dumps(vec_dt.to_dict()) + "\n").encode("utf-8"))
        with open(frozen_dir / f"decision_tree_{mode}.pkl", "wb") as f:
            pickle.dump(dt_models, f)

        # 2. MLP (TF-IDF, train-only oversampling, exact frozen config)
        print(f"[MLP | {mode}] Fitting vectorizer and 10 binary MLPs...")
        vec_mlp = TextVectorizer(
            min_df=int(mlp_cfg["min_df"]),
            max_features=int(mlp_cfg["max_features"]),
            ngram_range=tuple(mlp_cfg["ngram_range"]),
        ).fit(texts)
        X_mlp = vec_mlp.transform_tfidf(texts)
        mlp_models = {
            cat: train_binary_mlp(
                X_mlp,
                train_df[cat].values.astype(int),
                hidden_layer_sizes=tuple(mlp_cfg["hidden_layer_sizes"]),
                alpha=float(mlp_cfg["alpha"]),
                pos_neg_ratio=float(mlp_cfg["pos_neg_ratio"]),
                max_iter=int(mlp_cfg["max_iter"]),
                seed=seed,
            )
            for cat in categories
        }
        (frozen_dir / f"vocab_mlp_{mode}.json").write_bytes((json.dumps(vec_mlp.to_dict()) + "\n").encode("utf-8"))
        with open(frozen_dir / f"mlp_{mode}.pkl", "wb") as f:
            pickle.dump(mlp_models, f)

    # Compare every file hash against manifest.json (normalizing CRLF->LF on text files)
    print("\n=== SHA-256 Verification vs models/frozen/manifest.json ===")
    expected_hashes = manifest["files_sha256"]
    matches, mismatches = 0, 0
    local_hashes: dict[str, str] = {}
    for fname, expected in sorted(expected_hashes.items()):
        fpath = frozen_dir / fname
        if not fpath.exists():
            print(f"  MISSING  {fname}")
            mismatches += 1
            continue
        is_text = fname.endswith((".json", ".txt"))
        actual = _sha256_file(fpath, normalize_lf=is_text)
        local_hashes[fname] = _sha256_file(fpath, normalize_lf=False)
        if actual == expected:
            print(f"  MATCH    {fname} ({actual[:16]}...)")
            matches += 1
        else:
            print(f"  MISMATCH {fname}")
            print(f"           expected={expected}")
            print(f"           actual  ={actual}")
            mismatches += 1
    (frozen_dir / "local_hashes.json").write_text(
        json.dumps({"files_sha256": local_hashes}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Summary: {matches}/{matches + mismatches} files matched manifest.json exactly.")
    print(f"Wrote local integrity hashes to {frozen_dir / 'local_hashes.json'}.")


if __name__ == "__main__":
    main()
