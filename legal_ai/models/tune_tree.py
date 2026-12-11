"""Step A: 3 quick Decision Tree iterations (small vocab, binary presence, larger leaf, val clause-F1 thresholds).

Does NOT touch the test split and does NOT retrain or modify the frozen MLP.
"""

import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
from scipy import sparse

from legal_ai.models.features import TextVectorizer
from legal_ai.data.loader import load_clauses_csv, load_config
from legal_ai.models.decision_tree import format_tree_rules, train_binary_tree
from legal_ai.models.metrics import (
    append_experiment_log,
    evaluate_all_categories,
    select_best_threshold,
)


def to_binary(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    """Convert raw term counts to 0/1 binary presence features."""
    b = mat.copy()
    b.data = np.ones_like(b.data, dtype=np.float32)
    return b


def fit_eval_binary_dt(
    train_texts: list[str],
    val_texts: list[str],
    train_df,
    val_df,
    categories: list[str],
    max_features: int,
    min_df: int,
    max_depth: int,
    min_samples_leaf: int,
    class_weight: str | dict | None,
    seed: int,
):
    vec = TextVectorizer(
        min_df=min_df,
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=False,
    ).fit(train_texts)
    X_tr = to_binary(vec.transform_counts(train_texts))
    X_va = to_binary(vec.transform_counts(val_texts))

    # Fine threshold grid optimized for clause-level F1 on validation only
    thr_grid = np.linspace(0.05, 0.95, 91)
    models = {}
    thresholds = {}
    preds = {}
    for cat in categories:
        y_tr = train_df[cat].values.astype(int)
        y_va = val_df[cat].values.astype(int)
        clf = train_binary_tree(
            X_tr,
            y_tr,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            seed=seed,
        )
        proba_va = clf.predict_proba(X_va)[:, 1]
        thr, _ = select_best_threshold(y_va, proba_va, thresholds=thr_grid)
        models[cat] = clf
        thresholds[cat] = round(thr, 4)
        preds[cat] = (proba_va >= thr).astype(int)

    metrics = evaluate_all_categories(val_df, preds, categories)
    return vec, models, thresholds, metrics


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    cfg = load_config()
    seed = int(cfg["seed"])
    categories = cfg["categories"]
    exp_log = str(Path(cfg["paths"]["reports_dir"]) / "experiments.csv")

    # Validation only: strictly exclude test split
    tv_df = load_clauses_csv(cfg["paths"]["processed_clauses"], splits=["train", "val"])
    assert "test" not in tv_df["split"].unique()
    train_df = tv_df[tv_df["split"] == "train"].reset_index(drop=True)
    val_df = tv_df[tv_df["split"] == "val"].reset_index(drop=True)

    frozen_dir = Path("models/frozen")
    summary = json.loads((frozen_dir / "phase2_summary.json").read_text(encoding="utf-8"))
    current_best_f1 = summary["decision_tree_no_headings"]["macro_clause"]["f1"]
    print(f"Current frozen DT (no_headings) val clause macro-F1: {current_best_f1:.4f}")
    print("Threshold objective: clause-level F1 on validation (grid 0.05..0.95 step 0.01)")

    candidates = [
        (
            "DT_A1",
            "binary presence, vocab=1500/min_df=5, depth=8, leaf=20, balanced, thr=val_clause_F1",
            {"max_features": 1500, "min_df": 5, "max_depth": 8, "min_samples_leaf": 20, "class_weight": "balanced"},
        ),
        (
            "DT_A2",
            "binary presence, vocab=600/min_df=10, depth=8, leaf=25, balanced, thr=val_clause_F1",
            {"max_features": 600, "min_df": 10, "max_depth": 8, "min_samples_leaf": 25, "class_weight": "balanced"},
        ),
        (
            "DT_A3",
            "binary presence, vocab=2000/min_df=5, depth=10, leaf=15, unweighted, thr=val_clause_F1",
            {"max_features": 2000, "min_df": 5, "max_depth": 10, "min_samples_leaf": 15, "class_weight": None},
        ),
    ]

    best_f1 = current_best_f1
    best_pack = None
    best_cfg = None
    best_iter = None

    tr_no = train_df["text_no_heading"].tolist()
    va_no = val_df["text_no_heading"].tolist()

    for iter_id, desc, params in candidates:
        vec, models, thrs, metrics = fit_eval_binary_dt(
            tr_no, va_no, train_df, val_df, categories, seed=seed, **params
        )
        f1 = metrics["macro_clause"]["f1"]
        gain = f1 - best_f1
        if gain >= 0.01:
            decision = f"keep (+{gain:.4f})"
            best_f1 = f1
            best_pack = (vec, models, thrs, metrics)
            best_cfg = {**params, "feature_type": "binary_presence", "ngram_range": [1, 2], "threshold_objective": "val_clause_f1"}
            best_iter = iter_id
        else:
            decision = f"reject ({gain:+.4f} < 0.01)"
        mc = metrics["macro_clause"]
        mct = metrics["macro_contract"]
        append_experiment_log(
            exp_log,
            {
                "iteration": iter_id,
                "model_family": "decision_tree",
                "heading_mode": "no_headings",
                "ledgar": "no",
                "what_changed": desc,
                "val_macro_p": f"{mc['precision']:.4f}",
                "val_macro_r": f"{mc['recall']:.4f}",
                "val_macro_f1": f"{mc['f1']:.4f}",
                "val_contract_macro_p": f"{mct['precision']:.4f}",
                "val_contract_macro_r": f"{mct['recall']:.4f}",
                "val_contract_macro_f1": f"{mct['f1']:.4f}",
                "decision": decision,
            },
        )
        print(f"[{iter_id}] val clause macro-F1={f1:.4f} (contract={mct['f1']:.4f}) -> {decision}")

    if best_pack is None:
        print("No Step A variant beat current DT by >= 0.01. Keeping existing frozen tree.")
        return

    print(f"\nWinning Step A tree: {best_iter} (val clause macro-F1={best_f1:.4f}). Re-freezing DT artifacts...")
    vec_no, dt_no_models, dt_no_thrs, dt_no_metrics = best_pack

    # Also fit same winning config WITH headings for consistency
    tr_w = train_df["text"].tolist()
    va_w = val_df["text"].tolist()
    vec_w, dt_w_models, dt_w_thrs, dt_w_metrics = fit_eval_binary_dt(
        tr_w, va_w, train_df, val_df, categories, seed=seed,
        max_features=best_cfg["max_features"],
        min_df=best_cfg["min_df"],
        max_depth=best_cfg["max_depth"],
        min_samples_leaf=best_cfg["min_samples_leaf"],
        class_weight=best_cfg["class_weight"],
    )
    print(f"[{best_iter} with_headings] val clause macro-F1={dt_w_metrics['macro_clause']['f1']:.4f}")

    # Overwrite ONLY DT frozen files (leave MLP frozen files untouched!)
    (frozen_dir / "vocab_dt_no_headings.json").write_bytes((json.dumps(vec_no.to_dict()) + "\n").encode("utf-8"))
    (frozen_dir / "vocab_dt_with_headings.json").write_bytes((json.dumps(vec_w.to_dict()) + "\n").encode("utf-8"))
    with open(frozen_dir / "decision_tree_no_headings.pkl", "wb") as f:
        pickle.dump(dt_no_models, f)
    with open(frozen_dir / "decision_tree_with_headings.pkl", "wb") as f:
        pickle.dump(dt_w_models, f)

    thrs_all = json.loads((frozen_dir / "thresholds.json").read_text(encoding="utf-8"))
    thrs_all["decision_tree_no_headings"] = dt_no_thrs
    thrs_all["decision_tree_with_headings"] = dt_w_thrs
    (frozen_dir / "thresholds.json").write_bytes((json.dumps(thrs_all, indent=2) + "\n").encode("utf-8"))

    # Update readable tree rules
    for fname, mdl_dict, vec_obj, thr_dict in [
        ("tree_rules_with_headings.txt", dt_w_models, vec_w, dt_w_thrs),
        ("tree_rules_no_headings.txt", dt_no_models, vec_no, dt_no_thrs),
    ]:
        blocks = []
        for cat in categories:
            blocks.append(f"=== {cat} (threshold={thr_dict[cat]:.2f}, objective=val_clause_f1) ===")
            blocks.append(format_tree_rules(mdl_dict[cat], vec_obj.feature_names_, positive_only=True, max_paths=8))
            blocks.append("")
        (frozen_dir / fname).write_bytes(("\n".join(blocks) + "\n").encode("utf-8"))

    # Update summary & manifest hash
    summary["decision_tree_no_headings"] = dt_no_metrics
    summary["decision_tree_with_headings"] = dt_w_metrics
    summary["dt_best_config"] = best_cfg
    (frozen_dir / "phase2_summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))

    manifest = json.loads((frozen_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["dt_best_config"] = best_cfg
    artifact_files = sorted(p.name for p in frozen_dir.iterdir() if p.is_file() and not p.name.startswith("manifest.json"))
    manifest["files_sha256"] = {name: sha256_file(frozen_dir / name) for name in artifact_files}
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    (frozen_dir / "manifest.json").write_bytes(manifest_bytes)
    new_sha = hashlib.sha256(manifest_bytes).hexdigest()
    (frozen_dir / "manifest.json.sha256").write_bytes(f"{new_sha}  manifest.json\n".encode("utf-8"))
    print(f"Re-frozen manifest SHA256: {new_sha}")


if __name__ == "__main__":
    main()
