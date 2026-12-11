"""Phase 2 training, budgeted improvement loop, rare-class grouped CV, and model freezing.

STRICT RULE: Uses train + val splits ONLY. Never loads or touches the test split.
"""

import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

from legal_ai.models.baseline import predict_baseline_all
from legal_ai.models.features import TextVectorizer
from legal_ai.data.loader import load_clauses_csv, load_config
from legal_ai.models.decision_tree import format_tree_rules, train_binary_tree
from legal_ai.models.metrics import (
    append_experiment_log,
    clause_prf,
    evaluate_all_categories,
    select_best_threshold,
)
from legal_ai.models.mlp import train_binary_mlp

RARE_CATEGORIES = ["Uncapped Liability", "Notice Period To Terminate Renewal"]
LEDGAR_CLEAN_MAP = {
    "Governing Laws": "Governing Law",
    "Assignments": "Anti-Assignment",
}


def load_ledgar_clean_positives(ledgar_train_csv: Path) -> dict[str, list[str]]:
    """Load ONLY clean-mapping LEDGAR positives (never treat other LEDGAR labels as negatives)."""
    ldf = pd.read_csv(ledgar_train_csv, usecols=["text", "label_name"], keep_default_na=False)
    out: dict[str, list[str]] = {}
    for ledgar_lbl, cuad_cat in LEDGAR_CLEAN_MAP.items():
        out[cuad_cat] = ldf.loc[ldf["label_name"] == ledgar_lbl, "text"].tolist()
    return out


def augment_with_ledgar(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    cat: str,
    vec: TextVectorizer,
    ledgar_pos: dict[str, list[str]] | None,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Append clean-mapping LEDGAR positives to TRAIN only for mapped categories."""
    if not ledgar_pos or cat not in ledgar_pos:
        return X_train, y_train
    extra_texts = ledgar_pos[cat]
    X_extra = vec.transform_tfidf(extra_texts)
    y_extra = np.ones(len(extra_texts), dtype=int)
    return sparse.vstack([X_train, X_extra], format="csr"), np.concatenate([y_train, y_extra])


def fit_eval_tree_suite(
    X_train: sparse.csr_matrix,
    X_val: sparse.csr_matrix,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    categories: list[str],
    vec: TextVectorizer,
    max_depth: int,
    min_samples_leaf: int,
    class_weight: str | dict | None,
    seed: int,
    ledgar_pos: dict[str, list[str]] | None = None,
) -> tuple[dict, dict, dict]:
    models = {}
    thresholds = {}
    preds = {}
    for cat in categories:
        y_tr = train_df[cat].values.astype(int)
        X_tr_use, y_tr_use = augment_with_ledgar(X_train, y_tr, cat, vec, ledgar_pos)
        clf = train_binary_tree(
            X_tr_use,
            y_tr_use,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            seed=seed,
        )
        proba_val = clf.predict_proba(X_val)[:, 1]
        thr, _ = select_best_threshold(val_df[cat].values.astype(int), proba_val)
        models[cat] = clf
        thresholds[cat] = thr
        preds[cat] = (proba_val >= thr).astype(int)
    metrics = evaluate_all_categories(val_df, preds, categories)
    return models, thresholds, metrics


def fit_eval_mlp_suite(
    X_train: sparse.csr_matrix,
    X_val: sparse.csr_matrix,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    categories: list[str],
    vec: TextVectorizer,
    hidden_layer_sizes: tuple[int, ...],
    alpha: float,
    pos_neg_ratio: float,
    max_iter: int,
    seed: int,
    ledgar_pos: dict[str, list[str]] | None = None,
) -> tuple[dict, dict, dict]:
    models = {}
    thresholds = {}
    preds = {}
    for cat in categories:
        y_tr = train_df[cat].values.astype(int)
        X_tr_use, y_tr_use = augment_with_ledgar(X_train, y_tr, cat, vec, ledgar_pos)
        clf = train_binary_mlp(
            X_tr_use,
            y_tr_use,
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            pos_neg_ratio=pos_neg_ratio,
            max_iter=max_iter,
            seed=seed,
        )
        proba_val = clf.predict_proba(X_val)[:, 1]
        thr, _ = select_best_threshold(val_df[cat].values.astype(int), proba_val)
        models[cat] = clf
        thresholds[cat] = thr
        preds[cat] = (proba_val >= thr).astype(int)
    metrics = evaluate_all_categories(val_df, preds, categories)
    return models, thresholds, metrics


def make_grouped_folds(tv_df: pd.DataFrame, cat: str, n_folds: int = 5, seed: int = 42) -> list[set[str]]:
    """Assign contracts to n_folds so positive contracts for `cat` are balanced across folds."""
    rng = np.random.RandomState(seed)
    c_pos = tv_df.groupby("contract_id")[cat].max()
    pos_cids = sorted(c_pos[c_pos == 1].index.tolist())
    neg_cids = sorted(c_pos[c_pos == 0].index.tolist())
    rng.shuffle(pos_cids)
    rng.shuffle(neg_cids)

    folds: list[set[str]] = [set() for _ in range(n_folds)]
    for i, cid in enumerate(pos_cids):
        folds[i % n_folds].add(cid)
    for i, cid in enumerate(neg_cids):
        folds[i % n_folds].add(cid)
    return folds


def run_rare_grouped_cv(
    tv_df: pd.DataFrame,
    dt_cfg: dict,
    mlp_cfg: dict,
    text_col: str = "text",
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """5-fold contract-grouped CV on train+val for the two rare categories."""
    results = {}
    for cat in RARE_CATEGORIES:
        folds = make_grouped_folds(tv_df, cat, n_folds=n_folds, seed=seed)
        scores = {"baseline": [], "decision_tree": [], "mlp": []}

        for fold_idx in range(n_folds):
            val_cids = folds[fold_idx]
            val_mask = tv_df["contract_id"].isin(val_cids)
            tr_f = tv_df[~val_mask].reset_index(drop=True)
            va_f = tv_df[val_mask].reset_index(drop=True)
            y_tr = tr_f[cat].values.astype(int)
            y_va = va_f[cat].values.astype(int)

            # Baseline
            b_pred = np.asarray(predict_baseline_all(va_f[text_col].tolist(), [cat])[cat], dtype=int)
            scores["baseline"].append(clause_prf(y_va, b_pred)["f1"])

            # Fit TF-IDF on fold train ONLY
            vec = TextVectorizer(
                min_df=dt_cfg["min_df"],
                max_features=dt_cfg["max_features"],
                ngram_range=tuple(dt_cfg["ngram_range"]),
            ).fit(tr_f[text_col].tolist())
            X_tr = vec.transform_tfidf(tr_f[text_col].tolist())
            X_va = vec.transform_tfidf(va_f[text_col].tolist())

            # Decision Tree (fixed 0.50 threshold to avoid fold-val threshold leakage)
            dt = train_binary_tree(
                X_tr,
                y_tr,
                max_depth=dt_cfg["max_depth"],
                min_samples_leaf=dt_cfg["min_samples_leaf"],
                class_weight=dt_cfg["class_weight"],
                seed=seed,
            )
            dt_pred = (dt.predict_proba(X_va)[:, 1] >= 0.50).astype(int)
            scores["decision_tree"].append(clause_prf(y_va, dt_pred)["f1"])

            # MLP (fixed 0.50 threshold, train-only oversampling)
            mlp = train_binary_mlp(
                X_tr,
                y_tr,
                hidden_layer_sizes=tuple(mlp_cfg["hidden_layer_sizes"]),
                alpha=mlp_cfg["alpha"],
                pos_neg_ratio=mlp_cfg["pos_neg_ratio"],
                max_iter=mlp_cfg["max_iter"],
                seed=seed,
            )
            mlp_pred = (mlp.predict_proba(X_va)[:, 1] >= 0.50).astype(int)
            scores["mlp"].append(clause_prf(y_va, mlp_pred)["f1"])

        summary = {}
        for mname, vals in scores.items():
            summary[mname] = {
                "fold_f1s": [round(v, 4) for v in vals],
                "mean_f1": round(float(np.mean(vals)), 4),
                "std_f1": round(float(np.std(vals, ddof=1)), 4),
            }
        # Flag differences smaller than 1 std (noise floor)
        dt_m, dt_s = summary["decision_tree"]["mean_f1"], summary["decision_tree"]["std_f1"]
        mlp_m, mlp_s = summary["mlp"]["mean_f1"], summary["mlp"]["std_f1"]
        base_m, base_s = summary["baseline"]["mean_f1"], summary["baseline"]["std_f1"]
        summary["mlp_vs_dt_diff"] = round(mlp_m - dt_m, 4)
        summary["mlp_vs_dt_within_noise"] = abs(mlp_m - dt_m) < max(dt_s, mlp_s)
        summary["dt_vs_base_diff"] = round(dt_m - base_m, 4)
        summary["dt_vs_base_within_noise"] = abs(dt_m - base_m) < max(dt_s, base_s)
        results[cat] = summary
    return results


def _log_row(log_path: str, iteration: str, family: str, heading: str, ledgar: str, changed: str, metrics: dict, decision: str) -> None:
    mc = metrics["macro_clause"]
    mct = metrics["macro_contract"]
    append_experiment_log(
        log_path,
        {
            "iteration": iteration,
            "model_family": family,
            "heading_mode": heading,
            "ledgar": ledgar,
            "what_changed": changed,
            "val_macro_p": f"{mc['precision']:.4f}",
            "val_macro_r": f"{mc['recall']:.4f}",
            "val_macro_f1": f"{mc['f1']:.4f}",
            "val_contract_macro_p": f"{mct['precision']:.4f}",
            "val_contract_macro_r": f"{mct['recall']:.4f}",
            "val_contract_macro_f1": f"{mct['f1']:.4f}",
            "decision": decision,
        },
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    cfg = load_config()
    seed = int(cfg["seed"])
    categories: list[str] = cfg["categories"]
    exp_log = str(Path(cfg["paths"]["reports_dir"]) / "experiments.csv")
    # Reset experiments.csv for a clean Phase 2 run
    if Path(exp_log).exists():
        Path(exp_log).unlink()

    # STRICT ISOLATION: Load train and val ONLY; never touch test
    tv_df = load_clauses_csv(cfg["paths"]["processed_clauses"], splits=["train", "val"])
    assert "test" not in tv_df["split"].unique(), "Test split must NEVER be loaded in Phase 2!"
    train_df = tv_df[tv_df["split"] == "train"].reset_index(drop=True)
    val_df = tv_df[tv_df["split"] == "val"].reset_index(drop=True)
    print(f"Loaded TRAIN ({len(train_df):,}) and VAL ({len(val_df):,}) clauses. Test split untouched.")

    ledgar_pos = load_ledgar_clean_positives(Path(cfg["paths"]["ledgar_dir"]) / "ledgar_train.csv")

    # 1. KEYWORD / REGEX BASELINE (WITH and WITHOUT headings)
    base_with_preds = predict_baseline_all(val_df["text"].tolist(), categories)
    base_with_metrics = evaluate_all_categories(val_df, base_with_preds, categories)
    _log_row(exp_log, "B0", "baseline", "with_headings", "no", "CUAD description regexes", base_with_metrics, "baseline")

    base_no_preds = predict_baseline_all(val_df["text_no_heading"].tolist(), categories)
    base_no_metrics = evaluate_all_categories(val_df, base_no_preds, categories)
    _log_row(exp_log, "B0_nohead", "baseline", "no_headings", "no", "CUAD description regexes (no headings)", base_no_metrics, "baseline")
    print(
        f"Baseline val macro-F1 -> with_headings: {base_with_metrics['macro_clause']['f1']:.4f} | "
        f"no_headings: {base_no_metrics['macro_clause']['f1']:.4f}"
    )

    # Fit base TF-IDF vectorisers on TRAIN only (10k features, unigrams+bigrams, min_df=3)
    vec_10k_with = TextVectorizer(min_df=3, max_features=10000, ngram_range=(1, 2)).fit(train_df["text"].tolist())
    X_tr_10k = vec_10k_with.transform_tfidf(train_df["text"].tolist())
    X_va_10k = vec_10k_with.transform_tfidf(val_df["text"].tolist())

    # 2. DECISION TREE IMPROVEMENT LOOP (max 5 iterations, 1 change at a time, stop when gain < 0.01)
    dt_best_cfg = {
        "max_depth": 5,
        "min_samples_leaf": 10,
        "class_weight": "balanced",
        "min_df": 3,
        "max_features": 10000,
        "ngram_range": (1, 2),
    }
    dt_models, dt_thrs, dt_metrics = fit_eval_tree_suite(
        X_tr_10k, X_va_10k, train_df, val_df, categories, vec_10k_with,
        max_depth=5, min_samples_leaf=10, class_weight="balanced", seed=seed,
    )
    dt_best_f1 = dt_metrics["macro_clause"]["f1"]
    dt_best_vec = vec_10k_with
    _log_row(exp_log, "DT1", "decision_tree", "with_headings", "no", "initial: depth=5, leaf=10, tfidf 10k 1-2g", dt_metrics, "keep (initial)")
    print(f"[DT1] val macro-F1: {dt_best_f1:.4f}")

    # DT2: change max_depth 5 -> 8
    m2, t2, met2 = fit_eval_tree_suite(
        X_tr_10k, X_va_10k, train_df, val_df, categories, vec_10k_with,
        max_depth=8, min_samples_leaf=10, class_weight="balanced", seed=seed,
    )
    gain2 = met2["macro_clause"]["f1"] - dt_best_f1
    if gain2 >= 0.01:
        dt_best_cfg["max_depth"] = 8
        dt_models, dt_thrs, dt_metrics = m2, t2, met2
        dt_best_f1 = met2["macro_clause"]["f1"]
        dec2 = f"keep (+{gain2:.4f})"
    else:
        dec2 = f"reject ({gain2:+.4f} < 0.01)"
    _log_row(exp_log, "DT2", "decision_tree", "with_headings", "no", "max_depth 5 -> 8", met2, dec2)
    print(f"[DT2] val macro-F1: {met2['macro_clause']['f1']:.4f} -> {dec2}")

    # DT3: change min_samples_leaf 10 -> 5
    m3, t3, met3 = fit_eval_tree_suite(
        X_tr_10k, X_va_10k, train_df, val_df, categories, vec_10k_with,
        max_depth=dt_best_cfg["max_depth"], min_samples_leaf=5, class_weight="balanced", seed=seed,
    )
    gain3 = met3["macro_clause"]["f1"] - dt_best_f1
    if gain3 >= 0.01:
        dt_best_cfg["min_samples_leaf"] = 5
        dt_models, dt_thrs, dt_metrics = m3, t3, met3
        dt_best_f1 = met3["macro_clause"]["f1"]
        dec3 = f"keep (+{gain3:.4f})"
    else:
        dec3 = f"reject ({gain3:+.4f} < 0.01)"
    _log_row(exp_log, "DT3", "decision_tree", "with_headings", "no", "min_samples_leaf 10 -> 5", met3, dec3)
    print(f"[DT3] val macro-F1: {met3['macro_clause']['f1']:.4f} -> {dec3}")

    # DT4: change features -> unigrams only vs 1-2g (or larger vocab 15k min_df=2)
    vec_15k_with = TextVectorizer(min_df=2, max_features=15000, ngram_range=(1, 2)).fit(train_df["text"].tolist())
    X_tr_15k = vec_15k_with.transform_tfidf(train_df["text"].tolist())
    X_va_15k = vec_15k_with.transform_tfidf(val_df["text"].tolist())
    m4, t4, met4 = fit_eval_tree_suite(
        X_tr_15k, X_va_15k, train_df, val_df, categories, vec_15k_with,
        max_depth=dt_best_cfg["max_depth"], min_samples_leaf=dt_best_cfg["min_samples_leaf"],
        class_weight="balanced", seed=seed,
    )
    gain4 = met4["macro_clause"]["f1"] - dt_best_f1
    if gain4 >= 0.01:
        dt_best_cfg["max_features"] = 15000
        dt_best_cfg["min_df"] = 2
        dt_models, dt_thrs, dt_metrics = m4, t4, met4
        dt_best_f1 = met4["macro_clause"]["f1"]
        dt_best_vec = vec_15k_with
        dec4 = f"keep (+{gain4:.4f})"
    else:
        dec4 = f"reject ({gain4:+.4f} < 0.01)"
    _log_row(exp_log, "DT4", "decision_tree", "with_headings", "no", "vocab 10k/min_df=3 -> 15k/min_df=2", met4, dec4)
    print(f"[DT4] val macro-F1: {met4['macro_clause']['f1']:.4f} -> {dec4}")

    # DT5: add clean-mapping LEDGAR positives on TRAIN only (Governing Law & Anti-Assignment)
    X_tr_dt_best = X_tr_15k if dt_best_cfg["max_features"] == 15000 else X_tr_10k
    X_va_dt_best = X_va_15k if dt_best_cfg["max_features"] == 15000 else X_va_10k
    m5, t5, met5 = fit_eval_tree_suite(
        X_tr_dt_best, X_va_dt_best, train_df, val_df, categories, dt_best_vec,
        max_depth=dt_best_cfg["max_depth"], min_samples_leaf=dt_best_cfg["min_samples_leaf"],
        class_weight="balanced", seed=seed, ledgar_pos=ledgar_pos,
    )
    gain5 = met5["macro_clause"]["f1"] - dt_best_f1
    dec5 = f"keep (+{gain5:.4f})" if gain5 >= 0.01 else f"reject ({gain5:+.4f} < 0.01; CUAD-only kept)"
    _log_row(exp_log, "DT5", "decision_tree", "with_headings", "yes_clean_map", "add LEDGAR Governing Laws + Assignments (train only)", met5, dec5)
    print(f"[DT5 LEDGAR] val macro-F1: {met5['macro_clause']['f1']:.4f} -> {dec5}")

    # Evaluate best DT WITHOUT headings
    vec_dt_no = TextVectorizer(
        min_df=dt_best_cfg["min_df"], max_features=dt_best_cfg["max_features"], ngram_range=tuple(dt_best_cfg["ngram_range"])
    ).fit(train_df["text_no_heading"].tolist())
    X_tr_dt_no = vec_dt_no.transform_tfidf(train_df["text_no_heading"].tolist())
    X_va_dt_no = vec_dt_no.transform_tfidf(val_df["text_no_heading"].tolist())
    dt_no_models, dt_no_thrs, dt_no_metrics = fit_eval_tree_suite(
        X_tr_dt_no, X_va_dt_no, train_df, val_df, categories, vec_dt_no,
        max_depth=dt_best_cfg["max_depth"], min_samples_leaf=dt_best_cfg["min_samples_leaf"],
        class_weight="balanced", seed=seed,
    )
    _log_row(exp_log, "DT_nohead", "decision_tree", "no_headings", "no", "best DT config on text_no_heading", dt_no_metrics, "freeze_no_headings")
    print(f"[DT no_headings] val macro-F1: {dt_no_metrics['macro_clause']['f1']:.4f}")

    # 3. MLP IMPROVEMENT LOOP (max 5 iterations, 1 change at a time)
    mlp_best_cfg = {
        "hidden_layer_sizes": (32,),
        "alpha": 1e-3,
        "pos_neg_ratio": 0.10,
        "max_iter": 15,
        "min_df": 3,
        "max_features": 10000,
        "ngram_range": (1, 2),
    }
    mlp_models, mlp_thrs, mlp_metrics = fit_eval_mlp_suite(
        X_tr_10k, X_va_10k, train_df, val_df, categories, vec_10k_with,
        hidden_layer_sizes=(32,), alpha=1e-3, pos_neg_ratio=0.10, max_iter=15, seed=seed,
    )
    mlp_best_f1 = mlp_metrics["macro_clause"]["f1"]
    mlp_best_vec = vec_10k_with
    _log_row(exp_log, "MLP1", "mlp", "with_headings", "no", "initial: hidden=(32,), alpha=1e-3, oversample=0.10", mlp_metrics, "keep (initial)")
    print(f"[MLP1] val macro-F1: {mlp_best_f1:.4f}")

    # MLP2: change alpha 1e-3 -> 1e-2
    mm2, mt2, mmet2 = fit_eval_mlp_suite(
        X_tr_10k, X_va_10k, train_df, val_df, categories, vec_10k_with,
        hidden_layer_sizes=(32,), alpha=1e-2, pos_neg_ratio=0.10, max_iter=15, seed=seed,
    )
    mg2 = mmet2["macro_clause"]["f1"] - mlp_best_f1
    if mg2 >= 0.01:
        mlp_best_cfg["alpha"] = 1e-2
        mlp_models, mlp_thrs, mlp_metrics = mm2, mt2, mmet2
        mlp_best_f1 = mmet2["macro_clause"]["f1"]
        mdec2 = f"keep (+{mg2:.4f})"
    else:
        mdec2 = f"reject ({mg2:+.4f} < 0.01)"
    _log_row(exp_log, "MLP2", "mlp", "with_headings", "no", "alpha 1e-3 -> 1e-2", mmet2, mdec2)
    print(f"[MLP2] val macro-F1: {mmet2['macro_clause']['f1']:.4f} -> {mdec2}")

    # MLP3: change hidden_layer_sizes (32,) -> (64,)
    mm3, mt3, mmet3 = fit_eval_mlp_suite(
        X_tr_10k, X_va_10k, train_df, val_df, categories, vec_10k_with,
        hidden_layer_sizes=(64,), alpha=mlp_best_cfg["alpha"], pos_neg_ratio=0.10, max_iter=15, seed=seed,
    )
    mg3 = mmet3["macro_clause"]["f1"] - mlp_best_f1
    if mg3 >= 0.01:
        mlp_best_cfg["hidden_layer_sizes"] = (64,)
        mlp_models, mlp_thrs, mlp_metrics = mm3, mt3, mmet3
        mlp_best_f1 = mmet3["macro_clause"]["f1"]
        mdec3 = f"keep (+{mg3:.4f})"
    else:
        mdec3 = f"reject ({mg3:+.4f} < 0.01)"
    _log_row(exp_log, "MLP3", "mlp", "with_headings", "no", "hidden (32,) -> (64,)", mmet3, mdec3)
    print(f"[MLP3] val macro-F1: {mmet3['macro_clause']['f1']:.4f} -> {mdec3}")

    # MLP4: change pos_neg_ratio 0.10 -> 0.25
    mm4, mt4, mmet4 = fit_eval_mlp_suite(
        X_tr_10k, X_va_10k, train_df, val_df, categories, vec_10k_with,
        hidden_layer_sizes=mlp_best_cfg["hidden_layer_sizes"], alpha=mlp_best_cfg["alpha"],
        pos_neg_ratio=0.25, max_iter=15, seed=seed,
    )
    mg4 = mmet4["macro_clause"]["f1"] - mlp_best_f1
    if mg4 >= 0.01:
        mlp_best_cfg["pos_neg_ratio"] = 0.25
        mlp_models, mlp_thrs, mlp_metrics = mm4, mt4, mmet4
        mlp_best_f1 = mmet4["macro_clause"]["f1"]
        mdec4 = f"keep (+{mg4:.4f})"
    else:
        mdec4 = f"reject ({mg4:+.4f} < 0.01)"
    _log_row(exp_log, "MLP4", "mlp", "with_headings", "no", "oversample pos_neg_ratio 0.10 -> 0.25", mmet4, mdec4)
    print(f"[MLP4] val macro-F1: {mmet4['macro_clause']['f1']:.4f} -> {mdec4}")

    # MLP5: add clean-mapping LEDGAR positives on TRAIN only
    mm5, mt5, mmet5 = fit_eval_mlp_suite(
        X_tr_10k, X_va_10k, train_df, val_df, categories, vec_10k_with,
        hidden_layer_sizes=mlp_best_cfg["hidden_layer_sizes"], alpha=mlp_best_cfg["alpha"],
        pos_neg_ratio=mlp_best_cfg["pos_neg_ratio"], max_iter=15, seed=seed, ledgar_pos=ledgar_pos,
    )
    mg5 = mmet5["macro_clause"]["f1"] - mlp_best_f1
    mdec5 = f"keep (+{mg5:.4f})" if mg5 >= 0.01 else f"reject ({mg5:+.4f} < 0.01; CUAD-only kept)"
    _log_row(exp_log, "MLP5", "mlp", "with_headings", "yes_clean_map", "add LEDGAR Governing Laws + Assignments (train only)", mmet5, mdec5)
    print(f"[MLP5 LEDGAR] val macro-F1: {mmet5['macro_clause']['f1']:.4f} -> {mdec5}")

    # Evaluate best MLP WITHOUT headings
    vec_mlp_no = TextVectorizer(
        min_df=mlp_best_cfg["min_df"], max_features=mlp_best_cfg["max_features"], ngram_range=tuple(mlp_best_cfg["ngram_range"])
    ).fit(train_df["text_no_heading"].tolist())
    X_tr_mlp_no = vec_mlp_no.transform_tfidf(train_df["text_no_heading"].tolist())
    X_va_mlp_no = vec_mlp_no.transform_tfidf(val_df["text_no_heading"].tolist())
    mlp_no_models, mlp_no_thrs, mlp_no_metrics = fit_eval_mlp_suite(
        X_tr_mlp_no, X_va_mlp_no, train_df, val_df, categories, vec_mlp_no,
        hidden_layer_sizes=mlp_best_cfg["hidden_layer_sizes"], alpha=mlp_best_cfg["alpha"],
        pos_neg_ratio=mlp_best_cfg["pos_neg_ratio"], max_iter=15, seed=seed,
    )
    _log_row(exp_log, "MLP_nohead", "mlp", "no_headings", "no", "best MLP config on text_no_heading", mlp_no_metrics, "freeze_no_headings")
    print(f"[MLP no_headings] val macro-F1: {mlp_no_metrics['macro_clause']['f1']:.4f}")

    # 4. GROUPED 5-FOLD CV ON TRAIN+VAL FOR THE TWO RARE CATEGORIES
    print("\nRunning 5-fold contract-grouped CV on train+val for rare categories...")
    rare_cv = run_rare_grouped_cv(tv_df, dt_best_cfg, mlp_best_cfg, text_col="text", n_folds=5, seed=seed)
    for cat, res in rare_cv.items():
        print(
            f"  {cat}: Base={res['baseline']['mean_f1']:.3f}±{res['baseline']['std_f1']:.3f} | "
            f"DT={res['decision_tree']['mean_f1']:.3f}±{res['decision_tree']['std_f1']:.3f} | "
            f"MLP={res['mlp']['mean_f1']:.3f}±{res['mlp']['std_f1']:.3f} | "
            f"MLP-DT within noise={res['mlp_vs_dt_within_noise']}"
        )

    # 5. FREEZE MODELS, VOCABS, THRESHOLDS, RULES, AND HASHES
    frozen_dir = Path("models/frozen")
    frozen_dir.mkdir(parents=True, exist_ok=True)

    # Save vocabularies as JSON
    (frozen_dir / "vocab_dt_with_headings.json").write_bytes((json.dumps(dt_best_vec.to_dict()) + "\n").encode("utf-8"))
    (frozen_dir / "vocab_dt_no_headings.json").write_bytes((json.dumps(vec_dt_no.to_dict()) + "\n").encode("utf-8"))
    (frozen_dir / "vocab_mlp_with_headings.json").write_bytes((json.dumps(mlp_best_vec.to_dict()) + "\n").encode("utf-8"))
    (frozen_dir / "vocab_mlp_no_headings.json").write_bytes((json.dumps(vec_mlp_no.to_dict()) + "\n").encode("utf-8"))

    # Save models as pickle
    for fname, obj in [
        ("decision_tree_with_headings.pkl", dt_models),
        ("decision_tree_no_headings.pkl", dt_no_models),
        ("mlp_with_headings.pkl", mlp_models),
        ("mlp_no_headings.pkl", mlp_no_models),
    ]:
        with open(frozen_dir / fname, "wb") as f:
            pickle.dump(obj, f)

    # Save validation-chosen thresholds
    thresholds_payload = {
        "decision_tree_with_headings": dt_thrs,
        "decision_tree_no_headings": dt_no_thrs,
        "mlp_with_headings": mlp_thrs,
        "mlp_no_headings": mlp_no_thrs,
    }
    (frozen_dir / "thresholds.json").write_bytes((json.dumps(thresholds_payload, indent=2) + "\n").encode("utf-8"))

    # Save readable Decision Tree rules for all 10 categories
    for fname, mdl_dict, vec_obj in [
        ("tree_rules_with_headings.txt", dt_models, dt_best_vec),
        ("tree_rules_no_headings.txt", dt_no_models, vec_dt_no),
    ]:
        blocks = []
        for cat in categories:
            blocks.append(f"=== {cat} (threshold={thresholds_payload[fname.replace('tree_rules', 'decision_tree').replace('.txt', '')][cat]:.2f}) ===")
            blocks.append(format_tree_rules(mdl_dict[cat], vec_obj.feature_names_, positive_only=True, max_paths=8))
            blocks.append("")
        (frozen_dir / fname).write_bytes(("\n".join(blocks) + "\n").encode("utf-8"))

    # Save full Phase 2 validation summary
    summary_payload = {
        "baseline_with_headings": base_with_metrics,
        "baseline_no_headings": base_no_metrics,
        "decision_tree_with_headings": dt_metrics,
        "decision_tree_with_headings_ledgar": met5,
        "decision_tree_no_headings": dt_no_metrics,
        "mlp_with_headings": mlp_metrics,
        "mlp_with_headings_ledgar": mmet5,
        "mlp_no_headings": mlp_no_metrics,
        "dt_best_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in dt_best_cfg.items()},
        "mlp_best_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in mlp_best_cfg.items()},
        "rare_grouped_cv": rare_cv,
    }
    (frozen_dir / "phase2_summary.json").write_bytes((json.dumps(summary_payload, indent=2) + "\n").encode("utf-8"))

    # Build frozen manifest + SHA256
    split_sha = Path(cfg["paths"]["splits_sha256"]).read_text(encoding="utf-8").strip().split()[0]
    artifact_files = sorted(p.name for p in frozen_dir.iterdir() if p.is_file() and not p.name.startswith("manifest.json"))
    manifest = {
        "split_sha256": split_sha,
        "seed": seed,
        "categories": categories,
        "dt_best_config": summary_payload["dt_best_config"],
        "mlp_best_config": summary_payload["mlp_best_config"],
        "files_sha256": {name: sha256_file(frozen_dir / name) for name in artifact_files},
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    (frozen_dir / "manifest.json").write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    (frozen_dir / "manifest.json.sha256").write_bytes(f"{manifest_sha}  manifest.json\n".encode("utf-8"))
    print(f"\nFrozen Phase 2 artifacts in {frozen_dir}/")
    print(f"Manifest SHA256: {manifest_sha}")


if __name__ == "__main__":
    main()
