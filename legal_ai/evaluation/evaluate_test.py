"""ONE-TIME locked test-set evaluation script (legal_ai/evaluation/evaluate_test.py).

Every call appends a row to reports/test_access_log.csv.
Evaluates the frozen models (Baseline, Decision Tree, MLP; with & without headings),
runs the rule engine on GOLD vs PREDICTED labels, checks SWI-Prolog agreement,
verifies explanation completeness, and creates reports/manual_check_template.csv
(unfilled, for human verification of 10 contracts).
"""

import csv
import datetime
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

from legal_ai.models.baseline import predict_baseline_all
from legal_ai.models.features import TextVectorizer
from legal_ai.data.loader import load_clauses_csv, load_config
from legal_ai.models.metrics import evaluate_all_categories
from legal_ai.evaluation.run_val_rules import (
    evaluate_rule_propagation,
    gold_clause_labels,
    load_frozen_predictions,
    run_engine_on_split,
)
from legal_ai.reasoning.check_prolog import compare_python_vs_prolog


def _predict_frozen_matrix(
    df: pd.DataFrame,
    categories: list[str],
    model_key: str,
    text_col: str,
    frozen_dir: Path = Path("models/frozen"),
) -> dict[str, np.ndarray]:
    manifest = json.loads((frozen_dir / "manifest.json").read_text(encoding="utf-8"))
    thresholds = json.loads((frozen_dir / "thresholds.json").read_text(encoding="utf-8"))[model_key]
    prefix = "dt" if model_key.startswith("decision_tree") else "mlp"
    suffix = "no_headings" if model_key.endswith("no_headings") else "with_headings"
    vec = TextVectorizer.from_dict(
        json.loads((frozen_dir / f"vocab_{prefix}_{suffix}.json").read_text(encoding="utf-8"))
    )
    with open(frozen_dir / f"{model_key}.pkl", "rb") as f:
        models = pickle.load(f)

    texts = df[text_col].tolist()
    if prefix == "dt" and manifest.get("dt_best_config", {}).get("feature_type") == "binary_presence":
        X = vec.transform_counts(texts)
        X.data = np.ones_like(X.data, dtype=np.float32)
    else:
        X = vec.transform_tfidf(texts)

    out = {}
    for cat in categories:
        proba = models[cat].predict_proba(X)[:, 1]
        out[cat] = (proba >= thresholds[cat]).astype(int)
    return out


def log_test_access(log_path: Path, row: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_utc",
        "model_name",
        "heading_mode",
        "manifest_sha256",
        "split_sha256",
        "test_clause_macro_p",
        "test_clause_macro_r",
        "test_clause_macro_f1",
        "test_contract_macro_p",
        "test_contract_macro_r",
        "test_contract_macro_f1",
    ]
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)


def write_manual_check_template(
    test_df: pd.DataFrame,
    mlp_exps: list,
    out_path: Path,
    n_contracts: int = 10,
) -> None:
    """Create reports/manual_check_template.csv for humans to verify 10 contracts (do NOT fill human columns)."""
    cids = sorted(test_df["contract_id"].unique().tolist())[:n_contracts]
    selected = set(cids)
    rows = []
    for exp in mlp_exps:
        if exp.contract_id not in selected:
            continue
        rows.append(
            {
                "contract_id": exp.contract_id,
                "rule_id": exp.rule_id,
                "flag_name": exp.flag_name,
                "clause_numbers": "; ".join(exp.clause_numbers),
                "supporting_text_snippet": exp.supporting_texts[0][:300],
                "facts_used": "; ".join(exp.facts_used),
                "human_agrees_yes_no": "",
                "human_explanation_clear_yes_no": "",
                "human_notes": "",
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "contract_id",
                "rule_id",
                "flag_name",
                "clause_numbers",
                "supporting_text_snippet",
                "facts_used",
                "human_agrees_yes_no",
                "human_explanation_clear_yes_no",
                "human_notes",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"Created unfilled human verification template: {out_path} ({len(rows)} flags across {len(cids)} contracts)")


def evaluate_test() -> dict:
    cfg = load_config()
    categories = cfg["categories"]
    frozen_dir = Path("models/frozen")
    reports_dir = Path(cfg["paths"]["reports_dir"])
    log_path = reports_dir / "test_access_log.csv"

    manifest_sha = (frozen_dir / "manifest.json.sha256").read_text(encoding="utf-8").strip().split()[0]
    split_sha = Path(cfg["paths"]["splits_sha256"]).read_text(encoding="utf-8").strip().split()[0]

    test_df = load_clauses_csv(cfg["paths"]["processed_clauses"], splits=["test"])
    assert set(test_df["split"].unique()) == {"test"}
    print(f"Evaluating frozen models ONCE on locked TEST split ({test_df['contract_id'].nunique()} contracts, {len(test_df):,} clauses)...")

    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    clf_results = {}

    # 1. Baseline (with and without headings)
    for heading_mode, col in [("with_headings", "text"), ("no_headings", "text_no_heading")]:
        preds = predict_baseline_all(test_df[col].tolist(), categories)
        res = evaluate_all_categories(test_df, preds, categories)
        key = f"baseline_{heading_mode}"
        clf_results[key] = res
        log_test_access(
            log_path,
            {
                "timestamp_utc": now_utc,
                "model_name": "baseline",
                "heading_mode": heading_mode,
                "manifest_sha256": manifest_sha,
                "split_sha256": split_sha,
                "test_clause_macro_p": f"{res['macro_clause']['precision']:.4f}",
                "test_clause_macro_r": f"{res['macro_clause']['recall']:.4f}",
                "test_clause_macro_f1": f"{res['macro_clause']['f1']:.4f}",
                "test_contract_macro_p": f"{res['macro_contract']['precision']:.4f}",
                "test_contract_macro_r": f"{res['macro_contract']['recall']:.4f}",
                "test_contract_macro_f1": f"{res['macro_contract']['f1']:.4f}",
            },
        )

    # 2. Frozen Decision Tree & MLP (with and without headings)
    for model_family in ("decision_tree", "mlp"):
        for heading_mode, col in [("with_headings", "text"), ("no_headings", "text_no_heading")]:
            key = f"{model_family}_{heading_mode}"
            preds = _predict_frozen_matrix(test_df, categories, key, col, frozen_dir=frozen_dir)
            res = evaluate_all_categories(test_df, preds, categories)
            clf_results[key] = res
            log_test_access(
                log_path,
                {
                    "timestamp_utc": now_utc,
                    "model_name": model_family,
                    "heading_mode": heading_mode,
                    "manifest_sha256": manifest_sha,
                    "split_sha256": split_sha,
                    "test_clause_macro_p": f"{res['macro_clause']['precision']:.4f}",
                    "test_clause_macro_r": f"{res['macro_clause']['recall']:.4f}",
                    "test_clause_macro_f1": f"{res['macro_clause']['f1']:.4f}",
                    "test_contract_macro_p": f"{res['macro_contract']['precision']:.4f}",
                    "test_contract_macro_r": f"{res['macro_contract']['recall']:.4f}",
                    "test_contract_macro_f1": f"{res['macro_contract']['f1']:.4f}",
                },
            )
            print(
                f"  [{key}] TEST clause macro P/R/F1 = "
                f"{res['macro_clause']['precision']:.4f} / {res['macro_clause']['recall']:.4f} / {res['macro_clause']['f1']:.4f} | "
                f"contract F1 = {res['macro_contract']['f1']:.4f}"
            )

    # 3. Rule engine on Test GOLD vs Test MLP (no_headings) vs Test Decision Tree (no_headings)
    gold_lbls = gold_clause_labels(test_df, categories)
    mlp_lbls = load_frozen_predictions(test_df, categories, "mlp_no_headings", "text_no_heading", frozen_dir=frozen_dir)
    dt_lbls = load_frozen_predictions(test_df, categories, "decision_tree_no_headings", "text_no_heading", frozen_dir=frozen_dir)

    gold_kbs, gold_flags, _ = run_engine_on_split(test_df, gold_lbls)
    mlp_kbs, mlp_flags, mlp_exps = run_engine_on_split(test_df, mlp_lbls)
    _, dt_flags, _ = run_engine_on_split(test_df, dt_lbls)

    mlp_prop = evaluate_rule_propagation(gold_flags, mlp_flags)
    dt_prop = evaluate_rule_propagation(gold_flags, dt_flags)
    prolog_gold = compare_python_vs_prolog(gold_kbs)
    prolog_mlp = compare_python_vs_prolog(mlp_kbs)

    complete_mlp = sum(1 for e in mlp_exps if e.is_complete())
    complete_pct = (100.0 * complete_mlp / len(mlp_exps)) if mlp_exps else 100.0

    # 4. Write unfilled manual_check_template.csv for 10 test contracts
    write_manual_check_template(test_df, mlp_exps, reports_dir / "manual_check_template.csv", n_contracts=10)

    payload = {
        "timestamp_utc": now_utc,
        "manifest_sha256": manifest_sha,
        "split_sha256": split_sha,
        "test_contracts": int(test_df["contract_id"].nunique()),
        "test_clauses": int(len(test_df)),
        "classifiers": clf_results,
        "rules_mlp_no_headings_vs_gold": mlp_prop,
        "rules_dt_no_headings_vs_gold": dt_prop,
        "prolog_test_gold": prolog_gold,
        "prolog_test_mlp": prolog_mlp,
        "explainability_test_mlp": {
            "total_flags": len(mlp_exps),
            "complete_flags": complete_mlp,
            "complete_pct": round(complete_pct, 2),
        },
    }
    out_json = reports_dir / "test_evaluation.json"
    out_json.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    print(f"\nTEST Rule Propagation (MLP no_headings vs Gold): macro F1 = {mlp_prop['macro']['f1']:.4f}")
    print(f"TEST Rule Propagation (DT  no_headings vs Gold): macro F1 = {dt_prop['macro']['f1']:.4f}")
    print(f"TEST SWI-Prolog Agreement (gold / MLP): {prolog_gold['agreement_pct']}% / {prolog_mlp['agreement_pct']}%")
    print(f"TEST Explanation Completeness (MLP): {complete_mlp}/{len(mlp_exps)} ({complete_pct:.1f}%)")
    print(f"Saved {out_json} and logged to {log_path}")
    return payload


if __name__ == "__main__":
    evaluate_test()
