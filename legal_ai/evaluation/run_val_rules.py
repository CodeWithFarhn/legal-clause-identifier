"""Run fact extraction, forward-chaining rules, Prolog check, and explanations on VAL only.

Compares rule outputs on GOLD labels vs frozen MLP (no_headings) vs frozen Decision Tree (no_headings).
"""

import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from legal_ai.models.features import TextVectorizer
from legal_ai.data.loader import load_clauses_csv, load_config
from legal_ai.reasoning.facts import extract_contract_facts
from legal_ai.reasoning.rules import RULES
from legal_ai.reasoning.engine import run_forward_chaining
from legal_ai.reasoning.check_prolog import compare_python_vs_prolog
from legal_ai.reasoning.explain import build_explanations


def load_frozen_predictions(
    df: pd.DataFrame,
    categories: list[str],
    model_key: str,
    text_col: str,
    frozen_dir: Path = Path("models/frozen"),
) -> dict[str, dict[str, int]]:
    """Return {clause_id: {category: 0/1}} from a frozen model + vocab + threshold set."""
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

    per_cat_preds = {}
    for cat in categories:
        proba = models[cat].predict_proba(X)[:, 1]
        per_cat_preds[cat] = (proba >= thresholds[cat]).astype(int)

    clause_labels: dict[str, dict[str, int]] = {}
    clause_ids = df["clause_id"].tolist()
    for i, cid in enumerate(clause_ids):
        clause_labels[cid] = {cat: int(per_cat_preds[cat][i]) for cat in categories}
    return clause_labels


def gold_clause_labels(df: pd.DataFrame, categories: list[str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for row in df[["clause_id", *categories]].itertuples(index=False):
        cid = row[0]
        out[cid] = {cat: int(row[idx + 1]) for idx, cat in enumerate(categories)}
    return out


def run_engine_on_split(
    df: pd.DataFrame,
    clause_labels: dict[str, dict[str, int]],
) -> tuple[list[dict], dict[str, set[str]], list]:
    """Run fact extraction, forward chaining, and explanations across all contracts in df."""
    kbs = []
    fired_by_contract: dict[str, set[str]] = {}
    all_explanations = []

    for contract_id, grp in df.groupby("contract_id", sort=True):
        clauses = grp[["clause_id", "clause_index", "clause_number", "text"]].to_dict("records")
        kb = extract_contract_facts(contract_id, clauses, clause_labels)
        _, traces = run_forward_chaining(kb)
        exps = build_explanations(kb, traces)
        kbs.append(kb)
        fired_by_contract[contract_id] = {t.rule.rule_id for t in traces}
        all_explanations.extend(exps)

    return kbs, fired_by_contract, all_explanations


def evaluate_rule_propagation(
    gold_flags: dict[str, set[str]],
    pred_flags: dict[str, set[str]],
) -> dict:
    """Compare rule flags fired on PREDICTED labels vs GOLD labels across contracts."""
    cids = sorted(gold_flags.keys())
    per_rule = {}
    for rule in RULES:
        rid = rule.rule_id
        y_true = np.array([1 if rid in gold_flags[c] else 0 for c in cids], dtype=int)
        y_pred = np.array([1 if rid in pred_flags[c] else 0 for c in cids], dtype=int)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        per_rule[rid] = {
            "flag_name": rule.flag_name,
            "gold_fired": int(y_true.sum()),
            "pred_fired": int(y_pred.sum()),
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f1), 4),
        }

    # Macro across rules that fired at least once in gold or pred
    active = [v for v in per_rule.values() if v["gold_fired"] > 0 or v["pred_fired"] > 0]
    macro = {
        "precision": round(float(np.mean([v["precision"] for v in active])), 4) if active else 0.0,
        "recall": round(float(np.mean([v["recall"] for v in active])), 4) if active else 0.0,
        "f1": round(float(np.mean([v["f1"] for v in active])), 4) if active else 0.0,
    }
    return {"per_rule": per_rule, "macro": macro}


def main() -> None:
    cfg = load_config()
    categories = cfg["categories"]
    val_df = load_clauses_csv(cfg["paths"]["processed_clauses"], splits=["val"])
    assert "test" not in val_df["split"].unique()

    print(f"Running Phase 3 rule engine on VAL ({val_df['contract_id'].nunique()} contracts, {len(val_df):,} clauses)...")

    gold_lbls = gold_clause_labels(val_df, categories)
    mlp_lbls = load_frozen_predictions(val_df, categories, "mlp_no_headings", "text_no_heading")
    dt_lbls = load_frozen_predictions(val_df, categories, "decision_tree_no_headings", "text_no_heading")

    gold_kbs, gold_flags, gold_exps = run_engine_on_split(val_df, gold_lbls)
    mlp_kbs, mlp_flags, mlp_exps = run_engine_on_split(val_df, mlp_lbls)
    dt_kbs, dt_flags, dt_exps = run_engine_on_split(val_df, dt_lbls)

    mlp_prop = evaluate_rule_propagation(gold_flags, mlp_flags)
    dt_prop = evaluate_rule_propagation(gold_flags, dt_flags)

    # Cross-check Python vs SWI-Prolog on VAL gold KBs AND VAL MLP KBs
    prolog_gold = compare_python_vs_prolog(gold_kbs)
    prolog_mlp = compare_python_vs_prolog(mlp_kbs)

    # Check explanation completeness
    complete_mlp = sum(1 for e in mlp_exps if e.is_complete())
    complete_pct = (100.0 * complete_mlp / len(mlp_exps)) if mlp_exps else 100.0

    # Select 3 diverse sample traces from VAL MLP explanations (include R10 multi-step if present)
    sample_traces = []
    seen_rules = set()
    for target_r in ("R10", "R1", "R3", "R4", "R9", "R5", "R6"):
        for e in mlp_exps:
            if e.rule_id == target_r and target_r not in seen_rules:
                sample_traces.append(e.format_text())
                seen_rules.add(target_r)
                break
        if len(sample_traces) == 3:
            break

    print(f"\nVAL Rule Propagation (MLP no_headings vs Gold): macro P={mlp_prop['macro']['precision']:.4f} R={mlp_prop['macro']['recall']:.4f} F1={mlp_prop['macro']['f1']:.4f}")
    print(f"VAL Rule Propagation (DT  no_headings vs Gold): macro P={dt_prop['macro']['precision']:.4f} R={dt_prop['macro']['recall']:.4f} F1={dt_prop['macro']['f1']:.4f}")
    print(f"SWI-Prolog Agreement (VAL gold): {prolog_gold['agreement_pct']}% ({prolog_gold.get('agreed')}/{prolog_gold.get('contracts_checked')})")
    print(f"SWI-Prolog Agreement (VAL MLP):  {prolog_mlp['agreement_pct']}% ({prolog_mlp.get('agreed')}/{prolog_mlp.get('contracts_checked')})")
    print(f"Explanation completeness (VAL MLP): {complete_mlp}/{len(mlp_exps)} ({complete_pct:.1f}%)")

    summary = {
        "split": "val",
        "contracts": int(val_df["contract_id"].nunique()),
        "mlp_no_headings_vs_gold": mlp_prop,
        "dt_no_headings_vs_gold": dt_prop,
        "prolog_gold": prolog_gold,
        "prolog_mlp": prolog_mlp,
        "explainability": {
            "total_flags": len(mlp_exps),
            "complete_flags": complete_mlp,
            "complete_pct": round(complete_pct, 2),
        },
        "sample_traces": sample_traces,
    }
    out_path = Path(cfg["paths"]["reports_dir"]) / "val_rules_summary.json"
    out_path.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
