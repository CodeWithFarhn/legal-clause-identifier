"""Clause-level and contract-level precision/recall/F1 metrics (never accuracy)."""

import csv
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


def clause_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute binary precision, recall, and F1 at the clause level."""
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {"precision": float(p), "recall": float(r), "f1": float(f1)}


def contract_prf(
    contract_ids: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute contract-level 'contract contains category' precision, recall, and F1."""
    tmp = pd.DataFrame(
        {"contract_id": contract_ids.values, "y_true": y_true, "y_pred": y_pred}
    )
    grouped = tmp.groupby("contract_id", sort=False).max()
    p, r, f1, _ = precision_recall_fscore_support(
        grouped["y_true"].values,
        grouped["y_pred"].values,
        average="binary",
        zero_division=0,
    )
    return {"precision": float(p), "recall": float(r), "f1": float(f1)}


def select_best_threshold(
    y_val: np.ndarray,
    proba_val: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    """Choose the probability threshold maximizing clause-level F1 on validation only."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 37)
    best_t = 0.50
    best_f1 = -1.0
    for t in thresholds:
        preds = (proba_val >= t).astype(int)
        f1 = clause_prf(y_val, preds)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1


def evaluate_all_categories(
    val_df: pd.DataFrame,
    preds_by_cat: dict[str, np.ndarray],
    categories: list[str],
) -> dict:
    """Evaluate per-category and macro clause-level + contract-level P/R/F1."""
    per_cat = {}
    for cat in categories:
        y_true = val_df[cat].values.astype(int)
        y_pred = np.asarray(preds_by_cat[cat], dtype=int)
        per_cat[cat] = {
            "clause": clause_prf(y_true, y_pred),
            "contract": contract_prf(val_df["contract_id"], y_true, y_pred),
        }

    macro_clause = {
        m: float(np.mean([per_cat[c]["clause"][m] for c in categories]))
        for m in ("precision", "recall", "f1")
    }
    macro_contract = {
        m: float(np.mean([per_cat[c]["contract"][m] for c in categories]))
        for m in ("precision", "recall", "f1")
    }
    return {
        "per_category": per_cat,
        "macro_clause": macro_clause,
        "macro_contract": macro_contract,
    }


def append_experiment_log(
    log_path: str,
    row: dict,
) -> None:
    """Append one experiment row to reports/experiments.csv."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "iteration",
        "model_family",
        "heading_mode",
        "ledgar",
        "what_changed",
        "val_macro_p",
        "val_macro_r",
        "val_macro_f1",
        "val_contract_macro_p",
        "val_contract_macro_r",
        "val_contract_macro_f1",
        "decision",
    ]
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
