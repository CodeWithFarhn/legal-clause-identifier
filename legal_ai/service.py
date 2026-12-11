"""Inference service facade for the Explainable Legal Document Reasoning System.

Reuses legal_ai/ data, model, and reasoning modules directly, verifies SHA-256
hashes of frozen artifacts before unpickling, and keeps contract text in memory.
"""

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from legal_ai.reasoning.check_prolog import compare_python_vs_prolog, find_swipl
from legal_ai.reasoning.engine import run_forward_chaining
from legal_ai.reasoning.explain import DISCLAIMER, build_explanations
from legal_ai.reasoning.facts import extract_contract_facts
from legal_ai.models.baseline import predict_baseline_all
from legal_ai.models.features import TextVectorizer
from legal_ai.data.segmenter import extract_heading_and_number, segment_raw_text

SEGMENTATION_NOTE = (
    "Note: Pasted or uploaded contracts may segment differently from CUAD training "
    "contracts, which can affect clause boundaries and downstream flags."
)

MAX_CONTRACT_CHARS = 250_000
MAX_CLAUSE_CHARS = 10_000
MAX_CLAUSES_PER_CONTRACT = 1_000


class ModelIntegrityError(RuntimeError):
    """Raised when a frozen model or vocabulary file is missing or fails SHA-256 verification."""


def _sha256_file(path: Path, normalize_lf: bool = False) -> str:
    data = path.read_bytes()
    if normalize_lf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _to_binary(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    b = mat.copy()
    b.data = np.ones_like(b.data, dtype=np.float32)
    return b


def explain_tree_decision_path(
    clf: Any,
    x_row: sparse.csr_matrix,
    feature_names: list[str],
) -> dict[str, Any]:
    """Return the exact root-to-leaf decision path taken by a binary DecisionTreeClassifier."""
    tree = clf.tree_
    node_indicator = clf.decision_path(x_row)
    node_ids = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]

    steps: list[dict[str, Any]] = []
    for node_id in node_ids:
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        if left == right:
            counts = tree.value[node_id][0]
            total = float(counts.sum())
            leaf_prob = float(counts[1] / total) if total > 0 else 0.0
            leaf_samples = int(tree.n_node_samples[node_id])
            cond_str = " AND ".join(s["condition"] for s in steps) if steps else "TRUE"
            return {
                "steps": steps,
                "leaf_prob": round(leaf_prob, 4),
                "leaf_samples": leaf_samples,
                "rule_text": f"IF {cond_str} THEN p={leaf_prob:.2f} (n={leaf_samples})",
            }

        feat_idx = int(tree.feature[node_id])
        feat_name = feature_names[feat_idx]
        thr = float(tree.threshold[node_id])
        val = float(x_row[0, feat_idx])
        went_left = val <= thr
        if thr <= 0.001:
            cond = f"NOT('{feat_name}')" if went_left else f"HAS('{feat_name}')"
        else:
            cond = f"'{feat_name}' <= {thr:.3f}" if went_left else f"'{feat_name}' > {thr:.3f}"

        steps.append(
            {
                "feature": feat_name,
                "present": not went_left,
                "condition": cond,
                "node_samples": int(tree.n_node_samples[node_id]),
            }
        )

    return {"steps": steps, "leaf_prob": 0.0, "leaf_samples": 0, "rule_text": ""}


SAMPLE_CONTRACTS: list[dict[str, str]] = [
    {
        "id": "sample_commercial_saas",
        "title": "Commercial SaaS & Distribution Agreement (Multi-Flag Demo)",
        "description": "Triggers R5, R6, R7, R9, and chained Pass-2 rule R10 (Non-Compete + Exclusivity), plus extracts notice days and governing law.",
        "text": (
            "1. Appointment and Exclusivity.\n"
            "Company hereby grants Distributor the sole and exclusive right to market, promote, and distribute "
            "the Licensed Products within the Territory during the Term. Company shall not appoint any other "
            "reseller or distributor in the Territory without Distributor's prior written consent.\n\n"
            "2. Non-Competition.\n"
            "During the Term and for a period of twelve (12) months thereafter, Distributor shall not directly "
            "or indirectly manufacture, market, sell, or distribute any competing products in the Territory.\n\n"
            "3. Term and Automatic Renewal.\n"
            "This Agreement shall commence on the Effective Date and continue for an initial term of two (2) years. "
            "Thereafter, this Agreement shall automatically renew for successive one (1) year renewal terms.\n\n"
            "4. Termination for Convenience.\n"
            "Either party may terminate this Agreement without cause for convenience upon fifteen (15) days "
            "prior written notice to the other party.\n\n"
            "5. Limitation of Liability.\n"
            "In no event shall either party's aggregate liability arising out of or related to this Agreement "
            "exceed the total fees actually paid by Customer hereunder during the twelve (12) months preceding "
            "the claim.\n\n"
            "6. Assignment.\n"
            "Neither party may assign or transfer this Agreement, in whole or in part, by operation of law or "
            "otherwise, without the prior written consent of the other party, and any attempted assignment "
            "without such consent shall be null and void.\n\n"
            "7. Audit Rights.\n"
            "Company shall have the right, upon reasonable prior written notice and during normal business hours, "
            "to inspect and audit Distributor's books and records relating to sales and royalty payments.\n\n"
            "8. Governing Law.\n"
            "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware, "
            "without regard to its conflict of laws principles."
        ),
    },
    {
        "id": "sample_missing_protections",
        "title": "Short Services Agreement (Absence Rules Demo)",
        "description": "Triggers absence/risk rules R1 (termination without notice period) and R2 (missing governing law).",
        "text": (
            "1. Scope of Services.\n"
            "Contractor shall provide software consulting and integration services as described in each "
            "mutually executed Statement of Work.\n\n"
            "2. Termination.\n"
            "Client may terminate this Agreement at any time for convenience and without cause upon written "
            "notice to Contractor, with immediate effect.\n\n"
            "3. Confidentiality.\n"
            "Each party agrees to keep confidential all non-public business and technical information "
            "disclosed by the other party and to use such information solely to perform its obligations.\n\n"
            "4. Independent Contractor.\n"
            "Contractor is an independent contractor and nothing in this Agreement creates a partnership, "
            "joint venture, agency, or employment relationship between the parties."
        ),
    },
]


class LegalReasoningService:
    """Loads hash-verified frozen models once and runs clause & contract analysis in memory."""

    def __init__(self, frozen_dir: str | Path = "models/frozen") -> None:
        self.frozen_dir = Path(frozen_dir)
        self.manifest: dict[str, Any] = {}
        self.categories: list[str] = []
        self.thresholds: dict[str, dict[str, float]] = {}
        self.vectorizers: dict[str, TextVectorizer] = {}
        self.models: dict[str, dict[str, Any]] = {}
        self.hash_report: dict[str, dict[str, Any]] = {}
        self.swipl_available: bool = find_swipl() is not None
        self._load_and_verify()

    def _verify_file(self, filename: str) -> Path:
        fpath = self.frozen_dir / filename
        expected_manifest = self.manifest["files_sha256"].get(filename)
        if not expected_manifest:
            raise ModelIntegrityError(f"Artifact '{filename}' not listed in manifest.json.")
        if not fpath.exists():
            raise ModelIntegrityError(
                f"Frozen artifact missing: {fpath}. Run 'python -m legal_ai.models.train_frozen' to generate artifacts."
            )

        is_text = filename.endswith((".json", ".txt"))
        actual_raw = _sha256_file(fpath, normalize_lf=False)
        actual_manifest_cmp = _sha256_file(fpath, normalize_lf=is_text)
        manifest_matched = actual_manifest_cmp == expected_manifest

        # Allow verified local_hashes.json fallback ONLY when written by train_frozen.py
        expected_local = self._local_hashes.get(filename)
        local_matched = (expected_local is not None) and (actual_raw == expected_local)
        verified = manifest_matched or local_matched

        self.hash_report[filename] = {
            "expected_manifest": expected_manifest,
            "actual": actual_raw,
            "manifest_matched": manifest_matched,
            "matched": verified,
        }
        if not verified:
            raise ModelIntegrityError(
                f"SHA-256 verification failed for '{filename}' before unpickling "
                f"(expected {expected_manifest[:16]}..., got {actual_raw[:16]}...)."
            )
        return fpath

    def _load_and_verify(self) -> None:
        manifest_path = self.frozen_dir / "manifest.json"
        if not manifest_path.exists():
            raise ModelIntegrityError(f"Manifest not found: {manifest_path}")

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.categories = list(self.manifest["categories"])
        local_path = self.frozen_dir / "local_hashes.json"
        self._local_hashes: dict[str, str] = (
            json.loads(local_path.read_text(encoding="utf-8")).get("files_sha256", {})
            if local_path.exists()
            else {}
        )

        thr_path = self._verify_file("thresholds.json")
        self.thresholds = json.loads(thr_path.read_text(encoding="utf-8"))

        for mode in ("no_headings", "with_headings"):
            # Verify and load vectorizers (JSON)
            for family in ("dt", "mlp"):
                v_path = self._verify_file(f"vocab_{family}_{mode}.json")
                self.vectorizers[f"{family}_{mode}"] = TextVectorizer.from_dict(
                    json.loads(v_path.read_text(encoding="utf-8"))
                )

            # Verify SHA-256 strictly BEFORE unpickling
            dt_path = self._verify_file(f"decision_tree_{mode}.pkl")
            with open(dt_path, "rb") as f:
                self.models[f"decision_tree_{mode}"] = pickle.load(f)

            mlp_path = self._verify_file(f"mlp_{mode}.pkl")
            with open(mlp_path, "rb") as f:
                self.models[f"mlp_{mode}"] = pickle.load(f)

    def analyze_clause(self, text: str, use_headings: bool = False) -> dict[str, Any]:
        """Run MLP, Decision Tree, and Regex Baseline on a single clause string."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Clause text must not be empty.")
        if len(cleaned) > MAX_CLAUSE_CHARS:
            raise ValueError(f"Clause text exceeds maximum length of {MAX_CLAUSE_CHARS:,} characters.")

        clause_number, heading, text_no_heading = extract_heading_and_number(cleaned)
        model_text = cleaned if use_headings else text_no_heading
        mode = "with_headings" if use_headings else "no_headings"

        vec_mlp = self.vectorizers[f"mlp_{mode}"]
        vec_dt = self.vectorizers[f"dt_{mode}"]
        mlp_models = self.models[f"mlp_{mode}"]
        dt_models = self.models[f"decision_tree_{mode}"]
        mlp_thrs = self.thresholds[f"mlp_{mode}"]
        dt_thrs = self.thresholds[f"decision_tree_{mode}"]

        X_mlp = vec_mlp.transform_tfidf([model_text])
        X_dt = _to_binary(vec_dt.transform_counts([model_text]))
        base_preds = predict_baseline_all([model_text], self.categories)

        results: list[dict[str, Any]] = []
        for cat in self.categories:
            p_mlp = float(mlp_models[cat].predict_proba(X_mlp)[0, 1])
            p_dt = float(dt_models[cat].predict_proba(X_dt)[0, 1])
            t_mlp = float(mlp_thrs[cat])
            t_dt = float(dt_thrs[cat])
            tree_path = explain_tree_decision_path(dt_models[cat], X_dt, vec_dt.feature_names_)

            results.append(
                {
                    "category": cat,
                    "mlp_prob": round(p_mlp, 4),
                    "mlp_threshold": round(t_mlp, 4),
                    "mlp_pred": p_mlp >= t_mlp,
                    "dt_prob": round(p_dt, 4),
                    "dt_threshold": round(t_dt, 4),
                    "dt_pred": p_dt >= t_dt,
                    "baseline_pred": bool(base_preds[cat][0] == 1),
                    "dt_path": tree_path,
                }
            )

        results.sort(key=lambda r: r["mlp_prob"], reverse=True)
        return {
            "mode": mode,
            "detected_clause_number": clause_number,
            "detected_heading": heading,
            "evaluated_text": model_text,
            "mlp_predicted_categories": [r["category"] for r in results if r["mlp_pred"]],
            "dt_predicted_categories": [r["category"] for r in results if r["dt_pred"]],
            "baseline_predicted_categories": [r["category"] for r in results if r["baseline_pred"]],
            "predictions": results,
            "disclaimer": DISCLAIMER,
            "segmentation_note": SEGMENTATION_NOTE,
        }

    def analyze_contract(
        self,
        text: str,
        model: str = "mlp",
        use_headings: bool = False,
        check_prolog: bool = False,
    ) -> dict[str, Any]:
        """Segment a raw contract, classify clauses, extract facts, fire rules, and explain."""
        if model not in ("mlp", "decision_tree", "baseline"):
            raise ValueError("Model must be one of: 'mlp', 'decision_tree', 'baseline'.")
        if not text or not text.strip():
            raise ValueError("Contract text must not be empty.")
        if len(text) > MAX_CONTRACT_CHARS:
            raise ValueError(f"Contract text exceeds maximum length of {MAX_CONTRACT_CHARS:,} characters.")

        clauses = segment_raw_text(text, contract_id="ANALYZED_CONTRACT")
        if not clauses:
            raise ValueError("No readable clauses were found in the input text.")
        if len(clauses) > MAX_CLAUSES_PER_CONTRACT:
            raise ValueError(
                f"Contract produced {len(clauses):,} clauses, exceeding the cap of {MAX_CLAUSES_PER_CONTRACT:,}."
            )

        mode = "with_headings" if use_headings else "no_headings"
        col = "text" if use_headings else "text_no_heading"
        model_texts = [cl[col] for cl in clauses]

        probs_by_cat: dict[str, np.ndarray] = {}
        preds_by_cat: dict[str, np.ndarray] = {}

        if model == "baseline":
            base_out = predict_baseline_all(model_texts, self.categories)
            for cat in self.categories:
                arr = np.asarray(base_out[cat], dtype=int)
                preds_by_cat[cat] = arr
                probs_by_cat[cat] = arr.astype(float)
        elif model == "decision_tree":
            vec = self.vectorizers[f"dt_{mode}"]
            X = _to_binary(vec.transform_counts(model_texts))
            mdl = self.models[f"decision_tree_{mode}"]
            thrs = self.thresholds[f"decision_tree_{mode}"]
            for cat in self.categories:
                p = mdl[cat].predict_proba(X)[:, 1]
                probs_by_cat[cat] = p
                preds_by_cat[cat] = (p >= float(thrs[cat])).astype(int)
        else:
            vec = self.vectorizers[f"mlp_{mode}"]
            X = vec.transform_tfidf(model_texts)
            mdl = self.models[f"mlp_{mode}"]
            thrs = self.thresholds[f"mlp_{mode}"]
            for cat in self.categories:
                p = mdl[cat].predict_proba(X)[:, 1]
                probs_by_cat[cat] = p
                preds_by_cat[cat] = (p >= float(thrs[cat])).astype(int)

        clause_labels: dict[str, dict[str, int]] = {}
        annotated_clauses: list[dict[str, Any]] = []
        category_counts = {cat: 0 for cat in self.categories}

        for i, cl in enumerate(clauses):
            cid = cl["clause_id"]
            lbls = {cat: int(preds_by_cat[cat][i]) for cat in self.categories}
            clause_labels[cid] = lbls
            matched = []
            for cat in self.categories:
                if lbls[cat] == 1:
                    category_counts[cat] += 1
                    matched.append({"category": cat, "probability": round(float(probs_by_cat[cat][i]), 4)})
            matched.sort(key=lambda item: item["probability"], reverse=True)
            annotated_clauses.append(
                {
                    "clause_id": cid,
                    "clause_index": cl["clause_index"],
                    "clause_number": cl["clause_number"] or f"#{cl['clause_index'] + 1}",
                    "heading": cl["heading"],
                    "text": cl["text"],
                    "predicted_categories": matched,
                }
            )

        kb = extract_contract_facts("ANALYZED_CONTRACT", clauses, clause_labels)
        _, traces = run_forward_chaining(kb)
        explanations = build_explanations(kb, traces)

        # Map each explanation to exact clause_ids so the UI can jump & highlight reliably
        flags_out: list[dict[str, Any]] = []
        for tr, exp in zip(traces, explanations):
            supporting_ids: list[str] = []
            for cat in tr.rule.supporting_categories:
                for cl in kb["category_clauses"].get(cat, []):
                    if cl["clause_id"] not in supporting_ids:
                        supporting_ids.append(cl["clause_id"])
            flags_out.append(
                {
                    "rule_id": exp.rule_id,
                    "flag_name": exp.flag_name,
                    "message": exp.message,
                    "iteration": exp.iteration,
                    "clause_numbers": exp.clause_numbers,
                    "supporting_clause_ids": supporting_ids,
                    "supporting_texts": exp.supporting_texts,
                    "facts_used": exp.facts_used,
                    "is_complete": exp.is_complete(),
                    "disclaimer": exp.disclaimer,
                }
            )

        prolog_result = None
        if check_prolog:
            prolog_result = compare_python_vs_prolog([kb])

        return {
            "model": model,
            "mode": mode,
            "summary": {
                "total_clauses": len(annotated_clauses),
                "flagged_clauses": sum(1 for c in annotated_clauses if c["predicted_categories"]),
                "total_flags": len(flags_out),
                "categories_detected": [cat for cat, cnt in category_counts.items() if cnt > 0],
                "category_counts": {cat: cnt for cat, cnt in category_counts.items() if cnt > 0},
            },
            "facts": {
                "termination_notice_days": kb["termination_notice_days"],
                "renewal_notice_days": kb["renewal_notice_days"],
                "liability_caps": kb["liability_caps"],
                "governing_laws": kb["governing_laws"],
            },
            "flags": flags_out,
            "clauses": annotated_clauses,
            "prolog_check": prolog_result,
            "disclaimer": DISCLAIMER,
            "segmentation_note": SEGMENTATION_NOTE,
        }
