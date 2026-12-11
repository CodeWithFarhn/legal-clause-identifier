"""Binary per-category DecisionTreeClassifier with readable IF-THEN rule printing."""

import numpy as np
from scipy import sparse
from sklearn.tree import DecisionTreeClassifier


def train_binary_tree(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    max_depth: int = 5,
    min_samples_leaf: int = 10,
    class_weight: str | dict | None = "balanced",
    seed: int = 42,
) -> DecisionTreeClassifier:
    """Fit a shallow, interpretable binary DecisionTreeClassifier."""
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=seed,
    )
    clf.fit(X_train, y_train)
    return clf


def format_tree_rules(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    positive_only: bool = True,
    max_paths: int = 12,
) -> str:
    """Extract readable IF-THEN paths from a fitted binary DecisionTreeClassifier."""
    tree = clf.tree_
    paths: list[tuple[float, int, str]] = []

    def _walk(node_id: int, conditions: list[str]) -> None:
        left = tree.children_left[node_id]
        right = tree.children_right[node_id]
        if left == right:  # leaf node
            counts = tree.value[node_id][0]
            total_w = float(counts.sum())
            pos_prob = float(counts[1] / total_w) if total_w > 0 else 0.0
            n_samples = int(tree.n_node_samples[node_id])
            if positive_only and pos_prob < 0.5:
                return
            cond_str = " AND ".join(conditions) if conditions else "TRUE"
            label = "POSITIVE" if pos_prob >= 0.5 else "NEGATIVE"
            paths.append(
                (
                    pos_prob,
                    n_samples,
                    f"IF {cond_str} THEN {label} (p={pos_prob:.2f}, n={n_samples})",
                )
            )
            return

        feat = feature_names[tree.feature[node_id]]
        thr = tree.threshold[node_id]
        # Readable split labels: tfidf <= 0.001 means term is absent
        if thr <= 0.001:
            _walk(left, conditions + [f"NOT('{feat}')"])
            _walk(right, conditions + [f"HAS('{feat}')"])
        else:
            _walk(left, conditions + [f"'{feat}' <= {thr:.3f}"])
            _walk(right, conditions + [f"'{feat}' > {thr:.3f}"])

    _walk(0, [])
    paths.sort(key=lambda item: (-item[0], -item[1]))
    if not paths:
        return "(no positive leaf rules)"
    return "\n".join(p[2] for p in paths[:max_paths])
