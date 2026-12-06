"""Binary per-category MLPClassifier with TRAIN-only positive oversampling."""

import numpy as np
from scipy import sparse
from sklearn.neural_network import MLPClassifier


def oversample_positives_train(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    pos_neg_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Duplicate positive examples on TRAIN only to reach target pos:neg ratio."""
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return X_train, y_train

    target_pos = int(round(pos_neg_ratio * len(neg_idx)))
    if target_pos <= len(pos_idx):
        return X_train, y_train

    rng = np.random.RandomState(seed)
    extra_pos = rng.choice(pos_idx, size=target_pos - len(pos_idx), replace=True)
    all_idx = np.concatenate([neg_idx, pos_idx, extra_pos])
    rng.shuffle(all_idx)
    return X_train[all_idx], y_train[all_idx]


def train_binary_mlp(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    hidden_layer_sizes: tuple[int, ...] = (64,),
    alpha: float = 1e-3,
    pos_neg_ratio: float = 0.25,
    max_iter: int = 25,
    seed: int = 42,
) -> MLPClassifier:
    """Fit a small binary MLPClassifier after oversampling positives on TRAIN only."""
    X_bal, y_bal = oversample_positives_train(
        X_train, y_train, pos_neg_ratio=pos_neg_ratio, seed=seed
    )
    clf = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        alpha=alpha,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=False,
        random_state=seed,
    )
    clf.fit(X_bal, y_bal)
    return clf
