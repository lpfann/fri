from __future__ import annotations

from typing import Any, Tuple

import numpy as np


def distance(u: Any, v: Any) -> float:
    """
    Distance measure custom made for feature comparison.

    Parameters
    ----------
    u: first feature
    v: second feature

    Returns
    -------

    """
    u = np.asarray(u)
    v = np.asarray(v)
    # Euclidean differences
    diff = (u - v) ** 2
    # Nullify pairwise contribution
    diff[u == 0] = 0
    diff[v == 0] = 0
    return float(np.sqrt(np.sum(diff)))


def permutate_feature_in_data(
    data: Tuple[np.ndarray, np.ndarray], feature_i: int, random_state: Any
) -> Tuple[np.ndarray, np.ndarray]:
    X, y = data
    X_copy = np.copy(X)
    # Permute selected feature
    permutated_feature = random_state.permutation(X_copy[:, feature_i])
    # Add permutation back to dataset
    X_copy[:, feature_i] = permutated_feature
    return X_copy, y


def encode_labels_minus_one(y: Any) -> np.ndarray:
    """Equivalent to LabelEncoder().fit_transform(y) with class 0 set to -1."""
    y = np.asarray(y)
    classes = np.unique(y)
    encoded = np.searchsorted(classes, y).astype(int)
    encoded[encoded == 0] = -1
    return encoded


def weighted_f1_score(y_true: Any, y_pred: Any) -> float:
    """Fast weighted F1 score (beta=1) equivalent to sklearn's weighted fbeta."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = y_true.shape[0]
    if n == 0:
        return 0.0
    labels = np.union1d(y_true, y_pred)
    if labels.size == 0:
        return 0.0
    if labels.size == 1:
        return 1.0
    if labels.size == 2:
        pos = labels[1]
        t = y_true == pos
        p = y_pred == pos
        tcount = int(np.count_nonzero(t))
        pcount = int(np.count_nonzero(p))
        tp1 = int(np.count_nonzero(t & p))
        tp0 = n - int(np.count_nonzero(t | p))
        fp1 = pcount - tp1
        fn1 = tcount - tp1
        d1 = 2 * tp1 + fp1 + fn1
        f1_1 = (2.0 * tp1 / d1) if d1 > 0 else 0.0
        true0 = n - tcount
        d0 = 2 * tp0 + fp1 + fn1
        f1_0 = (2.0 * tp0 / d0) if d0 > 0 else 0.0
        return float((f1_0 * true0 + f1_1 * tcount) / n)
    true_pos = np.array([np.sum(y_true == label) for label in labels], dtype=float)
    pred_pos = np.array([np.sum(y_pred == label) for label in labels], dtype=float)
    tp = np.array(
        [np.sum((y_true == label) & (y_pred == label)) for label in labels],
        dtype=float,
    )
    fp = pred_pos - tp
    fn = true_pos - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    total_support = float(np.sum(true_pos))
    if total_support == 0.0:
        return 0.0
    return float(np.sum(f1 * true_pos) / total_support)


def r2_score_fast(y_true: Any, y_pred: Any) -> float:
    """Fast equivalent of sklearn.metrics.r2_score for 1-D targets."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    numerator = float(np.sum((y_true - y_pred) ** 2))
    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denominator == 0.0:
        return 1.0 if numerator == 0.0 else 0.0
    return 1.0 - numerator / denominator
