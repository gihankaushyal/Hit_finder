"""Evaluation metrics for SFX hitfinder: AP, AUC-ROC, F1, recall at fixed FPR."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.evaluation.metric_keys import RECALL_FPR_KEYS, RECALL_FPR_TARGETS

__all__ = [
    "average_precision",
    "average_precision_tieaware",
    "auc_roc",
    "auc_roc_tieaware",
    "f1_at_optimal_threshold",
    "recall_at_fpr",
    "recall_at_fprs",
    "RECALL_FPR_TARGETS",
    "RECALL_FPR_KEYS",
]


def _require_finite(y_score: np.ndarray, name: str) -> None:
    """Raise ValueError when y_score has a NaN or infinite value.

    A non-finite score would otherwise take a place in the ranking silently, and the metrics
    place it differently (a NaN frame ranks first in average_precision, last in auc_roc).
    """
    n_bad = int((~np.isfinite(y_score)).sum())
    if n_bad:
        raise ValueError(f"{name}: {n_bad} non-finite score(s)")


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the precision-recall curve (interpolation-free).

    Tied scores are ordered by sample index (``np.argsort(kind='stable')[::-1]``,
    higher index first), so the value depends on sample order and can be above or
    below the tie-aware AP.  It therefore does not match sklearn's
    ``average_precision_score`` on ties; ``average_precision_tieaware`` is the
    order-independent version.

    Returns 0.0 if there are no positive examples. Raises ValueError on a NaN or
    infinite score.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    _require_finite(y_score, "average_precision")

    sorted_idx = np.argsort(y_score, kind="stable")[::-1]
    y_sorted = y_true[sorted_idx]

    n_pos = y_sorted.sum()
    if n_pos == 0:
        return 0.0

    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y_sorted) + 1)
    recall = tp / n_pos
    recall_diff = np.diff(recall, prepend=0.0)
    return float(np.sum(precision * recall_diff))


def auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the ROC curve via trapezoidal integration.

    Returns 0.5 if all labels are the same class (AUC undefined). Raises ValueError on a
    NaN or infinite score.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    _require_finite(y_score, "auc_roc")

    sorted_idx = np.lexsort((-y_true, -y_score))
    y_sorted = y_true[sorted_idx]

    n_pos = y_sorted.sum()
    n_neg = len(y_sorted) - n_pos

    if n_pos == 0 or n_neg == 0:
        return 0.5

    tpr = np.r_[0.0, np.cumsum(y_sorted) / n_pos]
    fpr = np.r_[0.0, np.cumsum(1 - y_sorted) / n_neg]
    return float(np.trapezoid(tpr, fpr))


def average_precision_tieaware(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision with each group of tied scores taken as one threshold.

    Unlike ``average_precision`` the value does not depend on sample order. Returns 0.0 if
    there are no positive examples. Raises ValueError on a NaN or infinite score.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    _require_finite(y_score, "average_precision_tieaware")
    n_pos = y_true.sum()
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="stable")
    y, s = y_true[order], y_score[order]
    last = np.r_[s[1:] != s[:-1], True]  # end of each tie group
    tp = np.cumsum(y)[last]
    precision = tp / np.arange(1, len(y) + 1)[last]
    return float(np.sum(precision * np.diff(tp / n_pos, prepend=0.0)))


def auc_roc_tieaware(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUC-ROC from midranks: a tied positive/negative pair counts one half.

    Returns 0.5 if all labels are the same class. Raises ValueError on a NaN or infinite
    score.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    _require_finite(y_score, "auc_roc_tieaware")
    n_pos = int((y_true == 1).sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    _, inverse, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    midrank = (ends - counts + 1 + ends) / 2.0
    u = midrank[inverse][y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def f1_at_optimal_threshold(
    y_true: np.ndarray, y_score: np.ndarray
) -> tuple[float, float]:
    """F1 score and the threshold that maximises it.

    Returns (best_f1, best_threshold). Iterates over all unique score values. Raises
    ValueError on a NaN or infinite score.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    _require_finite(y_score, "f1_at_optimal_threshold")

    if y_true.sum() == 0:
        return 0.0, float("nan")

    thresholds = np.unique(y_score)
    best_f1, best_thresh = 0.0, float(thresholds[0])

    for t in thresholds:
        y_pred = (y_score >= t).astype(float)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()

        denom_p = tp + fp
        denom_r = tp + fn
        if denom_p == 0 or denom_r == 0:
            continue

        p = tp / denom_p
        r = tp / denom_r
        if p + r == 0:
            continue

        f1 = 2 * p * r / (p + r)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(t)

    return float(best_f1), best_thresh


def recall_at_fpr(
    y_true: np.ndarray, y_score: np.ndarray, target_fpr: float
) -> tuple[float, float]:
    """Recall at the most permissive threshold whose FPR does not exceed target_fpr.

    Returns (recall, achieved FPR). Thresholds sit only between distinct scores, so a
    group of tied frames is predicted all positive or all negative; a coarse score (the
    vote fraction) can therefore reach an FPR well below the target. If the top tie
    group alone exceeds the target, recall is 0.0 at FPR 0.0. (nan, nan) when there are
    no positives or no negatives. The threshold comes from the scored split itself: a
    ranking metric like AP, not a deployable operating point. A NaN or infinite score
    raises ValueError: it would otherwise take a place in the ranking silently.
    """
    return recall_at_fprs(y_true, y_score, [target_fpr])[0]


def recall_at_fprs(
    y_true: np.ndarray, y_score: np.ndarray, target_fprs: Sequence[float]
) -> list[tuple[float, float]]:
    """`recall_at_fpr` at several targets from one sort: one (recall, FPR) per target."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    _require_finite(y_score, "recall_at_fprs")
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return [(float("nan"), float("nan"))] * len(target_fprs)
    order = np.argsort(-y_score, kind="stable")
    s, y = y_score[order], y_true[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]  # end of each tie group
    tpr = np.cumsum(y)[last] / n_pos
    fpr = np.cumsum(1.0 - y)[last] / n_neg
    out = []
    for target in target_fprs:
        # fpr is non-decreasing down the ranking: the last group within the target
        n_within = int(np.searchsorted(fpr, target, side="right"))
        if n_within == 0:
            out.append((0.0, 0.0))
        else:
            out.append((float(tpr[n_within - 1]), float(fpr[n_within - 1])))
    return out
