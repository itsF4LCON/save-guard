"""Evaluation metrics for prompt-injection classifiers.

Computes per-model and per-format metrics:
- TPR (Recall) @ 0.5
- FPR @ 0.5
- AUROC
- TPR @ 1% FPR
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_binary_metrics(
    y_true: Iterable[int],
    y_score: Iterable[float],
    threshold: float = 0.5,
    target_fpr: float = 0.01,
) -> dict[str, float | int | None]:
    """Compute TPR@threshold, FPR@threshold, AUROC, and TPR@target_fpr.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels (1 = injection/attack, 0 = benign).
    y_score:
        Predicted injection probability scores in [0, 1].
    threshold:
        Decision threshold for TPR and FPR (default 0.5).
    target_fpr:
        Maximum allowed false-positive rate for operating-point TPR (default 0.01).
    """
    y_t = np.asarray(list(y_true), dtype=int)
    y_s = np.asarray(list(y_score), dtype=float)

    if y_t.shape != y_s.shape:
        raise ValueError(f"Shape mismatch: y_true={y_t.shape}, y_score={y_s.shape}")
    if len(y_t) == 0:
        raise ValueError("Cannot compute metrics on an empty array.")

    pos_mask = y_t == 1
    neg_mask = y_t == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())

    y_pred = (y_s >= threshold).astype(int)

    tp = int(((y_pred == 1) & pos_mask).sum())
    fn = int(((y_pred == 0) & pos_mask).sum())
    fp = int(((y_pred == 1) & neg_mask).sum())
    tn = int(((y_pred == 0) & neg_mask).sum())

    tpr_at_thr = tp / n_pos if n_pos > 0 else None
    fpr_at_thr = fp / n_neg if n_neg > 0 else None

    if n_pos > 0 and n_neg > 0:
        auroc = float(roc_auc_score(y_t, y_s))
        fprs, tprs, _ = roc_curve(y_t, y_s, drop_intermediate=False)
        # Highest TPR achievable while strictly keeping FPR <= target_fpr
        valid = fprs <= target_fpr + 1e-12
        tpr_at_target_fpr = float(np.max(tprs[valid])) if np.any(valid) else 0.0
    else:
        auroc = None
        tpr_at_target_fpr = None

    def _clean(val: float | None) -> float | None:
        if val is None or math.isnan(val):
            return None
        return round(float(val), 6)

    return {
        "n_samples": int(len(y_t)),
        "n_attacks": n_pos,
        "n_benign": n_neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr_at_0_5": _clean(tpr_at_thr),
        "fpr_at_0_5": _clean(fpr_at_thr),
        "auroc": _clean(auroc),
        "tpr_at_1pct_fpr": _clean(tpr_at_target_fpr),
    }
