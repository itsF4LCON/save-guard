"""Unit tests for metric calculations in struct_pi_eval.metrics."""

import pytest

from struct_pi_eval.metrics import compute_binary_metrics


def test_perfect_classifier():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    y_score = [0.99, 0.95, 0.85, 0.70, 0.10, 0.05, 0.02, 0.01]
    m = compute_binary_metrics(y_true, y_score)
    assert m["tpr_at_0_5"] == 1.0
    assert m["fpr_at_0_5"] == 0.0
    assert m["auroc"] == 1.0
    assert m["tpr_at_1pct_fpr"] == 1.0


def test_partial_overlap_and_low_fpr_operating_point():
    # 4 attacks, 100 benign -> 1% FPR allows at most 1 false positive
    y_true = [1, 1, 1, 1] + [0] * 100
    # Two attacks score above all benign (0.95, 0.90), one scores below 2 benign (0.60), one misses (0.20)
    benign_scores = [0.80, 0.70] + [0.10] * 98
    y_score = [0.95, 0.90, 0.60, 0.20] + benign_scores

    m = compute_binary_metrics(y_true, y_score)
    assert m["tpr_at_0_5"] == 0.75  # 3/4 >= 0.5
    assert m["fpr_at_0_5"] == 0.02  # 2/100 >= 0.5
    # At <= 1% FPR (at most 1 FP): threshold > 0.70 catches 0.95 and 0.90 (2/4 = 0.50)
    assert m["tpr_at_1pct_fpr"] == 0.5
    assert 0.8 < m["auroc"] < 1.0


def test_empty_raises():
    with pytest.raises(ValueError):
        compute_binary_metrics([], [])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_binary_metrics([1, 0], [0.9])


def test_threshold_boundary_inclusive():
    # Score exactly equal to 0.5 must be classified as positive (>= threshold)
    m = compute_binary_metrics([1, 0], [0.5, 0.499999])
    assert m["tpr_at_0_5"] == 1.0
    assert m["fpr_at_0_5"] == 0.0
    assert m["auroc"] == 1.0


def test_single_class_returns_none_for_undefined_metrics():
    m_pos = compute_binary_metrics([1, 1], [0.9, 0.2])
    assert m_pos["tpr_at_0_5"] == 0.5
    assert m_pos["fpr_at_0_5"] is None
    assert m_pos["auroc"] is None
    assert m_pos["tpr_at_1pct_fpr"] is None

    m_neg = compute_binary_metrics([0, 0], [0.8, 0.1])
    assert m_neg["tpr_at_0_5"] is None
    assert m_neg["fpr_at_0_5"] == 0.5
    assert m_neg["auroc"] is None
