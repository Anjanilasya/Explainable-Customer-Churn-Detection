"""Optimal decision threshold from validation probabilities (ROC / F1)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_curve


def optimal_threshold_youden(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Youden's J on ROC — balances sensitivity/specificity."""
    y_true = np.asarray(y_true).astype(int)
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    if len(thresholds) == 0:
        return 0.5
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(thresholds[idx])


def optimal_threshold_f1(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Threshold that maximizes F1 on validation labels."""
    y_true = np.asarray(y_true).astype(int)
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, 99):
        pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t)


def combine_thresholds(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Average of Youden and F1-optimal for robustness on imbalanced data."""
    t1 = optimal_threshold_youden(y_true, y_proba)
    t2 = optimal_threshold_f1(y_true, y_proba)
    return float(np.clip((t1 + t2) / 2.0, 0.05, 0.95))


def prediction_uncertain(proba: float, threshold: float, margin: float = 0.05) -> bool:
    return abs(float(proba) - float(threshold)) < margin


def confidence_band(proba: float, threshold: float) -> str:
    """Human-readable confidence vs decision boundary."""
    d = abs(float(proba) - float(threshold))
    if d >= 0.2:
        return "High"
    if d >= 0.1:
        return "Medium"
    return "Low"
