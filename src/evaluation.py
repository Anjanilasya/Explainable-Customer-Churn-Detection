"""Metrics, plots, and reports for churn models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline


def evaluate_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: str | Path,
    title: str = "Confusion Matrix",
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No churn", "Churn"],
        yticklabels=["No churn", "Churn"],
    )
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    out_path: str | Path,
    title: str = "ROC Curve",
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _feature_names(pipeline: Pipeline) -> np.ndarray:
    prep = pipeline.named_steps["preprocess"]
    return prep.get_feature_names_out()


def plot_feature_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    out_path: str | Path,
    top_n: int = 20,
    random_state: int = 42,
) -> None:
    """Permutation importance (works for any classifier in the pipeline)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = _feature_names(pipeline)
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=15,
        random_state=random_state,
        n_jobs=-1,
        scoring="roc_auc",
    )
    order = np.argsort(result.importances_mean)[::-1][:top_n]
    plt.figure(figsize=(8, max(4, top_n * 0.25)))
    plt.barh(
        range(len(order)),
        result.importances_mean[order][::-1],
        xerr=result.importances_std[order][::-1],
    )
    plt.yticks(range(len(order)), names[order][::-1])
    plt.xlabel("Mean ROC-AUC drop (permutation importance)")
    plt.title("Feature importance (permutation)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def classification_report_text(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> str:
    return classification_report(
        y_true,
        y_pred,
        target_names=["No churn", "Churn"],
        digits=4,
    )


def save_metrics_report(
    metrics: Dict[str, float],
    report_text: str,
    comparison_md: Optional[str],
    out_path: str | Path,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Evaluation report",
        "",
        "## Metrics",
        "",
    ]
    for k, v in metrics.items():
        lines.append(f"- **{k}**: {v:.4f}")
    lines.extend(["", "## Classification report", "", "```", report_text.strip(), "```", ""])
    if comparison_md:
        lines.extend(["## Model comparison", "", comparison_md, ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")
