"""SHAP-based explainability for the churn pipeline (FINAL STABLE VERSION)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


# -------------------------------
# Transform data using pipeline
# -------------------------------
def _transformed_matrix(pipeline: Pipeline, X: pd.DataFrame):
    prep = pipeline.named_steps["preprocess"]
    Xt = prep.transform(X)
    names = prep.get_feature_names_out()
    return Xt, names


# -------------------------------
# Pick stable model for SHAP
# -------------------------------
def _safe_tree_model(pipeline: Pipeline):
    clf = pipeline.named_steps["classifier"]

    # 🔥 extract RandomForest from VotingClassifier
    if hasattr(clf, "named_estimators_") and "rf" in clf.named_estimators_:
        return clf.named_estimators_["rf"]

    return clf


def _churn_class_explanation(explanation: shap.Explanation) -> shap.Explanation:
    """Binary classifiers: use output index 1 (positive / churn). Single-output: use as-is."""
    values = np.asarray(explanation.values)
    if values.ndim == 3 and values.shape[-1] >= 2:
        return explanation[..., 1]
    return explanation


# -------------------------------
# Main SHAP function
# -------------------------------
def explain_single_row(
    pipeline: Pipeline,
    X_row: pd.DataFrame,
    plots_dir: Optional[str | Path] = None,
    X_background: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, float]:

    # Transform input
    Xt, feat_names = _transformed_matrix(pipeline, X_row)
    model = _safe_tree_model(pipeline)

    Xt_dense = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)

    explanation: Optional[shap.Explanation] = None
    sv_row = np.zeros(Xt.shape[1], dtype=float)
    value_error: Optional[str] = None

    try:
        explainer = shap.TreeExplainer(model)
        # Callable form returns Explanation (required for waterfall in SHAP >= 0.42).
        explanation = explainer(Xt_dense)
        churn_explanation = _churn_class_explanation(explanation)
        sv_row = np.asarray(churn_explanation.values[0], dtype=float).ravel()
    except Exception as exc:
        value_error = f"SHAP values failed: {exc!r}"

    if plots_dir:
        p = Path(plots_dir)
        p.mkdir(parents=True, exist_ok=True)
        err_lines: list[str] = []
        if value_error:
            err_lines.append(value_error)
        if explanation is not None:
            try:
                churn_explanation = _churn_class_explanation(explanation)
                plt.figure()
                shap.plots.waterfall(churn_explanation[0], show=False, max_display=15)
                plt.tight_layout()
                plt.savefig(p / "streamlit_shap_waterfall.png", dpi=120)
                plt.close()
            except Exception as exc:
                err_lines.append(f"SHAP plot failed: {exc!r}")
        if err_lines:
            with open(p / "streamlit_shap_error.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(err_lines) + "\n")

    # Prediction probability
    proba = float(pipeline.predict_proba(X_row)[0, 1])

    return sv_row, proba