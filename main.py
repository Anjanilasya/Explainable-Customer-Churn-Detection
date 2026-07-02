"""
End-to-end pipeline: preprocess → train (ensemble + tuning) → evaluate → SHAP.

Usage:
  python main.py --dataset-path path/to/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import DEFAULT_DATASET_RELATIVE, full_prepare_from_path
from src.evaluation import (
    classification_report_text,
    evaluate_binary,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
    save_metrics_report,
)
from src.explainability import run_shap_explanations
from src.model_training import save_model_bundle, train_full_pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Explainable Customer Churn Prediction — full training pipeline",
    )
    p.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help=(
            "Path to the CSV. If omitted, uses data/WA_Fn-UseC_-Telco-Customer-Churn.csv "
            "under the project folder when that file exists."
        ),
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "outputs"),
        help="Directory for plots and reports.",
    )
    p.add_argument(
        "--model-path",
        type=str,
        default=str(ROOT / "models" / "saved_models" / "best_model.joblib"),
        help="Where to save the best model pipeline.",
    )
    p.add_argument("--cv", type=int, default=5, help="Cross-validation folds for tuning.")
    p.add_argument("--random-state", type=int, default=42)
    return p.parse_args()


def _resolve_dataset_arg(args: argparse.Namespace) -> str:
    if args.dataset_path:
        return args.dataset_path
    default_file = ROOT / DEFAULT_DATASET_RELATIVE
    if default_file.is_file():
        return str(default_file)
    raise SystemExit(
        "No dataset specified. Pass --dataset-path /path/to.csv or place the Telco CSV at "
        f"{default_file}"
    )


def main() -> None:
    args = parse_args()
    dataset_path = _resolve_dataset_arg(args)
    out = Path(args.output_dir)
    plots_dir = out / "plots"
    reports_dir = out / "reports"
    plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, _ = full_prepare_from_path(
        dataset_path,
        test_size=0.2,
        random_state=args.random_state,
        project_root=ROOT,
    )
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    pipeline, comparison_df, meta = train_full_pipeline(
        X_train,
        X_test,
        y_train,
        y_test,
        cv=args.cv,
    )

    save_model_bundle(pipeline, meta, args.model_path)

    thr = float(meta.get("decision_threshold", 0.5))
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= thr).astype(int)
    metrics = evaluate_binary(y_test, y_pred, y_proba)
    report = classification_report_text(y_test, y_pred)

    plot_roc_curve(
        y_test,
        y_proba,
        plots_dir / "roc_curve.png",
        title="ROC Curve (test set)",
    )
    plot_confusion_matrix(
        y_test,
        y_pred,
        plots_dir / "confusion_matrix.png",
    )
    plot_feature_importance(
        pipeline,
        X_test,
        y_test,
        plots_dir / "feature_importance.png",
    )

    comparison_md = "```\n" + comparison_df.to_string(index=False) + "\n```"
    save_metrics_report(
        metrics,
        report,
        comparison_md,
        reports_dir / "evaluation_report.md",
    )

    run_shap_explanations(
        pipeline,
        X_train,
        X_test,
        plots_dir,
    )

    print(f"Best model: {meta['best_model_name']}")
    print(f"Decision threshold (validation-calibrated): {thr:.4f}")
    print(comparison_df.to_string(index=False))
    print("Metrics:", metrics)
    print(f"Saved model to: {args.model_path}")
    print(f"Plots: {plots_dir}")
    print(f"Report: {reports_dir / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()
