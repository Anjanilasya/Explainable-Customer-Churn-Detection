"""Ensemble model training with tuning, class imbalance (sample weights), CV, threshold."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.data_preprocessing import build_preprocess_transformer
from src.thresholds import combine_thresholds
from src.training_schema import extract_training_schema


def _base_estimators() -> List[Tuple[str, Any]]:
    """Single imbalance strategy: sample_weight in fit (avoids double-counting vs class_weight)."""
    return [
        ("rf", RandomForestClassifier(random_state=42, n_jobs=-1)),
        ("gb", GradientBoostingClassifier(random_state=42)),
        (
            "xgb",
            XGBClassifier(
                random_state=42,
                eval_metric="logloss",
                n_jobs=-1,
            ),
        ),
        ("ada", AdaBoostClassifier(random_state=42)),
    ]


def _param_grids() -> Dict[str, Dict[str, List[Any]]]:
    return {
        "rf": {
            "n_estimators": [150, 250],
            "max_depth": [10, 20, None],
            "min_samples_leaf": [1, 2, 4],
        },
        "gb": {
            "n_estimators": [120, 180],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5],
        },
        "xgb": {
            "n_estimators": [120, 200],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0],
        },
        "ada": {
            "n_estimators": [80, 120],
            "learning_rate": [0.5, 1.0],
        },
    }


def build_voting_classifier(
    tuned_estimators: List[Tuple[str, Any]],
) -> VotingClassifier:
    return VotingClassifier(
        estimators=list(tuned_estimators),
        voting="soft",
        n_jobs=-1,
    )


def cross_val_auc(model: Any, X: np.ndarray, y: np.ndarray, cv: int = 5) -> float:
    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    return float(np.mean(scores))


def train_full_pipeline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    cv: int = 5,
) -> Tuple[Pipeline, pd.DataFrame, Dict[str, Any]]:
    """
    Tune on inner train; evaluate on test; fit final Pipeline on full X_train.
    Balanced sample weights address class imbalance; threshold tuned on validation split.
    """
    y_train = np.asarray(y_train).astype(int)
    y_test = np.asarray(y_test).astype(int)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        stratify=y_train,
        random_state=42,
    )

    preprocess = build_preprocess_transformer(X_tr)
    preprocess.fit(X_tr, y_tr)
    X_tr_m = preprocess.transform(X_tr)
    X_val_m = preprocess.transform(X_val)
    X_te_m = preprocess.transform(X_test)

    sw_tr = compute_sample_weight("balanced", y_tr)
    sw_full = compute_sample_weight("balanced", y_train)

    grids = _param_grids()
    cv_info: Dict[str, Any] = {}
    tuned_estimators: List[Tuple[str, Any]] = []

    for name, est in _base_estimators():
        gs = GridSearchCV(
            clone(est),
            grids[name],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_tr_m, y_tr, sample_weight=sw_tr)
        tuned_estimators.append((name, gs.best_estimator_))
        cv_info[name] = {
            "best_params": gs.best_params_,
            "best_score_cv": float(gs.best_score_),
            "mean_cv_auc_manual": cross_val_auc(
                gs.best_estimator_, X_tr_m, y_tr, cv=cv
            ),
        }

    tuned_map = dict(tuned_estimators)
    candidates: Dict[str, float] = {}

    for name, est in tuned_estimators:
        est.fit(X_tr_m, y_tr, sample_weight=sw_tr)
        proba = est.predict_proba(X_te_m)[:, 1]
        candidates[name] = roc_auc_score(y_test, proba)

    voting = build_voting_classifier(tuned_estimators)
    voting.fit(X_tr_m, y_tr, sample_weight=sw_tr)
    candidates["voting_soft"] = roc_auc_score(
        y_test, voting.predict_proba(X_te_m)[:, 1]
    )
    cv_info["voting_soft"] = {
        "mean_cv_auc_manual": cross_val_auc(voting, X_tr_m, y_tr, cv=cv),
    }

    best_name = max(candidates.keys(), key=lambda k: candidates[k])

    if best_name == "voting_soft":
        classifier = build_voting_classifier(
            [(n, clone(e)) for n, e in tuned_estimators]
        )
    else:
        classifier = clone(tuned_map[best_name])

    full_pipeline = Pipeline(
        [
            ("preprocess", build_preprocess_transformer(X_train)),
            ("classifier", classifier),
        ]
    )
    full_pipeline.fit(
        X_train,
        y_train,
        classifier__sample_weight=sw_full,
    )

    y_val_proba = full_pipeline.predict_proba(X_val)[:, 1]
    decision_threshold = combine_thresholds(y_val, y_val_proba)

    schema = extract_training_schema(X_train)

    rows = [{"model": k, "test_roc_auc": v} for k, v in candidates.items()]
    comparison_df = (
        pd.DataFrame(rows).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    )

    meta: Dict[str, Any] = {
        "cv_info": cv_info,
        "best_model_name": best_name,
        "comparison": comparison_df,
        "decision_threshold": decision_threshold,
        "schema": schema,
        "artifact_version": 2,
    }
    return full_pipeline, comparison_df, meta


def save_model_bundle(
    pipeline: Pipeline,
    meta: Dict[str, Any],
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "decision_threshold": meta.get("decision_threshold", 0.5),
        "schema": meta.get("schema"),
        "best_model_name": meta.get("best_model_name"),
        "artifact_version": meta.get("artifact_version", 2),
    }
    joblib.dump(bundle, path)


def load_model_bundle(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    obj = joblib.load(path)
    if isinstance(obj, dict) and "pipeline" in obj:
        return obj
    return {
        "pipeline": obj,
        "decision_threshold": 0.5,
        "schema": None,
        "artifact_version": 1,
    }


def save_model(pipeline: Pipeline, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
