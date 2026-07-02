"""
Streamlit UI: controlled inputs, calibrated threshold, SHAP, schema validation.

Run from project root:
  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import (
    DEFAULT_DATASET_RELATIVE,
    align_columns_to_training,
    build_inference_frame,
    full_prepare_from_dataframe,
    load_dataset,
    load_dataset_from_upload,
)
from src.explainability import explain_single_row
from src.model_training import load_model_bundle, save_model_bundle, train_full_pipeline
from src.thresholds import confidence_band, prediction_uncertain
from src.training_schema import categories_for_column, validate_row_against_schema

DEFAULT_MODEL = ROOT / "models" / "saved_models" / "best_model.joblib"
DEFAULT_DATA_CSV = ROOT / DEFAULT_DATASET_RELATIVE

# User-editable raw fields (engineered columns added inside build_inference_frame)
RAW_INPUT_FIELDS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def _init_session():
    if "model_bundle" in st.session_state:
        return
    if DEFAULT_MODEL.is_file():
        st.session_state.model_bundle = load_model_bundle(DEFAULT_MODEL)
        st.session_state.ref_X = None
    else:
        st.session_state.model_bundle = None
        st.session_state.ref_X = None


def train_from_df(df: pd.DataFrame, cv: int = 5):
    X_train, X_test, y_train, y_test, _ = full_prepare_from_dataframe(df)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    pipeline, comparison_df, meta = train_full_pipeline(
        X_train, X_test, y_train, y_test, cv=cv
    )
    ref = X_train.sample(n=min(200, len(X_train)), random_state=42)
    return pipeline, comparison_df, meta, ref


def main():
    st.set_page_config(
        page_title="Churn prediction (XAI)",
        layout="wide",
    )
    _init_session()

    st.title("Explainable Customer Churn Prediction")
    st.caption(
        "Ensemble + calibrated threshold + SHAP. Categorical inputs match training data exactly."
    )

    with st.sidebar:
        st.header("Data & training")
        uploaded = st.file_uploader(
            "Upload CSV (Telco churn format)",
            type=["csv"],
        )
        default_path_str = str(DEFAULT_DATA_CSV) if DEFAULT_DATA_CSV.is_file() else ""
        path_input = st.text_input(
            "Dataset path (optional)",
            value=default_path_str,
            placeholder="data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
        )
        cv = st.slider("CV folds", 3, 10, 5)

        if DEFAULT_DATA_CSV.is_file():
            st.caption(f"Local CSV: `{DEFAULT_DATA_CSV.name}`")

        if st.button("Train on bundled data/ CSV"):
            try:
                if not DEFAULT_DATA_CSV.is_file():
                    st.error(f"Not found: {DEFAULT_DATA_CSV}")
                    return
                with st.spinner("Training (GridSearchCV + imbalance handling)..."):
                    df = load_dataset(str(DEFAULT_DATA_CSV), project_root=ROOT)
                    pipe, comp, meta, ref = train_from_df(df, cv=cv)
                    save_model_bundle(pipe, meta, DEFAULT_MODEL)
                    st.session_state.model_bundle = {
                        "pipeline": pipe,
                        "decision_threshold": meta["decision_threshold"],
                        "schema": meta["schema"],
                        "best_model_name": meta["best_model_name"],
                        "artifact_version": meta.get("artifact_version", 2),
                    }
                    st.session_state.ref_X = ref
                st.success("Training complete. Model saved.")
                st.dataframe(comp, use_container_width=True)
            except Exception as e:
                st.exception(e)

        if st.button("Train on upload / path"):
            try:
                if uploaded is not None:
                    df = load_dataset_from_upload(uploaded)
                elif path_input.strip():
                    df = load_dataset(path_input.strip(), project_root=ROOT)
                else:
                    st.error("Upload a CSV or set a path.")
                    return
                with st.spinner("Training..."):
                    pipe, comp, meta, ref = train_from_df(df, cv=cv)
                    save_model_bundle(pipe, meta, DEFAULT_MODEL)
                    st.session_state.model_bundle = {
                        "pipeline": pipe,
                        "decision_threshold": meta["decision_threshold"],
                        "schema": meta["schema"],
                        "best_model_name": meta["best_model_name"],
                        "artifact_version": meta.get("artifact_version", 2),
                    }
                    st.session_state.ref_X = ref
                st.success("Training complete.")
                st.dataframe(comp, use_container_width=True)
            except Exception as e:
                st.exception(e)

        if st.button("Reload model from disk"):
            if DEFAULT_MODEL.is_file():
                st.session_state.model_bundle = load_model_bundle(DEFAULT_MODEL)
                st.session_state.ref_X = None
                st.success("Reloaded.")
            else:
                st.warning("No saved model.")

    bundle = st.session_state.model_bundle
    if bundle is None or bundle.get("pipeline") is None:
        st.info(
            f"Train a model from the sidebar, or run `python main.py` then reload. "
            f"Expected artifact: `{DEFAULT_MODEL}`"
        )
        return

    pipe = bundle["pipeline"]
    thr = float(bundle.get("decision_threshold", 0.5))
    schema = bundle.get("schema")

    st.subheader("Single-customer prediction")
    st.caption(
        f"Decision threshold (validation-calibrated): **{thr:.3f}** — "
        f"not fixed at 0.5. Best model: **{bundle.get('best_model_name', '?')}**"
    )

    c1, c2, c3 = st.columns(3)
    raw: dict = {}

    with c1:
        sch = schema
        raw["gender"] = st.selectbox(
            "gender",
            categories_for_column("gender", sch),
            index=0,
        )
        raw["SeniorCitizen"] = st.selectbox("SeniorCitizen", [0, 1], index=0)
        raw["Partner"] = st.selectbox(
            "Partner",
            categories_for_column("Partner", sch),
        )
        raw["Dependents"] = st.selectbox(
            "Dependents",
            categories_for_column("Dependents", sch),
        )
        raw["PhoneService"] = st.selectbox(
            "PhoneService",
            categories_for_column("PhoneService", sch),
        )
        raw["MultipleLines"] = st.selectbox(
            "MultipleLines",
            categories_for_column("MultipleLines", sch),
        )
        raw["InternetService"] = st.selectbox(
            "InternetService",
            categories_for_column("InternetService", sch),
        )

    with c2:
        raw["OnlineSecurity"] = st.selectbox(
            "OnlineSecurity",
            categories_for_column("OnlineSecurity", sch),
        )
        raw["OnlineBackup"] = st.selectbox(
            "OnlineBackup",
            categories_for_column("OnlineBackup", sch),
        )
        raw["DeviceProtection"] = st.selectbox(
            "DeviceProtection",
            categories_for_column("DeviceProtection", sch),
        )
        raw["TechSupport"] = st.selectbox(
            "TechSupport",
            categories_for_column("TechSupport", sch),
        )
        raw["StreamingTV"] = st.selectbox(
            "StreamingTV",
            categories_for_column("StreamingTV", sch),
        )
        raw["StreamingMovies"] = st.selectbox(
            "StreamingMovies",
            categories_for_column("StreamingMovies", sch),
        )

    with c3:
        raw["Contract"] = st.selectbox(
            "Contract",
            categories_for_column("Contract", sch),
        )
        raw["PaperlessBilling"] = st.selectbox(
            "PaperlessBilling",
            categories_for_column("PaperlessBilling", sch),
        )
        raw["PaymentMethod"] = st.selectbox(
            "PaymentMethod",
            categories_for_column("PaymentMethod", sch),
        )
        raw["tenure"] = int(
            st.number_input("tenure (months)", min_value=0, max_value=120, value=12)
        )
        raw["MonthlyCharges"] = float(
            st.number_input("MonthlyCharges", min_value=0.0, max_value=500.0, value=50.0)
        )
        raw["TotalCharges"] = float(
            st.number_input("TotalCharges", min_value=0.0, max_value=20000.0, value=600.0)
        )

    if st.button("Predict", type="primary"):
        try:
            X_one = build_inference_frame(raw)
            if schema and schema.get("columns_order"):
                X_one = align_columns_to_training(X_one, schema["columns_order"])
                errs = validate_row_against_schema(X_one, schema)
                if errs:
                    st.error("Validation: " + "; ".join(errs))
                    return

            proba = float(pipe.predict_proba(X_one)[0, 1])
            churn = proba >= thr
            uncertain = prediction_uncertain(proba, thr, margin=0.05)
            band = confidence_band(proba, thr)

            if churn:
                st.error("### Prediction: Customer will churn ❌")
            else:
                st.success("### Prediction: Customer will stay ✅")

            m1, m2, m3 = st.columns(3)
            m1.metric("P(churn)", f"{proba:.1%}")
            m2.metric("Confidence level", band)
            m3.metric("Threshold used", f"{thr:.3f}")

            if uncertain:
                st.warning(
                    "⚠️ Model is uncertain about this prediction "
                    "(probability is close to the decision threshold)."
                )

            tmp_plot = ROOT / "outputs" / "plots"
            bg = st.session_state.ref_X
            sv, _ = explain_single_row(
                pipe,
                X_one,
                plots_dir=tmp_plot,
                X_background=bg,
            )
            img = tmp_plot / "streamlit_shap_waterfall.png"
            if img.is_file():
                st.image(str(img), caption="SHAP waterfall (TreeExplainer, positive class)")

            prep = pipe.named_steps["preprocess"]
            names = np.array(prep.get_feature_names_out())
            order = np.argsort(np.abs(sv))[::-1][:15]
            st.markdown("**Top SHAP contributions (transformed features)**")
            st.dataframe(
                pd.DataFrame({"feature": names[order], "shap_value": sv[order]}),
                use_container_width=True,
            )
        except Exception as e:
            st.exception(e)


if __name__ == "__main__":
    main()
