"""Load, clean, engineer, and build preprocessing for churn data."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import engineer_features

# Columns expected in WA_Fn-UseC_-Telco-Customer-Churn.csv-style data
EXPECTED_COLUMNS = [
    "customerID",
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
    "Churn",
]

NUMERIC_SCALE = ["tenure", "MonthlyCharges", "TotalCharges"]
NUMERIC_PASS = ["SeniorCitizen", "avg_charge_per_month"]

# Typical local filename when the user places the Kaggle Telco file under data/
DEFAULT_DATASET_RELATIVE = Path("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def resolve_dataset_path(
    dataset_path: str | Path,
    project_root: Path | None = None,
) -> Path:
    """
    Resolve a user-supplied path. Relative paths are tried against cwd first,
    then against project_root (repo root) so `data/...` works from any cwd.
    """
    p = Path(dataset_path).expanduser()
    if p.is_file():
        return p.resolve()
    if project_root is not None:
        alt = (project_root / p).resolve()
        if alt.is_file():
            return alt
    raise FileNotFoundError(
        f"Dataset not found: {p}. Tried cwd and project root {project_root}."
    )


def load_dataset(dataset_path: str | Path, project_root: Path | None = None) -> pd.DataFrame:
    """Load CSV from a user-provided path (resolved dynamically, never a fixed-only path)."""
    path = resolve_dataset_path(dataset_path, project_root=project_root)
    return pd.read_csv(path)


def load_dataset_from_upload(file_obj: Union[BinaryIO, BytesIO]) -> pd.DataFrame:
    """Load CSV from Streamlit upload or any file-like object."""
    return pd.read_csv(file_obj)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop ID, coerce TotalCharges, handle missing values."""
    out = df.copy()
    if "customerID" in out.columns:
        out = out.drop(columns=["customerID"])

    if "TotalCharges" in out.columns:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")

    if "SeniorCitizen" in out.columns:
        out["SeniorCitizen"] = (
            pd.to_numeric(out["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
        )

    if "tenure" in out.columns:
        out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce").fillna(0).astype(int)

    out = out.replace(r"^\s*$", np.nan, regex=True)
    if "Churn" in out.columns:
        out = out.dropna(subset=["Churn"], how="any")

    for col in out.select_dtypes(include=["object"]).columns:
        if col != "Churn":
            out[col] = out[col].astype(str).str.strip()

    if "TotalCharges" in out.columns:
        med = out["TotalCharges"].median()
        out["TotalCharges"] = out["TotalCharges"].fillna(med)

    for col in out.columns:
        if out[col].isna().any() and col not in ("Churn",):
            if out[col].dtype in (np.float64, np.int64, "float64", "int64"):
                out[col] = out[col].fillna(out[col].median())
            else:
                mode = out[col].mode(dropna=True)
                fill = mode.iloc[0] if len(mode) else "Unknown"
                out[col] = out[col].fillna(fill)

    return out


def encode_target(y: pd.Series) -> pd.Series:
    """Churn: Yes/No -> 1/0."""
    ys = y.astype(str).str.strip()
    m = {"Yes": 1, "No": 0, "1": 1, "0": 0}
    return ys.map(lambda v: m.get(v, v))


def _categorical_columns(X: pd.DataFrame) -> list[str]:
    cats = []
    for c in X.columns:
        if c in NUMERIC_SCALE or c in NUMERIC_PASS:
            continue
        if X[c].dtype == object or str(X[c].dtype).startswith("category"):
            cats.append(c)
    return cats


def build_preprocess_transformer(X: pd.DataFrame) -> ColumnTransformer:
    """Fit-ready ColumnTransformer: scale selected numerics, OHE categoricals."""
    cat_cols = _categorical_columns(X)
    transformers: list[tuple[str, Any, list[str]]] = [
        ("num_scale", StandardScaler(), [c for c in NUMERIC_SCALE if c in X.columns]),
        (
            "num_pass",
            "passthrough",
            [c for c in NUMERIC_PASS if c in X.columns],
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            cat_cols,
        ),
    ]
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def prepare_raw_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """After clean + engineer: split X and y."""
    if "Churn" not in df.columns:
        raise ValueError("Column 'Churn' is required.")
    y = encode_target(df["Churn"])
    X = df.drop(columns=["Churn"])
    return X, y


def make_preprocess_pipeline(X_sample: pd.DataFrame) -> Pipeline:
    """Sklearn Pipeline with a single preprocessing step (for saving with model)."""
    return Pipeline(
        [
            ("preprocess", build_preprocess_transformer(X_sample)),
        ]
    )


def train_test_split_xy(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Stratified 80/20 split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def full_prepare_from_dataframe(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, Pipeline]:
    """Clean, engineer, split — same as path-based flow but from an in-memory DataFrame."""
    df = clean_data(df)
    df = engineer_features(df)
    X, y = prepare_raw_xy(df)
    X_train, X_test, y_train, y_test = train_test_split_xy(
        X, y, test_size=test_size, random_state=random_state
    )
    prep = make_preprocess_pipeline(X_train)
    return X_train, X_test, y_train, y_test, prep


def build_inference_frame(raw_row: dict) -> pd.DataFrame:
    """
    Build one inference row: same cleaning + feature engineering as training.
    Values must match training categories for categorical columns.
    """
    df = pd.DataFrame([raw_row])
    df = clean_data(df)
    df = engineer_features(df)
    df = df.drop(columns=["Churn"], errors="ignore")
    return df


def align_columns_to_training(X: pd.DataFrame, reference_columns: list[str]) -> pd.DataFrame:
    """Reorder / align columns to match the fitted preprocessor."""
    missing = [c for c in reference_columns if c not in X.columns]
    if missing:
        raise ValueError(f"Missing columns for prediction: {missing}")
    return X[reference_columns].copy()


def full_prepare_from_path(
    dataset_path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
    project_root: Path | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, Pipeline]:
    """
    Load, clean, engineer features, split, return raw X_train/X_test/y_train/y_test
    and an unfitted preprocess Pipeline (clone for fitting with classifier).
    """
    df = load_dataset(dataset_path, project_root=project_root)
    return full_prepare_from_dataframe(df, test_size=test_size, random_state=random_state)
