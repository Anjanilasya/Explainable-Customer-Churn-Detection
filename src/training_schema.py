"""Schema (category levels, dtypes) from training data for UI and validation."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.data_preprocessing import NUMERIC_PASS, NUMERIC_SCALE


def extract_training_schema(X: pd.DataFrame) -> Dict[str, Any]:
    """
    Per-column metadata for Streamlit: exact category lists for OHE alignment.
    """
    schema: Dict[str, Any] = {"columns_order": list(X.columns), "fields": {}}
    for col in X.columns:
        if col in NUMERIC_SCALE or col in NUMERIC_PASS:
            s = pd.to_numeric(X[col], errors="coerce")
            schema["fields"][col] = {
                "type": "numeric",
                "min": float(np.nanmin(s.values)),
                "max": float(np.nanmax(s.values)),
                "median": float(np.nanmedian(s.values)),
            }
        else:
            cats = sorted(X[col].astype(str).str.strip().unique().tolist())
            schema["fields"][col] = {"type": "categorical", "categories": cats}
    return schema


def validate_row_against_schema(row: pd.DataFrame, schema: Dict[str, Any]) -> List[str]:
    """Return list of validation error messages (empty if OK)."""
    errors: List[str] = []
    expected = set(schema.get("columns_order", []))
    got = set(row.columns)
    if expected and got != expected:
        errors.append(
            f"Column mismatch: extra={sorted(got - expected)} missing={sorted(expected - got)}"
        )
    fields = schema.get("fields", {})
    for col in row.columns:
        if col not in fields:
            continue
        meta = fields[col]
        v = row[col].iloc[0]
        if meta["type"] == "categorical":
            allowed = set(meta["categories"])
            if str(v).strip() not in allowed:
                errors.append(f"{col}: value {v!r} not in training categories.")
        elif meta["type"] == "numeric":
            try:
                float(v)
            except (TypeError, ValueError):
                errors.append(f"{col}: expected numeric.")
    return errors


# Raw input columns (before avg_charge_per_month / tenure_group). Used when schema is absent.
DEFAULT_TELCO_CATEGORICALS: Dict[str, List[str]] = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}


def categories_for_column(col: str, schema: Dict[str, Any] | None) -> List[str]:
    """Exact category list for dropdowns: training schema first, else Telco defaults."""
    if schema and col in schema.get("fields", {}):
        meta = schema["fields"][col]
        if meta.get("type") == "categorical":
            return list(meta["categories"])
    return list(DEFAULT_TELCO_CATEGORICALS.get(col, []))
