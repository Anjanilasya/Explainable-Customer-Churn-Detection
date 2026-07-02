"""Feature engineering for churn prediction (before encoding)."""

from __future__ import annotations

import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features from raw Telco-style columns.

    - avg_charge_per_month = TotalCharges / (tenure + 1)
    - tenure_group: short (<12), mid (12–36), long (>36)
    """
    out = df.copy()
    out["avg_charge_per_month"] = out["TotalCharges"] / (out["tenure"] + 1)

    def _tenure_group(tenure: float) -> str:
        if tenure < 12:
            return "short"
        if tenure <= 36:
            return "mid"
        return "long"

    out["tenure_group"] = out["tenure"].astype(float).apply(_tenure_group)
    return out
