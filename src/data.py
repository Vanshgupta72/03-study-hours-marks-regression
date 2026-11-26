"""Load and validate study-hours/marks data."""
import pandas as pd
import numpy as np
from .config import DEFAULT_DATA_PATH, FEATURE, TARGET

def load_dataset(path=DEFAULT_DATA_PATH):
    df = pd.read_csv(path)
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    missing = {FEATURE, TARGET}.difference(df.columns)
    if missing:
        raise ValueError(f"CSV must contain columns {FEATURE!r} and {TARGET!r}; missing: {sorted(missing)}")
    df = df[[FEATURE, TARGET]].copy()
    for column in (FEATURE, TARGET):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df.isna().any().any():
        raise ValueError("HOURS and MARKS must contain only numeric, non-missing values.")
    if not np.isfinite(df[[FEATURE, TARGET]].to_numpy()).all():
        raise ValueError("HOURS and MARKS must contain finite values.")
    if (df[FEATURE] < 0).any():
        raise ValueError("HOURS cannot be negative.")
    if ((df[TARGET] < 0) | (df[TARGET] > 100)).any():
        raise ValueError("MARKS must be between 0 and 100. Update validation if your marks use another scale.")
    if len(df) < 5:
        raise ValueError("At least 5 valid rows are required for a train/test split.")
    return df
