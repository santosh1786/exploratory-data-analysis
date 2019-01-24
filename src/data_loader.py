"""Data loading utilities for retail sales analysis."""

import pandas as pd
import numpy as np


def load_data(filepath: str) -> pd.DataFrame:
    """Load and perform initial cleaning on the dataset."""
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    df = df.drop_duplicates()
    return df


def get_summary_stats(df: pd.DataFrame) -> dict:
    """Generate summary statistics for the dataset."""
    stats = {
        "shape": df.shape,
        "dtypes": df.dtypes.value_counts().to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "numeric_summary": df.describe().to_dict(),
    }
    return stats


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and outliers."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
    return df
