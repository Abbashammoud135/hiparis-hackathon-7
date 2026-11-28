import pandas as pd
import numpy as np


def load_data(path):
    """Load CSV or Excel dataset."""
    if path.endswith(".csv"):
        return pd.read_csv(path)

    elif path.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)

    raise ValueError("Unsupported file format")


def inspect_data(df):
    """Display a comprehensive dataset overview."""

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Shape: {df.shape}")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\n========== FIRST ROWS ==========")
    print(df.head())

    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    print("\n========== MISSING VALUES ==========")
    missing = df.isnull().sum()
    print(missing[missing > 0].sort_values(ascending=False))

    print("\n========== DUPLICATES ==========")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print("\n========== STATISTICS ==========")
    print(df.describe(include="all").T)

    print("\n========== MEMORY USAGE ==========")
    print(f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")


def missing_summary(df):
    """Calculate missing value percentages."""

    result = pd.DataFrame({
        "missing_count": df.isnull().sum(),
        "missing_percentage": df.isnull().mean() * 100
    })

    return result.sort_values(
        "missing_percentage",
        ascending=False
    )


def remove_duplicates(df):
    """Remove duplicate rows."""
    return df.drop_duplicates().copy()


def separate_features_target(df, target):
    """Separate features and target variable."""

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found")

    X = df.drop(columns=[target])
    y = df[target]

    return X, y


def detect_column_types(df):
    """Identify numerical and categorical columns."""

    numerical = df.select_dtypes(
        include=np.number
    ).columns.tolist()  

    categorical = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    return numerical, categorical


def clean_column_names(df):
    """Standardize column names."""

    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace(r"[^a-zA-Z0-9_]", "", regex=True)
    )

    return df


if __name__ == "__main__":
    print("Preprocessing toolkit ready!")
