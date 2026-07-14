"""
data_preprocessing.py
----------------------
Rising Waters - Flood Prediction System
Epic 3: Data Pre-processing

Implements, in order:
    1. Handling Missing Values
    2. Handling Outliers (IQR-based capping)
    3. Handling Categorical Values (feature mapping / label encoding, if any)
    4. Splitting Data into Training and Test Sets
    5. Feature Scaling (StandardScaler)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def handle_missing_values(dataset: pd.DataFrame) -> pd.DataFrame:
    """Fill numeric missing values with the column median (robust to skew/outliers)."""
    print("[INFO] Missing values before handling:\n", dataset.isnull().sum())
    for col in dataset.columns:
        if dataset[col].isnull().any():
            dataset[col] = dataset[col].fillna(dataset[col].median())
    print("[INFO] Missing values after handling:\n", dataset.isnull().sum())
    return dataset


def handle_outliers(dataset: pd.DataFrame, columns) -> pd.DataFrame:
    """IQR-based capping: values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] are capped."""
    for col in columns:
        q1 = dataset[col].quantile(0.25)
        q3 = dataset[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        dataset[col] = dataset[col].clip(lower=lower, upper=upper)
    return dataset


def handle_categorical_values(dataset: pd.DataFrame) -> pd.DataFrame:
    """Label-encode any remaining text/categorical columns (none in the numeric
    weather dataset by default, but kept generic for real-world data)."""
    for col in dataset.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        dataset[col] = le.fit_transform(dataset[col].astype(str))
    return dataset


def split_and_scale(dataset: pd.DataFrame, target_col: str = "class"):
    """Create X / y, split into train/test, and fit-transform a StandardScaler
    on X (never on y)."""
    X = dataset.drop(target_col, axis=1)
    y = dataset[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=10
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, list(X.columns)


def preprocess(dataset: pd.DataFrame, target_col: str = "class"):
    """Run the full Epic 3 pipeline and return train/test splits + scaler."""
    dataset = dataset.copy()
    numeric_cols = [c for c in dataset.columns if c != target_col]

    dataset = handle_missing_values(dataset)
    dataset = handle_outliers(dataset, numeric_cols)
    dataset = handle_categorical_values(dataset)

    return split_and_scale(dataset, target_col)
