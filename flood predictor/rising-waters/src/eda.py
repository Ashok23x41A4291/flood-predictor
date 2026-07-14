"""
eda.py
-------
Rising Waters - Flood Prediction System
Epic 2: Visualizing and Analysing the Data

Generates:
    docs/eda_univariate.png    - histograms of each feature
    docs/eda_heatmap.png       - correlation heatmap (multivariate analysis)
    docs/eda_describe.csv      - descriptive statistics table

Run:
    python src/eda.py
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    os.makedirs("docs", exist_ok=True)
    dataset = pd.read_csv("data/flood_dataset.csv")

    print("[INFO] Shape:", dataset.shape)
    print("[INFO] Info:")
    dataset.info()
    print("[INFO] Descriptive statistics:\n", dataset.describe())
    dataset.describe().to_csv("docs/eda_describe.csv")

    # --- Univariate analysis ---
    numeric_cols = dataset.select_dtypes(include="number").columns
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flatten(), numeric_cols):
        sns.histplot(dataset[col], kde=True, ax=ax, color="#2E7DA1")
        ax.set_title(col)
    for ax in axes.flatten()[len(numeric_cols):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("docs/eda_univariate.png", dpi=140)
    plt.close()

    # --- Multivariate analysis: correlation heatmap ---
    plt.figure(figsize=(8, 6))
    sns.heatmap(dataset.corr(), annot=True, cmap="YlGnBu", cbar=True, fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("docs/eda_heatmap.png", dpi=140)
    plt.close()

    print("[INFO] Saved docs/eda_univariate.png, docs/eda_heatmap.png, docs/eda_describe.csv")


if __name__ == "__main__":
    main()
