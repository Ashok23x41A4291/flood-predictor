"""
generate_dataset.py
--------------------
Rising Waters - Flood Prediction System

The project's original dataset (Kaggle: arbethi/rainfall-dataset) sits behind a
Kaggle login wall, so this script generates a realistic, physically-plausible
synthetic dataset with the same schema described in the project brief:

    Temp, Humidity, Cloud_Cover, Annual_Rainfall, Jun_Sep_Rainfall, class

`class` is the target (1 = flood, 0 = no flood), driven by a noisy combination
of the rainfall/humidity/cloud-cover features so the downstream ML pipeline
(missing values, outliers, scaling, 4 classifiers) has real signal to learn.

If you have access to the real Kaggle dataset, just drop it in as
`data/flood_dataset.csv` with the same column names and skip this script.

Run:
    python src/generate_dataset.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 2000

def main():
    temp = np.random.normal(28, 4, N).clip(15, 42)
    humidity = np.random.normal(70, 15, N).clip(20, 100)
    cloud_cover = np.random.normal(55, 20, N).clip(0, 100)

    # Annual rainfall (mm) - gamma distribution mimics real rainfall skew
    annual_rainfall = np.random.gamma(shape=6.0, scale=180.0, size=N).clip(200, 4500)

    # June-September (monsoon) rainfall is a big chunk of annual rainfall
    monsoon_share = np.random.normal(0.62, 0.08, N).clip(0.35, 0.85)
    jun_sep_rainfall = (annual_rainfall * monsoon_share).clip(100, 3500)

    # Inject a few missing values (to exercise the "handling missing values" epic)
    for col in [temp, humidity, cloud_cover, annual_rainfall, jun_sep_rainfall]:
        idx = np.random.choice(N, size=int(N * 0.01), replace=False)
        col[idx] = np.nan

    # Inject a few extreme outliers (to exercise the IQR-capping epic)
    out_idx = np.random.choice(N, size=int(N * 0.015), replace=False)
    annual_rainfall[out_idx] = annual_rainfall[out_idx] * np.random.uniform(2.5, 4, len(out_idx))

    # Flood risk score: higher rainfall / humidity / cloud cover => higher risk
    rain_norm = (np.nan_to_num(annual_rainfall, nan=np.nanmean(annual_rainfall)) - 200) / (4500 - 200)
    monsoon_norm = (np.nan_to_num(jun_sep_rainfall, nan=np.nanmean(jun_sep_rainfall)) - 100) / (3500 - 100)
    humidity_norm = (np.nan_to_num(humidity, nan=np.nanmean(humidity)) - 20) / (100 - 20)
    cloud_norm = (np.nan_to_num(cloud_cover, nan=np.nanmean(cloud_cover)) - 0) / 100

    risk_score = (
        0.40 * rain_norm +
        0.35 * monsoon_norm +
        0.15 * humidity_norm +
        0.10 * cloud_norm +
        np.random.normal(0, 0.06, N)  # noise so it isn't trivially separable
    )

    threshold = np.quantile(risk_score, 0.55)  # roughly balanced classes
    flood_class = (risk_score > threshold).astype(int)

    df = pd.DataFrame({
        "Temp": np.round(temp, 2),
        "Humidity": np.round(humidity, 2),
        "Cloud_Cover": np.round(cloud_cover, 2),
        "Annual_Rainfall": np.round(annual_rainfall, 2),
        "Jun_Sep_Rainfall": np.round(jun_sep_rainfall, 2),
        "class": flood_class,
    })

    df.to_csv("data/flood_dataset.csv", index=False)
    print(f"[INFO] Generated synthetic dataset -> data/flood_dataset.csv  ({len(df)} rows)")
    print(df["class"].value_counts(normalize=True).rename("class distribution"))

if __name__ == "__main__":
    main()
