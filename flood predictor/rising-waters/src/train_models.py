"""
train_models.py
-----------------
Rising Waters - Flood Prediction System
Epic 4: Model Building

Trains Decision Tree, Random Forest, KNN, and XGBoost classifiers, compares
their accuracy / confusion matrix / classification report, and saves the
best-performing model (and the fitted scaler) with Joblib as described in
the project brief:

    models/floods.save      <- trained classifier
    models/transform.save   <- fitted StandardScaler

Run:
    python src/train_models.py
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from data_preprocessing import preprocess


def decisionTree(X_train, X_test, y_train, y_test):
    print("\n==== DECISION TREE MODEL BUILDING ====")
    model = DecisionTreeClassifier(random_state=10)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    _report("Decision Tree", y_test, y_pred)
    return model, y_pred


def randomForest(X_train, X_test, y_train, y_test):
    print("\n==== RANDOM FOREST MODEL BUILDING ====")
    model = RandomForestClassifier(n_estimators=200, random_state=10)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    _report("Random Forest", y_test, y_pred)
    return model, y_pred


def KNN(X_train, X_test, y_train, y_test):
    print("\n==== KNN MODEL BUILDING ====")
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    _report("KNN", y_test, y_pred)
    return model, y_pred


def xgboostModel(X_train, X_test, y_train, y_test):
    print("\n==== XGBOOST MODEL BUILDING ====")
    if HAS_XGBOOST:
        model = XGBClassifier(
            n_estimators=200,
            eval_metric="logloss", random_state=10
        )
    else:
        # Fallback: GradientBoostingClassifier behaves like XGBoost's
        # sklearn-compatible sibling if the xgboost package isn't installed.
        print("[WARN] xgboost not installed, falling back to GradientBoostingClassifier")
        model = GradientBoostingClassifier(random_state=10)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    _report("XGBoost", y_test, y_pred)
    return model, y_pred


def _report(name, y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    cr = classification_report(y_test, y_pred)
    print(f"[INFO] {name} accuracy: {acc:.4f}")
    print("[INFO] Confusion Matrix:\n", cm)
    print("[INFO] Classification Report:\n", cr)
    return acc


def compareModels(results: dict):
    """results: {model_name: (accuracy, model, y_pred)}"""
    print("\n==== COMPARING THE MODELS ====")
    for name, (acc, _, _) in results.items():
        print(f"  {name:<15} accuracy = {acc:.4f}")
    best_name = max(results, key=lambda k: results[k][0])
    print(f"\n[INFO] Best model: {best_name} (accuracy = {results[best_name][0]:.4f})")
    return best_name


def main():
    os.makedirs("models", exist_ok=True)

    dataset_path = "data/flood_dataset.csv"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"{dataset_path} not found. Run `python src/generate_dataset.py` first "
            "(or drop the real Kaggle dataset in as data/flood_dataset.csv)."
        )

    dataset = pd.read_csv(dataset_path)
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(dataset, target_col="class")

    results = {}
    dt_model, dt_pred = decisionTree(X_train, X_test, y_train, y_test)
    results["Decision Tree"] = (accuracy_score(y_test, dt_pred), dt_model, dt_pred)

    rf_model, rf_pred = randomForest(X_train, X_test, y_train, y_test)
    results["Random Forest"] = (accuracy_score(y_test, rf_pred), rf_model, rf_pred)

    knn_model, knn_pred = KNN(X_train, X_test, y_train, y_test)
    results["KNN"] = (accuracy_score(y_test, knn_pred), knn_model, knn_pred)

    xgb_model, xgb_pred = xgboostModel(X_train, X_test, y_train, y_test)
    results["XGBoost"] = (accuracy_score(y_test, xgb_pred), xgb_model, xgb_pred)

    best_name = compareModels(results)
    best_model = results[best_name][1]

    # Evaluating Performance and Saving the Model
    joblib.dump(best_model, "models/floods.save")
    joblib.dump(scaler, "models/transform.save")
    joblib.dump(feature_names, "models/feature_names.save")

    print(f"\n[INFO] Saved best model ({best_name}) -> models/floods.save")
    print("[INFO] Saved fitted scaler          -> models/transform.save")
    print("[INFO] Saved feature name order     -> models/feature_names.save")


if __name__ == "__main__":
    main()
